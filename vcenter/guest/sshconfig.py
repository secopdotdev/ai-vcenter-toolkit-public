"""Append-only ``~/.ssh/config`` onboarding for provisioned VMs.

After a successful deploy the VM is added to the workstation's SSH client config so
``ssh <vmname>`` connects as ``devops`` with the dedicated key — no manual editing.

Never overwrite hand-written content: writes are confined to a dedicated include file
``~/.ssh/config.d/vcenter-vms`` and, within it, to a per-VM marker-delimited block. Any
content outside a VM's markers — including the operator's own ``~/.ssh/config`` — is
never rewritten; the only edit to ``~/.ssh/config`` is a one-line ``Include`` prepended
if (and only if) it is absent.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from vcenter.guest.keys import guest_username

if TYPE_CHECKING:
    import paramiko

logger = logging.getLogger(__name__)

_INCLUDE_DIR = "config.d"
_INCLUDE_FILE = "vcenter-vms"
_INCLUDE_LINE = f"Include {_INCLUDE_DIR}/{_INCLUDE_FILE}"
_KNOWN_HOSTS_DIR = "known_hosts.d"
_KNOWN_HOSTS_FILE = "vcenter-vms"
_LOCK_FILE = ".vcenter-vms.lock"
_LOCK_TIMEOUT = 30.0

if sys.platform == "win32":
    import msvcrt

    def _try_lock(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

else:
    import fcntl

    def _try_lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _ssh_dir() -> Path:
    return Path.home() / ".ssh"


def known_hosts_path() -> Path:
    """Return the dedicated known_hosts file path for provisioned VMs.

    Scoped to this toolkit's VMs (``~/.ssh/known_hosts.d/vcenter-vms``), separate
    from the operator's own ``~/.ssh/known_hosts`` — so evicting a stale entry for
    a reused DHCP IP never touches the operator's unrelated host-key trust store.
    """
    return _ssh_dir() / _KNOWN_HOSTS_DIR / _KNOWN_HOSTS_FILE


@contextmanager
def _writer_lock() -> Iterator[None]:
    """Hold the inter-process lock every SSH config read-modify-write needs.

    Raises:
        ValueError: another process still holds it after ``_LOCK_TIMEOUT`` seconds.
    """
    ssh_dir = _ssh_dir()
    ssh_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    lock_path = ssh_dir / _LOCK_FILE
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        deadline = time.monotonic() + _LOCK_TIMEOUT
        while True:
            try:
                _try_lock(fd)
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise ValueError(
                        f"SSH config is locked by another writer ({lock_path}); nothing was "
                        "changed."
                    ) from exc
                time.sleep(0.05)
        yield
    finally:
        os.close(fd)  # closing releases the lock


class KnownHostsError(ValueError):
    """The toolkit's known_hosts file cannot be parsed."""


def load_known_hosts(client: paramiko.SSHClient) -> None:
    """Load the toolkit's known_hosts file into *client*, before it connects.

    A key that differs from the recorded one is then refused
    (``paramiko.BadHostKeyException``); the caller's ``AutoAddPolicy`` still records a
    host seen for the first time (trust on first use).

    Raises:
        KnownHostsError: a line of the file cannot be parsed.
    """
    from paramiko.hostkeys import InvalidHostKey

    path = known_hosts_path()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.touch(mode=0o600, exist_ok=True)
    try:
        client.load_host_keys(str(path))
    except (InvalidHostKey, ValueError) as exc:
        detail = (
            f"the key on the line for {exc.line.split()[0]} is not valid"
            if isinstance(exc, InvalidHostKey)
            else str(exc)
        )
        raise KnownHostsError(
            f"Cannot read the known_hosts file {path}: {detail}. Nothing was sent; fix or "
            "delete that line and re-run."
        ) from exc


def changed_host_key_message(host: str, port: int = 22) -> str:
    """The error text for a refused host key, with the command that forgets it (PURE)."""
    entry = host if port == 22 else f"'[{host}]:{port}'"
    return (
        f"The SSH host key of {host} differs from the recorded one; nothing was sent. If "
        f"the VM was re-provisioned, run 'ssh-keygen -R {entry} -f {known_hosts_path()}' "
        "and re-run."
    )


def evict_stale_host_key(ip: str, *, known_hosts_file: Path | None = None) -> None:
    """Remove any existing host-key entry for *ip* from *known_hosts_file*.

    Idempotent and safe to call before the known_hosts file (or its parent
    directory) exists — both are created first, so ``ssh-keygen -R`` always
    operates on an existing (possibly empty) file rather than gambling on its
    missing-file behavior. Safe to call repeatedly; a no-op result on a
    already-absent entry is ssh-keygen's own concern, not this function's.
    """
    resolved = known_hosts_file if known_hosts_file is not None else known_hosts_path()
    resolved.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    resolved.touch(mode=0o600, exist_ok=True)
    # fixed argv, no shell, ip is caller-controlled not raw shell input
    subprocess.run(  # noqa: S603
        ["ssh-keygen", "-R", ip, "-f", str(resolved)],  # noqa: S607
        capture_output=True,
        check=False,
    )


def _begin(vm: str) -> str:
    return f"# >>> vcenter-toolkit {vm} >>>"


def _end(vm: str) -> str:
    return f"# <<< vcenter-toolkit {vm} <<<"


def render_block(vm: str, ip: str, key_path: Path, *, username: str | None = None) -> str:
    """Render the marker-delimited SSH ``Host`` block for *vm* (PURE).

    Raises:
        ValueError: *ip* is not an IP address, or *vm*, *ip* or the user name is empty
            or holds whitespace or a control character. Each lands in the SSH config,
            where a newline would add a directive such as ``ProxyCommand``; *ip* comes
            from the guest.
    """
    username = username or guest_username()
    for label, value in (("VM name", vm), ("IP address", ip), ("user name", username)):
        if not value or not value.isprintable() or any(c.isspace() for c in value):
            raise ValueError(
                f"Refusing to write SSH config: the {label} {value!r} is empty or holds "
                "whitespace or a control character."
            )
    try:
        ipaddress.ip_address(ip)
    except ValueError as exc:
        raise ValueError(f"Refusing to write SSH config: {ip!r} is not an IP address.") from exc
    return "\n".join(
        [
            _begin(vm),
            f"Host {vm}",
            f"    HostName {ip}",
            f"    User {username}",
            f"    IdentityFile {key_path}",
            "    IdentitiesOnly yes",
            f"    UserKnownHostsFile {known_hosts_path()}",
            "    StrictHostKeyChecking accept-new",
            _end(vm),
            "",
        ]
    )


def _replace_block(existing: str, vm: str, block: str) -> str:
    """Return *existing* with *vm*'s managed block replaced, or appended if absent.

    Only the region between this VM's begin/end markers is touched — every other line
    (other VMs, human edits) is preserved byte-for-byte.
    """
    begin, end = _begin(vm), _end(vm)
    lines = existing.splitlines()
    if begin not in lines:
        # No existing block for this VM — append.
        prefix = existing if existing.endswith("\n") or not existing else existing + "\n"
        return prefix + block
    start_i = lines.index(begin)
    try:
        end_i = lines.index(end, start_i)
    except ValueError as exc:
        # A begin marker with no matching end is externally-corrupted state; appending a
        # second block would let the stale one silently win (ssh keeps the first Host match).
        raise ValueError(
            f"Corrupt SSH config: the begin marker for '{vm}' has no matching end marker. "
            "Repair ~/.ssh/config.d/vcenter-vms by hand before re-running."
        ) from exc
    new_lines = lines[:start_i] + block.rstrip("\n").splitlines() + lines[end_i + 1 :]
    return "\n".join(new_lines) + "\n"


def _ensure_include(config_path: Path) -> None:
    """Prepend the ``Include config.d/vcenter-vms`` line to ~/.ssh/config if absent."""
    existing = config_path.read_text(encoding="utf-8") if config_path.is_file() else ""
    if any(line.strip() == _INCLUDE_LINE for line in existing.splitlines()):
        return
    new = f"{_INCLUDE_LINE}\n{existing}" if existing else f"{_INCLUDE_LINE}\n"
    _atomic_write(config_path, new, mode=0o600)


def _atomic_write(path: Path, content: str, *, mode: int) -> None:
    """Write *content* to *path* via a temp file + replace, with a restrictive mode."""
    # A unique O_EXCL temp file (mkstemp): a shared name lets two writers clobber each other.
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(content.encode("utf-8"))
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)  # already renamed away on success


def onboard_vm(vm: str, ip: str, key_path: Path, *, username: str | None = None) -> Path:
    """Add/refresh *vm* in ``~/.ssh/config.d/vcenter-vms`` (append-only, idempotent).

    Ensures ``~/.ssh/`` (0700), the include file, and the ``Include`` line in
    ``~/.ssh/config`` all exist, then writes this VM's managed block. Returns the path to
    the include file. Re-running with a changed *ip* updates only this VM's block.
    """
    ssh_dir = _ssh_dir()
    include_dir = ssh_dir / _INCLUDE_DIR
    include_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    include_path = include_dir / _INCLUDE_FILE

    block = render_block(vm, ip, key_path, username=username)
    with _writer_lock():
        existing = include_path.read_text(encoding="utf-8") if include_path.is_file() else ""
        _atomic_write(include_path, _replace_block(existing, vm, block), mode=0o600)
        _ensure_include(ssh_dir / "config")
    logger.info("Onboarded VM '%s' (%s) into %s", vm, ip, include_path)
    return include_path


def remove_vm(vm: str) -> str | None:
    """Remove *vm*'s managed block; return its ``HostName``, or None if it had none.

    Raises:
        ValueError: the include file's markers are corrupted, or the writer lock is held.
    """
    include_path = _ssh_dir() / _INCLUDE_DIR / _INCLUDE_FILE
    if not include_path.is_file():
        return None
    with _writer_lock():
        existing = include_path.read_text(encoding="utf-8")
        if _begin(vm) not in existing.splitlines():
            return None
        host = entry_host(vm)
        _atomic_write(include_path, _replace_block(existing, vm, ""), mode=0o600)
    logger.info("Removed the SSH config block of VM '%s' from %s", vm, include_path)
    return host


def hosts_of_other_vms(vm: str | None) -> set[str]:
    """The ``HostName`` of every managed block except *vm*'s (None: of every block).

    Read under the writer lock. A block with a missing end marker still counts.

    Raises:
        ValueError: the writer lock is held.
    """
    include_path = _ssh_dir() / _INCLUDE_DIR / _INCLUDE_FILE
    if not include_path.is_file():
        return set()
    with _writer_lock():
        lines = include_path.read_text(encoding="utf-8").splitlines()
    begin, end = _begin("\0").split("\0"), _end("\0").split("\0")
    owner: str | None = None
    hosts: set[str] = set()
    for line in lines:
        parts = line.split()
        if line.startswith(begin[0]) and line.endswith(begin[1]):
            owner = line[len(begin[0]) : -len(begin[1])]
        elif line.startswith(end[0]):
            owner = None
        elif owner not in (None, vm) and len(parts) == 2 and parts[0] == "HostName":
            hosts.add(parts[1])
    return hosts


def entry_state(vm: str, ip: str, key_path: Path) -> str:
    """What :func:`onboard_vm` would do for *vm*: ``created`` (no block for it yet),
    ``changed`` (a block exists but differs, or the ``Include`` line is missing) or
    ``unchanged``.

    Raises:
        ValueError: the include file's markers are corrupted (same as :func:`onboard_vm`).
    """
    ssh_dir = _ssh_dir()
    include_path = ssh_dir / _INCLUDE_DIR / _INCLUDE_FILE
    config_path = ssh_dir / "config"
    existing = include_path.read_text(encoding="utf-8") if include_path.is_file() else ""
    if _begin(vm) not in existing.splitlines():
        return "created"
    if _replace_block(existing, vm, render_block(vm, ip, key_path)) != existing:
        return "changed"
    include_ok = config_path.is_file() and any(
        line.strip() == _INCLUDE_LINE
        for line in config_path.read_text(encoding="utf-8").splitlines()
    )
    return "unchanged" if include_ok else "changed"


def entry_is_current(vm: str, ip: str, key_path: Path) -> bool:
    """True when :func:`onboard_vm` would change nothing (see :func:`entry_state`)."""
    return entry_state(vm, ip, key_path) == "unchanged"


def entry_host(vm: str) -> str | None:
    """The ``HostName`` in *vm*'s managed block of the include file, or None (PURE read).

    Raises:
        ValueError: the include file's markers are corrupted.
    """
    include_path = _ssh_dir() / _INCLUDE_DIR / _INCLUDE_FILE
    if not include_path.is_file():
        return None
    lines = include_path.read_text(encoding="utf-8").splitlines()
    if _begin(vm) not in lines:
        return None
    start = lines.index(_begin(vm))
    try:
        end = lines.index(_end(vm), start)
    except ValueError as exc:
        raise ValueError(f"Corrupt SSH config: no end marker for '{vm}'.") from exc
    for line in lines[start:end]:
        parts = line.split()
        if len(parts) == 2 and parts[0] == "HostName":
            return parts[1]
    return None


def _main(argv: list[str] | None = None) -> int:
    import argparse

    from vcenter.cli import configure_logging
    from vcenter.config import load_env_config
    from vcenter.guest.keys import default_key_path

    # Honor VCENTER_GUEST_SSH_KEY (default IdentityFile) from .env.
    load_env_config()
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Add/refresh a provisioned VM in ~/.ssh/config (append-only).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_sync = sub.add_parser("sync", help="Write/refresh a VM's SSH config block.")
    p_sync.add_argument("--vm", required=True, help="VM name (becomes the Host alias).")
    p_sync.add_argument("--ip", required=True, help="VM IP address (HostName).")
    p_sync.add_argument(
        "--key", default=None, help="IdentityFile path (default ~/.ssh/vcenter_vms)."
    )

    args = parser.parse_args(argv)
    key_path = Path(args.key).expanduser() if args.key else default_key_path()
    try:
        path = onboard_vm(args.vm, args.ip, key_path)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(str(path))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
