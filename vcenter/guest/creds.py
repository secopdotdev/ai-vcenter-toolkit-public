"""Deploy-time credential mint/store and the operator retrieval CLI.

Two value-safe entry points:

* :func:`store_guest_credential` — called from the deploy path to persist a
  freshly-generated per-VM password in Bitwarden. The plaintext travels only on the
  ``bw-set`` stdin.
* ``python -m vcenter.guest.creds get`` — the operator retrieval command (reads Bitwarden).
  Writes the requested field to a mode-0600 file and prints ONLY the path — the value
  never reaches stdout/argv/logs (the secrets rule).
"""

from __future__ import annotations

import argparse
import logging
import os
import secrets
import stat
from dataclasses import dataclass
from pathlib import Path

from vcenter.cli import configure_logging
from vcenter.guest.vault import GuestVaultError, guest_vault

logger = logging.getLogger(__name__)

_FIELDS = ("password", "username", "ip")


def store_guest_credential(
    vm: str,
    *,
    username: str,
    password: str,
    ip: str | None,
    created_utc: str,
) -> None:
    """Persist the per-VM guest credential to Bitwarden (value-safe).

    The *password* value goes to the vault on stdin and is never logged or returned.
    Idempotent at the vault level (an existing item is updated, not duplicated).
    """
    data = {"username": username, "password": password, "created_utc": created_utc}
    if ip:
        data["ip"] = ip
    with guest_vault("rw") as vault:
        vault.put(vm, data)


@dataclass(frozen=True)
class RetrieveResult:
    """Outcome of an operator retrieval — carries the PATH, never the value."""

    vm: str
    field: str
    path: str
    state: str = "created"  # created | changed (an old file was replaced) | unchanged


def _current_uid() -> int:
    """Seam for the owner check (tests substitute it; never chown)."""
    return os.getuid()


def _refuse(to_file: str, *, differs: bool = False) -> GuestVaultError:
    if differs:
        return GuestVaultError(
            f"Refusing to overwrite existing path '{to_file}': its content differs from the "
            "vault value. Choose a fresh --creds-to-file path, or remove the existing one first."
        )
    return GuestVaultError(
        f"Refusing to write to existing path '{to_file}' (a stale file or a symlink). "
        "Choose a fresh --to-file path, or remove the existing one first."
    )


def _read_existing(to_file: str) -> bytes | None:
    """The bytes of a regular, user-owned, owner-only file at *to_file*, else None.

    Never follows a symlink; anything that is not such a file is None (treated as different).
    """
    if not _is_replaceable_stale(to_file):
        return None
    try:
        fd = os.open(to_file, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None
    try:
        if os.fstat(fd).st_mode & 0o077:
            return None  # group/other can read it: not the private copy we would have made
        return os.read(fd, 1 << 20)
    finally:
        os.close(fd)


def _is_replaceable_stale(to_file: str) -> bool:
    """True only for a regular file (not a symlink) owned by the current uid."""
    try:
        st = os.lstat(to_file)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_uid == _current_uid()


def _replace_atomically(to_file: str, payload: bytes) -> None:
    """Write *payload* to a fresh 0600 temp file beside *to_file*, then os.replace onto it.

    The temp file is removed on any failure; the old target is untouched until the replace.
    After the replace the containing directory is fsynced so the rename is durable.
    """
    directory = os.path.dirname(to_file) or "."
    tmp = os.path.join(directory, f".{os.path.basename(to_file)}.{secrets.token_hex(8)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        try:
            os.write(fd, payload)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, to_file)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    _fsync_directory(directory)


def _fsync_directory(directory: str) -> None:
    """fsync *directory* so the rename survives a crash (no old password file comes back).

    POSIX only: Windows cannot open a directory for fsync, and NTFS journals the rename.
    """
    if os.name == "nt":  # pragma: no cover - POSIX CI only
        return
    dir_fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def default_creds_path(vm: str, field: str) -> Path:
    """Where onboard writes *field* of *vm* when no path is given."""
    return Path.home() / ".vcenter-creds" / f"{vm}.{field}"


def default_creds_paths(vm: str) -> list[Path]:
    """Every default credential file *vm* can have on this workstation."""
    return [default_creds_path(vm, field) for field in _FIELDS]


def retrieve_to_file(
    vm: str,
    field: str,
    to_file: str,
    *,
    replace_stale: bool = False,
    unchanged_ok: bool = False,
) -> RetrieveResult:
    """Fetch *field* for *vm* (from Bitwarden) and write it to a mode-0600 file.

    Returns the path only; the value is written to disk, never returned or printed.

    With ``replace_stale`` (default-path callers only), an existing regular file owned by the
    current uid (the leftover of a destroyed VM) is replaced atomically; a symlink, non-regular
    file, or other-uid file is still refused. Explicit paths keep the strict O_EXCL contract.

    With ``unchanged_ok`` (a resume), an existing private regular file that already holds the
    vault value is left alone and reported ``state="unchanged"`` for either kind of path; an
    explicit path whose bytes differ is still refused. ``state`` is ``"changed"`` when an old
    file was replaced and ``"created"`` when there was none.

    Raises:
        GuestVaultError: the secret or field is missing, the request failed, or the path
            exists and may not be replaced.
    """
    with guest_vault("ro") as vault:
        data = vault.get(vm)
    if field not in data:
        raise GuestVaultError(f"Field '{field}' not stored for VM '{vm}'.")
    payload = str(data[field]).encode("utf-8")

    if (replace_stale or unchanged_ok) and _read_existing(to_file) == payload:
        return RetrieveResult(vm=vm, field=field, path=to_file, state="unchanged")

    # O_EXCL: create fresh at mode 0600 or fail — never follow a pre-planted symlink and
    # never inherit a stale file's looser permissions (a mode arg to os.open is ignored
    # for an existing path). Mirrors the private-key write in keys.py.
    try:
        fd = os.open(to_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        if not (replace_stale and _is_replaceable_stale(to_file)):
            raise _refuse(to_file, differs=unchanged_ok and _is_replaceable_stale(to_file)) from exc
        _replace_atomically(to_file, payload)
        return RetrieveResult(vm=vm, field=field, path=to_file, state="changed")
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)
    return RetrieveResult(vm=vm, field=field, path=to_file)


def _main(argv: list[str] | None = None) -> int:
    # Honor non-secret settings from .env, not only exported env.
    from vcenter.config import load_env_config

    load_env_config()
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Retrieve a provisioned VM's guest credential from Bitwarden (value-safe: "
        "writes a 0600 file, prints only the path).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_get = sub.add_parser("get", help="Fetch a field to a mode-0600 file.")
    p_get.add_argument(
        "--vm", required=True, help="VM name (Bitwarden item `toolkit-guest: <vm>`)."
    )
    p_get.add_argument(
        "--field", choices=_FIELDS, default="password", help="Field to fetch (default password)."
    )
    p_get.add_argument(
        "--to-file", required=True, dest="to_file", help="Destination path (created mode 0600)."
    )

    args = parser.parse_args(argv)
    try:
        result = retrieve_to_file(args.vm, args.field, args.to_file)
    except GuestVaultError as exc:
        print(f"error: {exc}")
        return 1
    # Path only — never the value.
    print(result.path)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
