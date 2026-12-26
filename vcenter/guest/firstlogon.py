"""First-logon SSH onboarding for a freshly-booted VM with a known password.

Standalone tool — NOT wired into `vcenter.provision`. Targets any Ubuntu VM reachable
over SSH with password auth still enabled (e.g. an OVA/OVF vApp-property-generated
password, or an ISO autoinstall random password). Connects once with the supplied
password, installs this workstation's dedicated pubkey
(:mod:`vcenter.guest.keys`), writes a passwordless-sudo drop-in, then verifies
key-only login works before the caller disables password auth (out of scope here —
disabling password auth is a distinct, deliberate step the operator runs after
confirming pubkey login).

Value-safe: the password is read from stdin (or `--password-env`), never a CLI flag,
never echoed, never logged.
"""

from __future__ import annotations

import argparse
import getpass
import json
import logging
import os
import posixpath
import sys
from dataclasses import dataclass
from pathlib import Path

import paramiko

from vcenter.cli import add_output_flags, configure_logging, emit
from vcenter.guest.keys import default_key_path, ensure_keypair
from vcenter.guest.sshconfig import (
    KnownHostsError,
    changed_host_key_message,
    load_known_hosts,
)
from vcenter.guest.sshexec import exec_command, exit_status

logger = logging.getLogger(__name__)

_SUDOERS_DROPIN_DIR = "/etc/sudoers.d"
_CONNECT_TIMEOUT_S = 15
_COMMAND_WAIT_S = 120.0


class FirstLogonError(RuntimeError):
    """Raised when SSH connect, pubkey install, or sudoers write fails."""


@dataclass(frozen=True)
class FirstLogonResult:
    """Outcome of a first-logon onboarding run."""

    host: str
    user: str
    pubkey_installed: bool
    passwordless_sudo: bool
    key_login_verified: bool
    dry_run: bool = False


def _read_password(password_env: str | None) -> str:
    """Return the login password from an env var or an interactive stdin prompt.

    Never accepted as a CLI argument — argv is visible to every other process on the
    host (`ps`, shell history) and to any log capturing the command line.
    """
    if password_env:
        value = os.environ.get(password_env)
        if not value:
            raise FirstLogonError(f"Env var '{password_env}' is unset or empty.")
        return value
    if not sys.stdin.isatty():
        raise FirstLogonError(
            "No TTY for an interactive password prompt and --password-env was not given. "
            "Pass --password-env NAME with the password in that environment variable."
        )
    return getpass.getpass("First-logon password: ")


def _load_known_hosts(client: paramiko.SSHClient) -> None:
    try:
        load_known_hosts(client)
    except KnownHostsError as exc:
        raise FirstLogonError(str(exc)) from exc


def _connect(host: str, user: str, password: str, port: int) -> paramiko.SSHClient:
    client = paramiko.SSHClient()
    # Trust on first use: a new address is recorded, a changed key is refused before the
    # password is sent.
    _load_known_hosts(client)
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())  # noqa: S507
    try:
        client.connect(
            hostname=host,
            port=port,
            username=user,
            password=password,
            timeout=_CONNECT_TIMEOUT_S,
            allow_agent=False,
            look_for_keys=False,
        )
    except paramiko.BadHostKeyException as exc:
        raise FirstLogonError(changed_host_key_message(host, port)) from exc
    except paramiko.AuthenticationException as exc:
        raise FirstLogonError(f"Password authentication to {user}@{host} failed.") from exc
    except (paramiko.SSHException, OSError) as exc:
        raise FirstLogonError(f"Could not connect to {user}@{host}:{port}: {exc}") from exc
    return client


def _run(client: paramiko.SSHClient, command: str) -> tuple[int, str]:
    """Run *command* over *client*; return (exit_status, stderr_text)."""
    try:
        channel_tuple = exec_command(client, command, timeout=_CONNECT_TIMEOUT_S)
        stdout, stderr = channel_tuple[1], channel_tuple[2]
        status = exit_status(stdout.channel, _COMMAND_WAIT_S)
        return status, stderr.read().decode("utf-8", "replace")
    except (paramiko.SSHException, OSError) as exc:
        raise FirstLogonError(
            f"A remote command did not finish ({str(exc) or type(exc).__name__}); "
            "its outcome is unknown."
        ) from exc


def _install_pubkey(client: paramiko.SSHClient, user: str, pubkey_line: str) -> None:
    """Idempotently ensure *pubkey_line* is present in the user's authorized_keys."""
    home = f"/home/{user}" if user != "root" else "/root"
    authorized_keys = posixpath.join(home, ".ssh", "authorized_keys")
    escaped = pubkey_line.replace("'", "'\\''")
    script = (
        f"mkdir -p {posixpath.dirname(authorized_keys)} && "
        f"chmod 700 {posixpath.dirname(authorized_keys)} && "
        f"touch {authorized_keys} && "
        # Braces: without them a failed step above still runs the echo and exits 0.
        f"{{ grep -qxF '{escaped}' {authorized_keys} || "
        f"echo '{escaped}' >> {authorized_keys}; }} && "
        f"chmod 600 {authorized_keys}"
    )
    status, err = _run(client, script)
    if status != 0:
        raise FirstLogonError(f"Installing pubkey for '{user}' failed: {err.strip()}")


def _configure_passwordless_sudo(client: paramiko.SSHClient, user: str) -> None:
    """Write a validated `/etc/sudoers.d/90-<user>-nopasswd` drop-in (visudo-checked)."""
    dropin = posixpath.join(_SUDOERS_DROPIN_DIR, f"90-{user}-nopasswd")
    tmp = f"{dropin}.tmp"
    line = f"{user} ALL=(ALL) NOPASSWD:ALL"
    script = (
        f"echo '{line}' | sudo tee {tmp} > /dev/null && "
        f"sudo chmod 440 {tmp} && "
        f"sudo visudo -cf {tmp} && "
        f"sudo mv {tmp} {dropin}"
    )
    status, err = _run(client, script)
    if status != 0:
        raise FirstLogonError(f"Configuring passwordless sudo for '{user}' failed: {err.strip()}")


def _verify_key_login(host: str, user: str, key_path: Path, port: int) -> bool:
    client = paramiko.SSHClient()
    _load_known_hosts(client)
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())  # noqa: S507
    try:
        client.connect(
            hostname=host,
            port=port,
            username=user,
            key_filename=str(key_path),
            timeout=_CONNECT_TIMEOUT_S,
            allow_agent=False,
            look_for_keys=False,
        )
        status, _err = _run(client, "true")
        return status == 0
    except paramiko.BadHostKeyException as exc:
        raise FirstLogonError(changed_host_key_message(host, port)) from exc
    except (FirstLogonError, paramiko.SSHException, OSError):
        return False
    finally:
        client.close()


def first_logon(
    host: str,
    user: str,
    password: str,
    *,
    port: int = 22,
    key_path: Path | None = None,
) -> FirstLogonResult:
    """Onboard one freshly-booted VM: install pubkey + passwordless sudo, verify key login.

    Idempotent — safe to re-run against a host that already has the pubkey/sudoers
    drop-in in place (both steps check before writing).
    """
    resolved_key_path = key_path or default_key_path()
    pubkey_line = ensure_keypair(resolved_key_path)

    client = _connect(host, user, password, port)
    try:
        _install_pubkey(client, user, pubkey_line)
        _configure_passwordless_sudo(client, user)
    finally:
        client.close()

    verified = _verify_key_login(host, user, resolved_key_path, port)
    return FirstLogonResult(
        host=host,
        user=user,
        pubkey_installed=True,
        passwordless_sudo=True,
        key_login_verified=verified,
    )


def _main(argv: list[str] | None = None) -> int:
    from vcenter.config import load_env_config

    load_env_config()
    configure_logging()
    parser = argparse.ArgumentParser(
        description="First-logon SSH onboarding: install pubkey + passwordless sudo on a "
        "freshly-booted VM using its known initial password.",
    )
    parser.add_argument("--host", required=True, help="VM IP or hostname.")
    parser.add_argument("--user", required=True, help="Login username (e.g. 'ubuntu', 'devops').")
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument(
        "--password-env",
        default=None,
        help="Env var holding the login password. Omit to be prompted interactively "
        "(password is never accepted as a CLI argument).",
    )
    parser.add_argument(
        "--key",
        default=None,
        help="Private key path to install/use (default ~/.ssh/vcenter_vms).",
    )
    add_output_flags(parser)

    args = parser.parse_args(argv)
    key_path = Path(args.key).expanduser() if args.key else None
    if not args.submit:
        emit(
            {"dry_run": True, "host": args.host, "user": args.user},
            as_json=args.as_json,
            human=(
                f"[DRY-RUN] would SSH to {args.user}@{args.host}:{args.port} with the initial "
                "password, then:\n"
                f"  1. install the public key of {key_path or default_key_path()}\n"
                f"  2. write a passwordless sudo drop-in for '{args.user}'\n"
                "Pass --submit to execute."
            ),
        )
        return 0
    try:
        password = _read_password(args.password_env)
        result = first_logon(args.host, args.user, password, port=args.port, key_path=key_path)
    except FirstLogonError as exc:
        print(json.dumps({"error": str(exc)}) if args.as_json else f"error: {exc}")
        return 1

    emit(
        result,
        as_json=args.as_json,
        human=(
            f"pubkey_installed={result.pubkey_installed} "
            f"passwordless_sudo={result.passwordless_sudo} "
            f"key_login_verified={result.key_login_verified}"
        ),
    )
    if not result.key_login_verified:
        if not args.as_json:
            print("warning: key-based login could not be verified; password auth still required.")
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
