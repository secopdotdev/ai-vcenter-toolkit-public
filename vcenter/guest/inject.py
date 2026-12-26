"""Deploy-path orchestration for `devops` guest-credential injection.

Keeps :func:`vcenter.provision.clone.provision_clone` a thin map: this module decides
whether injection is enabled, mints the per-VM password on submit, and — after a
successful live deploy — persists the plaintext to Bitwarden and onboards the VM into
``~/.ssh/config``.

Value-safety: the generated plaintext lives only in a local variable here and travels
only into the ``bw-set`` stdin (:func:`vcenter.guest.creds.store_guest_credential`). It
is never logged, returned, or placed on the spec — only its sha512-crypt hash reaches
cloud-init.
"""

from __future__ import annotations

import logging
import os
import secrets
import string
from dataclasses import dataclass
from datetime import UTC, datetime

from vcenter.guest import keys, sshconfig
from vcenter.guest.cloudinit import hash_password
from vcenter.guest.creds import store_guest_credential
from vcenter.guest.keys import guest_username
from vcenter.guest.vault import GuestVaultError, guest_vault

logger = logging.getLogger(__name__)

_PASSWORD_ALPHABET = (
    string.ascii_letters.replace("l", "").replace("I", "").replace("O", "")
    + string.digits.replace("0", "").replace("1", "")
    + "!@#$%^&*()-_=+[]{}|;:,.<>?"
)
_PASSWORD_LENGTH = 24


def generate_password(length: int = _PASSWORD_LENGTH) -> str:
    """Generate a cryptographically-random password from a safe printable alphabet.

    Uses ``secrets.choice`` (CSPRNG) over a character set that excludes
    whitespace and visually ambiguous characters (0/O/l/1/I).

    Args:
        length: Number of characters (default 24).
    """
    return "".join(secrets.choice(_PASSWORD_ALPHABET) for _ in range(length))


_FALSEY = {"false", "0", "no", "off"}

# Synthetic VM name used only to force a real Bitwarden wrapper round-trip during
# the preflight below -- never a real VM name, never written to.
_PREFLIGHT_SENTINEL = "__preflight__"


def injection_enabled(source_flag: bool) -> bool:
    """True when injection is on for this VM (source flag AND the env kill-switch)."""
    if not source_flag:
        return False
    return os.environ.get("VCENTER_GUEST_INJECT", "true").strip().lower() not in _FALSEY


@dataclass(frozen=True)
class GuestPlan:
    """Resolved injection inputs for one deploy (never carries a plaintext password)."""

    enabled: bool
    username: str
    pubkey: str | None
    password_hash: str | None


def prepare(source_flag: bool, *, submit: bool) -> tuple[GuestPlan, str | None]:
    """Resolve the injection plan and, on submit, mint the password.

    Returns ``(plan, password)`` where *password* is the plaintext (submit only) that the
    caller must hand to :func:`finalize` after a successful deploy — it is NOT stored on
    the returned plan. On a dry run *password* is ``None`` and only the pubkey is folded
    in (no password, no Bitwarden store).

    Raises:
        FileNotFoundError: injection is enabled but the workstation keypair is absent
            (run ``python -m vcenter.guest.keys init``).
        GuestVaultError: submit + injection but the Bitwarden vault is unauthenticated, the
            repo is not approved, or bw-status or the lookup fails (fail-fast BEFORE the VM is
            created, so a misconfig never orphans a secret).
    """
    if not injection_enabled(source_flag):
        return GuestPlan(
            enabled=False, username=guest_username(), pubkey=None, password_hash=None
        ), None

    pubkey = keys.read_public_key()
    if not submit:
        return GuestPlan(True, guest_username(), pubkey, None), None

    # Fail fast: prove the Bitwarden wrapper is usable and approved before we clone
    # anything. bw-status reads the repo approval first, a second layer over the toolkit's
    # own refusal. A bw-find
    # on a sentinel name that's expected to be absent still requires a working vault to
    # reach that determination, so this forces a real round-trip without touching any
    # real VM's credential.
    with guest_vault("rw") as vault:
        vault.check_ready()
        try:
            vault.get(_PREFLIGHT_SENTINEL)
        except GuestVaultError as exc:
            if "No guest credential stored" not in str(exc):
                raise  # a real auth/connectivity failure, not just "sentinel absent"

    password = generate_password()
    return GuestPlan(True, guest_username(), pubkey, hash_password(password)), password


@dataclass(frozen=True)
class FinalizeResult:
    """Outcome of a finalize() call — never raises, always inspectable by the caller."""

    ssh_ok: bool
    ssh_error: str | None
    store_ok: bool
    store_error: str | None


def finalize(
    vm: str, *, username: str, password: str, ip: str | None, skip_store: bool = False
) -> FinalizeResult:
    """Onboard the VM into ``~/.ssh/config`` and persist the minted password to Bitwarden.

    Called only after a successful live deploy. SSH onboarding runs first and Bitwarden
    persistence second — each step is independent and non-raising: a failure in either
    is logged and does NOT prevent the other from running, and does NOT propagate out of
    this function. The VM remains reachable via the SSH key regardless of either
    outcome — the password is break-glass only.

    Args:
        skip_store: when True, the Bitwarden store is skipped entirely (used by the standalone
            CLI, which never has a plaintext password to store).

    Returns:
        A :class:`FinalizeResult` describing whether SSH onboarding and the Bitwarden store
        each succeeded, and — on failure — the exception's ``str()``. Never raises.
    """
    if ip:
        try:
            # A new VM on a re-used address has a new host key.
            sshconfig.evict_stale_host_key(ip)
            sshconfig.onboard_vm(vm, ip, keys.default_key_path())
        except Exception as exc:
            logger.exception("VM '%s': SSH config onboarding failed.", vm)
            ssh_ok = False
            ssh_error = str(exc)
        else:
            ssh_ok = True
            ssh_error = None
    else:
        logger.warning("VM '%s' reported no IP; skipped ~/.ssh/config onboarding.", vm)
        ssh_ok = False
        ssh_error = "no IP reported; SSH config onboarding skipped"

    if skip_store:
        return FinalizeResult(ssh_ok=ssh_ok, ssh_error=ssh_error, store_ok=False, store_error=None)

    created = datetime.now(UTC).isoformat()
    try:
        store_guest_credential(vm, username=username, password=password, ip=ip, created_utc=created)
    except Exception as exc:
        logger.exception("VM '%s': Bitwarden credential store failed.", vm)
        store_ok = False
        store_error = str(exc)
    else:
        store_ok = True
        store_error = None

    return FinalizeResult(
        ssh_ok=ssh_ok, ssh_error=ssh_error, store_ok=store_ok, store_error=store_error
    )


def _main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    from vcenter.config import load_env_config

    load_env_config()
    parser = argparse.ArgumentParser(
        description="Standalone guest-credential injection finalize step.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_finalize = sub.add_parser(
        "finalize", help="Onboard an already-provisioned VM into ~/.ssh/config."
    )
    p_finalize.add_argument("--vm", required=True, help="VM name (becomes the Host alias).")
    p_finalize.add_argument("--ip", required=True, help="VM IP address (HostName).")
    p_finalize.add_argument(
        "--skip-store",
        dest="skip_store",
        action="store_true",
        help="Skip the Bitwarden credential store (required: no plaintext password is ever "
        "available standalone).",
    )
    p_finalize.add_argument(
        "--username",
        default=None,
        help="Guest username (default: $VCENTER_GUEST_USERNAME, else devops).",
    )

    args = parser.parse_args(argv)

    if not args.skip_store:
        print(
            "error: no minted password available standalone; pass --skip-store to onboard SSH only",
            file=sys.stderr,
        )
        return 2

    # Passed only when given: onboard_vm already defaults to guest_username().
    override = {"username": args.username} if args.username else {}
    try:
        path = sshconfig.onboard_vm(args.vm, args.ip, keys.default_key_path(), **override)
    except Exception as exc:  # noqa: BLE001 - reported to stderr, exit 3
        print(str(exc), file=sys.stderr)
        return 3
    print(str(path))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
