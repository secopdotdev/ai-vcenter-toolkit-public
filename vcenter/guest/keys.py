"""Dedicated Ed25519 keypair for passwordless SSH into provisioned VMs.

One keypair lives on this workstation; its public half is baked into every VM's
cloud-init (see :mod:`vcenter.guest.cloudinit`) so ``ssh devops@<ip>`` works with no
password. The private key never leaves the workstation and never enters the vault
(pubkey-in-config is safe; a private key is not).

Default location: ``~/.ssh/vcenter_vms`` (private, mode 0600) + ``~/.ssh/vcenter_vms.pub``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

logger = logging.getLogger(__name__)

DEFAULT_KEY_PATH = Path.home() / ".ssh" / "vcenter_vms"
_KEY_COMMENT = "vcenter-toolkit-guest"


def guest_username() -> str:
    """The non-root account name (``VCENTER_GUEST_USERNAME`` overrides ``devops``).

    Injection creates the account and readiness and the SSH config log in as it, so
    all three resolve the name here.
    """
    return os.environ.get("VCENTER_GUEST_USERNAME") or "devops"


def default_key_path() -> Path:
    """Return the default private-key path (``$VCENTER_GUEST_SSH_KEY`` overrides)."""
    override = os.environ.get("VCENTER_GUEST_SSH_KEY")
    return Path(override).expanduser() if override else DEFAULT_KEY_PATH


def read_public_key(key_path: Path | None = None) -> str:
    """Return the OpenSSH public-key line for *key_path* (``<path>.pub``).

    Raises:
        FileNotFoundError: the public key does not exist (run ``keys init`` first).
    """
    priv = key_path or default_key_path()
    pub = priv.with_suffix(priv.suffix + ".pub") if priv.suffix else Path(f"{priv}.pub")
    if not pub.is_file():
        raise FileNotFoundError(
            f"Guest SSH public key not found at {pub}. Run "
            "'python -m vcenter.guest.keys init' to generate the keypair."
        )
    return pub.read_text(encoding="utf-8").strip()


def ensure_keypair(key_path: Path | None = None) -> str:
    """Generate the Ed25519 keypair at *key_path* if absent; return the public-key line.

    Idempotent: if the private key already exists it is left untouched and its existing
    public key is returned (never regenerated — that would orphan every VM already
    trusting the old key). The private key is written mode 0600; the public key 0644.
    """
    priv_path = key_path or default_key_path()
    pub_path = Path(f"{priv_path}.pub")
    priv_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)

    if priv_path.exists():
        logger.info("Guest SSH keypair already present at %s (leaving untouched).", priv_path)
        return read_public_key(priv_path)

    key = Ed25519PrivateKey.generate()
    priv_bytes = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.OpenSSH,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_bytes = key.public_key().public_bytes(
        encoding=serialization.Encoding.OpenSSH,
        format=serialization.PublicFormat.OpenSSH,
    )
    pub_line = f"{pub_bytes.decode('ascii')} {_KEY_COMMENT}"

    # Write private key atomically-ish with a restrictive mode from creation.
    fd = os.open(priv_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.write(fd, priv_bytes)
    finally:
        os.close(fd)
    pub_path.write_text(f"{pub_line}\n", encoding="utf-8")
    logger.info("Generated guest SSH keypair at %s", priv_path)
    return pub_line


def _main(argv: list[str] | None = None) -> int:
    import argparse

    from vcenter.cli import configure_logging
    from vcenter.config import load_env_config

    # Honor VCENTER_GUEST_SSH_KEY from .env, not only exported env.
    load_env_config()
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Manage the dedicated Ed25519 keypair used for passwordless SSH "
        "into provisioned VMs.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    _help = "Private-key path (default ~/.ssh/vcenter_vms)."
    p_init = sub.add_parser("init", help="Generate the keypair if absent (idempotent).")
    p_init.add_argument("--path", default=None, help=_help)
    p_show = sub.add_parser("show", help="Print the public-key line.")
    p_show.add_argument("--path", default=None, help=_help)

    args = parser.parse_args(argv)
    path = Path(args.path).expanduser() if args.path else None
    if args.cmd == "init":
        print(ensure_keypair(path))
    else:  # show
        print(read_public_key(path))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
