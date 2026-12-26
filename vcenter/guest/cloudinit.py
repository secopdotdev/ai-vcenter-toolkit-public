"""PURE cloud-init userdata builders for the `devops` guest login.

No I/O — every function here is deterministic and golden-testable. The output is a
``#cloud-config`` YAML string suitable for base64-encoding into the guestinfo
``userdata`` OptionValue (see :func:`vcenter.deploy.build_cloud_init_extra_config`).

Security posture:
  * SSH is **key-only** (``ssh_pwauth: false``) — the generated password is a
    break-glass/console credential, never an SSH factor.
  * The password is embedded **only as a sha512-crypt hash** (``chpasswd`` ``type: hash``);
    the plaintext is never written into userdata (guestinfo userdata is base64, readable
    by anyone with vCenter access).
  * ``devops`` gets passwordless (NOPASSWD) sudo so the workstation can drive it over
    key-only SSH without an interactive password.
"""

from __future__ import annotations

import yaml

# passlib.hash is a lazy module (dynamic __getattr__); it ships no stubs, so pyright
# cannot see sha512_crypt statically. The symbol is real at runtime.
from passlib.hash import sha512_crypt  # pyright: ignore[reportAttributeAccessIssue]

_CLOUD_CONFIG_HEADER = "#cloud-config"

# Security-critical keys this builder OWNS and will overwrite in a merged userdata:
# key-only SSH is non-negotiable for the devops posture.
_ENFORCED: dict[str, object] = {"ssh_pwauth": False}


def hash_password(password: str) -> str:
    """Return a sha512-crypt hash of *password* for a cloud-init ``chpasswd`` entry.

    Uses passlib because the stdlib ``crypt`` module was removed in Python 3.13.
    The returned value is a ``$6$``-prefixed hash — safe to embed in userdata; the
    plaintext is never derivable from it.
    """
    return sha512_crypt.hash(password)


def _devops_user_block(username: str, pubkey: str) -> dict[str, object]:
    """Build the cloud-init ``users`` entry for the non-root management account."""
    return {
        "name": username,
        "groups": ["sudo"],
        "sudo": "ALL=(ALL) NOPASSWD:ALL",
        "shell": "/bin/bash",
        "lock_passwd": False,
        "ssh_authorized_keys": [pubkey.strip()],
    }


_ROOT_DROPIN_PATH = "/etc/ssh/sshd_config.d/10-root-key-only.conf"
_ROOT_DROPIN_CONTENT = "PermitRootLogin prohibit-password\nPasswordAuthentication no\n"
_SSHD_RESTART: list[str] = ["systemctl", "restart", "ssh"]


def _append_list(config: dict[str, object], key: str, items: list[object]) -> None:
    """Append *items* to the list under *key* (creating it); a non-list base is an error."""
    existing = config.get(key)
    if existing is None:
        config[key] = items
    elif isinstance(existing, list):
        config[key] = [*existing, *items]
    else:
        raise ValueError(
            f"base userdata {key!r} must be a list when present, got {type(existing).__name__}."
        )


def build_guest_userdata(
    base_userdata: str,
    *,
    username: str,
    pubkey: str,
    password_hash: str | None,
    root_ssh_key: bool = False,
) -> str:
    """Fold a ``devops`` login into *base_userdata* and return a ``#cloud-config`` string.

    *base_userdata* is the operator's own userdata (from ``userdata_file``) or the
    toolkit default. It MUST be a ``#cloud-config`` document (a mapping) — a raw shell
    ``#!/bin/bash`` userdata cannot be merged and raises ``ValueError`` (disable
    guest-injection for that VM instead).

    Merge semantics:
      * ``users``            — the image ``default`` user (if the base omitted it) plus
                               any base users, with ``devops`` appended.
      * ``ssh_pwauth``       — forced ``False`` (key-only SSH; toolkit-owned).
      * ``chpasswd``         — when *password_hash* is given, a ``type: hash`` entry for
                               *username* joins the base block's users (replacing one of
                               the same name); ``expire`` is forced ``false``.
      * every other base key — preserved unchanged.

    When *root_ssh_key* is true (default false; output is otherwise byte-identical):
      * ``disable_root: false`` so cloud-init does not prefix root's keys with the
        ``command="echo 'Please login as the user ...'"`` rejection line;
      * a ``users`` entry ``{name: root, ssh_authorized_keys: [pubkey]}`` — the same
        guest key, no options, no password (cloud-init skips creating the existing root
        account but still installs its keys);
      * a ``write_files`` sshd drop-in (``PermitRootLogin prohibit-password`` and
        ``PasswordAuthentication no``) and one ``runcmd`` ``systemctl restart ssh``
        (write_files runs in the init stage, runcmd in the final stage, so the file
        exists before the restart); ``ssh_pwauth`` stays false.

    Args:
        base_userdata: operator or default ``#cloud-config`` text.
        username:      the non-root account name (e.g. ``devops``).
        pubkey:        OpenSSH public key line for key-only auth.
        password_hash: the hash produced by :func:`hash_password`, or ``None`` to
                       skip setting a console password.
        root_ssh_key:  also authorize *pubkey* for root (key-only); see above.

    Raises:
        ValueError: *base_userdata* is not a YAML mapping (e.g. a shell-script userdata).
    """
    parsed = yaml.safe_load(base_userdata) if base_userdata.strip() else None
    if parsed is None:
        parsed = {}
    if not isinstance(parsed, dict):
        raise ValueError(
            "guest-injection requires a #cloud-config (mapping) userdata; got a "
            f"{type(parsed).__name__}. Provide a cloud-config userdata_file or disable "
            "guest injection (guest_inject=False) for this VM."
        )

    config: dict[str, object] = dict(parsed)

    # users: keep the image default + any base-declared users, then append devops.
    base_users = config.get("users")
    if base_users is None:
        users: list[object] = ["default"]
    elif isinstance(base_users, list):
        users = list(base_users) or ["default"]
    else:
        raise ValueError(
            f"base userdata 'users' must be a list when present, got {type(base_users).__name__}."
        )
    if any(isinstance(u, dict) and u.get("name") == username for u in users):
        raise ValueError(f"base userdata already declares a user named {username!r}.")
    users.append(_devops_user_block(username, pubkey))
    if root_ssh_key:
        if any(isinstance(u, dict) and u.get("name") == "root" for u in users):
            raise ValueError("base userdata already declares a user named 'root'.")
        users.append({"name": "root", "ssh_authorized_keys": [pubkey.strip()]})
    config["users"] = users

    if root_ssh_key:
        config["disable_root"] = False
        _append_list(
            config,
            "write_files",
            [
                {
                    "path": _ROOT_DROPIN_PATH,
                    "content": _ROOT_DROPIN_CONTENT,
                    "owner": "root:root",
                    "permissions": "0644",
                }
            ],
        )
        _append_list(config, "runcmd", [list(_SSHD_RESTART)])

    # Enforce key-only SSH.
    config.update(_ENFORCED)

    # Console/break-glass password as a hash (never plaintext).
    if password_hash is not None:
        chpasswd = config.get("chpasswd") or {}
        if not isinstance(chpasswd, dict):
            raise ValueError("Base userdata 'chpasswd' must be a mapping to be merged.")
        others = [
            user
            for user in chpasswd.get("users") or []
            if not (isinstance(user, dict) and user.get("name") == username)
        ]
        entry = {"name": username, "password": password_hash, "type": "hash"}
        # expire stays toolkit-owned: an expired password also blocks the key login.
        config["chpasswd"] = {**chpasswd, "expire": False, "users": [*others, entry]}

    body = yaml.safe_dump(config, sort_keys=True, default_flow_style=False)
    return f"{_CLOUD_CONFIG_HEADER}\n{body}"
