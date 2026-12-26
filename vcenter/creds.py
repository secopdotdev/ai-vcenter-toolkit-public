"""Environment-only credential resolution for the vCenter SSO password.

`require_password()` reads only the role-suffixed env var (``VCENTER_PASSWORD_RO`` /
``VCENTER_PASSWORD_OPS`` / ``VCENTER_PASSWORD_RW`` / ``VCENTER_PASSWORD`` for admin),
which your secret manager sets before the wrapped process starts. There is no
keyring, `.env` or direct-vault fallback: on a miss it raises, naming the invocation.

This does not affect `vcenter/guest/*` (per-VM guest credentials).
"""

from __future__ import annotations

import argparse
import os
import sys

from vcenter.config import Role, Settings, load_settings

# The env-var NAME for the headless password override (not a secret value).
# Admin/break-glass uses VCENTER_PASSWORD; the least-privilege roles use the
# role-suffixed forms so all three can coexist in the environment at once.
PASSWORD_ENV_VAR = "VCENTER_PASSWORD"  # noqa: S105  # var name, not a hardcoded password
_PASSWORD_ENV_BY_ROLE: dict[Role, str] = {
    "admin": "VCENTER_PASSWORD",  # noqa: S105  # var name, not a secret
    "ro": "VCENTER_PASSWORD_RO",  # noqa: S105  # var name, not a secret
    "ops": "VCENTER_PASSWORD_OPS",  # noqa: S105  # var name, not a secret
    "rw": "VCENTER_PASSWORD_RW",  # noqa: S105  # var name, not a secret
}


def require_password(settings: Settings, role: Role = "ro") -> str:
    """Return the vCenter password for *role*.

    Reads only the role-suffixed env var (``VCENTER_PASSWORD_RO`` /
    ``VCENTER_PASSWORD_OPS`` / ``VCENTER_PASSWORD_RW`` / ``VCENTER_PASSWORD``
    for admin). No direct-to-vault call is made here.

    Raises:
        RuntimeError: if the env var is not set, naming the
            variable to set.
        ValueError:   if *role*'s UPN is not configured (from ``user_for_role``).
    """
    upn = settings.user_for_role(role)
    env_pwd = os.getenv(_PASSWORD_ENV_BY_ROLE[role])
    if env_pwd:
        return env_pwd
    env_var = _PASSWORD_ENV_BY_ROLE[role]
    raise RuntimeError(
        f"No password for {upn}@{settings.host} (role={role}): {env_var} is not set. "
        f"Run the command under your secret manager so that {env_var} is set only for "
        f"that process: <secret-run> -- python -m vcenter.<module> --role {role} ..."
    )


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m vcenter.creds")
    parser.add_argument("action", choices=("status",))
    parser.add_argument(
        "--role",
        choices=("ro", "ops", "rw", "admin"),
        default="admin",
        help=(
            "Which least-privilege account to check: ro (read-only), "
            "ops (day-2: power/snapshot), rw (read-write), or admin (break-glass; "
            "default). The role selects the UPN (VCENTER_USER_RO / VCENTER_USER_OPS "
            "/ VCENTER_USER_RW / VCENTER_USER) and its env var override."
        ),
    )
    args = parser.parse_args(argv)

    settings = load_settings()
    role: Role = args.role
    try:
        target = f"{settings.user_for_role(role)}@{settings.host}"
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    # status: report whether require_password(role) currently resolves, without
    # ever printing the value itself (there is no local store to report on).
    try:
        require_password(settings, role=role)
    except RuntimeError as exc:
        print(f"Password for {target}: NOT resolvable ({exc})", file=sys.stderr)
        return 1
    print(f"Password for {target}: resolvable.")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
