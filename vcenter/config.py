"""Configuration loading for the vCenter toolkit.

Non-secret settings come from environment variables (prefix VCENTER_) or a
gitignored .env file (see template.env), validated via Pydantic Settings.
The vCenter password is NOT stored here -- see vcenter.creds (process environment only).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Least-privilege roles. The toolkit selects credentials by
# role: read paths use "ro", reversible day-2 ops use "ops", destructive paths use
# "rw", "admin" is break-glass. ops/rw/admin are increasingly privileged accounts.
Role = Literal["ro", "ops", "rw", "admin"]

# Per-role UPN field + its env-var name, for roles that are NOT the break-glass
# admin (admin always resolves to ``user``/VCENTER_USER). Single source of truth
# so user_for_role() stays exhaustive as roles are added.
_NON_ADMIN_ROLE_FIELDS: dict[Role, tuple[str, str]] = {
    "ro": ("user_ro", "VCENTER_USER_RO"),
    "ops": ("user_ops", "VCENTER_USER_OPS"),
    "rw": ("user_rw", "VCENTER_USER_RW"),
}


class Settings(BaseSettings):
    """Validated, immutable vCenter connection settings.

    Field <-> env mapping (env_prefix="VCENTER_"):
      host         -> VCENTER_HOST          (required)
      user         -> VCENTER_USER          (required; the break-glass/admin UPN)
      user_ro      -> VCENTER_USER_RO       (read-only UPN;  default None)
      user_ops     -> VCENTER_USER_OPS      (day-2 ops UPN;  default None)
      user_rw      -> VCENTER_USER_RW       (read-write UPN; default None)
      port         -> VCENTER_PORT          (default 443)
      tls_ca_file  -> VCENTER_TLS_CA_FILE   (default None; empty string -> None)
      tls_insecure -> VCENTER_TLS_INSECURE  (default False)
      default_portgroup     -> VCENTER_DEFAULT_PORTGROUP     (default None)
      default_datastore     -> VCENTER_DEFAULT_DATASTORE     (default None)
      default_resource_pool -> VCENTER_DEFAULT_RESOURCE_POOL (default None)
      default_cpu           -> VCENTER_DEFAULT_CPU           (default None)
      default_memory_mb     -> VCENTER_DEFAULT_MEMORY_MB     (default None)
      default_disk_gb       -> VCENTER_DEFAULT_DISK_GB       (default None)
      backup_location       -> VCENTER_BACKUP_LOCATION       (default None)
      backup_location_type  -> VCENTER_BACKUP_LOCATION_TYPE  (default None)

    ``user`` remains required so existing single-account flows keep working; it is
    the break-glass identity (``--role admin``). ``user_ro`` / ``user_ops`` /
    ``user_rw`` enable the least-privilege split — read operations resolve to
    ``user_ro``, reversible day-2 ops to ``user_ops``, destructive operations to
    ``user_rw`` (see :meth:`user_for_role`). Each is optional; a role whose UPN is
    unset fails fast rather than silently falling back to the admin account.
    """

    model_config = SettingsConfigDict(
        env_prefix="VCENTER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    host: str
    user: str
    user_ro: str | None = None
    user_ops: str | None = None
    user_rw: str | None = None
    user_backup: str | None = None  # appliance file-based backup login (vcenter.backup)
    port: int = 443
    tls_ca_file: str | None = None
    tls_insecure: bool = False
    default_portgroup: str | None = None
    default_datastore: str | None = None
    default_resource_pool: str | None = None
    default_cpu: int | None = None
    default_memory_mb: int | None = None
    default_disk_gb: int | None = None
    backup_location: str | None = None
    backup_location_type: str | None = None

    @field_validator(
        "tls_ca_file",
        "user_ro",
        "user_ops",
        "user_rw",
        "user_backup",
        "default_portgroup",
        "default_datastore",
        "default_resource_pool",
        "default_cpu",
        "default_memory_mb",
        "default_disk_gb",
        "backup_location",
        "backup_location_type",
        mode="before",
    )
    @classmethod
    def _empty_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def user_for_role(self, role: Role) -> str:
        """Return the SSO UPN for *role*.

        ``admin`` -> ``user`` (always set). ``ro``/``ops``/``rw`` resolve to
        ``user_ro``/``user_ops``/``user_rw`` respectively, each raising
        :exc:`ValueError` when that role's UPN has not been configured, so a missing
        least-privilege account fails fast rather than silently falling back to the
        break-glass admin.
        """
        if role == "admin":
            return self.user
        field, env_var = _NON_ADMIN_ROLE_FIELDS[role]
        upn = getattr(self, field)
        if not upn:
            raise ValueError(
                f"No {role.upper()} vCenter account configured. Set {env_var} "
                f"(e.g. {role}@vsphere.local), or pass --role admin to use the "
                f"break-glass account {self.user!r}."
            )
        return upn


def _main_checkout_root(git_file: Path) -> Path | None:
    """The main checkout's root when *git_file* is a linked worktree's ``.git`` file, else None.

    A linked worktree's ``.git`` file reads ``gitdir: <main>/.git/worktrees/<name>``; that admin
    directory holds ``commondir`` (the shared git dir, relative to it). The main checkout is the
    parent of the shared git dir, and only when that dir is named ``.git``. A submodule's ``.git``
    file has no ``commondir`` and a bare repository's shared dir is not named ``.git``: both give
    None, so the search stops there rather than guessing.
    """
    try:
        first = git_file.read_text(encoding="utf-8").splitlines()[0]
        if not first.startswith("gitdir:"):
            return None
        admin = (git_file.parent / first.removeprefix("gitdir:").strip()).resolve()
        common = (admin / (admin / "commondir").read_text(encoding="utf-8").strip()).resolve()
    except (OSError, IndexError, UnicodeDecodeError):
        return None
    return common.parent if common.name == ".git" else None


def _find_env_file(name: str = ".env", start: Path | None = None) -> Path | None:
    """Locate the default env file without ever leaving the git checkout.

    Walk up from *start* (default: the cwd), checking each directory for *name*, and stop at the
    first directory holding a ``.git`` entry (a directory, or the file a linked worktree has):
    that is the checkout root and the last directory checked. When that ``.git`` is a linked
    worktree's file and the root has no file, check exactly the main checkout's root, so a
    worktree finds the operator's single root ``.env``; nothing above either root is read. With
    no ``.git`` anywhere above, only *start* itself is checked. Nothing found returns None.
    """
    here = (start or Path.cwd()).resolve()
    walked: list[Path] = []
    git_entry: Path | None = None
    for directory in (here, *here.parents):
        walked.append(directory)
        if (directory / ".git").exists():
            git_entry = directory / ".git"
            break
    if git_entry is None:
        walked = [here]  # no checkout above: never search the whole ancestry
    for directory in walked:
        if (directory / name).is_file():
            return directory / name
    if git_entry is not None and git_entry.is_file():
        main = _main_checkout_root(git_entry)
        if main is not None and (main / name).is_file():
            return main / name
    return None


# The non-secret names the CLIs read from the process environment rather than through
# Settings. An allowlist: a password, key or token never comes from a file.
_ENV_CONFIG_NAMES = (
    "VCENTER_SAFETY_CONFIG",
    "VCENTER_GUEST_INJECT",
    "VCENTER_GUEST_USERNAME",
    "VCENTER_GUEST_SSH_KEY",
    "NETBOX_API_URL",
    "NETBOX_HOST_HEADER",
    "VCENTER_BACKUP_LOCATION_USER",
)


def load_env_config() -> None:
    """Copy the non-secret :data:`_ENV_CONFIG_NAMES` from ``.env`` into ``os.environ``.

    The file is the one :func:`load_settings` finds. A value already set in the process wins.
    """
    path = _find_env_file()
    if path is None:
        return
    values = dotenv_values(path)
    for name in _ENV_CONFIG_NAMES:
        value = values.get(name)
        if value is not None:
            os.environ.setdefault(name, value)


def load_settings(env_file: str | os.PathLike[str] | None = ".env") -> Settings:
    """Load and validate settings from the environment / .env file.

    The default ``".env"`` is looked up by :func:`_find_env_file`: upward from the current
    directory to the git checkout root, and from a linked worktree also in the main checkout's
    root (so a worktree finds the single ``.env`` there), never above that. Not found means no
    env file, as before. An explicit path is used exactly as given (no search).

    Raises:
        pydantic.ValidationError: if a required setting (host, user) is missing.
    """
    if isinstance(env_file, str) and env_file == ".env":
        env_file = _find_env_file()
    return Settings(_env_file=env_file)  # type: ignore[call-arg]
