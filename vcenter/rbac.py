# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# pyright: reportCallIssue=false
# ^ pyVmomi ships only partial stubs; constructing its DataObjects by keyword
#   (ResourceConfigSpec(cpuAllocation=...), ResourceAllocationInfo(limit=...))
#   trips reportCallIssue despite being correct at runtime (see
#   vcenter/uplink_remediation.py for the same, pre-existing suppression).
"""Role and permission management — STAGE → PAUSE → SUBMIT.

Operations
----------
Read-only (no submit gate):
  list_roles   — authorizationManager.roleList
  list_privs   — authorizationManager.privilegeList
  show_permissions — authorizationManager.RetrieveEntityPermissions
  audit_tiers  — toolkit roles and ro/ops/rw permissions against the tier model

Mutating (STAGE → PAUSE → SUBMIT):
  create_role  — AddAuthorizationRole(name, privIds)
  update_role  — UpdateAuthorizationRole(roleId, newName, privIds)
  delete_role  — RemoveAuthorizationRole(roleId, failIfUsed)
  grant_permission  — SetEntityPermissions(entity, permission)
  revoke_permission — RemoveEntityPermission(entity, user, isGroup)

Security invariant
------------------
BACKUP_ROLE_PRIVS defines the minimal privilege set for the backup
service account: snapshot create/remove + datastore browse + session
validate. This role must never include Global.VCServer, Global.Diagnostics,
or Admin.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass

from pyVmomi import vim

from vcenter.cli import (
    add_output_flags,
    add_role_flags,
    configure_logging,
    emit,
    is_ro_preflight,
    resolve_role,
)
from vcenter.client import vcenter_session
from vcenter.config import Role, Settings, load_settings
from vcenter.inventory import find_cluster, find_datacenter, find_host, find_resource_pool, find_vm

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Backup service account role constants
# ---------------------------------------------------------------------------

BACKUP_ROLE_NAME = "vcenter-backup-ro"

BACKUP_ROLE_PRIVS: tuple[str, ...] = (
    "VirtualMachine.State.CreateSnapshot",
    "VirtualMachine.State.RemoveSnapshot",
    "VirtualMachine.State.RevertToSnapshot",
    "Datastore.Browse",
    "Sessions.ValidateSession",
    "System.Anonymous",
    "System.Read",
    "System.View",
)

# ---------------------------------------------------------------------------
# Dev-loop role constants
# ---------------------------------------------------------------------------

DEV_LOOP_ROLE_NAME = "dev-loop"

DEV_LOOP_ROLE_PRIVS: tuple[str, ...] = (
    "System.Anonymous",
    "System.View",
    "System.Read",
    "VirtualMachine.Interact.PowerOn",
    "VirtualMachine.Interact.PowerOff",
    "VirtualMachine.Interact.Reset",
    "VirtualMachine.Interact.Suspend",
    "VirtualMachine.Inventory.CreateFromExisting",
    "VirtualMachine.Inventory.Delete",
    "VirtualMachine.Provisioning.Clone",
    "VirtualMachine.Provisioning.CloneTemplate",
    "VirtualMachine.Provisioning.DiskRandomAccess",
    "VirtualMachine.Config.CPUCount",
    "VirtualMachine.Config.Memory",
    "VirtualMachine.Config.Settings",
    "VirtualMachine.Config.AddNewDisk",
    "VirtualMachine.Config.AddRemoveDevice",
    "VirtualMachine.Config.EditDevice",
    "Network.Assign",
    "Datastore.AllocateSpace",
    "Datastore.Browse",
    "StorageProfile.View",
    "Resource.AssignVMToPool",
)

# ---------------------------------------------------------------------------
# Split-privilege automation roles (toolkit-ro / toolkit-ops / toolkit-rw)
# ---------------------------------------------------------------------------
#
# Least-privilege role tiers backing the RO/RW(/OPS) automation accounts
# (ro@ / ops@ / rw@ vsphere.local). Each tier is a STRICT SUPERSET of the one
# below (ro ⊂ ops ⊂ rw), composed by tuple concatenation so the nesting is
# self-evident and an account needs membership in exactly one tier.
#
# These roles assign to vCenter principals (user OR group) via a Permission at
# an inventory scope. They do NOT create SSO users/groups or manage membership
# (that is the SSO Admin service, not AuthorizationManager).
#
# Privilege IDs are the vSphere 8.0 API identifiers (NOT the UI checkbox
# labels), verified against the Broadcom "defined privileges" reference. The
# sets were minimised against what the toolkit modules actually call:
#   - ContentLibrary.* IS in rw. The toolkit's OWN provision deploys OVF/OVA via
#     OvfManager + ImportVApp + HttpNfcLease (direct disk streaming) and needs only
#     VApp.Import. But rw also covers content-library-based IaC tools run with the
#     same account: they must create a local library + import OVA items via
#     the Content Library REST API (vcenter.library). The minimal CL set below
#     covers local-library create/delete + item add/update/delete + the
#     update-session upload + storage import (URL PULL and storage).
#   - NO Sessions.TerminateSession on toolkit-ro — the web troubleshoot view
#     reads inventory/host properties (System.Read); it never lists or kills
#     sessions, so a "read-only" token must not be able to terminate sessions.
#   - NO Authorization.* in any tier — rbac management (create/grant/revoke)
#     is deliberately left to the break-glass admin so rw@ cannot self-escalate
#     its own permissions. Run `rbac` management with --role admin.

# Tier 1 — read-only. Equivalent to the built-in "Read-only" role; defined
# explicitly as the tiering base. Backs ro@ and every --ro preflight.
TOOLKIT_RO_ROLE_NAME = "toolkit-ro"
TOOLKIT_RO_ROLE_PRIVS: tuple[str, ...] = (
    "System.Anonymous",
    "System.View",
    "System.Read",
)

# Tier 2 — day-2 operations: a genuine middle ground that can run + automate the
# toolkit's recurring operational tasks WITHOUT rw. Scoped exactly to the day-2
# modules (power / snapshot / migrate / maintenance) — no inventory create/delete,
# no hardware reconfigure, no provisioning/clone, no datastore file writes (those
# stay rw). Backs ops@.
_OPS_DELTA: tuple[str, ...] = (
    # Power lifecycle (power.py)
    "VirtualMachine.Interact.PowerOn",
    "VirtualMachine.Interact.PowerOff",
    "VirtualMachine.Interact.Reset",
    "VirtualMachine.Interact.Suspend",
    # Snapshot lifecycle (snapshot.py)
    "VirtualMachine.State.CreateSnapshot",
    "VirtualMachine.State.RevertToSnapshot",
    "VirtualMachine.State.RemoveSnapshot",
    # vMotion / svMotion (migrate.py) — rebalance load, evacuate hosts
    "Resource.HotMigrate",
    "Resource.ColdMigrate",
    "Resource.AssignVMToPool",
    "Datastore.AllocateSpace",  # storage vMotion target
    "Datastore.Browse",  # relocate validation
    # Host maintenance mode (maintenance.py) — patching / evacuation workflows
    "Host.Config.Maintenance",
)
TOOLKIT_OPS_ROLE_NAME = "toolkit-ops"
TOOLKIT_OPS_ROLE_PRIVS: tuple[str, ...] = TOOLKIT_RO_ROLE_PRIVS + _OPS_DELTA

# Tier 3 — full VM lifecycle on top of ops: create/destroy, hardware reconfigure,
# clone/OVF provision, ISO/datastore file writes, and network assignment. The
# migrate + maintenance + datastore-allocate privileges live in ops (inherited
# here), so this delta is lifecycle-only. Backs rw@.
_RW_DELTA: tuple[str, ...] = (
    # Inventory create / destroy / unregister
    "VirtualMachine.Inventory.Create",
    # Cloning a VM into a destination folder (deploy.py's Clone()) requires this
    # DISTINCT privilege from plain Create -- Create alone covers CreateVM_Task
    # (from-scratch VMs, e.g. provision/ovf.py's OVF import), not cloning an
    # existing template. Without it, deploy.py --submit as rw@ hits NoPermission.
    "VirtualMachine.Inventory.CreateFromExisting",
    "VirtualMachine.Inventory.Delete",
    # Remove-from-inventory (vcenter.unregister; record-only, files kept). Without
    # it, orphan cleanup needs break-glass admin.
    "VirtualMachine.Inventory.Unregister",
    # Hardware reconfigure (deploy / reconfigure / provision)
    "VirtualMachine.Config.AddNewDisk",
    "VirtualMachine.Config.AddExistingDisk",
    "VirtualMachine.Config.AddRemoveDevice",
    "VirtualMachine.Config.CPUCount",
    "VirtualMachine.Config.Memory",
    # A ConfigSpec that carries memoryAllocation (shares/reservation/limit), as
    # terraform-provider-vsphere sends on reconfigure, needs this privilege in
    # addition to Config.Memory.
    "VirtualMachine.Config.Resource",
    # A ConfigSpec that carries the VM name, even unchanged, needs this.
    "VirtualMachine.Config.Rename",
    "VirtualMachine.Config.Settings",
    "VirtualMachine.Config.EditDevice",
    "VirtualMachine.Config.DiskExtend",
    "VirtualMachine.Config.AdvancedConfig",
    "VirtualMachine.Config.Annotation",
    "VirtualMachine.Config.RemoveDisk",
    # Provisioning (clone / template / OVF disk access)
    "VirtualMachine.Provisioning.Clone",
    "VirtualMachine.Provisioning.DeployTemplate",
    "VirtualMachine.Provisioning.CloneTemplate",
    "VirtualMachine.Provisioning.DiskRandomAccess",
    # vcenter.template calls VirtualMachine.MarkAsTemplate(); pyVmomi's method
    # info (vim.VirtualMachine.MarkAsTemplate.info.privId) names this privilege.
    # Without it the call raises NoPermission. (MarkAsVirtualMachine
    # is never called, so its MarkAsVM privilege is deliberately not granted.)
    "VirtualMachine.Provisioning.MarkAsTemplate",
    # OVF/OVA import (ImportVApp)
    "VApp.Import",
    # Datastore low-level file writes (ISO upload); allocate/browse are in ops
    "Datastore.FileManagement",
    # Networking — VM vNIC portgroup assignment + HOST standard-vSwitch/portgroup
    # reconfiguration (uplink_remediation's UpdateVirtualSwitch/UpdatePortGroup).
    # Host.Config.Network lets host-network ops run as least-privilege rw
    # instead of break-glass admin.
    "Network.Assign",
    "Host.Config.Network",
    # Host autostart (vcenter.host autostart -> HostAutoStartManager.
    # ReconfigureAutostart; pyVmomi method info privId = Host.Config.AutoStart).
    # In rw so onboard's autostart = true runs as rw, not admin.
    "Host.Config.AutoStart",
    # Content Library: local-library create + OVA item import, for IaC tools that use this
    # account. vcenter.library uses the Content Library REST API; the toolkit's own
    # provision still uses OvfManager+ImportVApp.
    # Datastore.AllocateSpace/Browse (needed on the backing datastore) are inherited
    # from ops. Grounded set — minimal for create local lib + import/manage items:
    "ContentLibrary.CreateLocalLibrary",
    "ContentLibrary.DeleteLocalLibrary",
    "ContentLibrary.AddLibraryItem",
    "ContentLibrary.UpdateLibraryItem",
    "ContentLibrary.DeleteLibraryItem",
    "ContentLibrary.UpdateSession",
    "ContentLibrary.ReadStorage",
    "ContentLibrary.ImportStorage",
    # Cloud Native Storage (CNS) — vSphere CSI driver's controller needs these to
    # query and detach existing volumes.
    # Cns.Searchable is architecturally root-only per VMware's official CNS docs
    # (CNS QueryVolume is a vCenter-global API, not scoped to a lower object) — this
    # role is bound at the root folder (TOOLKIT_BINDINGS), which satisfies that.
    # Datastore.FileManagement + VirtualMachine.Config.AddExistingDisk/AddRemoveDevice
    # (CNS-DATASTORE / CNS-VM per VMware's role table) were already present above.
    "Cns.Searchable",
    "StorageProfile.View",
)
TOOLKIT_RW_ROLE_NAME = "toolkit-rw"
TOOLKIT_RW_ROLE_PRIVS: tuple[str, ...] = TOOLKIT_OPS_ROLE_PRIVS + _RW_DELTA

# Registry consumed by ensure_toolkit_roles() — ordered low → high privilege.
TOOLKIT_ROLES: dict[str, tuple[str, ...]] = {
    TOOLKIT_RO_ROLE_NAME: TOOLKIT_RO_ROLE_PRIVS,
    TOOLKIT_OPS_ROLE_NAME: TOOLKIT_OPS_ROLE_PRIVS,
    TOOLKIT_RW_ROLE_NAME: TOOLKIT_RW_ROLE_PRIVS,
}

_VALID_ACTIONS = (
    "list-roles",
    "list-privs",
    "create-role",
    "update-role",
    "delete-role",
    "ensure-toolkit-roles",
    "ensure-toolkit-bindings",
    "grant",
    "revoke",
    "show-perms",
    "audit-tiers",
)

# Desired account→role bindings for the least-privilege model. Tier UPNs come from
# Settings (VCENTER_USER_{RO,OPS,RW}); the role names are the toolkit roles built by
# ensure_toolkit_roles. ensure_toolkit_bindings binds each principal to its role at a
# propagating scope (default: the root folder, where the bindings sit).
TOOLKIT_BINDINGS: dict[Role, str] = {
    "ro": TOOLKIT_RO_ROLE_NAME,
    "ops": TOOLKIT_OPS_ROLE_NAME,
    "rw": TOOLKIT_RW_ROLE_NAME,
}

# The only account each tier may be bound to. EDIT THIS TABLE for your SSO domain and
# account names. It is deliberately not read from Settings: the configured VCENTER_USER_*
# is the value being checked.
TOOLKIT_PRINCIPALS: dict[Role, str] = {
    "ro": "ro@vsphere.local",
    "ops": "ops@vsphere.local",
    "rw": "rw@vsphere.local",
}

# Fail-closed: a binding principal must be exactly its tier's account above AND must
# not contain any of these substrings (defends against a misconfigured
# VCENTER_USER_* pointing at a privileged/solution principal).
_FORBIDDEN_PRINCIPAL_SUBSTR = (
    "administrator",
    "vpxd",
    "-svc",
    "svcs",
    "solution",
    "autodeploy",
    "perfcharts",
)


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoleInfo:
    id: int
    name: str
    privilege_ids: tuple[str, ...]


@dataclass(frozen=True)
class PrivInfo:
    id: str
    name: str
    group_name: str


@dataclass(frozen=True)
class RoleResult:
    dry_run: bool
    action: str
    role_name: str
    applied: bool


@dataclass(frozen=True)
class PermissionResult:
    dry_run: bool
    action: str
    entity_name: str
    user: str
    applied: bool


@dataclass(frozen=True)
class BindingResult:
    """Outcome of reconciling one account→role binding (ensure_toolkit_bindings)."""

    dry_run: bool
    principal: str
    role_name: str
    entity_name: str
    action: str  # "no-op" | "grant" | "skip" | "refuse"
    applied: bool


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_auth_manager(si: object) -> object:
    content = si.RetrieveContent()
    return content.authorizationManager


def _find_role_by_name(auth_mgr: object, role_name: str) -> object | None:
    for role in auth_mgr.roleList or []:
        if role.name == role_name:
            return role
    return None


def _find_entity(content: object, entity_name: str) -> object | None:
    """Resolve *entity_name* to a managed object for permission scoping.

    Resolution order: VM → host → cluster → datacenter → root folder. The
    datacenter and root-folder cases extend the original VM/host/cluster
    resolution so permissions can be granted at the inventory scope where the
    toolkit's account bindings live (the root folder ``Datacenters``, where the
    built-in ``ReadOnly``/``Admin``/solution-user permissions also sit). Matching
    the existing binding entity is what lets ``SetEntityPermissions`` REPLACE a
    principal's role in place (e.g. supersede a ``LegacyOperators`` grant).
    """
    mo = find_vm(content, entity_name)
    if mo is not None:
        return mo
    mo = find_host(content, entity_name)
    if mo is not None:
        return mo
    mo = find_cluster(content, entity_name)
    if mo is not None:
        return mo
    mo = find_datacenter(content, entity_name)
    if mo is not None:
        return mo
    mo = find_resource_pool(content, entity_name)
    if mo is not None:
        return mo
    # Root folder (e.g. "Datacenters") — top-level scope for propagating grants.
    # *content* is already ServiceContent (si.RetrieveContent() result).
    root = getattr(content, "rootFolder", None)
    if root is not None and getattr(root, "name", None) == entity_name:
        return root
    return None


# ---------------------------------------------------------------------------
# Read-only operations
# ---------------------------------------------------------------------------


def list_roles(si: object) -> list[RoleInfo]:
    """List all roles in the authorization manager."""
    auth_mgr = _get_auth_manager(si)
    roles = []
    for role in auth_mgr.roleList or []:
        roles.append(
            RoleInfo(
                id=int(role.roleId),
                name=str(role.name),
                privilege_ids=tuple(role.privilege or []),
            )
        )
    return roles


def list_privs(si: object) -> list[PrivInfo]:
    """List all privilege IDs available in vCenter."""
    auth_mgr = _get_auth_manager(si)
    privs = []
    for priv in auth_mgr.privilegeList or []:
        privs.append(
            PrivInfo(
                id=str(priv.privId),
                name=str(priv.name),
                group_name=str(priv.privGroupName),
            )
        )
    return privs


def show_permissions(si: object, entity_name: str, *, inherited: bool = False) -> list[dict]:
    """Return the permissions assigned to *entity_name*."""
    content = si.RetrieveContent()
    entity = _find_entity(content, entity_name)
    if entity is None:
        raise ValueError(f"Entity '{entity_name}' not found in vCenter inventory.")
    auth_mgr = content.authorizationManager
    perms = auth_mgr.RetrieveEntityPermissions(entity=entity, inherited=inherited)
    result = []
    for p in perms or []:
        result.append(
            {
                "principal": str(p.principal),
                "role_id": int(p.roleId),
                "is_group": bool(p.group),  # field name is 'group' in pyVmomi 9.1
                "propagate": bool(p.propagate),
            }
        )
    return result


# ---------------------------------------------------------------------------
# Mutating operations — STAGE → PAUSE → SUBMIT
# ---------------------------------------------------------------------------


def create_role(
    si: object,
    role_name: str,
    priv_ids: list[str],
    *,
    submit: bool = False,
) -> RoleResult:
    """Create a custom vCenter role."""
    auth_mgr = _get_auth_manager(si)

    if _find_role_by_name(auth_mgr, role_name) is not None:
        raise ValueError(f"Role '{role_name}' already exists. Use update-role to modify it.")

    if not submit:
        return RoleResult(dry_run=True, action="create-role", role_name=role_name, applied=False)

    try:
        auth_mgr.AddAuthorizationRole(name=role_name, privIds=priv_ids)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"AddAuthorizationRole '{role_name}' failed: {exc}") from exc

    logger.info("Role '%s' created.", role_name)
    return RoleResult(dry_run=False, action="create-role", role_name=role_name, applied=True)


def create_resource_pool(parent_pool: object, name: str) -> bool:
    """Create a child resource pool under *parent_pool*.

    Unlike ``create_role``, this function takes no ``submit``/dry-run parameter:
    it always executes the ``CreateResourcePool`` call when invoked. Library
    function; no CLI action exposes it.
    """
    for child in getattr(parent_pool, "resourcePool", None) or []:
        if child.name == name:
            raise ValueError(f"Resource pool '{name}' already exists under the given parent.")

    cpu_allocation = vim.ResourceAllocationInfo(
        limit=-1,
        reservation=0,
        expandableReservation=True,
        shares=vim.SharesInfo(level="normal"),
    )
    memory_allocation = vim.ResourceAllocationInfo(
        limit=-1,
        reservation=0,
        expandableReservation=True,
        shares=vim.SharesInfo(level="normal"),
    )
    spec = vim.ResourceConfigSpec(
        cpuAllocation=cpu_allocation,
        memoryAllocation=memory_allocation,
    )

    try:
        parent_pool.CreateResourcePool(name, spec)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"CreateResourcePool '{name}' failed: {exc}") from exc

    logger.info("Resource pool '%s' created.", name)
    return True


def update_role(
    si: object,
    role_name: str,
    priv_ids: list[str],
    *,
    submit: bool = False,
) -> RoleResult:
    """Update an existing role's privileges."""
    auth_mgr = _get_auth_manager(si)
    role = _find_role_by_name(auth_mgr, role_name)
    if role is None:
        raise ValueError(f"Role '{role_name}' not found. Use create-role to create it first.")

    if not submit:
        return RoleResult(dry_run=True, action="update-role", role_name=role_name, applied=False)

    try:
        auth_mgr.UpdateAuthorizationRole(
            roleId=role.roleId,
            newName=role_name,
            privIds=priv_ids,
        )
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"UpdateAuthorizationRole '{role_name}' failed: {exc}") from exc

    logger.info("Role '%s' updated.", role_name)
    return RoleResult(dry_run=False, action="update-role", role_name=role_name, applied=True)


def delete_role(
    si: object,
    role_name: str,
    *,
    fail_if_used: bool = True,
    submit: bool = False,
) -> RoleResult:
    """Delete a vCenter role."""
    auth_mgr = _get_auth_manager(si)
    role = _find_role_by_name(auth_mgr, role_name)
    if role is None:
        raise ValueError(f"Role '{role_name}' not found.")

    if not submit:
        return RoleResult(dry_run=True, action="delete-role", role_name=role_name, applied=False)

    try:
        auth_mgr.RemoveAuthorizationRole(
            roleId=role.roleId,
            failIfUsed=fail_if_used,
        )
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"RemoveAuthorizationRole '{role_name}' failed: {exc}") from exc

    logger.info("Role '%s' deleted.", role_name)
    return RoleResult(dry_run=False, action="delete-role", role_name=role_name, applied=True)


def ensure_toolkit_roles(si: object, *, submit: bool = False) -> list[RoleResult]:
    """Idempotently reconcile the toolkit-ro/ops/rw least-privilege roles.

    Declarative: for each role in ``TOOLKIT_ROLES`` it creates the role if
    absent, updates it if its privilege set has drifted, and skips it (action
    ``no-op``) if it already matches. Re-running is safe and a no-op once the
    roles are correct (global idempotency invariant).

    This builds the *roles* only. SSO user/group creation, group membership,
    and credential storage remain operator actions (SSO Admin service); and the
    bootstrap run requires a principal holding ``Authorization.ModifyRoles``
    (the break-glass admin until these roles exist) — invoke with --role admin.
    Never touches the administrator account itself.
    """
    auth_mgr = _get_auth_manager(si)
    results: list[RoleResult] = []
    for role_name, desired in TOOLKIT_ROLES.items():
        existing = _find_role_by_name(auth_mgr, role_name)
        if existing is None:
            results.append(create_role(si, role_name, list(desired), submit=submit))
            continue
        # Drift check: server-side privilege list is order-independent, and
        # vCenter always carries System.Anonymous/View/Read (present in every
        # desired set), so set-equality is the correct comparison.
        current = set(existing.privilege or [])
        if current == set(desired):
            results.append(
                RoleResult(
                    dry_run=not submit,
                    action="no-op",
                    role_name=role_name,
                    applied=False,
                )
            )
            continue
        results.append(update_role(si, role_name, list(desired), submit=submit))
    return results


def grant_permission(
    si: object,
    entity_name: str,
    user: str,
    role_name: str,
    *,
    propagate: bool = True,
    is_group: bool = False,
    submit: bool = False,
) -> PermissionResult:
    """Grant *role_name* to *user* on *entity_name*."""
    content = si.RetrieveContent()
    auth_mgr = content.authorizationManager

    role = _find_role_by_name(auth_mgr, role_name)
    if role is None:
        raise ValueError(f"Role '{role_name}' not found. Create it first with create-role.")

    entity = _find_entity(content, entity_name)
    if entity is None:
        raise ValueError(f"Entity '{entity_name}' not found in vCenter inventory.")

    if not submit:
        return PermissionResult(
            dry_run=True, action="grant", entity_name=entity_name, user=user, applied=False
        )

    perm = vim.AuthorizationManager.Permission()
    perm.entity = entity
    perm.principal = user
    perm.roleId = role.roleId
    perm.propagate = propagate
    perm.group = is_group  # field name is 'group' in pyVmomi 9.1

    try:
        auth_mgr.SetEntityPermissions(entity=entity, permission=[perm])
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"SetEntityPermissions for '{entity_name}' failed: {exc}") from exc

    logger.info("Permission granted: %s -> %s on %s", user, role_name, entity_name)
    return PermissionResult(
        dry_run=False, action="grant", entity_name=entity_name, user=user, applied=True
    )


def revoke_permission(
    si: object,
    entity_name: str,
    user: str,
    *,
    is_group: bool = False,
    submit: bool = False,
) -> PermissionResult:
    """Revoke *user*'s permission on *entity_name*."""
    content = si.RetrieveContent()
    auth_mgr = content.authorizationManager

    entity = _find_entity(content, entity_name)
    if entity is None:
        raise ValueError(f"Entity '{entity_name}' not found in vCenter inventory.")

    if not submit:
        return PermissionResult(
            dry_run=True, action="revoke", entity_name=entity_name, user=user, applied=False
        )

    try:
        auth_mgr.RemoveEntityPermission(entity=entity, user=user, isGroup=is_group)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            f"RemoveEntityPermission for '{entity_name}/{user}' failed: {exc}"
        ) from exc

    logger.info("Permission revoked: %s on %s", user, entity_name)
    return PermissionResult(
        dry_run=False, action="revoke", entity_name=entity_name, user=user, applied=True
    )


def _downlevel_principal(upn: str) -> str:
    """Map an SSO UPN to vCenter's stored down-level form.

    ``rw@vsphere.local`` → ``VSPHERE.LOCAL\\rw``. vCenter stores local SSO-user
    permission principals down-level; binding with the exact stored form makes the
    grant REPLACE an existing permission for that principal at the same entity
    (one permission per (principal, entity)) rather than create a duplicate.
    """
    if "@" in upn:
        user, domain = upn.split("@", 1)
        return f"{domain.upper()}\\{user}"
    return upn


def _principal_allowed(principal: str, allowed: set[str]) -> bool:
    """Fail-closed: principal must be an expected toolkit account and contain no
    forbidden (privileged/solution) substring."""
    low = principal.lower()
    if low not in {a.lower() for a in allowed}:
        return False
    return not any(f in low for f in _FORBIDDEN_PRINCIPAL_SUBSTR)


def ensure_toolkit_bindings(
    si: object,
    settings: Settings,
    *,
    entity_name: str | None = None,
    submit: bool = False,
) -> list[BindingResult]:
    """Idempotently reconcile account→toolkit-role bindings at a propagating scope.

    Declarative companion to :func:`ensure_toolkit_roles`. For each tier in
    ``TOOLKIT_BINDINGS`` whose UPN is configured, bind its down-level principal to
    the toolkit role at *entity_name* (default: the root folder). Per principal:

    - ``skip``   — the tier's UPN is unset in Settings (e.g. ``ops`` not provisioned).
    - ``refuse`` — fail-closed allowlist rejected the principal (never mutates). The
      allowlist is ``TOOLKIT_PRINCIPALS``: EDIT THAT TABLE for your SSO domain and account
      names. It is deliberately not read from Settings: the configured VCENTER_USER_* is
      the value being checked.
    - ``no-op``  — the principal already maps to the desired role at the entity.
    - ``grant``  — bind (submit) / would-bind (dry-run); REPLACES any other role the
      principal holds at this entity (e.g. ``LegacyOperators``).

    Binding at the entity that already carries the permission is what lets the
    grant replace that role in place. Requires the toolkit roles to exist
    (run ``ensure-toolkit-roles`` first) and, to submit, ``Authorization.Modify*``
    (break-glass ``--role admin``). Never touches the ``Administrator`` or any
    solution-user permission (allowlist + forbidden-substring guard).
    """
    content = si.RetrieveContent()
    auth_mgr = content.authorizationManager

    if entity_name is None:
        entity = content.rootFolder
        entity_name = str(entity.name)
    else:
        entity = _find_entity(content, entity_name)
        if entity is None:
            raise ValueError(f"Entity '{entity_name}' not found in vCenter inventory.")

    roles_by_name = {r.name: r for r in (auth_mgr.roleList or [])}
    role_name_by_id = {r.roleId: r.name for r in (auth_mgr.roleList or [])}
    current = {
        str(p.principal).lower(): p
        for p in (auth_mgr.RetrieveEntityPermissions(entity=entity, inherited=False) or [])
    }

    planned: list[tuple[Role, str, str]] = []  # (tier, principal, role_name)
    results: list[BindingResult] = []
    for tier, role_name in TOOLKIT_BINDINGS.items():
        upn = getattr(settings, f"user_{tier}", None)
        if not upn:
            results.append(
                BindingResult(
                    dry_run=not submit,
                    principal=f"<{tier} UPN unset>",
                    role_name=role_name,
                    entity_name=entity_name,
                    action="skip",
                    applied=False,
                )
            )
            continue
        planned.append((tier, _downlevel_principal(upn), role_name))

    for tier, principal, role_name in planned:
        if not _principal_allowed(principal, {_downlevel_principal(TOOLKIT_PRINCIPALS[tier])}):
            results.append(
                BindingResult(
                    dry_run=not submit,
                    principal=principal,
                    role_name=role_name,
                    entity_name=entity_name,
                    action="refuse",
                    applied=False,
                )
            )
            continue
        if role_name not in roles_by_name:
            raise ValueError(f"Role '{role_name}' not found — run ensure-toolkit-roles first.")
        cur = current.get(principal.lower())
        cur_role = role_name_by_id.get(cur.roleId) if cur is not None else None
        if cur_role == role_name:
            results.append(
                BindingResult(
                    dry_run=not submit,
                    principal=principal,
                    role_name=role_name,
                    entity_name=entity_name,
                    action="no-op",
                    applied=False,
                )
            )
            continue
        if not submit:
            results.append(
                BindingResult(
                    dry_run=True,
                    principal=principal,
                    role_name=role_name,
                    entity_name=entity_name,
                    action="grant",
                    applied=False,
                )
            )
            continue
        grant_permission(
            si,
            entity_name,
            principal,
            role_name,
            propagate=True,
            is_group=False,
            submit=True,
        )
        results.append(
            BindingResult(
                dry_run=False,
                principal=principal,
                role_name=role_name,
                entity_name=entity_name,
                action="grant",
                applied=True,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Read-only tier audit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TierAudit:
    """Outcome of audit_tiers: "pass", "fail" (drift) or "blocked" (could not check)."""

    status: str
    findings: tuple[str, ...]


def _where(entity: object) -> str:
    try:
        return str(entity.name)
    except Exception:  # noqa: BLE001 - an unreadable name must not hide the finding
        return str(getattr(entity, "_moId", "?"))


def audit_tiers(si: object) -> TierAudit:
    """Compare the live toolkit roles and account permissions with the tier model.

    Expected: each role holds exactly its privileges, and each tier account has one
    permission, its own role on the root folder, propagating. Group memberships are
    not visible to AuthorizationManager and are not audited.
    """
    try:
        content = si.RetrieveContent()
        auth_mgr = content.authorizationManager
        roles = list(auth_mgr.roleList or [])
        permissions = list(auth_mgr.RetrieveAllPermissions() or [])
        root = content.rootFolder
    except Exception as exc:  # noqa: BLE001
        return TierAudit("blocked", (f"cannot read roles and permissions: {exc}",))
    if not roles or not permissions:
        return TierAudit("blocked", ("vCenter returned no roles or no permissions",))

    findings: list[str] = []
    by_name = {r.name: r for r in roles}
    role_names = {r.roleId: str(r.name) for r in roles}
    for role_name, desired in TOOLKIT_ROLES.items():
        role = by_name.get(role_name)
        if role is None:
            findings.append(f"role {role_name} is missing")
            continue
        live = set(role.privilege or [])
        if extra := sorted(live - set(desired)):
            findings.append(f"role {role_name} has extra privileges: {', '.join(extra)}")
        if lacking := sorted(set(desired) - live):
            findings.append(f"role {role_name} lacks privileges: {', '.join(lacking)}")

    accounts = {
        _downlevel_principal(TOOLKIT_PRINCIPALS[tier]).lower(): (tier, role_name)
        for tier, role_name in TOOLKIT_BINDINGS.items()
    }
    bound: set[str] = set()
    for perm in permissions:
        principal = str(perm.principal)
        held = role_names.get(perm.roleId, f"role id {perm.roleId}")
        account = accounts.get(principal.lower())
        if account is None:
            if held in TOOLKIT_ROLES:
                findings.append(f"{principal} holds {held} and is not a tier account")
            continue
        _, role_name = account
        if perm.entity != root or held != role_name:
            findings.append(
                f"{principal} holds {held} on {_where(perm.entity)}; expected only "
                f"{role_name} on the root folder"
            )
            continue
        bound.add(principal.lower())
        if not perm.propagate:
            findings.append(f"{principal}: {role_name} on the root folder does not propagate")
    for principal, (tier, role_name) in accounts.items():
        if principal not in bound:
            findings.append(f"{tier} account has no permission for {role_name} on the root folder")

    return TierAudit("fail" if findings else "pass", tuple(findings))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Manage vCenter roles and permissions (dry-run by default)."
    )
    sub = parser.add_subparsers(dest="action", required=True)

    sub.add_parser("list-roles", help="List all roles.")
    sub.add_parser("list-privs", help="List all privilege IDs.")

    p_create = sub.add_parser("create-role", help="Create a custom role.")
    p_create.add_argument("--role-name", required=True)
    p_create.add_argument("--privs", required=True, help="Comma-separated privilege IDs.")
    add_output_flags(p_create)
    add_role_flags(p_create, default_role="admin")

    p_update = sub.add_parser("update-role", help="Update an existing role's privileges.")
    p_update.add_argument("--role-name", required=True)
    p_update.add_argument("--privs", required=True)
    add_output_flags(p_update)
    add_role_flags(p_update, default_role="admin")

    p_delete = sub.add_parser("delete-role", help="Delete a role.")
    p_delete.add_argument("--role-name", required=True)
    p_delete.add_argument(
        "--allow-used", action="store_true", help="Delete even if role is in use."
    )
    add_output_flags(p_delete)
    add_role_flags(p_delete, default_role="admin")

    p_ensure = sub.add_parser(
        "ensure-toolkit-roles",
        help="Idempotently create/reconcile the toolkit-ro/ops/rw least-privilege roles.",
    )
    add_output_flags(p_ensure)
    add_role_flags(p_ensure, default_role="admin")

    p_bind = sub.add_parser(
        "ensure-toolkit-bindings",
        help="Idempotently bind ro/ops/rw accounts to their toolkit roles (root folder).",
    )
    p_bind.add_argument(
        "--entity",
        default=None,
        help="Scope entity name (default: root folder, e.g. 'Datacenters').",
    )
    add_output_flags(p_bind)
    add_role_flags(p_bind, default_role="admin")

    p_grant = sub.add_parser("grant", help="Grant a role to a user on an entity.")
    p_grant.add_argument("--entity", required=True, help="VM/host/cluster name.")
    p_grant.add_argument("--user", required=True, help="user@vsphere.local")
    p_grant.add_argument("--role-name", required=True)
    p_grant.add_argument("--no-propagate", action="store_true")
    p_grant.add_argument("--is-group", action="store_true")
    add_output_flags(p_grant)
    add_role_flags(p_grant, default_role="admin")

    p_revoke = sub.add_parser("revoke", help="Revoke a user's permission on an entity.")
    p_revoke.add_argument("--entity", required=True)
    p_revoke.add_argument("--user", required=True)
    p_revoke.add_argument("--is-group", action="store_true")
    add_output_flags(p_revoke)
    add_role_flags(p_revoke, default_role="admin")

    p_show = sub.add_parser("show-perms", help="Show permissions on an entity.")
    p_show.add_argument("--entity", required=True)
    p_show.add_argument("--inherited", action="store_true")
    p_show.add_argument("--json", action="store_true", dest="as_json")

    p_audit = sub.add_parser(
        "audit-tiers",
        help="Read-only: compare the toolkit roles and ro/ops/rw permissions with the model.",
    )
    p_audit.add_argument("--json", action="store_true", dest="as_json")

    args = parser.parse_args(argv)

    # Read subcommands connect read-only. Authorization.* is in no toolkit role, so write
    # subcommands default to admin (--ro still forces a read-only pass with no mutation).
    write_actions = {
        "create-role",
        "update-role",
        "delete-role",
        "ensure-toolkit-roles",
        "ensure-toolkit-bindings",
        "grant",
        "revoke",
    }
    if args.action in write_actions:
        role = resolve_role(args, "admin")
        submit = bool(getattr(args, "submit", False)) and not is_ro_preflight(args)
        if is_ro_preflight(args) and not getattr(args, "as_json", False):
            print("[PREFLIGHT] read-only validation (role=ro, no mutation)")
        if submit and role != "admin":
            print(
                f"[ROLE DENIED] rbac {args.action} is admin-only; re-run with --role admin.",
                file=sys.stderr,
            )
            return 2
    else:
        role = "ro"
        submit = False

    with vcenter_session(role=role) as si:
        action = args.action

        if action == "list-roles":
            roles = list_roles(si)
            for r in roles:
                print(f"[{r.id:5d}] {r.name}  ({len(r.privilege_ids)} privs)")
            return 0

        if action == "list-privs":
            privs = list_privs(si)
            for p in privs:
                print(f"{p.id}  [{p.group_name}]  {p.name}")
            return 0

        if action == "audit-tiers":
            audit = audit_tiers(si)
            tag = f"[{audit.status.upper()}] rbac audit-tiers"
            emit(audit, as_json=args.as_json, human="\n  - ".join((tag, *audit.findings)))
            return {"fail": 1, "blocked": 2}.get(audit.status, 0)

        if action == "show-perms":
            perms = show_permissions(si, args.entity, inherited=args.inherited)
            if getattr(args, "as_json", False):
                import json

                print(json.dumps(perms, sort_keys=True))
            else:
                for p in perms:
                    print(f"  {p['principal']}  role={p['role_id']}  propagate={p['propagate']}")
            return 0

        if action == "ensure-toolkit-roles":
            results = ensure_toolkit_roles(si, submit=submit)
            if getattr(args, "as_json", False):
                import json

                print(
                    json.dumps(
                        {
                            "roles": [
                                {
                                    "role_name": r.role_name,
                                    "action": r.action,
                                    "applied": r.applied,
                                    "dry_run": r.dry_run,
                                }
                                for r in results
                            ]
                        },
                        sort_keys=True,
                    )
                )
            else:
                tag = "[DONE]" if submit else "[DRY RUN]"
                for r in results:
                    print(f"{tag} {r.action} role={r.role_name} applied={r.applied}")
                if not submit:
                    print(
                        "Pass --submit to execute. Bootstrap requires --role admin "
                        "(only the break-glass admin holds Authorization.ModifyRoles "
                        "until these roles exist)."
                    )
            return 0

        if action == "ensure-toolkit-bindings":
            bresults = ensure_toolkit_bindings(
                si, load_settings(), entity_name=args.entity, submit=submit
            )
            if getattr(args, "as_json", False):
                import json

                print(
                    json.dumps(
                        {
                            "bindings": [
                                {
                                    "principal": b.principal,
                                    "role_name": b.role_name,
                                    "entity": b.entity_name,
                                    "action": b.action,
                                    "applied": b.applied,
                                    "dry_run": b.dry_run,
                                }
                                for b in bresults
                            ]
                        },
                        sort_keys=True,
                    )
                )
            else:
                tag = "[DONE]" if submit else "[DRY RUN]"
                for b in bresults:
                    print(
                        f"{tag} {b.action:<7} {b.principal} -> {b.role_name} "
                        f"@ {b.entity_name} applied={b.applied}"
                    )
                if not submit:
                    print(
                        "Pass --submit to execute (break-glass --role admin needed for "
                        "Authorization.ModifyPermissions). Run ensure-toolkit-roles first."
                    )
            return 1 if any(b.action == "refuse" for b in bresults) else 0

        if action == "create-role":
            result = create_role(si, args.role_name, args.privs.split(","), submit=submit)
        elif action == "update-role":
            result = update_role(si, args.role_name, args.privs.split(","), submit=submit)
        elif action == "delete-role":
            result = delete_role(
                si,
                args.role_name,
                fail_if_used=not args.allow_used,
                submit=submit,
            )
        elif action == "grant":
            result = grant_permission(
                si,
                args.entity,
                args.user,
                args.role_name,
                propagate=not args.no_propagate,
                is_group=args.is_group,
                submit=submit,
            )
        else:  # revoke
            result = revoke_permission(
                si,
                args.entity,
                args.user,
                is_group=args.is_group,
                submit=submit,
            )

    if result.dry_run and not getattr(args, "as_json", False):
        if isinstance(result, RoleResult):
            if result.action == "create-role":
                print(f"[DRY RUN] rbac create-role '{result.role_name}'\nPass --submit to execute.")
            elif result.action == "update-role":
                print(f"[DRY RUN] rbac update-role '{result.role_name}'\nPass --submit to execute.")
            else:  # delete-role
                print(f"[DRY RUN] rbac delete-role '{result.role_name}'\nPass --submit to execute.")
        else:
            if result.action == "grant":
                print(
                    f"[DRY RUN] rbac grant '{result.entity_name}' user={result.user}\n"
                    "Pass --submit to execute."
                )
            else:  # revoke
                print(
                    f"[DRY RUN] rbac revoke '{result.entity_name}' user={result.user}\n"
                    "Pass --submit to execute."
                )
    tag = "[DRY RUN]" if result.dry_run else "[DONE]"
    if isinstance(result, RoleResult):
        human = f"{tag} {result.action} role={result.role_name} applied={result.applied}"
    else:
        human = (
            f"{tag} {result.action} entity={result.entity_name}"
            f" user={result.user} applied={result.applied}"
        )
    emit(result, as_json=getattr(args, "as_json", False), human=human)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
