# pyright: reportOptionalMemberAccess=false
# ^ vim.ResourceAllocationInfo.shares is typed Optional in pyVmomi's partial stubs;
#   TestCreateResourcePool asserts into it (spec.cpuAllocation.shares.level) knowing
#   create_resource_pool always populates it. See other test_*.py files for the same
#   pre-existing suppression pattern on vim-dense test modules.
"""Hermetic tests for vcenter.rbac — no live vCenter required.

Coverage target: ≥95% of vcenter/rbac.py.

Patch targets (module-level):
  vcenter.rbac.find_vm
  vcenter.rbac.find_host
  vcenter.rbac.find_cluster
  vcenter.rbac.vcenter_session  (for _main tests only)
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

from vcenter.rbac import (
    BACKUP_ROLE_NAME,
    BACKUP_ROLE_PRIVS,
    DEV_LOOP_ROLE_NAME,
    DEV_LOOP_ROLE_PRIVS,
    TOOLKIT_OPS_ROLE_NAME,
    TOOLKIT_OPS_ROLE_PRIVS,
    TOOLKIT_RO_ROLE_NAME,
    TOOLKIT_RO_ROLE_PRIVS,
    TOOLKIT_ROLES,
    TOOLKIT_RW_ROLE_NAME,
    TOOLKIT_RW_ROLE_PRIVS,
    BindingResult,
    PermissionResult,
    PrivInfo,
    RoleInfo,
    RoleResult,
    _downlevel_principal,
    _find_entity,
    _find_role_by_name,
    _main,
    _principal_allowed,
    audit_tiers,
    create_resource_pool,
    create_role,
    delete_role,
    ensure_toolkit_bindings,
    ensure_toolkit_roles,
    grant_permission,
    list_privs,
    list_roles,
    revoke_permission,
    show_permissions,
    update_role,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_si_with_auth_manager() -> tuple[MagicMock, MagicMock, MagicMock]:
    """Return (si, content, auth_mgr) with wired RetrieveContent."""
    si = MagicMock()
    content = MagicMock()
    si.RetrieveContent.return_value = content
    auth_mgr = MagicMock()
    content.authorizationManager = auth_mgr
    return si, content, auth_mgr


def _make_role(role_id: int, name: str, privs: list[str] | None = None) -> MagicMock:
    role = MagicMock()
    role.roleId = role_id
    role.name = name
    role.privilege = privs or []
    return role


def _make_priv(priv_id: str, name: str, group: str) -> MagicMock:
    priv = MagicMock()
    priv.privId = priv_id
    priv.name = name
    priv.privGroupName = group
    return priv


def _make_perm(
    principal: str, role_id: int, is_group: bool = False, propagate: bool = True
) -> MagicMock:
    p = MagicMock()
    p.principal = principal
    p.roleId = role_id
    p.group = is_group  # pyVmomi 9.1 Permission DataObject uses 'group', not 'isGroup'
    p.propagate = propagate
    return p


def _make_vim_vm(moref: str = "vm-1") -> vim.VirtualMachine:
    """Return a real vim.VirtualMachine MO reference.

    Required by vim.AuthorizationManager.Permission.entity type check in pyVmomi 9.1.
    """
    return vim.VirtualMachine(moref)


def _make_vim_host(moref: str = "host-1") -> vim.HostSystem:
    return vim.HostSystem(moref)


def _make_vim_cluster(moref: str = "domain-c1") -> vim.ClusterComputeResource:
    return vim.ClusterComputeResource(moref)


def _make_vim_resource_pool(moref: str = "respool-1") -> vim.ResourcePool:
    return vim.ResourcePool(moref)


# ---------------------------------------------------------------------------
# TestConstants
# ---------------------------------------------------------------------------


class TestConstants:
    def test_backup_role_name(self) -> None:
        assert BACKUP_ROLE_NAME == "vcenter-backup-ro"

    def test_backup_role_privs_nonempty(self) -> None:
        assert len(BACKUP_ROLE_PRIVS) > 0

    def test_backup_role_privs_no_admin(self) -> None:
        for priv in BACKUP_ROLE_PRIVS:
            assert "Admin" not in priv, f"Unexpected 'Admin' in priv: {priv}"

    def test_backup_role_privs_no_vcserver(self) -> None:
        for priv in BACKUP_ROLE_PRIVS:
            assert "VCServer" not in priv, f"Unexpected 'VCServer' in priv: {priv}"

    def test_backup_role_privs_includes_snapshot(self) -> None:
        assert "VirtualMachine.State.CreateSnapshot" in BACKUP_ROLE_PRIVS

    def test_backup_role_privs_includes_datastore_browse(self) -> None:
        assert "Datastore.Browse" in BACKUP_ROLE_PRIVS

    def test_backup_role_privs_includes_session_validate(self) -> None:
        assert "Sessions.ValidateSession" in BACKUP_ROLE_PRIVS

    def test_backup_role_privs_is_tuple(self) -> None:
        assert isinstance(BACKUP_ROLE_PRIVS, tuple)

    def test_dev_loop_role_name(self) -> None:
        assert DEV_LOOP_ROLE_NAME == "dev-loop"

    def test_dev_loop_role_privs_nonempty(self) -> None:
        assert len(DEV_LOOP_ROLE_PRIVS) > 0

    def test_dev_loop_role_privs_is_tuple(self) -> None:
        assert isinstance(DEV_LOOP_ROLE_PRIVS, tuple)

    def test_dev_loop_role_privs_no_forbidden_prefixes(self) -> None:
        for priv in DEV_LOOP_ROLE_PRIVS:
            assert not priv.startswith("Global."), f"Unexpected 'Global.' prefix in priv: {priv}"
            assert "Admin" not in priv, f"Unexpected 'Admin' in priv: {priv}"
            assert not priv.startswith("Host.Config."), (
                f"Unexpected 'Host.Config.' prefix in priv: {priv}"
            )


# ---------------------------------------------------------------------------
# TestToolkitRoleConstants — least-privilege invariants for ro/ops/rw tiers
# ---------------------------------------------------------------------------


class TestToolkitRoleConstants:
    def test_role_names(self) -> None:
        assert TOOLKIT_RO_ROLE_NAME == "toolkit-ro"
        assert TOOLKIT_OPS_ROLE_NAME == "toolkit-ops"
        assert TOOLKIT_RW_ROLE_NAME == "toolkit-rw"

    def test_all_tiers_are_tuples(self) -> None:
        for privs in (TOOLKIT_RO_ROLE_PRIVS, TOOLKIT_OPS_ROLE_PRIVS, TOOLKIT_RW_ROLE_PRIVS):
            assert isinstance(privs, tuple)

    def test_strict_tiering_ro_subset_ops_subset_rw(self) -> None:
        """Each tier must be a STRICT superset of the one below it."""
        ro, ops, rw = (
            set(TOOLKIT_RO_ROLE_PRIVS),
            set(TOOLKIT_OPS_ROLE_PRIVS),
            set(TOOLKIT_RW_ROLE_PRIVS),
        )
        assert ro < ops, "toolkit-ro must be a proper subset of toolkit-ops"
        assert ops < rw, "toolkit-ops must be a proper subset of toolkit-rw"

    def test_no_duplicate_privileges_in_any_tier(self) -> None:
        for name, privs in TOOLKIT_ROLES.items():
            assert len(privs) == len(set(privs)), f"duplicate priv in {name}"

    def test_ro_is_base_read_only(self) -> None:
        assert set(TOOLKIT_RO_ROLE_PRIVS) == {"System.Anonymous", "System.View", "System.Read"}

    def test_no_admin_or_global_in_any_tier(self) -> None:
        for name, privs in TOOLKIT_ROLES.items():
            for priv in privs:
                assert "Admin" not in priv, f"'Admin' priv in {name}: {priv}"
                assert not priv.startswith("Global."), f"Global.* in {name}: {priv}"

    def test_no_authorization_privs_in_any_tier(self) -> None:
        """rw must not be able to manage RBAC / self-escalate its own permissions."""
        for name, privs in TOOLKIT_ROLES.items():
            for priv in privs:
                assert not priv.startswith("Authorization."), (
                    f"Authorization.* must stay break-glass-only, found in {name}: {priv}"
                )

    def test_ro_cannot_terminate_sessions(self) -> None:
        """A read-only token must not be able to kill other users' sessions."""
        assert "Sessions.TerminateSession" not in TOOLKIT_RO_ROLE_PRIVS

    # Grounded Content Library privilege set in rw.
    _CONTENT_LIBRARY_PRIVS = {
        "ContentLibrary.CreateLocalLibrary",
        "ContentLibrary.DeleteLocalLibrary",
        "ContentLibrary.AddLibraryItem",
        "ContentLibrary.UpdateLibraryItem",
        "ContentLibrary.DeleteLibraryItem",
        "ContentLibrary.UpdateSession",
        "ContentLibrary.ReadStorage",
        "ContentLibrary.ImportStorage",
    }

    def test_content_library_privs_in_rw_only(self) -> None:
        """Content Library privileges back content-library-based IaC consumers
        (which authenticate as rw@) — they belong to rw ONLY, never to the
        read-only or day-2 ops tiers (reads need only System.Read)."""
        for priv in self._CONTENT_LIBRARY_PRIVS:
            assert priv in TOOLKIT_RW_ROLE_PRIVS, f"missing CL priv in rw: {priv}"
        assert self._CONTENT_LIBRARY_PRIVS.isdisjoint(set(TOOLKIT_RO_ROLE_PRIVS))
        assert self._CONTENT_LIBRARY_PRIVS.isdisjoint(set(TOOLKIT_OPS_ROLE_PRIVS))

    def test_ops_covers_the_day2_modules(self) -> None:
        """ops must be able to run power / snapshot / migrate / maintenance."""
        for priv in (
            "VirtualMachine.Interact.PowerOn",
            "VirtualMachine.Interact.PowerOff",
            "VirtualMachine.State.CreateSnapshot",
            "VirtualMachine.State.RemoveSnapshot",
            "Resource.HotMigrate",  # migrate.py vMotion
            "Resource.ColdMigrate",
            "Datastore.AllocateSpace",  # migrate.py svMotion target
            "Host.Config.Maintenance",  # maintenance.py
        ):
            assert priv in TOOLKIT_OPS_ROLE_PRIVS

    def test_ops_cannot_create_destroy_reconfigure_or_provision(self) -> None:
        """The ops/rw boundary: day-2 ops, but NOT lifecycle or hardware changes."""
        forbidden = {
            "VirtualMachine.Inventory.Create",
            "VirtualMachine.Inventory.Delete",
            "VirtualMachine.Config.AddRemoveDevice",
            "VirtualMachine.Config.CPUCount",
            "VirtualMachine.Config.Memory",
            "VirtualMachine.Provisioning.Clone",
            "VApp.Import",
            "Datastore.FileManagement",
            "Network.Assign",
        }
        assert forbidden.isdisjoint(set(TOOLKIT_OPS_ROLE_PRIVS))

    def test_rw_includes_lifecycle_and_ovf_import(self) -> None:
        for priv in (
            "VirtualMachine.Inventory.Create",
            "VirtualMachine.Inventory.Delete",
            "VirtualMachine.Provisioning.Clone",
            "VApp.Import",
            "Resource.HotMigrate",  # inherited from ops
            "Datastore.AllocateSpace",  # inherited from ops
            "Datastore.FileManagement",  # rw-only (ISO upload)
            "Network.Assign",
            "Host.Config.Network",  # host std-vSwitch/portgroup reconfig
            "Host.Config.Maintenance",  # inherited from ops
            "Host.Config.AutoStart",  # vcenter.host autostart (VM autostart on the host)
        ):
            assert priv in TOOLKIT_RW_ROLE_PRIVS

    def test_autostart_priv_is_rw_only_and_matches_pyvmomi_privid(self) -> None:
        from pyVmomi import vim

        priv = vim.host.AutoStartManager.ReconfigureAutostart.info.privId  # type: ignore[attr-defined]
        assert priv == "Host.Config.AutoStart"
        assert priv in TOOLKIT_RW_ROLE_PRIVS
        assert priv not in TOOLKIT_OPS_ROLE_PRIVS
        assert priv not in TOOLKIT_RO_ROLE_PRIVS

    def test_rw_total_authority_exact_set(self) -> None:
        """Pin the exact rw privilege set. Host.Config.Network is in it so
        host-network ops run as least-privilege rw, not break-glass admin."""
        assert set(TOOLKIT_RW_ROLE_PRIVS) == {
            # base read (ro)
            "System.Anonymous",
            "System.View",
            "System.Read",
            # power + snapshot
            "VirtualMachine.Interact.PowerOn",
            "VirtualMachine.Interact.PowerOff",
            "VirtualMachine.Interact.Reset",
            "VirtualMachine.Interact.Suspend",
            "VirtualMachine.State.CreateSnapshot",
            "VirtualMachine.State.RevertToSnapshot",
            "VirtualMachine.State.RemoveSnapshot",
            # migrate + maintenance + datastore allocate/browse
            "Resource.HotMigrate",
            "Resource.ColdMigrate",
            "Resource.AssignVMToPool",
            "Datastore.AllocateSpace",
            "Datastore.Browse",
            "Host.Config.Maintenance",
            # lifecycle
            "VirtualMachine.Inventory.Create",
            "VirtualMachine.Inventory.CreateFromExisting",
            "VirtualMachine.Inventory.Delete",
            "VirtualMachine.Inventory.Unregister",
            "VirtualMachine.Config.AddNewDisk",
            "VirtualMachine.Config.AddExistingDisk",
            "VirtualMachine.Config.AddRemoveDevice",
            "VirtualMachine.Config.CPUCount",
            # Change resource — terraform-provider-vsphere always sets the
            # memoryAllocation block on reconfigure, even for a memory-only
            # HCL diff; distinct privilege check from Config.Memory.
            "VirtualMachine.Config.Memory",
            "VirtualMachine.Config.Resource",
            "VirtualMachine.Config.Rename",
            "VirtualMachine.Config.Settings",
            "VirtualMachine.Config.EditDevice",
            "VirtualMachine.Config.DiskExtend",
            "VirtualMachine.Config.AdvancedConfig",
            "VirtualMachine.Config.Annotation",
            "VirtualMachine.Config.RemoveDisk",
            "VirtualMachine.Provisioning.Clone",
            "VirtualMachine.Provisioning.DeployTemplate",
            "VirtualMachine.Provisioning.CloneTemplate",
            "VirtualMachine.Provisioning.DiskRandomAccess",
            # vcenter.template -> VirtualMachine.MarkAsTemplate (pyVmomi privId)
            "VirtualMachine.Provisioning.MarkAsTemplate",
            "VApp.Import",
            "Datastore.FileManagement",
            "Network.Assign",
            # host-network reconfiguration
            "Host.Config.Network",
            # host autostart (HostAutoStartManager.ReconfigureAutostart privId),
            # for onboard's autostart = true (vcenter.host autostart)
            "Host.Config.AutoStart",
            # Content Library — create local lib + import/manage OVA items for
            # content-library-based IaC consumers (rw@). Grounded set;
            # Datastore.AllocateSpace/Browse inherited.
            "ContentLibrary.CreateLocalLibrary",
            "ContentLibrary.DeleteLocalLibrary",
            "ContentLibrary.AddLibraryItem",
            "ContentLibrary.UpdateLibraryItem",
            "ContentLibrary.DeleteLibraryItem",
            "ContentLibrary.UpdateSession",
            "ContentLibrary.ReadStorage",
            "ContentLibrary.ImportStorage",
            # Cloud Native Storage — vSphere CSI detach/query (Cns.Searchable is
            # root-scoped per VMware docs; without it a CSI controller can
            # create+attach volumes but not detach/query them).
            "Cns.Searchable",
            "StorageProfile.View",
        }

    def test_registry_matches_named_constants(self) -> None:
        assert TOOLKIT_ROLES == {
            TOOLKIT_RO_ROLE_NAME: TOOLKIT_RO_ROLE_PRIVS,
            TOOLKIT_OPS_ROLE_NAME: TOOLKIT_OPS_ROLE_PRIVS,
            TOOLKIT_RW_ROLE_NAME: TOOLKIT_RW_ROLE_PRIVS,
        }


# ---------------------------------------------------------------------------
# TestEnsureToolkitRoles — idempotent reconcile
# ---------------------------------------------------------------------------


class TestEnsureToolkitRoles:
    def test_dryrun_creates_nothing(self) -> None:
        si, _content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = []  # no roles exist yet

        results = ensure_toolkit_roles(si, submit=False)

        assert len(results) == len(TOOLKIT_ROLES)
        assert all(r.dry_run and not r.applied for r in results)
        assert all(r.action == "create-role" for r in results)
        auth_mgr.AddAuthorizationRole.assert_not_called()

    def test_submit_creates_missing_roles(self) -> None:
        si, _content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = []

        results = ensure_toolkit_roles(si, submit=True)

        assert all(r.applied and not r.dry_run for r in results)
        assert auth_mgr.AddAuthorizationRole.call_count == len(TOOLKIT_ROLES)
        # The created role carries the exact least-privilege set, by name.
        created = {
            c.kwargs["name"]: set(c.kwargs["privIds"])
            for c in auth_mgr.AddAuthorizationRole.call_args_list
        }
        assert created[TOOLKIT_RO_ROLE_NAME] == set(TOOLKIT_RO_ROLE_PRIVS)
        assert created[TOOLKIT_RW_ROLE_NAME] == set(TOOLKIT_RW_ROLE_PRIVS)

    def test_noop_when_roles_already_correct(self) -> None:
        si, _content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [
            _make_role(i + 10, name, list(privs))
            for i, (name, privs) in enumerate(TOOLKIT_ROLES.items())
        ]

        results = ensure_toolkit_roles(si, submit=True)

        assert all(r.action == "no-op" and not r.applied for r in results)
        auth_mgr.AddAuthorizationRole.assert_not_called()
        auth_mgr.UpdateAuthorizationRole.assert_not_called()

    def test_updates_drifted_role(self) -> None:
        si, _content, auth_mgr = _make_si_with_auth_manager()
        # ro/ops correct; rw drifted (missing a privilege).
        drifted_rw = list(TOOLKIT_RW_ROLE_PRIVS)[:-1]
        auth_mgr.roleList = [
            _make_role(10, TOOLKIT_RO_ROLE_NAME, list(TOOLKIT_RO_ROLE_PRIVS)),
            _make_role(11, TOOLKIT_OPS_ROLE_NAME, list(TOOLKIT_OPS_ROLE_PRIVS)),
            _make_role(12, TOOLKIT_RW_ROLE_NAME, drifted_rw),
        ]

        results = ensure_toolkit_roles(si, submit=True)

        by_name = {r.role_name: r for r in results}
        assert by_name[TOOLKIT_RO_ROLE_NAME].action == "no-op"
        assert by_name[TOOLKIT_OPS_ROLE_NAME].action == "no-op"
        assert by_name[TOOLKIT_RW_ROLE_NAME].action == "update-role"
        assert by_name[TOOLKIT_RW_ROLE_NAME].applied
        auth_mgr.AddAuthorizationRole.assert_not_called()
        auth_mgr.UpdateAuthorizationRole.assert_called_once()
        # Drift is reconciled back to the full least-privilege set.
        assert set(auth_mgr.UpdateAuthorizationRole.call_args.kwargs["privIds"]) == set(
            TOOLKIT_RW_ROLE_PRIVS
        )


# ---------------------------------------------------------------------------
# TestListRoles
# ---------------------------------------------------------------------------


class TestListRoles:
    def test_returns_list_of_role_info(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        r1 = _make_role(1, "ReadOnly", ["System.Read"])
        r2 = _make_role(2, "Admin", ["System.Read", "System.View"])
        auth_mgr.roleList = [r1, r2]

        result = list_roles(si)

        assert len(result) == 2
        assert isinstance(result[0], RoleInfo)
        assert result[0].id == 1
        assert result[0].name == "ReadOnly"
        assert result[0].privilege_ids == ("System.Read",)
        assert result[1].id == 2
        assert result[1].name == "Admin"
        assert result[1].privilege_ids == ("System.Read", "System.View")

    def test_empty_role_list(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = []

        result = list_roles(si)

        assert result == []

    def test_role_with_no_privileges(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        r = _make_role(10, "Empty", [])
        auth_mgr.roleList = [r]

        result = list_roles(si)

        assert result[0].privilege_ids == ()

    def test_role_none_privilege_field(self) -> None:
        """Role with privilege=None should produce empty tuple via 'or []'."""
        si, content, auth_mgr = _make_si_with_auth_manager()
        r = _make_role(10, "NullPriv")
        r.privilege = None
        auth_mgr.roleList = [r]

        result = list_roles(si)

        assert result[0].privilege_ids == ()

    def test_role_list_none_returns_empty(self) -> None:
        """authorizationManager.roleList=None should not crash."""
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = None

        result = list_roles(si)

        assert result == []


# ---------------------------------------------------------------------------
# TestListPrivs
# ---------------------------------------------------------------------------


class TestListPrivs:
    def test_returns_list_of_priv_info(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        p1 = _make_priv("System.Read", "Read", "System")
        p2 = _make_priv("Datastore.Browse", "Browse Datastore", "Datastore")
        auth_mgr.privilegeList = [p1, p2]

        result = list_privs(si)

        assert len(result) == 2
        assert isinstance(result[0], PrivInfo)
        assert result[0].id == "System.Read"
        assert result[0].name == "Read"
        assert result[0].group_name == "System"
        assert result[1].id == "Datastore.Browse"

    def test_empty_priv_list(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.privilegeList = []

        result = list_privs(si)

        assert result == []

    def test_priv_list_none_returns_empty(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.privilegeList = None

        result = list_privs(si)

        assert result == []


# ---------------------------------------------------------------------------
# TestFindRoleByName (internal)
# ---------------------------------------------------------------------------


class TestFindRoleByName:
    def test_finds_existing_role(self) -> None:
        auth_mgr = MagicMock()
        role = _make_role(5, "MyRole")
        auth_mgr.roleList = [role]

        found = _find_role_by_name(auth_mgr, "MyRole")

        assert found is role

    def test_returns_none_for_missing_role(self) -> None:
        auth_mgr = MagicMock()
        role = _make_role(5, "OtherRole")
        auth_mgr.roleList = [role]

        found = _find_role_by_name(auth_mgr, "Missing")

        assert found is None

    def test_none_role_list_returns_none(self) -> None:
        auth_mgr = MagicMock()
        auth_mgr.roleList = None

        found = _find_role_by_name(auth_mgr, "Anything")

        assert found is None

    def test_empty_role_list_returns_none(self) -> None:
        auth_mgr = MagicMock()
        auth_mgr.roleList = []

        found = _find_role_by_name(auth_mgr, "Anything")

        assert found is None


# ---------------------------------------------------------------------------
# TestFindEntity (internal)
# ---------------------------------------------------------------------------


class TestFindEntity:
    @staticmethod
    def _patch_all_none(monkeypatch: Any) -> None:
        """Patch every resolver to miss; tests override the one under test."""
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.rbac.find_host", lambda c, n: None)
        monkeypatch.setattr("vcenter.rbac.find_cluster", lambda c, n: None)
        monkeypatch.setattr("vcenter.rbac.find_datacenter", lambda c, n: None)
        monkeypatch.setattr("vcenter.rbac.find_resource_pool", lambda c, n: None)

    def test_vm_hit_returns_vm(self, monkeypatch: Any) -> None:
        vm_mock = MagicMock()
        self._patch_all_none(monkeypatch)
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: vm_mock)

        result = _find_entity(MagicMock(), "myvm")

        assert result is vm_mock

    def test_host_hit_when_vm_missing(self, monkeypatch: Any) -> None:
        host_mock = MagicMock()
        self._patch_all_none(monkeypatch)
        monkeypatch.setattr("vcenter.rbac.find_host", lambda c, n: host_mock)

        result = _find_entity(MagicMock(), "myhost")

        assert result is host_mock

    def test_cluster_hit_when_vm_and_host_missing(self, monkeypatch: Any) -> None:
        cluster_mock = MagicMock()
        self._patch_all_none(monkeypatch)
        monkeypatch.setattr("vcenter.rbac.find_cluster", lambda c, n: cluster_mock)

        result = _find_entity(MagicMock(), "mycluster")

        assert result is cluster_mock

    def test_datacenter_hit_when_vm_host_cluster_missing(self, monkeypatch: Any) -> None:
        dc_mock = MagicMock()
        self._patch_all_none(monkeypatch)
        monkeypatch.setattr("vcenter.rbac.find_datacenter", lambda c, n: dc_mock)

        result = _find_entity(MagicMock(), "Datacenter")

        assert result is dc_mock

    def test_resource_pool_hit_when_others_missing(self, monkeypatch: Any) -> None:
        """Resource pool resolution fits between datacenter and root folder."""
        rp_mo = _make_vim_resource_pool()
        self._patch_all_none(monkeypatch)
        monkeypatch.setattr("vcenter.rbac.find_resource_pool", lambda c, n: rp_mo)

        result = _find_entity(MagicMock(), "mypool")

        assert result is rp_mo

    def test_root_folder_hit_by_name(self, monkeypatch: Any) -> None:
        """When all object resolvers miss, a name matching the root folder
        resolves to content.rootFolder (the scope for propagating grants)."""
        self._patch_all_none(monkeypatch)
        content = MagicMock()
        content.rootFolder.name = "Datacenters"

        result = _find_entity(content, "Datacenters")

        assert result is content.rootFolder

    def test_root_folder_name_mismatch_returns_none(self, monkeypatch: Any) -> None:
        self._patch_all_none(monkeypatch)
        content = MagicMock()
        content.rootFolder.name = "Datacenters"

        result = _find_entity(content, "NotTheRoot")

        assert result is None

    def test_all_none_returns_none(self, monkeypatch: Any) -> None:
        self._patch_all_none(monkeypatch)
        content = MagicMock()
        content.rootFolder.name = "Datacenters"

        result = _find_entity(content, "missing")

        assert result is None


# ---------------------------------------------------------------------------
# TestCreateRole
# ---------------------------------------------------------------------------


class TestCreateRole:
    def test_dryrun_does_not_call_api(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = []

        result = create_role(si, "MyRole", ["System.Read"])

        assert result.dry_run is True
        assert result.applied is False
        assert result.action == "create-role"
        assert result.role_name == "MyRole"
        auth_mgr.AddAuthorizationRole.assert_not_called()

    def test_submit_calls_add_authorization_role(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = []

        result = create_role(si, "MyRole", ["System.Read", "Datastore.Browse"], submit=True)

        assert result.dry_run is False
        assert result.applied is True
        auth_mgr.AddAuthorizationRole.assert_called_once_with(
            name="MyRole", privIds=["System.Read", "Datastore.Browse"]
        )

    def test_duplicate_role_raises_value_error(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        existing = _make_role(1, "MyRole")
        auth_mgr.roleList = [existing]

        with pytest.raises(ValueError, match="already exists"):
            create_role(si, "MyRole", ["System.Read"])

    def test_api_fault_raises_value_error(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = []
        auth_mgr.AddAuthorizationRole.side_effect = RuntimeError("API boom")

        with pytest.raises(ValueError, match="AddAuthorizationRole.*failed"):
            create_role(si, "MyRole", ["System.Read"], submit=True)

    def test_result_is_frozen(self) -> None:
        result = RoleResult(dry_run=True, action="create-role", role_name="x", applied=False)
        with pytest.raises((TypeError, AttributeError)):
            result.applied = True  # type: ignore[misc]


# ---------------------------------------------------------------------------
# TestCreateResourcePool
#
# vim.ResourcePool is a ManagedObject (not a DataObject): its .name/.resourcePool
# properties have no setter on a bare, unbound instance (verified live —
# vim.ResourcePool("x").name = "x" raises AttributeError: property 'name' of
# 'vim.ResourcePool' object has no setter). Per this repo's existing precedent at
# tests/test_migrate.py::_make_pool(), use MagicMock(spec=vim.ResourcePool) for the
# parent/child pool fixtures here. The "never mock DataObject types" convention is
# scoped to DataObjects and does not apply to ManagedObjects. The ResourceConfigSpec/
# ResourceAllocationInfo/SharesInfo DataObjects that create_resource_pool constructs
# are real, unmocked instances.
# ---------------------------------------------------------------------------


def _make_pool(name: str = "test-pool") -> MagicMock:
    """Return a fake ResourcePool MO (mirrors tests/test_migrate.py::_make_pool)."""
    rp = MagicMock(spec=vim.ResourcePool)
    rp.name = name
    return rp


class TestCreateResourcePool:
    def test_succeeds_for_new_name(self) -> None:
        parent = MagicMock(spec=vim.ResourcePool)
        parent.resourcePool = []

        result = create_resource_pool(parent, "test-pool")

        assert result is True
        parent.CreateResourcePool.assert_called_once()
        call_args = parent.CreateResourcePool.call_args
        assert call_args.args[0] == "test-pool"
        spec = call_args.args[1]
        assert isinstance(spec, vim.ResourceConfigSpec)
        assert isinstance(spec.cpuAllocation, vim.ResourceAllocationInfo)
        assert isinstance(spec.memoryAllocation, vim.ResourceAllocationInfo)
        assert spec.cpuAllocation is not spec.memoryAllocation
        assert spec.cpuAllocation.limit == -1
        assert spec.cpuAllocation.reservation == 0
        assert spec.cpuAllocation.expandableReservation is True
        assert spec.cpuAllocation.shares.level == "normal"
        assert spec.memoryAllocation.limit == -1
        assert spec.memoryAllocation.reservation == 0
        assert spec.memoryAllocation.expandableReservation is True
        assert spec.memoryAllocation.shares.level == "normal"

    def test_succeeds_alongside_non_matching_sibling(self) -> None:
        parent = MagicMock(spec=vim.ResourcePool)
        sibling = _make_pool("other-pool")
        parent.resourcePool = [sibling]

        result = create_resource_pool(parent, "test-pool")

        assert result is True
        parent.CreateResourcePool.assert_called_once()

    def test_raises_for_duplicate_name(self) -> None:
        parent = MagicMock(spec=vim.ResourcePool)
        existing_child = _make_pool("test-pool")
        parent.resourcePool = [existing_child]

        with pytest.raises(ValueError, match="already exists"):
            create_resource_pool(parent, "test-pool")

        parent.CreateResourcePool.assert_not_called()

    def test_api_fault_raises_value_error(self) -> None:
        parent = MagicMock(spec=vim.ResourcePool)
        parent.resourcePool = []
        parent.CreateResourcePool.side_effect = RuntimeError("API boom")

        with pytest.raises(ValueError, match="CreateResourcePool.*failed"):
            create_resource_pool(parent, "test-pool")


# ---------------------------------------------------------------------------
# TestUpdateRole
# ---------------------------------------------------------------------------


class TestUpdateRole:
    def test_dryrun_does_not_call_api(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(3, "ExistingRole")]

        result = update_role(si, "ExistingRole", ["System.View"])

        assert result.dry_run is True
        assert result.applied is False
        auth_mgr.UpdateAuthorizationRole.assert_not_called()

    def test_submit_calls_update_with_correct_role_id(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        role = _make_role(7, "ExistingRole")
        auth_mgr.roleList = [role]

        result = update_role(si, "ExistingRole", ["System.Read"], submit=True)

        assert result.applied is True
        auth_mgr.UpdateAuthorizationRole.assert_called_once_with(
            roleId=7,
            newName="ExistingRole",
            privIds=["System.Read"],
        )

    def test_not_found_raises_value_error(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = []

        with pytest.raises(ValueError, match="not found"):
            update_role(si, "Missing", ["System.Read"])

    def test_api_fault_raises_value_error(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(3, "ExistingRole")]
        auth_mgr.UpdateAuthorizationRole.side_effect = RuntimeError("fault")

        with pytest.raises(ValueError, match="UpdateAuthorizationRole.*failed"):
            update_role(si, "ExistingRole", ["System.Read"], submit=True)


# ---------------------------------------------------------------------------
# TestDeleteRole
# ---------------------------------------------------------------------------


class TestDeleteRole:
    def test_dryrun_does_not_call_api(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(4, "OldRole")]

        result = delete_role(si, "OldRole")

        assert result.dry_run is True
        assert result.applied is False
        auth_mgr.RemoveAuthorizationRole.assert_not_called()

    def test_submit_calls_remove_with_role_id(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        role = _make_role(4, "OldRole")
        auth_mgr.roleList = [role]

        result = delete_role(si, "OldRole", submit=True)

        assert result.applied is True
        auth_mgr.RemoveAuthorizationRole.assert_called_once_with(roleId=4, failIfUsed=True)

    def test_allow_used_flag_passes_fail_if_used_false(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(4, "OldRole")]

        delete_role(si, "OldRole", fail_if_used=False, submit=True)

        auth_mgr.RemoveAuthorizationRole.assert_called_once_with(roleId=4, failIfUsed=False)

    def test_not_found_raises_value_error(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = []

        with pytest.raises(ValueError, match="not found"):
            delete_role(si, "Missing")

    def test_api_fault_raises_value_error(self) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(4, "OldRole")]
        auth_mgr.RemoveAuthorizationRole.side_effect = RuntimeError("in-use")

        with pytest.raises(ValueError, match="RemoveAuthorizationRole.*failed"):
            delete_role(si, "OldRole", submit=True)


# ---------------------------------------------------------------------------
# TestGrantPermission
# ---------------------------------------------------------------------------


class TestGrantPermission:
    def test_dryrun_does_not_call_api(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(1, "ReadOnly")]
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)

        result = grant_permission(si, "myvm", "user@vsphere.local", "ReadOnly")

        assert result.dry_run is True
        assert result.applied is False
        auth_mgr.SetEntityPermissions.assert_not_called()

    def test_submit_calls_set_entity_permissions(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        role = _make_role(1, "ReadOnly")
        auth_mgr.roleList = [role]
        vim_vm = _make_vim_vm()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: vim_vm)

        result = grant_permission(si, "myvm", "user@vsphere.local", "ReadOnly", submit=True)

        assert result.applied is True
        assert result.user == "user@vsphere.local"
        auth_mgr.SetEntityPermissions.assert_called_once()
        call_kwargs = auth_mgr.SetEntityPermissions.call_args.kwargs
        perm_obj = call_kwargs["permission"][0]
        assert perm_obj.principal == "user@vsphere.local"
        assert perm_obj.roleId == 1

    def test_role_not_found_raises_value_error(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = []
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: MagicMock())

        with pytest.raises(ValueError, match="not found"):
            grant_permission(si, "myvm", "user@vsphere.local", "MissingRole")

    def test_entity_not_found_raises_value_error(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(1, "ReadOnly")]
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.rbac.find_host", lambda c, n: None)
        monkeypatch.setattr("vcenter.rbac.find_cluster", lambda c, n: None)

        with pytest.raises(ValueError, match="not found in vCenter inventory"):
            grant_permission(si, "missing-entity", "user@vsphere.local", "ReadOnly")

    def test_api_fault_raises_value_error(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(1, "ReadOnly")]
        vim_vm = _make_vim_vm()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: vim_vm)
        auth_mgr.SetEntityPermissions.side_effect = RuntimeError("perm denied")

        with pytest.raises(ValueError, match="SetEntityPermissions.*failed"):
            grant_permission(si, "myvm", "user@vsphere.local", "ReadOnly", submit=True)

    def test_propagate_and_is_group_flags(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(5, "vcenter-backup-ro")]
        vim_vm = _make_vim_vm()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: vim_vm)
        monkeypatch.setattr("vcenter.rbac.find_host", lambda c, n: None)
        monkeypatch.setattr("vcenter.rbac.find_cluster", lambda c, n: None)

        grant_permission(
            si,
            "myvm",
            "svc@vsphere.local",
            "vcenter-backup-ro",
            propagate=False,
            is_group=True,
            submit=True,
        )

        auth_mgr.SetEntityPermissions.assert_called_once()
        call_kwargs = auth_mgr.SetEntityPermissions.call_args.kwargs
        perm_obj = call_kwargs["permission"][0]
        assert perm_obj.propagate is False
        assert perm_obj.group is True

    def test_entity_found_via_host_fallthrough(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(1, "ReadOnly")]
        vim_host = _make_vim_host()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.rbac.find_host", lambda c, n: vim_host)

        result = grant_permission(si, "192.0.2.14", "user@vsphere.local", "ReadOnly", submit=True)

        assert result.applied is True

    def test_entity_found_via_cluster_fallthrough(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(1, "ReadOnly")]
        vim_cluster = _make_vim_cluster()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.rbac.find_host", lambda c, n: None)
        monkeypatch.setattr("vcenter.rbac.find_cluster", lambda c, n: vim_cluster)

        result = grant_permission(si, "lab-cluster", "user@vsphere.local", "ReadOnly", submit=True)

        assert result.applied is True


# ---------------------------------------------------------------------------
# TestRevokePermission
# ---------------------------------------------------------------------------


class TestRevokePermission:
    def test_dryrun_does_not_call_api(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)

        result = revoke_permission(si, "myvm", "user@vsphere.local")

        assert result.dry_run is True
        assert result.applied is False
        auth_mgr.RemoveEntityPermission.assert_not_called()

    def test_submit_calls_remove_entity_permission(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)

        result = revoke_permission(si, "myvm", "user@vsphere.local", submit=True)

        assert result.applied is True
        auth_mgr.RemoveEntityPermission.assert_called_once_with(
            entity=entity_mock, user="user@vsphere.local", isGroup=False
        )

    def test_is_group_flag_forwarded(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)

        revoke_permission(si, "myvm", "grp@vsphere.local", is_group=True, submit=True)

        auth_mgr.RemoveEntityPermission.assert_called_once_with(
            entity=entity_mock, user="grp@vsphere.local", isGroup=True
        )

    def test_entity_not_found_raises_value_error(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.rbac.find_host", lambda c, n: None)
        monkeypatch.setattr("vcenter.rbac.find_cluster", lambda c, n: None)

        with pytest.raises(ValueError, match="not found in vCenter inventory"):
            revoke_permission(si, "missing", "user@vsphere.local")

    def test_api_fault_raises_value_error(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)
        auth_mgr.RemoveEntityPermission.side_effect = RuntimeError("fault")

        with pytest.raises(ValueError, match="RemoveEntityPermission.*failed"):
            revoke_permission(si, "myvm", "user@vsphere.local", submit=True)

    def test_result_fields(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)

        result = revoke_permission(si, "myvm", "user@vsphere.local", submit=True)

        assert isinstance(result, PermissionResult)
        assert result.entity_name == "myvm"
        assert result.user == "user@vsphere.local"
        assert result.action == "revoke"

    def test_permission_result_is_frozen(self) -> None:
        result = PermissionResult(
            dry_run=True, action="revoke", entity_name="e", user="u", applied=False
        )
        with pytest.raises((TypeError, AttributeError)):
            result.applied = True  # type: ignore[misc]


# ---------------------------------------------------------------------------
# TestShowPermissions
# ---------------------------------------------------------------------------


class TestShowPermissions:
    def test_returns_list_of_dicts(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)
        perm = _make_perm("user@vsphere.local", 5, is_group=False, propagate=True)
        auth_mgr.RetrieveEntityPermissions.return_value = [perm]

        result = show_permissions(si, "myvm")

        assert len(result) == 1
        assert result[0]["principal"] == "user@vsphere.local"
        assert result[0]["role_id"] == 5
        assert result[0]["is_group"] is False
        assert result[0]["propagate"] is True

    def test_empty_perms_returns_empty_list(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)
        auth_mgr.RetrieveEntityPermissions.return_value = []

        result = show_permissions(si, "myvm")

        assert result == []

    def test_none_perms_returns_empty_list(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)
        auth_mgr.RetrieveEntityPermissions.return_value = None

        result = show_permissions(si, "myvm")

        assert result == []

    def test_entity_not_found_raises_value_error(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.rbac.find_host", lambda c, n: None)
        monkeypatch.setattr("vcenter.rbac.find_cluster", lambda c, n: None)

        with pytest.raises(ValueError, match="not found in vCenter inventory"):
            show_permissions(si, "missing-entity")

    def test_inherited_flag_forwarded(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)
        auth_mgr.RetrieveEntityPermissions.return_value = []

        show_permissions(si, "myvm", inherited=True)

        auth_mgr.RetrieveEntityPermissions.assert_called_once_with(
            entity=entity_mock, inherited=True
        )

    def test_multiple_perms(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)
        p1 = _make_perm("user1@vsphere.local", 1)
        p2 = _make_perm("grp@vsphere.local", 2, is_group=True)
        auth_mgr.RetrieveEntityPermissions.return_value = [p1, p2]

        result = show_permissions(si, "myvm")

        assert len(result) == 2
        assert result[1]["is_group"] is True


# ---------------------------------------------------------------------------
# TestRbacCLI
# ---------------------------------------------------------------------------


def _fake_session(monkeypatch: Any, si: MagicMock) -> None:
    """Wire vcenter_session to yield the provided si mock."""

    @contextmanager
    def fake_ctx(**kwargs: Any):
        yield si

    monkeypatch.setattr("vcenter.rbac.vcenter_session", fake_ctx)


class TestRbacCLI:
    # --- list-roles ---

    def test_list_roles_exit_code_zero(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(1, "ReadOnly", ["System.Read"])]
        _fake_session(monkeypatch, si)

        rc = _main(["list-roles"])

        assert rc == 0

    def test_list_roles_prints_role_info(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(1, "ReadOnly", ["System.Read", "System.View"])]
        _fake_session(monkeypatch, si)

        _main(["list-roles"])

        out = capsys.readouterr().out
        assert "ReadOnly" in out
        assert "2 privs" in out

    def test_list_roles_empty(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = []
        _fake_session(monkeypatch, si)

        rc = _main(["list-roles"])

        assert rc == 0
        assert capsys.readouterr().out == ""

    # --- list-privs ---

    def test_list_privs_exit_code_zero(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.privilegeList = [_make_priv("System.Read", "Read", "System")]
        _fake_session(monkeypatch, si)

        rc = _main(["list-privs"])

        assert rc == 0

    def test_list_privs_prints_priv_info(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.privilegeList = [_make_priv("Datastore.Browse", "Browse", "Datastore")]
        _fake_session(monkeypatch, si)

        _main(["list-privs"])

        out = capsys.readouterr().out
        assert "Datastore.Browse" in out
        assert "Datastore" in out

    def test_list_privs_empty(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.privilegeList = []
        _fake_session(monkeypatch, si)

        rc = _main(["list-privs"])

        assert rc == 0

    # --- create-role ---

    def test_create_role_dryrun(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = []
        _fake_session(monkeypatch, si)

        rc = _main(
            [
                "create-role",
                "--role-name",
                "TestRole",
                "--privs",
                "System.Read,Datastore.Browse",
            ]
        )

        assert rc == 0
        out = capsys.readouterr().out
        assert "DRY RUN" in out
        assert "TestRole" in out

    def test_create_role_submit(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = []
        _fake_session(monkeypatch, si)

        rc = _main(
            [
                "create-role",
                "--role-name",
                "TestRole",
                "--privs",
                "System.Read",
                "--submit",
                "--role",
                "admin",
            ]
        )

        assert rc == 0
        auth_mgr.AddAuthorizationRole.assert_called_once_with(
            name="TestRole", privIds=["System.Read"]
        )
        out = capsys.readouterr().out
        assert "DONE" in out

    def test_create_role_json_output(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = []
        _fake_session(monkeypatch, si)

        rc = _main(["create-role", "--role-name", "TestRole", "--privs", "System.Read", "--json"])

        assert rc == 0
        out = capsys.readouterr().out
        # find the JSON line
        json_line = next(line for line in out.splitlines() if line.startswith("{"))
        data = json.loads(json_line)
        assert data["role_name"] == "TestRole"
        assert data["dry_run"] is True

    def test_main_ro_json_stdout_is_json_only(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = []
        _fake_session(monkeypatch, si)
        argv = ["create-role", "--role-name", "test-role", "--privs", "System.Read"]

        assert _main([*argv, "--ro", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["applied"] is False

    def test_main_create_role_dryrun_json(self, monkeypatch: Any, capsys: Any) -> None:
        """--json without --submit must produce a single parseable JSON line."""
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = []
        _fake_session(monkeypatch, si)

        rc = _main(["create-role", "--role-name", "test-role", "--privs", "System.Read", "--json"])

        assert rc == 0
        out = capsys.readouterr().out
        data = json.loads(out)  # must not raise — no DRY RUN prefix in output
        assert data["dry_run"] is True
        assert data["applied"] is False

    # --- update-role ---

    def test_update_role_dryrun(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(3, "ExistingRole")]
        _fake_session(monkeypatch, si)

        rc = _main(["update-role", "--role-name", "ExistingRole", "--privs", "System.View"])

        assert rc == 0
        out = capsys.readouterr().out
        assert "DRY RUN" in out

    def test_update_role_submit(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(3, "ExistingRole")]
        _fake_session(monkeypatch, si)

        rc = _main(
            [
                "update-role",
                "--role-name",
                "ExistingRole",
                "--privs",
                "System.View",
                "--submit",
                "--role",
                "admin",
            ]
        )

        assert rc == 0
        auth_mgr.UpdateAuthorizationRole.assert_called_once()
        out = capsys.readouterr().out
        assert "DONE" in out

    # --- delete-role ---

    def test_delete_role_dryrun(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(4, "OldRole")]
        _fake_session(monkeypatch, si)

        rc = _main(["delete-role", "--role-name", "OldRole"])

        assert rc == 0
        out = capsys.readouterr().out
        assert "DRY RUN" in out

    def test_delete_role_submit(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(4, "OldRole")]
        _fake_session(monkeypatch, si)

        rc = _main(["delete-role", "--role-name", "OldRole", "--submit", "--role", "admin"])

        assert rc == 0
        auth_mgr.RemoveAuthorizationRole.assert_called_once_with(roleId=4, failIfUsed=True)

    def test_delete_role_allow_used(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(4, "OldRole")]
        _fake_session(monkeypatch, si)

        rc = _main(
            [
                "delete-role",
                "--role-name",
                "OldRole",
                "--allow-used",
                "--submit",
                "--role",
                "admin",
            ]
        )

        assert rc == 0
        auth_mgr.RemoveAuthorizationRole.assert_called_once_with(roleId=4, failIfUsed=False)

    # --- grant ---

    def test_grant_dryrun(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(1, "ReadOnly")]
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)
        _fake_session(monkeypatch, si)

        rc = _main(
            [
                "grant",
                "--entity",
                "myvm",
                "--user",
                "user@vsphere.local",
                "--role-name",
                "ReadOnly",
            ]
        )

        assert rc == 0
        out = capsys.readouterr().out
        assert "DRY RUN" in out

    def test_grant_submit(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(1, "ReadOnly")]
        vim_vm = _make_vim_vm()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: vim_vm)
        _fake_session(monkeypatch, si)

        rc = _main(
            [
                "grant",
                "--entity",
                "myvm",
                "--user",
                "user@vsphere.local",
                "--role-name",
                "ReadOnly",
                "--submit",
                "--role",
                "admin",
            ]
        )

        assert rc == 0
        auth_mgr.SetEntityPermissions.assert_called_once()
        out = capsys.readouterr().out
        assert "DONE" in out

    def test_grant_json_output(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(1, "ReadOnly")]
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)
        _fake_session(monkeypatch, si)

        # dry-run (no --submit) so perm.entity is never assigned; MagicMock entity is safe
        rc = _main(
            [
                "grant",
                "--entity",
                "myvm",
                "--user",
                "user@vsphere.local",
                "--role-name",
                "ReadOnly",
                "--json",
            ]
        )

        assert rc == 0
        out = capsys.readouterr().out
        # find JSON line (starts with '{')
        json_line = next(line for line in out.splitlines() if line.startswith("{"))
        data = json.loads(json_line)
        assert data["action"] == "grant"
        assert data["user"] == "user@vsphere.local"

    def test_grant_no_propagate_flag(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        auth_mgr.roleList = [_make_role(1, "ReadOnly")]
        vim_vm = _make_vim_vm()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: vim_vm)
        _fake_session(monkeypatch, si)

        rc = _main(
            [
                "grant",
                "--entity",
                "myvm",
                "--user",
                "user@vsphere.local",
                "--role-name",
                "ReadOnly",
                "--no-propagate",
                "--submit",
                "--role",
                "admin",
            ]
        )

        assert rc == 0

    # --- revoke ---

    def test_revoke_dryrun(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)
        _fake_session(monkeypatch, si)

        rc = _main(["revoke", "--entity", "myvm", "--user", "user@vsphere.local"])

        assert rc == 0
        out = capsys.readouterr().out
        assert "DRY RUN" in out

    def test_revoke_submit(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)
        _fake_session(monkeypatch, si)

        rc = _main(
            [
                "revoke",
                "--entity",
                "myvm",
                "--user",
                "user@vsphere.local",
                "--submit",
                "--role",
                "admin",
            ]
        )

        assert rc == 0
        auth_mgr.RemoveEntityPermission.assert_called_once()
        out = capsys.readouterr().out
        assert "DONE" in out

    def test_revoke_json_output(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)
        _fake_session(monkeypatch, si)

        rc = _main(["revoke", "--entity", "myvm", "--user", "user@vsphere.local", "--json"])

        assert rc == 0
        out = capsys.readouterr().out
        json_line = next(line for line in out.splitlines() if line.startswith("{"))
        data = json.loads(json_line)
        assert data["action"] == "revoke"

    def test_revoke_is_group_flag(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)
        _fake_session(monkeypatch, si)

        rc = _main(
            [
                "revoke",
                "--entity",
                "myvm",
                "--user",
                "grp@vsphere.local",
                "--is-group",
                "--submit",
                "--role",
                "admin",
            ]
        )

        assert rc == 0
        auth_mgr.RemoveEntityPermission.assert_called_once_with(
            entity=entity_mock, user="grp@vsphere.local", isGroup=True
        )

    # --- show-perms ---

    def test_show_perms_human_output(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)
        perm = _make_perm("user@vsphere.local", 5, propagate=True)
        auth_mgr.RetrieveEntityPermissions.return_value = [perm]
        _fake_session(monkeypatch, si)

        rc = _main(["show-perms", "--entity", "myvm"])

        assert rc == 0
        out = capsys.readouterr().out
        assert "user@vsphere.local" in out
        assert "role=5" in out

    def test_show_perms_json_output(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)
        perm = _make_perm("user@vsphere.local", 7)
        auth_mgr.RetrieveEntityPermissions.return_value = [perm]
        _fake_session(monkeypatch, si)

        rc = _main(["show-perms", "--entity", "myvm", "--json"])

        assert rc == 0
        out = capsys.readouterr().out
        data = json.loads(out.strip())
        assert isinstance(data, list)
        assert data[0]["role_id"] == 7

    def test_show_perms_inherited_flag(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)
        auth_mgr.RetrieveEntityPermissions.return_value = []
        _fake_session(monkeypatch, si)

        rc = _main(["show-perms", "--entity", "myvm", "--inherited"])

        assert rc == 0
        auth_mgr.RetrieveEntityPermissions.assert_called_once_with(
            entity=entity_mock, inherited=True
        )

    def test_show_perms_empty_list(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = _make_si_with_auth_manager()
        entity_mock = MagicMock()
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: entity_mock)
        auth_mgr.RetrieveEntityPermissions.return_value = []
        _fake_session(monkeypatch, si)

        rc = _main(["show-perms", "--entity", "myvm"])

        assert rc == 0
        assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# TestBindingHelpers / TestEnsureToolkitBindings
# ---------------------------------------------------------------------------

from types import SimpleNamespace  # noqa: E402
from typing import cast  # noqa: E402

from vcenter.config import Settings  # noqa: E402


def _fake_settings(**kw: Any) -> Settings:
    """A Settings-shaped stub carrying only the toolkit UPN fields (hermetic)."""
    base: dict[str, Any] = {"user_ro": None, "user_ops": None, "user_rw": None}
    base.update(kw)
    return cast(Settings, SimpleNamespace(**base))


def _bindings_content(
    auth_mgr: MagicMock, perms: list, *, root_name: str = "Datacenters", roles: list | None = None
) -> None:
    """Wire roleList + RetrieveEntityPermissions for binding tests."""
    auth_mgr.roleList = (
        roles
        if roles is not None
        else [
            _make_role(10, TOOLKIT_RO_ROLE_NAME),
            _make_role(11, TOOLKIT_OPS_ROLE_NAME),
            _make_role(12, TOOLKIT_RW_ROLE_NAME),
            _make_role(57, "LegacyOperators"),
            _make_role(-2, "ReadOnly"),
        ]
    )
    auth_mgr.RetrieveEntityPermissions.return_value = perms


class TestBindingHelpers:
    def test_downlevel_principal_maps_upn(self) -> None:
        assert _downlevel_principal("rw@vsphere.local") == "VSPHERE.LOCAL\\rw"

    def test_downlevel_principal_passthrough_without_at(self) -> None:
        assert _downlevel_principal("VSPHERE.LOCAL\\rw") == "VSPHERE.LOCAL\\rw"

    def test_principal_allowed_true_for_listed(self) -> None:
        assert _principal_allowed("VSPHERE.LOCAL\\rw", {"VSPHERE.LOCAL\\rw"}) is True

    def test_principal_allowed_false_for_unlisted(self) -> None:
        assert _principal_allowed("VSPHERE.LOCAL\\evil", {"VSPHERE.LOCAL\\rw"}) is False

    def test_principal_allowed_false_for_forbidden_substr(self) -> None:
        # Even if "allowed" (e.g. a misconfigured VCENTER_USER_RW), forbidden wins.
        p = "VSPHERE.LOCAL\\administrator"
        assert _principal_allowed(p, {p}) is False


class TestEnsureToolkitBindings:
    def _si(self):
        si, content, auth_mgr = _make_si_with_auth_manager()
        content.rootFolder = MagicMock()
        content.rootFolder.name = "Datacenters"
        return si, content, auth_mgr

    def test_dryrun_plan_grant_and_skip(self) -> None:
        si, content, auth_mgr = self._si()
        # rw holds another role; ro has no permission
        _bindings_content(auth_mgr, [_make_perm("VSPHERE.LOCAL\\rw", 57)])
        settings = _fake_settings(
            user_ro="ro@vsphere.local", user_ops=None, user_rw="rw@vsphere.local"
        )

        results = ensure_toolkit_bindings(si, settings, submit=False)

        by_p = {r.principal: r for r in results}
        assert by_p["<ops UPN unset>"].action == "skip"
        assert by_p["VSPHERE.LOCAL\\ro"].action == "grant" and by_p["VSPHERE.LOCAL\\ro"].dry_run
        assert by_p["VSPHERE.LOCAL\\rw"].action == "grant" and not by_p["VSPHERE.LOCAL\\rw"].applied
        auth_mgr.SetEntityPermissions.assert_not_called()

    def test_noop_when_already_bound(self) -> None:
        si, content, auth_mgr = self._si()
        _bindings_content(
            auth_mgr,
            [
                _make_perm("VSPHERE.LOCAL\\ro", 10),  # already toolkit-ro
                _make_perm("VSPHERE.LOCAL\\rw", 12),  # already toolkit-rw
            ],
        )
        settings = _fake_settings(
            user_ro="ro@vsphere.local", user_ops=None, user_rw="rw@vsphere.local"
        )

        results = ensure_toolkit_bindings(si, settings, submit=False)

        actions = {r.principal: r.action for r in results}
        assert actions["VSPHERE.LOCAL\\ro"] == "no-op"
        assert actions["VSPHERE.LOCAL\\rw"] == "no-op"

    def test_refuse_forbidden_principal(self) -> None:
        si, content, auth_mgr = self._si()
        _bindings_content(auth_mgr, [])
        settings = _fake_settings(
            user_ro=None, user_ops=None, user_rw="administrator@vsphere.local"
        )

        results = ensure_toolkit_bindings(si, settings, submit=True)

        rw = next(r for r in results if "administrator" in r.principal.lower())
        assert rw.action == "refuse" and rw.applied is False
        auth_mgr.SetEntityPermissions.assert_not_called()

    @pytest.mark.parametrize(
        "upn",
        [
            "evil@vsphere.local",  # not a toolkit account, no forbidden substring
            "rw@other.example",  # right name, wrong SSO domain
            "ro@vsphere.local",  # a toolkit account, but another tier's
        ],
    )
    def test_allowlist_independent_of_configured_upn(self, upn: str) -> None:
        """The allowlist is not derived from the Settings value it checks."""
        si, content, auth_mgr = self._si()
        _bindings_content(auth_mgr, [])
        settings = _fake_settings(user_rw=upn)

        results = ensure_toolkit_bindings(si, settings, submit=True)

        rw = next(r for r in results if r.role_name == TOOLKIT_RW_ROLE_NAME)
        assert rw.action == "refuse" and rw.applied is False
        auth_mgr.SetEntityPermissions.assert_not_called()

    def test_allowlist_independent_accepts_the_three_toolkit_accounts(self) -> None:
        si, content, auth_mgr = self._si()
        _bindings_content(auth_mgr, [])
        settings = _fake_settings(
            user_ro="RO@VSPHERE.LOCAL", user_ops="ops@vsphere.local", user_rw="rw@vsphere.local"
        )

        results = ensure_toolkit_bindings(si, settings, submit=False)

        assert [r.action for r in results] == ["grant", "grant", "grant"]

    def test_missing_role_raises(self) -> None:
        si, content, auth_mgr = self._si()
        # roleList lacks toolkit-rw
        _bindings_content(auth_mgr, [], roles=[_make_role(57, "LegacyOperators")])
        settings = _fake_settings(user_ro=None, user_ops=None, user_rw="rw@vsphere.local")

        with pytest.raises(ValueError, match="ensure-toolkit-roles first"):
            ensure_toolkit_bindings(si, settings, submit=False)

    def test_submit_calls_grant_permission(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = self._si()
        _bindings_content(auth_mgr, [_make_perm("VSPHERE.LOCAL\\rw", 57)])
        settings = _fake_settings(user_ro=None, user_ops=None, user_rw="rw@vsphere.local")
        calls = []
        monkeypatch.setattr(
            "vcenter.rbac.grant_permission",
            lambda *a, **k: (
                calls.append((a, k))
                or PermissionResult(
                    dry_run=False,
                    action="grant",
                    entity_name="Datacenters",
                    user="VSPHERE.LOCAL\\rw",
                    applied=True,
                )
            ),
        )

        results = ensure_toolkit_bindings(si, settings, submit=True)

        assert len(calls) == 1
        args, kwargs = calls[0]
        assert args[1:4] == ("Datacenters", "VSPHERE.LOCAL\\rw", TOOLKIT_RW_ROLE_NAME)
        assert kwargs["propagate"] is True and kwargs["submit"] is True
        assert any(r.action == "grant" and r.applied for r in results)

    def test_entity_not_found_raises(self, monkeypatch: Any) -> None:
        si, content, auth_mgr = self._si()
        _bindings_content(auth_mgr, [])
        monkeypatch.setattr("vcenter.rbac.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.rbac.find_host", lambda c, n: None)
        monkeypatch.setattr("vcenter.rbac.find_cluster", lambda c, n: None)
        monkeypatch.setattr("vcenter.rbac.find_datacenter", lambda c, n: None)
        settings = _fake_settings(user_ro="ro@vsphere.local", user_ops=None, user_rw=None)

        with pytest.raises(ValueError, match="not found in vCenter inventory"):
            ensure_toolkit_bindings(si, settings, entity_name="Nope", submit=False)

    def test_cli_dryrun(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, auth_mgr = self._si()
        _bindings_content(auth_mgr, [])  # nothing bound yet
        monkeypatch.setattr(
            "vcenter.rbac.load_settings",
            lambda: _fake_settings(user_ro="ro@vsphere.local", user_rw="rw@vsphere.local"),
        )
        _fake_session(monkeypatch, si)

        rc = _main(["ensure-toolkit-bindings"])

        assert rc == 0
        out = capsys.readouterr().out
        assert "DRY RUN" in out
        assert TOOLKIT_RW_ROLE_NAME in out
        assert isinstance(BindingResult(True, "p", "r", "e", "no-op", False), BindingResult)

    @pytest.mark.parametrize("extra", [[], ["--json"], ["--submit", "--role", "admin"]])
    def test_cli_refused_binding_exits_1(self, extra: list[str], monkeypatch: Any) -> None:
        si, content, auth_mgr = self._si()
        _bindings_content(auth_mgr, [])
        monkeypatch.setattr(
            "vcenter.rbac.load_settings",
            lambda: _fake_settings(user_ro=None, user_rw="administrator@vsphere.local"),
        )
        _fake_session(monkeypatch, si)

        assert _main(["ensure-toolkit-bindings", *extra]) == 1


# ---------------------------------------------------------------------------
# Writes default to the role that holds Authorization.* (admin), not rw
# ---------------------------------------------------------------------------

_WRITE_ARGV: tuple[list[str], ...] = (
    ["create-role", "--role-name", "r", "--privs", "System.Read"],
    ["update-role", "--role-name", "r", "--privs", "System.Read"],
    ["delete-role", "--role-name", "r"],
    ["ensure-toolkit-roles"],
    ["ensure-toolkit-bindings"],
    ["grant", "--entity", "vm", "--user", "u@vsphere.local", "--role-name", "r"],
    ["revoke", "--entity", "vm", "--user", "u@vsphere.local"],
)


@pytest.mark.parametrize("argv", _WRITE_ARGV, ids=lambda argv: argv[0])
def test_write_defaults_to_admin(argv: list[str], monkeypatch: Any) -> None:
    seen: list[str] = []

    def stop(**kwargs: Any) -> Any:
        seen.append(kwargs["role"])
        raise RuntimeError("stop before connecting")

    monkeypatch.setattr("vcenter.rbac.vcenter_session", stop)
    with pytest.raises(RuntimeError, match="stop before connecting"):
        _main(argv)
    assert seen == ["admin"]


@pytest.mark.parametrize("argv", _WRITE_ARGV, ids=lambda argv: argv[0])
def test_write_submit_refuses_rw_before_connecting(
    argv: list[str], monkeypatch: Any, capsys: Any
) -> None:
    session = MagicMock()
    monkeypatch.setattr("vcenter.rbac.vcenter_session", session)
    assert _main([*argv, "--role", "rw", "--submit"]) == 2
    session.assert_not_called()
    assert "ROLE DENIED" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# audit-tiers: read-only drift report for the three tiers
# ---------------------------------------------------------------------------

_ROOT = vim.Folder("group-d1")


def _permission(
    principal: str,
    role_id: int,
    *,
    entity: Any = _ROOT,
    propagate: bool = True,
    group: bool = False,
) -> Any:
    return vim.AuthorizationManager.Permission(
        entity=entity,  # pyright: ignore[reportCallIssue]
        principal=principal,  # pyright: ignore[reportCallIssue]
        roleId=role_id,  # pyright: ignore[reportCallIssue]
        propagate=propagate,  # pyright: ignore[reportCallIssue]
        group=group,  # pyright: ignore[reportCallIssue]
    )


def _live_tiers() -> tuple[MagicMock, MagicMock]:
    """(si, auth_mgr) for a vCenter whose tiers match the toolkit's definitions."""
    si, content, auth_mgr = _make_si_with_auth_manager()
    content.rootFolder = _ROOT
    auth_mgr.roleList = [
        _make_role(10, "toolkit-ro", list(TOOLKIT_RO_ROLE_PRIVS)),
        _make_role(11, "toolkit-ops", list(TOOLKIT_OPS_ROLE_PRIVS)),
        _make_role(12, "toolkit-rw", list(TOOLKIT_RW_ROLE_PRIVS)),
    ]
    auth_mgr.RetrieveAllPermissions.return_value = [
        _permission("VSPHERE.LOCAL\\Administrator", -1),
        _permission("VSPHERE.LOCAL\\ro", 10),
        _permission("VSPHERE.LOCAL\\ops", 11),
        _permission("VSPHERE.LOCAL\\rw", 12),
    ]
    return si, auth_mgr


def test_audit_tiers_passes_on_the_expected_model() -> None:
    si, auth_mgr = _live_tiers()
    audit = audit_tiers(si)
    assert (audit.status, audit.findings) == ("pass", ())
    for write in ("SetEntityPermissions", "UpdateAuthorizationRole", "AddAuthorizationRole"):
        getattr(auth_mgr, write).assert_not_called()


def _drift_extra_priv(auth_mgr: MagicMock) -> None:
    auth_mgr.roleList[0].privilege = [*TOOLKIT_RO_ROLE_PRIVS, "Authorization.ModifyRoles"]


def _drift_missing_role(auth_mgr: MagicMock) -> None:
    del auth_mgr.roleList[1]


def _drift_wrong_role(auth_mgr: MagicMock) -> None:
    auth_mgr.RetrieveAllPermissions.return_value[1] = _permission("VSPHERE.LOCAL\\ro", 12)


def _drift_second_permission(auth_mgr: MagicMock) -> None:
    auth_mgr.RetrieveAllPermissions.return_value.append(
        _permission("vsphere.local\\RO", 12, entity=vim.VirtualMachine("vm-9"))
    )


def _drift_no_propagate(auth_mgr: MagicMock) -> None:
    auth_mgr.RetrieveAllPermissions.return_value[3] = _permission(
        "VSPHERE.LOCAL\\rw", 12, propagate=False
    )


def _drift_role_on_a_stranger(auth_mgr: MagicMock) -> None:
    auth_mgr.RetrieveAllPermissions.return_value.append(_permission("VSPHERE.LOCAL\\intern", 12))


def _drift_unbound(auth_mgr: MagicMock) -> None:
    del auth_mgr.RetrieveAllPermissions.return_value[2]


@pytest.mark.parametrize(
    ("drift", "expected"),
    [
        (_drift_extra_priv, "Authorization.ModifyRoles"),
        (_drift_missing_role, "toolkit-ops is missing"),
        (_drift_wrong_role, "toolkit-rw"),
        (_drift_second_permission, "vm-9"),
        (_drift_no_propagate, "does not propagate"),
        (_drift_role_on_a_stranger, "intern"),
        (_drift_unbound, "has no permission"),
    ],
)
def test_audit_tiers_fails_on_drift(drift: Any, expected: str) -> None:
    si, auth_mgr = _live_tiers()
    drift(auth_mgr)
    audit = audit_tiers(si)
    assert audit.status == "fail"
    assert any(expected in f for f in audit.findings), audit.findings


@pytest.mark.parametrize("unreadable", ["error", "empty"])
def test_audit_tiers_is_blocked_when_permissions_cannot_be_read(unreadable: str) -> None:
    si, auth_mgr = _live_tiers()
    if unreadable == "error":
        auth_mgr.RetrieveAllPermissions.side_effect = RuntimeError("NoPermission")
    else:
        auth_mgr.RetrieveAllPermissions.return_value = []
    assert audit_tiers(si).status == "blocked"


@pytest.mark.parametrize(("status", "code"), [("pass", 0), ("fail", 1), ("blocked", 2)])
def test_audit_tiers_cli_reads_as_ro_and_prints_json(
    status: str, code: int, monkeypatch: Any, capsys: Any
) -> None:
    si, auth_mgr = _live_tiers()
    if status == "fail":
        _drift_wrong_role(auth_mgr)
    if status == "blocked":
        auth_mgr.RetrieveAllPermissions.return_value = []
    roles: list[str] = []

    @contextmanager
    def session(**kwargs: Any):
        roles.append(kwargs["role"])
        yield si

    monkeypatch.setattr("vcenter.rbac.vcenter_session", session)
    assert _main(["audit-tiers", "--json"]) == code
    assert roles == ["ro"]
    assert json.loads(capsys.readouterr().out)["status"] == status
