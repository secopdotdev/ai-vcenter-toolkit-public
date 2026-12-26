"""Hermetic tests for vcenter.migrate — no live vCenter required.

Coverage targets:
  - host-only, datastore-only, pool-only, combined migrations
  - RelocateSpec carries the right resolved MOs and ONLY those (submit path)
  - missing VM → ValueError
  - no-target → ValueError (exact message)
  - each named-but-missing target → ValueError naming it (host/datastore/pool)
  - dry-run issues NO RelocateVM_Task call
  - submit calls RelocateVM_Task + run_task exactly once
  - fault → ValueError mapping (TaskError, InvalidState, VimFault, generic)
  - MigrateResult is frozen + all fields accessible
  - _main --json / human / --submit passthrough / missing --name → SystemExit
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

from vcenter.migrate import MigrateResult, _main, migrate
from vcenter.tasks import TaskError

pytestmark = pytest.mark.usefixtures("library_safety_config")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_si() -> MagicMock:
    """Return a fake ServiceInstance; find_* are patched at module level."""
    si = MagicMock()
    si.RetrieveContent.return_value = MagicMock()
    return si


def _make_vm(disk_keys: list[int] | None = None) -> MagicMock:
    """Return a fake VirtualMachine whose task methods return a MagicMock task.

    disk_keys, when given, populates vm.config.hardware.device with real
    vim.vm.device.VirtualDisk instances (plus one non-disk device) so the
    isinstance() filter in migrate()'s DiskLocator build actually exercises.
    """
    vm = MagicMock()
    vm.RelocateVM_Task.return_value = MagicMock()
    devices: list[Any] = [MagicMock(spec=vim.vm.device.VirtualEthernetCard)]
    for key in disk_keys or []:
        disk = vim.vm.device.VirtualDisk()
        disk.key = key
        devices.append(disk)
    vm.config.hardware.device = devices
    return vm


def _make_host(name: str = "192.0.2.14") -> MagicMock:
    """Return a fake HostSystem MO."""
    h = MagicMock(spec=vim.HostSystem)
    h.name = name
    return h


def _make_datastore(name: str = "datastore1") -> MagicMock:
    """Return a fake Datastore MO."""
    ds = MagicMock(spec=vim.Datastore)
    ds.name = name
    return ds


def _make_pool(name: str = "my-pool") -> MagicMock:
    """Return a fake ResourcePool MO."""
    rp = MagicMock(spec=vim.ResourcePool)
    rp.name = name
    return rp


def _patch_all_finders(
    monkeypatch: Any,
    *,
    vm: Any = None,
    host_mo: Any = None,
    ds_mo: Any = None,
    pool_mo: Any = None,
) -> None:
    """Patch all four module-level inventory lookups in vcenter.migrate."""
    monkeypatch.setattr("vcenter.migrate.find_vm", lambda c, n: vm)
    monkeypatch.setattr("vcenter.migrate.find_host", lambda c, n: host_mo)
    monkeypatch.setattr("vcenter.migrate.find_datastore", lambda c, n: ds_mo)
    monkeypatch.setattr("vcenter.migrate.find_resource_pool", lambda c, n: pool_mo)


# ---------------------------------------------------------------------------
# Missing VM → ValueError
# ---------------------------------------------------------------------------


class TestMissingVM:
    def test_missing_vm_raises_value_error(self, monkeypatch: Any) -> None:
        _patch_all_finders(monkeypatch, vm=None)
        with pytest.raises(ValueError, match="not found"):
            migrate(_make_si(), "ghost-vm", host="192.0.2.14")

    def test_missing_vm_names_the_vm(self, monkeypatch: Any) -> None:
        _patch_all_finders(monkeypatch, vm=None)
        with pytest.raises(ValueError, match="ghost-vm"):
            migrate(_make_si(), "ghost-vm", host="192.0.2.14")

    def test_missing_vm_no_task_call(self, monkeypatch: Any) -> None:
        _patch_all_finders(monkeypatch, vm=None)
        run_task_mock = MagicMock()
        monkeypatch.setattr("vcenter.migrate.run_task", run_task_mock)
        with pytest.raises(ValueError):
            migrate(_make_si(), "ghost-vm", host="192.0.2.14")
        run_task_mock.assert_not_called()


# ---------------------------------------------------------------------------
# No target → ValueError
# ---------------------------------------------------------------------------


class TestNoTarget:
    def test_no_target_raises(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm)
        with pytest.raises(ValueError, match="nothing to migrate"):
            migrate(_make_si(), "my-vm")

    def test_no_target_exact_message(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm)
        with pytest.raises(ValueError) as exc_info:
            migrate(_make_si(), "my-vm")
        assert "nothing to migrate: specify --host, --datastore, and/or --resource-pool" in str(
            exc_info.value
        )

    def test_no_target_no_task_call(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm)
        run_task_mock = MagicMock()
        monkeypatch.setattr("vcenter.migrate.run_task", run_task_mock)
        with pytest.raises(ValueError):
            migrate(_make_si(), "my-vm")
        run_task_mock.assert_not_called()


# ---------------------------------------------------------------------------
# Named-but-missing targets → ValueError naming each
# ---------------------------------------------------------------------------


class TestMissingTargets:
    def test_missing_host_raises(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm, host_mo=None)
        with pytest.raises(ValueError, match="Host '192.0.2.14' not found"):
            migrate(_make_si(), "my-vm", host="192.0.2.14")

    def test_missing_host_names_host(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm, host_mo=None)
        with pytest.raises(ValueError) as exc_info:
            migrate(_make_si(), "my-vm", host="192.0.2.14")
        assert "192.0.2.14" in str(exc_info.value)

    def test_missing_datastore_raises(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm, ds_mo=None)
        with pytest.raises(ValueError, match="Datastore 'ds1' not found"):
            migrate(_make_si(), "my-vm", datastore="ds1")

    def test_missing_datastore_names_datastore(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm, ds_mo=None)
        with pytest.raises(ValueError) as exc_info:
            migrate(_make_si(), "my-vm", datastore="ds1")
        assert "ds1" in str(exc_info.value)

    def test_missing_pool_raises(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm, pool_mo=None)
        with pytest.raises(ValueError, match="Resource pool 'rp1' not found"):
            migrate(_make_si(), "my-vm", pool="rp1")

    def test_missing_pool_names_pool(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm, pool_mo=None)
        with pytest.raises(ValueError) as exc_info:
            migrate(_make_si(), "my-vm", pool="rp1")
        assert "rp1" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Dry-run (submit=False) — no RelocateVM_Task called
# ---------------------------------------------------------------------------


class TestDryRun:
    def test_dry_run_returns_dry_run_true(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        host_mo = _make_host()
        _patch_all_finders(monkeypatch, vm=vm, host_mo=host_mo)
        monkeypatch.setattr("vcenter.migrate.run_task", MagicMock())

        result = migrate(_make_si(), "my-vm", host="192.0.2.14", submit=False)

        assert result.dry_run is True

    def test_dry_run_migrated_false(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm, ds_mo=_make_datastore())
        monkeypatch.setattr("vcenter.migrate.run_task", MagicMock())

        result = migrate(_make_si(), "my-vm", datastore="ds1", submit=False)

        assert result.migrated is False

    def test_dry_run_no_relocate_task_call(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm, host_mo=_make_host())
        monkeypatch.setattr("vcenter.migrate.run_task", MagicMock())

        migrate(_make_si(), "my-vm", host="192.0.2.14", submit=False)

        vm.RelocateVM_Task.assert_not_called()

    def test_dry_run_no_run_task_call(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm, host_mo=_make_host())
        run_task_mock = MagicMock()
        monkeypatch.setattr("vcenter.migrate.run_task", run_task_mock)

        migrate(_make_si(), "my-vm", host="192.0.2.14", submit=False)

        run_task_mock.assert_not_called()

    def test_dry_run_result_fields(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(
            monkeypatch,
            vm=vm,
            host_mo=_make_host(),
            ds_mo=_make_datastore(),
            pool_mo=_make_pool(),
        )
        monkeypatch.setattr("vcenter.migrate.run_task", MagicMock())

        result = migrate(
            _make_si(), "my-vm", host="esxi1", datastore="ds1", pool="rp1", submit=False
        )

        assert result.name == "my-vm"
        assert result.target_host == "esxi1"
        assert result.target_datastore == "ds1"
        assert result.target_pool == "rp1"
        assert result.dry_run is True
        assert result.migrated is False

    def test_dry_run_host_only_datastore_none(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm, host_mo=_make_host())
        monkeypatch.setattr("vcenter.migrate.run_task", MagicMock())

        result = migrate(_make_si(), "my-vm", host="192.0.2.14", submit=False)

        assert result.target_datastore is None
        assert result.target_pool is None


# ---------------------------------------------------------------------------
# Submit path — RelocateSpec carries the right resolved MOs and only those
# ---------------------------------------------------------------------------


class TestSubmitRelocateSpec:
    """The fidelity tests: inspect the real vim.vm.RelocateSpec built in submit mode."""

    def _get_spec(self, monkeypatch: Any, **kwargs: Any) -> vim.vm.RelocateSpec:
        """Run migrate(..., submit=True) and return the captured RelocateSpec."""
        monkeypatch.setattr("vcenter.migrate.run_task", MagicMock())
        result_spec: list[vim.vm.RelocateSpec] = []

        # kwargs keys: vm_obj, host_mo, ds_mo, pool_mo, host, datastore, pool
        vm_obj = kwargs.pop("vm_obj", None) or _make_vm()
        original_task = vm_obj.RelocateVM_Task

        def _capture_spec(**call_kwargs: Any) -> Any:
            result_spec.append(call_kwargs["spec"])
            return original_task.return_value

        vm_obj.RelocateVM_Task.side_effect = _capture_spec
        host_mo = kwargs.pop("host_mo", None)
        ds_mo = kwargs.pop("ds_mo", None)
        pool_mo = kwargs.pop("pool_mo", None)
        _patch_all_finders(monkeypatch, vm=vm_obj, host_mo=host_mo, ds_mo=ds_mo, pool_mo=pool_mo)
        migrate(_make_si(), "my-vm", submit=True, **kwargs)
        return result_spec[0]

    def test_host_only_spec_has_host(self, monkeypatch: Any) -> None:
        host_mo = _make_host()
        spec = self._get_spec(monkeypatch, host_mo=host_mo, host="192.0.2.14")
        assert spec.host is host_mo

    def test_host_only_spec_no_datastore(self, monkeypatch: Any) -> None:
        host_mo = _make_host()
        spec = self._get_spec(monkeypatch, host_mo=host_mo, host="192.0.2.14")
        # datastore was never set, so it remains the default (None on a fresh RelocateSpec)
        assert spec.datastore is None

    def test_host_only_spec_no_pool(self, monkeypatch: Any) -> None:
        host_mo = _make_host()
        spec = self._get_spec(monkeypatch, host_mo=host_mo, host="192.0.2.14")
        assert spec.pool is None

    def test_datastore_only_spec_has_datastore(self, monkeypatch: Any) -> None:
        ds_mo = _make_datastore()
        spec = self._get_spec(monkeypatch, ds_mo=ds_mo, datastore="ds1")
        assert spec.datastore is ds_mo

    def test_datastore_only_spec_no_host(self, monkeypatch: Any) -> None:
        ds_mo = _make_datastore()
        spec = self._get_spec(monkeypatch, ds_mo=ds_mo, datastore="ds1")
        assert spec.host is None

    def test_datastore_only_spec_no_pool(self, monkeypatch: Any) -> None:
        ds_mo = _make_datastore()
        spec = self._get_spec(monkeypatch, ds_mo=ds_mo, datastore="ds1")
        assert spec.pool is None

    def test_pool_only_spec_has_pool(self, monkeypatch: Any) -> None:
        pool_mo = _make_pool()
        spec = self._get_spec(monkeypatch, pool_mo=pool_mo, pool="rp1")
        assert spec.pool is pool_mo

    def test_pool_only_spec_no_host(self, monkeypatch: Any) -> None:
        pool_mo = _make_pool()
        spec = self._get_spec(monkeypatch, pool_mo=pool_mo, pool="rp1")
        assert spec.host is None

    def test_pool_only_spec_no_datastore(self, monkeypatch: Any) -> None:
        pool_mo = _make_pool()
        spec = self._get_spec(monkeypatch, pool_mo=pool_mo, pool="rp1")
        assert spec.datastore is None

    def test_combined_spec_has_all_three(self, monkeypatch: Any) -> None:
        host_mo = _make_host()
        ds_mo = _make_datastore()
        pool_mo = _make_pool()
        spec = self._get_spec(
            monkeypatch,
            host_mo=host_mo,
            ds_mo=ds_mo,
            pool_mo=pool_mo,
            host="192.0.2.14",
            datastore="ds1",
            pool="rp1",
        )
        assert spec.host is host_mo
        assert spec.datastore is ds_mo
        assert spec.pool is pool_mo

    def test_host_ds_combined_spec_no_pool(self, monkeypatch: Any) -> None:
        host_mo = _make_host()
        ds_mo = _make_datastore()
        spec = self._get_spec(
            monkeypatch, host_mo=host_mo, ds_mo=ds_mo, host="192.0.2.14", datastore="ds1"
        )
        assert spec.host is host_mo
        assert spec.datastore is ds_mo
        assert spec.pool is None

    def test_datastore_spec_has_disk_locator_per_virtual_disk(self, monkeypatch: Any) -> None:
        """Regression: disks must move too, not only the VM home.

        RelocateSpec.datastore alone only moves the VM's home/config directory;
        every VirtualDisk needs its own DiskLocator or the task reports success
        while leaving the disk on its original datastore.
        """
        ds_mo = _make_datastore()
        vm_obj = _make_vm(disk_keys=[2000, 2001])
        spec = self._get_spec(monkeypatch, vm_obj=vm_obj, ds_mo=ds_mo, datastore="ds1")
        assert len(spec.disk) == 2
        assert {locator.diskId for locator in spec.disk} == {2000, 2001}
        assert all(locator.datastore is ds_mo for locator in spec.disk)

    def test_datastore_spec_ignores_non_disk_devices(self, monkeypatch: Any) -> None:
        ds_mo = _make_datastore()
        vm_obj = _make_vm(disk_keys=[2000])
        spec = self._get_spec(monkeypatch, vm_obj=vm_obj, ds_mo=ds_mo, datastore="ds1")
        assert len(spec.disk) == 1

    def test_host_only_spec_has_no_disk_locators(self, monkeypatch: Any) -> None:
        """No --datastore means no relocation target, so spec.disk must stay empty
        even when the VM has real disks."""
        host_mo = _make_host()
        vm_obj = _make_vm(disk_keys=[2000])
        spec = self._get_spec(monkeypatch, vm_obj=vm_obj, host_mo=host_mo, host="192.0.2.14")
        assert spec.disk == []


# ---------------------------------------------------------------------------
# Submit path — calls + return value
# ---------------------------------------------------------------------------


class TestSubmitBehaviour:
    def test_submit_calls_relocate_task_once(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm, host_mo=_make_host())
        monkeypatch.setattr("vcenter.migrate.run_task", MagicMock())

        migrate(_make_si(), "my-vm", host="192.0.2.14", submit=True)

        vm.RelocateVM_Task.assert_called_once()

    def test_submit_calls_run_task_once(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm, host_mo=_make_host())
        run_task_mock = MagicMock()
        monkeypatch.setattr("vcenter.migrate.run_task", run_task_mock)

        migrate(_make_si(), "my-vm", host="192.0.2.14", submit=True)

        run_task_mock.assert_called_once()

    def test_submit_run_task_receives_correct_task(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        fake_task = MagicMock()
        vm.RelocateVM_Task.return_value = fake_task
        _patch_all_finders(monkeypatch, vm=vm, host_mo=_make_host())
        run_task_mock = MagicMock()
        monkeypatch.setattr("vcenter.migrate.run_task", run_task_mock)

        migrate(_make_si(), "my-vm", host="192.0.2.14", submit=True)

        run_task_mock.assert_called_once_with(fake_task, timeout=600.0)

    def test_submit_returns_migrated_true(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm, host_mo=_make_host())
        monkeypatch.setattr("vcenter.migrate.run_task", MagicMock())

        result = migrate(_make_si(), "my-vm", host="192.0.2.14", submit=True)

        assert result.migrated is True
        assert result.dry_run is False

    def test_submit_result_fields(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm, host_mo=_make_host(), ds_mo=_make_datastore())
        monkeypatch.setattr("vcenter.migrate.run_task", MagicMock())

        result = migrate(_make_si(), "my-vm", host="esxi1", datastore="ds1", submit=True)

        assert result.name == "my-vm"
        assert result.target_host == "esxi1"
        assert result.target_datastore == "ds1"
        assert result.target_pool is None
        assert result.migrated is True
        assert result.dry_run is False

    def test_submit_custom_timeout_forwarded(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm, host_mo=_make_host())
        run_task_mock = MagicMock()
        monkeypatch.setattr("vcenter.migrate.run_task", run_task_mock)

        migrate(_make_si(), "my-vm", host="192.0.2.14", submit=True, timeout=120.0)

        _, kwargs = run_task_mock.call_args
        assert kwargs["timeout"] == 120.0


# ---------------------------------------------------------------------------
# Fault → ValueError mapping
# ---------------------------------------------------------------------------


class TestFaultMapping:
    def _setup(
        self, monkeypatch: Any, *, task_side_effect: Any = None, run_task_side_effect: Any = None
    ) -> tuple[MagicMock, MagicMock]:
        vm = _make_vm()
        if task_side_effect is not None:
            vm.RelocateVM_Task.side_effect = task_side_effect
        _patch_all_finders(monkeypatch, vm=vm, host_mo=_make_host())
        run_task_mock = MagicMock()
        if run_task_side_effect is not None:
            run_task_mock.side_effect = run_task_side_effect
        monkeypatch.setattr("vcenter.migrate.run_task", run_task_mock)
        return _make_si(), vm

    def test_task_error_raises_value_error(self, monkeypatch: Any) -> None:
        fault = MagicMock()
        si, vm = self._setup(
            monkeypatch,
            run_task_side_effect=TaskError("vCenter task failed: boom", fault),
        )
        with pytest.raises(ValueError, match="my-vm"):
            migrate(si, "my-vm", host="192.0.2.14", submit=True)

    def test_task_error_chained_cause(self, monkeypatch: Any) -> None:
        fault = MagicMock()
        inner = TaskError("vCenter task failed: boom", fault)
        si, vm = self._setup(monkeypatch, run_task_side_effect=inner)
        with pytest.raises(ValueError) as exc_info:
            migrate(si, "my-vm", host="192.0.2.14", submit=True)
        assert exc_info.value.__cause__ is inner

    def test_invalid_state_on_task_call_raises_value_error(self, monkeypatch: Any) -> None:
        fault = vim.fault.InvalidState()
        si, vm = self._setup(monkeypatch, task_side_effect=fault)
        with pytest.raises(ValueError, match="invalid VM state"):
            migrate(si, "my-vm", host="192.0.2.14", submit=True)

    def test_invalid_state_names_vm(self, monkeypatch: Any) -> None:
        fault = vim.fault.InvalidState()
        si, vm = self._setup(monkeypatch, task_side_effect=fault)
        with pytest.raises(ValueError) as exc_info:
            migrate(si, "my-vm", host="192.0.2.14", submit=True)
        assert "my-vm" in str(exc_info.value)

    def test_invalid_state_chained_cause(self, monkeypatch: Any) -> None:
        fault = vim.fault.InvalidState()
        si, vm = self._setup(monkeypatch, task_side_effect=fault)
        with pytest.raises(ValueError) as exc_info:
            migrate(si, "my-vm", host="192.0.2.14", submit=True)
        assert exc_info.value.__cause__ is fault

    def test_vim_fault_raises_value_error(self, monkeypatch: Any) -> None:
        # Use a VimFault subclass that is NOT InvalidState to exercise the VimFault branch.
        # MigrationFault is a genuine vim.fault.VimFault and semantically relevant here.
        fault = vim.fault.MigrationFault()
        si, vm = self._setup(monkeypatch, task_side_effect=fault)
        with pytest.raises(ValueError, match="vCenter fault"):
            migrate(si, "my-vm", host="192.0.2.14", submit=True)

    def test_vim_fault_names_vm(self, monkeypatch: Any) -> None:
        fault = vim.fault.MigrationFault()
        si, vm = self._setup(monkeypatch, task_side_effect=fault)
        with pytest.raises(ValueError) as exc_info:
            migrate(si, "my-vm", host="192.0.2.14", submit=True)
        assert "my-vm" in str(exc_info.value)

    def test_vim_fault_chained_cause(self, monkeypatch: Any) -> None:
        fault = vim.fault.MigrationFault()
        si, vm = self._setup(monkeypatch, task_side_effect=fault)
        with pytest.raises(ValueError) as exc_info:
            migrate(si, "my-vm", host="192.0.2.14", submit=True)
        assert exc_info.value.__cause__ is fault

    def test_generic_exception_raises_value_error(self, monkeypatch: Any) -> None:
        si, vm = self._setup(monkeypatch, run_task_side_effect=RuntimeError("network gone"))
        with pytest.raises(ValueError, match="network gone"):
            migrate(si, "my-vm", host="192.0.2.14", submit=True)

    def test_generic_exception_names_vm(self, monkeypatch: Any) -> None:
        si, vm = self._setup(monkeypatch, run_task_side_effect=RuntimeError("network gone"))
        with pytest.raises(ValueError) as exc_info:
            migrate(si, "my-vm", host="192.0.2.14", submit=True)
        assert "my-vm" in str(exc_info.value)

    def test_generic_exception_chained_cause(self, monkeypatch: Any) -> None:
        inner = RuntimeError("network gone")
        si, vm = self._setup(monkeypatch, run_task_side_effect=inner)
        with pytest.raises(ValueError) as exc_info:
            migrate(si, "my-vm", host="192.0.2.14", submit=True)
        assert exc_info.value.__cause__ is inner


# ---------------------------------------------------------------------------
# MigrateResult — dataclass invariants
# ---------------------------------------------------------------------------


class TestMigrateResult:
    def test_is_frozen_dataclass(self) -> None:
        result = MigrateResult(
            dry_run=True,
            name="vm",
            target_host=None,
            target_datastore=None,
            target_pool=None,
            migrated=False,
        )
        with pytest.raises((TypeError, AttributeError)):
            result.dry_run = False  # type: ignore[misc]

    def test_fields_accessible(self) -> None:
        result = MigrateResult(
            dry_run=False,
            name="prod-vm",
            target_host="192.0.2.14",
            target_datastore="datastore1",
            target_pool="my-pool",
            migrated=True,
        )
        assert result.dry_run is False
        assert result.name == "prod-vm"
        assert result.target_host == "192.0.2.14"
        assert result.target_datastore == "datastore1"
        assert result.target_pool == "my-pool"
        assert result.migrated is True

    def test_none_targets_allowed(self) -> None:
        result = MigrateResult(
            dry_run=True,
            name="vm",
            target_host=None,
            target_datastore=None,
            target_pool=None,
            migrated=False,
        )
        assert result.target_host is None
        assert result.target_datastore is None
        assert result.target_pool is None


# ---------------------------------------------------------------------------
# _main CLI
# ---------------------------------------------------------------------------


@contextmanager
def _fake_session(si: Any) -> Any:
    yield si


class TestMain:
    """Hermetic CLI tests — vcenter_session and migrate patched."""

    def _patch_session(self, monkeypatch: Any, si: Any) -> None:
        monkeypatch.setattr("vcenter.migrate.vcenter_session", lambda **kwargs: _fake_session(si))

    def _dry_run_result(self, name: str = "vm1") -> MigrateResult:
        return MigrateResult(
            dry_run=True,
            name=name,
            target_host="192.0.2.14",
            target_datastore=None,
            target_pool=None,
            migrated=False,
        )

    def _live_result(self, name: str = "vm1") -> MigrateResult:
        return MigrateResult(
            dry_run=False,
            name=name,
            target_host="192.0.2.14",
            target_datastore=None,
            target_pool=None,
            migrated=True,
        )

    def test_dry_run_default(self, monkeypatch: Any) -> None:
        si = MagicMock()
        self._patch_session(monkeypatch, si)
        migrate_spy = MagicMock(return_value=self._dry_run_result())
        monkeypatch.setattr("vcenter.migrate.migrate", migrate_spy)

        rc = _main(["--name", "vm1", "--host", "192.0.2.14"])

        assert rc == 0
        _, kwargs = migrate_spy.call_args
        assert kwargs["submit"] is False

    def test_submit_flag_forwarded(self, monkeypatch: Any) -> None:
        si = MagicMock()
        self._patch_session(monkeypatch, si)
        migrate_spy = MagicMock(return_value=self._live_result())
        monkeypatch.setattr("vcenter.migrate.migrate", migrate_spy)
        # Bypass safety guard — vm1 is unclassified; guard is tested separately.
        monkeypatch.setattr("vcenter.migrate.run_safety_check", MagicMock())

        rc = _main(["--name", "vm1", "--host", "192.0.2.14", "--submit"])

        assert rc == 0
        _, kwargs = migrate_spy.call_args
        assert kwargs["submit"] is True

    def test_host_flag_forwarded(self, monkeypatch: Any) -> None:
        si = MagicMock()
        self._patch_session(monkeypatch, si)
        migrate_spy = MagicMock(return_value=self._dry_run_result())
        monkeypatch.setattr("vcenter.migrate.migrate", migrate_spy)

        _main(["--name", "vm1", "--host", "192.0.2.14"])

        _, kwargs = migrate_spy.call_args
        assert kwargs["host"] == "192.0.2.14"

    def test_datastore_flag_forwarded(self, monkeypatch: Any) -> None:
        si = MagicMock()
        self._patch_session(monkeypatch, si)
        result = MigrateResult(
            dry_run=True,
            name="vm1",
            target_host=None,
            target_datastore="ds1",
            target_pool=None,
            migrated=False,
        )
        migrate_spy = MagicMock(return_value=result)
        monkeypatch.setattr("vcenter.migrate.migrate", migrate_spy)

        _main(["--name", "vm1", "--datastore", "ds1"])

        _, kwargs = migrate_spy.call_args
        assert kwargs["datastore"] == "ds1"

    def test_resource_pool_flag_forwarded(self, monkeypatch: Any) -> None:
        si = MagicMock()
        self._patch_session(monkeypatch, si)
        result = MigrateResult(
            dry_run=True,
            name="vm1",
            target_host=None,
            target_datastore=None,
            target_pool="rp1",
            migrated=False,
        )
        migrate_spy = MagicMock(return_value=result)
        monkeypatch.setattr("vcenter.migrate.migrate", migrate_spy)

        _main(["--name", "vm1", "--resource-pool", "rp1"])

        _, kwargs = migrate_spy.call_args
        assert kwargs["pool"] == "rp1"

    def test_human_output_dry_run_tag(
        self, monkeypatch: Any, capsys: pytest.CaptureFixture[str]
    ) -> None:
        si = MagicMock()
        self._patch_session(monkeypatch, si)
        monkeypatch.setattr(
            "vcenter.migrate.migrate", MagicMock(return_value=self._dry_run_result())
        )

        _main(["--name", "vm1", "--host", "192.0.2.14"])

        out = capsys.readouterr().out
        assert "[DRY RUN]" in out

    def test_human_output_migrated_tag(
        self, monkeypatch: Any, capsys: pytest.CaptureFixture[str]
    ) -> None:
        si = MagicMock()
        self._patch_session(monkeypatch, si)
        monkeypatch.setattr(
            "vcenter.migrate.migrate",
            MagicMock(return_value=self._live_result()),
        )
        # Bypass safety guard — vm1 is unclassified; guard is tested separately.
        monkeypatch.setattr("vcenter.migrate.run_safety_check", MagicMock())

        _main(["--name", "vm1", "--host", "192.0.2.14", "--submit"])

        out = capsys.readouterr().out
        assert "[MIGRATED]" in out

    def test_json_output_mode(self, monkeypatch: Any, capsys: pytest.CaptureFixture[str]) -> None:
        si = MagicMock()
        self._patch_session(monkeypatch, si)
        monkeypatch.setattr(
            "vcenter.migrate.migrate", MagicMock(return_value=self._dry_run_result())
        )

        rc = _main(["--name", "vm1", "--host", "192.0.2.14", "--json"])

        assert rc == 0
        out = capsys.readouterr().out
        payload = json.loads(out)
        assert payload["name"] == "vm1"
        assert payload["dry_run"] is True
        assert payload["migrated"] is False

    def test_missing_name_raises_system_exit(self, monkeypatch: Any) -> None:
        si = MagicMock()
        self._patch_session(monkeypatch, si)
        monkeypatch.setattr("vcenter.migrate.migrate", MagicMock())

        with pytest.raises(SystemExit):
            _main(["--host", "192.0.2.14"])

    def test_returns_zero(self, monkeypatch: Any) -> None:
        si = MagicMock()
        self._patch_session(monkeypatch, si)
        monkeypatch.setattr(
            "vcenter.migrate.migrate", MagicMock(return_value=self._dry_run_result())
        )

        rc = _main(["--name", "vm1", "--host", "192.0.2.14"])

        assert rc == 0

    def test_json_keys_sorted(self, monkeypatch: Any, capsys: pytest.CaptureFixture[str]) -> None:
        si = MagicMock()
        self._patch_session(monkeypatch, si)
        monkeypatch.setattr(
            "vcenter.migrate.migrate", MagicMock(return_value=self._dry_run_result())
        )

        _main(["--name", "vm1", "--host", "192.0.2.14", "--json"])

        out = capsys.readouterr().out
        # JSON keys must be sorted (stable diffs)
        parsed = json.loads(out)
        keys = list(parsed.keys())
        assert keys == sorted(keys)


# ---------------------------------------------------------------------------
# --json contract: stdout must be a single line of valid JSON, and nothing
# else — no [PREFLIGHT]/[DRY RUN] banner leaking from migrate() itself.
# ---------------------------------------------------------------------------


class TestJsonContract:
    def _setup(self, monkeypatch: Any) -> MagicMock:
        vm = _make_vm()
        _patch_all_finders(monkeypatch, vm=vm, host_mo=_make_host())
        si = _make_si()
        monkeypatch.setattr("vcenter.migrate.vcenter_session", lambda **kwargs: _fake_session(si))
        return si

    def test_ro_preflight_json_stdout_is_single_json_line(
        self, monkeypatch: Any, capsys: Any
    ) -> None:
        self._setup(monkeypatch)

        rc = _main(["--name", "vm1", "--host", "192.0.2.14", "--json", "--ro"])

        assert rc == 0
        out = capsys.readouterr().out
        lines = out.strip("\n").splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["dry_run"] is True

    def test_plain_dry_run_json_stdout_is_single_json_line(
        self, monkeypatch: Any, capsys: Any
    ) -> None:
        self._setup(monkeypatch)

        rc = _main(["--name", "vm1", "--host", "192.0.2.14", "--json"])

        assert rc == 0
        out = capsys.readouterr().out
        lines = out.strip("\n").splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["dry_run"] is True

    def test_value_error_returns_1_plain(self, monkeypatch: Any, capsys: Any) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.migrate.vcenter_session", lambda **kwargs: _fake_session(si))
        monkeypatch.setattr(
            "vcenter.migrate.migrate",
            MagicMock(side_effect=ValueError("VM 'x' not found")),
        )

        rc = _main(["--name", "x", "--host", "192.0.2.14"])

        assert rc == 1
        assert "error: VM 'x' not found" in capsys.readouterr().out

    def test_value_error_returns_1_json(self, monkeypatch: Any, capsys: Any) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.migrate.vcenter_session", lambda **kwargs: _fake_session(si))
        monkeypatch.setattr(
            "vcenter.migrate.migrate",
            MagicMock(side_effect=ValueError("VM 'x' not found")),
        )

        rc = _main(["--name", "x", "--host", "192.0.2.14", "--json"])

        assert rc == 1
        out = capsys.readouterr().out
        lines = out.strip("\n").splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["error"] == "VM 'x' not found"


# ---------------------------------------------------------------------------
# Guard enforcement boundary — vcenter_session not entered when guard denies
# ---------------------------------------------------------------------------


def test_migrate_off_limits_submit_exit4_no_session(monkeypatch: Any, tmp_path: Any) -> None:
    """Off-limits VM with --submit must return 4 and never open a vCenter session."""
    cfg = tmp_path / "safety.yaml"
    cfg.write_text("version: 1\nvalidation_test_patterns: []\nowned: {}\n")

    session_spy = MagicMock()
    monkeypatch.setattr("vcenter.migrate.vcenter_session", session_spy)

    rc = _main(
        [
            "--name",
            "unclassified-vm",
            "--host",
            "192.0.2.14",
            "--submit",
            "--safety-config",
            str(cfg),
        ]
    )

    assert rc == 4
    session_spy.assert_not_called()


# ---------------------------------------------------------------------------
# CLI defaults
# ---------------------------------------------------------------------------


class TestDefaultRole:
    def test_default_role_is_ops(self, monkeypatch: Any) -> None:
        import argparse

        from vcenter import migrate

        captured: dict[str, object] = {}
        original = migrate.add_role_flags

        def spy(parser: argparse.ArgumentParser, **kwargs: Any) -> None:
            captured.update(kwargs)
            original(parser, **kwargs)

        monkeypatch.setattr(migrate, "add_role_flags", spy)

        with pytest.raises(SystemExit):
            migrate._main(["--help"])

        assert captured["default_role"] == "ops"
