# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportCallIssue=false
"""Hermetic tests for vcenter.reconfigure — no live vCenter required.

Uses REAL vim.* DataObjects where code reads/builds them; only ManagedObject
method calls and module-level helpers (find_vm, run_task, vcenter_session) are
mocked.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

from vcenter.reconfigure import ReconfigureResult, _main, _parse_grow_disk, reconfigure
from vcenter.tasks import TaskError

pytestmark = pytest.mark.usefixtures("library_safety_config")

# ---------------------------------------------------------------------------
# Helpers — fake SI / VM fixtures
# ---------------------------------------------------------------------------


def _make_si(vm_obj: Any) -> MagicMock:
    """ServiceInstance whose RetrieveContent returns a recognisable fake content."""
    si = MagicMock()
    si.RetrieveContent.return_value = MagicMock()
    return si


def _make_disk(label: str, size_gb: int) -> vim.vm.device.VirtualDisk:
    """Return a REAL VirtualDisk DataObject with label + capacityInKB set."""
    disk = vim.vm.device.VirtualDisk()
    disk.capacityInKB = size_gb * 1024 * 1024
    disk.deviceInfo = vim.Description(label=label)
    return disk


def _make_vm(
    *,
    disks: list[vim.vm.device.VirtualDisk] | None = None,
    extra_devices: list[Any] | None = None,
) -> MagicMock:
    """Return a fake VirtualMachine MagicMock with a real hardware device list."""
    vm = MagicMock()
    devices: list[Any] = list(disks or []) + list(extra_devices or [])
    vm.config.hardware.device = devices
    return vm


# ---------------------------------------------------------------------------
# Missing VM → ValueError
# ---------------------------------------------------------------------------


class TestMissingVM:
    def test_missing_vm_raises_value_error(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: None)
        si = _make_si(None)

        with pytest.raises(ValueError, match="not found"):
            reconfigure(si, "ghost-vm", cpus=2)

    def test_missing_vm_names_the_vm(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: None)
        si = _make_si(None)

        with pytest.raises(ValueError, match="ghost-vm"):
            reconfigure(si, "ghost-vm", cpus=2)

    def test_missing_vm_no_task_calls(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: None)
        run_task_mock = MagicMock()
        monkeypatch.setattr("vcenter.reconfigure.run_task", run_task_mock)
        si = _make_si(None)

        with pytest.raises(ValueError):
            reconfigure(si, "ghost-vm", cpus=2)

        run_task_mock.assert_not_called()


# ---------------------------------------------------------------------------
# No-change-requested → ValueError
# ---------------------------------------------------------------------------


class TestNoChangeRequested:
    def test_no_params_raises_value_error(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        si = _make_si(vm)

        with pytest.raises(ValueError, match="Nothing to reconfigure"):
            reconfigure(si, "my-vm")

    def test_error_names_the_vm(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        si = _make_si(vm)

        with pytest.raises(ValueError, match="my-vm"):
            reconfigure(si, "my-vm")


# ---------------------------------------------------------------------------
# Invalid scalar inputs → ValueError
# ---------------------------------------------------------------------------


class TestInvalidInputs:
    def test_zero_cpus_raises_value_error(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        si = _make_si(vm)

        with pytest.raises(ValueError, match="cpus"):
            reconfigure(si, "my-vm", cpus=0)

    def test_negative_cpus_raises_value_error(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        si = _make_si(vm)

        with pytest.raises(ValueError, match="cpus"):
            reconfigure(si, "my-vm", cpus=-1)

    def test_zero_memory_mb_raises_value_error(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        si = _make_si(vm)

        with pytest.raises(ValueError, match="memory_mb"):
            reconfigure(si, "my-vm", memory_mb=0)

    def test_negative_memory_mb_raises_value_error(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        si = _make_si(vm)

        with pytest.raises(ValueError, match="memory_mb"):
            reconfigure(si, "my-vm", memory_mb=-512)


# ---------------------------------------------------------------------------
# Disk validation — not found / shrink / no-op
# ---------------------------------------------------------------------------


class TestDiskValidation:
    def test_disk_not_found_raises_value_error(self, monkeypatch: Any) -> None:
        disk = _make_disk("Hard disk 1", 60)
        vm = _make_vm(disks=[disk])
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        si = _make_si(vm)

        with pytest.raises(ValueError, match="Hard disk 99"):
            reconfigure(si, "my-vm", grow_disk=("Hard disk 99", 120))

    def test_disk_not_found_names_vm(self, monkeypatch: Any) -> None:
        disk = _make_disk("Hard disk 1", 60)
        vm = _make_vm(disks=[disk])
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        si = _make_si(vm)

        with pytest.raises(ValueError, match="my-vm"):
            reconfigure(si, "my-vm", grow_disk=("Hard disk 99", 120))

    def test_shrink_raises_value_error(self, monkeypatch: Any) -> None:
        disk = _make_disk("Hard disk 1", 60)
        vm = _make_vm(disks=[disk])
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        si = _make_si(vm)

        with pytest.raises(ValueError, match="shrink"):
            reconfigure(si, "my-vm", grow_disk=("Hard disk 1", 30))

    def test_no_op_grow_exact_size_raises(self, monkeypatch: Any) -> None:
        """Requesting the exact current size is a no-op — refuse it."""
        disk = _make_disk("Hard disk 1", 60)
        vm = _make_vm(disks=[disk])
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        si = _make_si(vm)

        with pytest.raises(ValueError, match="shrink"):
            reconfigure(si, "my-vm", grow_disk=("Hard disk 1", 60))

    def test_shrink_raises_in_dry_run(self, monkeypatch: Any) -> None:
        """Shrink guard fires in dry-run mode too (before PAUSE split)."""
        disk = _make_disk("Hard disk 1", 60)
        vm = _make_vm(disks=[disk])
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.reconfigure.run_task", MagicMock())
        si = _make_si(vm)

        with pytest.raises(ValueError, match="shrink"):
            reconfigure(si, "my-vm", grow_disk=("Hard disk 1", 40), submit=False)

    def test_disk_not_found_raises_in_dry_run(self, monkeypatch: Any) -> None:
        """Disk-not-found guard fires in dry-run mode too."""
        disk = _make_disk("Hard disk 1", 60)
        vm = _make_vm(disks=[disk])
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.reconfigure.run_task", MagicMock())
        si = _make_si(vm)

        with pytest.raises(ValueError, match="Hard disk 99"):
            reconfigure(si, "my-vm", grow_disk=("Hard disk 99", 120), submit=False)

    def test_non_disk_device_skipped(self, monkeypatch: Any) -> None:
        """A non-VirtualDisk device with a matching label is NOT matched."""
        # REAL DataObject (project rule) — a spec-mock rejects pyVmomi's dynamic
        # `deviceInfo` attr. The isinstance guard must reject this despite the label.
        non_disk = vim.vm.device.VirtualVmxnet3()
        non_disk.deviceInfo = vim.Description(label="Hard disk 1")
        disk = _make_disk("Hard disk 1", 60)
        vm = _make_vm(disks=[disk], extra_devices=[non_disk])
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.reconfigure.run_task", MagicMock())
        si = _make_si(vm)

        # Should resolve to the real VirtualDisk — no error
        result = reconfigure(si, "my-vm", grow_disk=("Hard disk 1", 120), submit=False)
        assert result.grow_disk == ("Hard disk 1", 120)

    def test_only_non_disk_with_matching_label_raises_not_found(self, monkeypatch: Any) -> None:
        """isinstance guard: if the only matching-label device is a non-disk, raise."""
        non_disk = vim.vm.device.VirtualVmxnet3()
        non_disk.deviceInfo = vim.Description(label="Hard disk 1")
        vm = _make_vm(extra_devices=[non_disk])  # no real VirtualDisk
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        si = _make_si(vm)

        with pytest.raises(ValueError, match="not found"):
            reconfigure(si, "my-vm", grow_disk=("Hard disk 1", 120))


# ---------------------------------------------------------------------------
# Dry-run happy paths
# ---------------------------------------------------------------------------


class TestDryRunHappyPaths:
    def _setup(
        self,
        monkeypatch: Any,
        disks: list[vim.vm.device.VirtualDisk] | None = None,
    ) -> tuple[MagicMock, MagicMock]:
        vm = _make_vm(disks=disks)
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        run_mock = MagicMock()
        monkeypatch.setattr("vcenter.reconfigure.run_task", run_mock)
        si = _make_si(vm)
        return si, run_mock

    def test_cpu_only_dry_run_result_fields(self, monkeypatch: Any) -> None:
        si, run_mock = self._setup(monkeypatch)

        result = reconfigure(si, "my-vm", cpus=4, submit=False)

        assert result.dry_run is True
        assert result.applied is False
        assert result.cpus == 4
        assert result.memory_mb is None
        assert result.grow_disk is None
        assert "cpus: 4" in result.changes

    def test_memory_only_dry_run_result_fields(self, monkeypatch: Any) -> None:
        si, run_mock = self._setup(monkeypatch)

        result = reconfigure(si, "my-vm", memory_mb=8192, submit=False)

        assert result.dry_run is True
        assert result.applied is False
        assert result.cpus is None
        assert result.memory_mb == 8192
        assert "memory_mb: 8192" in result.changes

    def test_grow_only_dry_run_result_fields(self, monkeypatch: Any) -> None:
        disk = _make_disk("Hard disk 1", 60)
        si, run_mock = self._setup(monkeypatch, disks=[disk])

        result = reconfigure(si, "my-vm", grow_disk=("Hard disk 1", 120), submit=False)

        assert result.dry_run is True
        assert result.applied is False
        assert result.grow_disk == ("Hard disk 1", 120)
        assert any("Hard disk 1" in c for c in result.changes)
        assert any("120" in c for c in result.changes)

    def test_combined_dry_run_all_fields(self, monkeypatch: Any) -> None:
        disk = _make_disk("Hard disk 1", 60)
        si, run_mock = self._setup(monkeypatch, disks=[disk])

        result = reconfigure(
            si,
            "my-vm",
            cpus=4,
            memory_mb=8192,
            grow_disk=("Hard disk 1", 120),
            submit=False,
        )

        assert result.cpus == 4
        assert result.memory_mb == 8192
        assert result.grow_disk == ("Hard disk 1", 120)
        assert len(result.changes) == 3

    def test_dry_run_no_task_call(self, monkeypatch: Any) -> None:
        si, run_mock = self._setup(monkeypatch)

        reconfigure(si, "my-vm", cpus=4, submit=False)

        run_mock.assert_not_called()

    def test_dry_run_no_reconfig_task_on_vm(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.reconfigure.run_task", MagicMock())
        si = _make_si(vm)

        reconfigure(si, "my-vm", cpus=4, submit=False)

        vm.ReconfigVM_Task.assert_not_called()

    def test_dry_run_output_contains_dry_run_tag(self, monkeypatch: Any, capsys: Any) -> None:
        si, _ = self._setup(monkeypatch)

        reconfigure(si, "my-vm", cpus=2, submit=False)

        assert "[DRY RUN]" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Submit happy paths — spec correctness
# ---------------------------------------------------------------------------


class TestSubmitHappyPaths:
    def _setup(
        self,
        monkeypatch: Any,
        disks: list[vim.vm.device.VirtualDisk] | None = None,
    ) -> tuple[MagicMock, MagicMock, MagicMock]:
        vm = _make_vm(disks=disks)
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        run_mock = MagicMock()
        monkeypatch.setattr("vcenter.reconfigure.run_task", run_mock)
        si = _make_si(vm)
        return si, vm, run_mock

    def test_cpu_only_submit_calls_reconfig_once(self, monkeypatch: Any) -> None:
        si, vm, run_mock = self._setup(monkeypatch)

        result = reconfigure(si, "my-vm", cpus=4, submit=True)

        vm.ReconfigVM_Task.assert_called_once()
        run_mock.assert_called_once()
        assert result.applied is True
        assert result.dry_run is False

    def test_cpu_only_spec_has_correct_numcpus(self, monkeypatch: Any) -> None:
        si, vm, _ = self._setup(monkeypatch)

        reconfigure(si, "my-vm", cpus=8, submit=True)

        spec = vm.ReconfigVM_Task.call_args.kwargs["spec"]
        assert spec.numCPUs == 8

    def test_memory_only_submit_spec_has_correct_memorymb(self, monkeypatch: Any) -> None:
        si, vm, _ = self._setup(monkeypatch)

        reconfigure(si, "my-vm", memory_mb=16384, submit=True)

        spec = vm.ReconfigVM_Task.call_args.kwargs["spec"]
        assert spec.memoryMB == 16384

    def test_grow_only_submit_spec_has_device_change(self, monkeypatch: Any) -> None:
        disk = _make_disk("Hard disk 1", 60)
        si, vm, _ = self._setup(monkeypatch, disks=[disk])

        reconfigure(si, "my-vm", grow_disk=("Hard disk 1", 120), submit=True)

        spec = vm.ReconfigVM_Task.call_args.kwargs["spec"]
        assert len(spec.deviceChange) == 1
        dc = spec.deviceChange[0]
        assert dc.operation == vim.vm.device.VirtualDeviceSpec.Operation.edit
        assert dc.device is disk

    def test_grow_disk_updates_capacity_in_kb(self, monkeypatch: Any) -> None:
        disk = _make_disk("Hard disk 1", 60)
        si, vm, _ = self._setup(monkeypatch, disks=[disk])

        reconfigure(si, "my-vm", grow_disk=("Hard disk 1", 120), submit=True)

        assert disk.capacityInKB == 120 * 1024 * 1024

    def test_combined_submit_spec_has_all_fields(self, monkeypatch: Any) -> None:
        """ONE ReconfigVM_Task carries numCPUs + memoryMB + deviceChange."""
        disk = _make_disk("Hard disk 1", 60)
        si, vm, run_mock = self._setup(monkeypatch, disks=[disk])

        reconfigure(
            si,
            "my-vm",
            cpus=4,
            memory_mb=8192,
            grow_disk=("Hard disk 1", 120),
            submit=True,
        )

        vm.ReconfigVM_Task.assert_called_once()
        run_mock.assert_called_once()
        spec = vm.ReconfigVM_Task.call_args.kwargs["spec"]
        assert spec.numCPUs == 4
        assert spec.memoryMB == 8192
        assert len(spec.deviceChange) == 1

    def test_submit_result_fields(self, monkeypatch: Any) -> None:
        si, vm, _ = self._setup(monkeypatch)

        result = reconfigure(si, "my-vm", cpus=2, memory_mb=4096, submit=True)

        assert result.dry_run is False
        assert result.applied is True
        assert result.name == "my-vm"
        assert result.cpus == 2
        assert result.memory_mb == 4096

    def test_run_task_receives_timeout(self, monkeypatch: Any) -> None:
        si, vm, run_mock = self._setup(monkeypatch)

        reconfigure(si, "my-vm", cpus=2, submit=True, timeout=300.0)

        _, kwargs = run_mock.call_args
        assert kwargs["timeout"] == 300.0

    def test_multiple_disks_matches_correct_one(self, monkeypatch: Any) -> None:
        disk1 = _make_disk("Hard disk 1", 40)
        disk2 = _make_disk("Hard disk 2", 80)
        si, vm, _ = self._setup(monkeypatch, disks=[disk1, disk2])

        reconfigure(si, "my-vm", grow_disk=("Hard disk 2", 160), submit=True)

        spec = vm.ReconfigVM_Task.call_args.kwargs["spec"]
        assert spec.deviceChange[0].device is disk2
        assert disk1.capacityInKB == 40 * 1024 * 1024  # untouched


# ---------------------------------------------------------------------------
# Submit fault handlers
# ---------------------------------------------------------------------------


class TestSubmitFaults:
    def _setup_for_fault(self, monkeypatch: Any, side_effect: Any) -> tuple[MagicMock, MagicMock]:
        vm = _make_vm()
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        run_mock = MagicMock(side_effect=side_effect)
        monkeypatch.setattr("vcenter.reconfigure.run_task", run_mock)
        si = _make_si(vm)
        return si, vm

    def test_task_error_raises_value_error(self, monkeypatch: Any) -> None:
        fault = TaskError("task failed", object())
        si, _ = self._setup_for_fault(monkeypatch, fault)

        with pytest.raises(ValueError, match="failed"):
            reconfigure(si, "my-vm", cpus=2, submit=True)

    def test_task_error_names_vm(self, monkeypatch: Any) -> None:
        fault = TaskError("boom", object())
        si, _ = self._setup_for_fault(monkeypatch, fault)

        with pytest.raises(ValueError) as exc_info:
            reconfigure(si, "my-vm", cpus=2, submit=True)

        assert "my-vm" in str(exc_info.value)

    def test_task_error_chained_cause(self, monkeypatch: Any) -> None:
        fault = TaskError("boom", object())
        si, _ = self._setup_for_fault(monkeypatch, fault)

        with pytest.raises(ValueError) as exc_info:
            reconfigure(si, "my-vm", cpus=2, submit=True)

        assert exc_info.value.__cause__ is fault

    def test_invalid_state_raises_value_error(self, monkeypatch: Any) -> None:
        fault = vim.fault.InvalidState()
        si, _ = self._setup_for_fault(monkeypatch, fault)

        with pytest.raises(ValueError, match="invalid VM state"):
            reconfigure(si, "my-vm", cpus=2, submit=True)

    def test_invalid_state_names_vm(self, monkeypatch: Any) -> None:
        fault = vim.fault.InvalidState()
        si, _ = self._setup_for_fault(monkeypatch, fault)

        with pytest.raises(ValueError) as exc_info:
            reconfigure(si, "my-vm", cpus=2, submit=True)

        assert "my-vm" in str(exc_info.value)

    def test_invalid_state_chained_cause(self, monkeypatch: Any) -> None:
        fault = vim.fault.InvalidState()
        si, _ = self._setup_for_fault(monkeypatch, fault)

        with pytest.raises(ValueError) as exc_info:
            reconfigure(si, "my-vm", cpus=2, submit=True)

        assert exc_info.value.__cause__ is fault

    def test_vim_fault_raises_value_error(self, monkeypatch: Any) -> None:
        # InsufficientResourcesFault is a VimFault but NOT an InvalidState subclass
        fault = vim.fault.InsufficientResourcesFault()
        si, _ = self._setup_for_fault(monkeypatch, fault)

        with pytest.raises(ValueError, match="vCenter fault"):
            reconfigure(si, "my-vm", cpus=2, submit=True)

    def test_vim_fault_names_vm(self, monkeypatch: Any) -> None:
        fault = vim.fault.InsufficientResourcesFault()
        si, _ = self._setup_for_fault(monkeypatch, fault)

        with pytest.raises(ValueError) as exc_info:
            reconfigure(si, "my-vm", cpus=2, submit=True)

        assert "my-vm" in str(exc_info.value)

    def test_vim_fault_chained_cause(self, monkeypatch: Any) -> None:
        fault = vim.fault.InsufficientResourcesFault()
        si, _ = self._setup_for_fault(monkeypatch, fault)

        with pytest.raises(ValueError) as exc_info:
            reconfigure(si, "my-vm", cpus=2, submit=True)

        assert exc_info.value.__cause__ is fault

    def test_generic_exception_raises_value_error(self, monkeypatch: Any) -> None:
        inner = RuntimeError("kaboom")
        si, _ = self._setup_for_fault(monkeypatch, inner)

        with pytest.raises(ValueError, match="kaboom"):
            reconfigure(si, "my-vm", cpus=2, submit=True)

    def test_generic_exception_chained_cause(self, monkeypatch: Any) -> None:
        inner = RuntimeError("kaboom")
        si, _ = self._setup_for_fault(monkeypatch, inner)

        with pytest.raises(ValueError) as exc_info:
            reconfigure(si, "my-vm", cpus=2, submit=True)

        assert exc_info.value.__cause__ is inner


# ---------------------------------------------------------------------------
# ReconfigureResult — dataclass invariants
# ---------------------------------------------------------------------------


class TestReconfigureResult:
    def test_is_frozen(self) -> None:
        result = ReconfigureResult(
            dry_run=True,
            name="vm",
            cpus=None,
            memory_mb=None,
            grow_disk=None,
            changes=[],
            applied=False,
        )
        with pytest.raises((TypeError, AttributeError)):
            result.dry_run = False

    def test_all_fields_accessible(self) -> None:
        result = ReconfigureResult(
            dry_run=False,
            name="prod-vm",
            cpus=4,
            memory_mb=8192,
            grow_disk=("Hard disk 1", 120),
            changes=["cpus: 4", "memory_mb: 8192", "grow disk 'Hard disk 1' -> 120 GiB"],
            applied=True,
        )
        assert result.dry_run is False
        assert result.name == "prod-vm"
        assert result.cpus == 4
        assert result.memory_mb == 8192
        assert result.grow_disk == ("Hard disk 1", 120)
        assert len(result.changes) == 3
        assert result.applied is True

    def test_optional_fields_can_be_none(self) -> None:
        result = ReconfigureResult(
            dry_run=True,
            name="vm",
            cpus=None,
            memory_mb=None,
            grow_disk=None,
            changes=["cpus: 2"],
            applied=False,
        )
        assert result.cpus is None
        assert result.memory_mb is None
        assert result.grow_disk is None


# ---------------------------------------------------------------------------
# _parse_grow_disk
# ---------------------------------------------------------------------------


class TestParseGrowDisk:
    def test_valid_simple_label(self) -> None:
        assert _parse_grow_disk("Hard disk 1:120") == ("Hard disk 1", 120)

    def test_valid_label_with_colon(self) -> None:
        """Label containing a colon is handled by rsplit."""
        assert _parse_grow_disk("a:b:50") == ("a:b", 50)

    def test_missing_colon_raises(self) -> None:
        import argparse

        with pytest.raises(argparse.ArgumentTypeError, match="format"):
            _parse_grow_disk("Hard disk 1-120")

    def test_non_integer_size_raises(self) -> None:
        import argparse

        with pytest.raises(argparse.ArgumentTypeError, match="integer"):
            _parse_grow_disk("Hard disk 1:big")

    def test_empty_label_raises(self) -> None:
        import argparse

        with pytest.raises(argparse.ArgumentTypeError, match="empty"):
            _parse_grow_disk(":120")

    def test_size_preserved_as_int(self) -> None:
        label, size = _parse_grow_disk("sdb:200")
        assert isinstance(size, int)
        assert size == 200


# ---------------------------------------------------------------------------
# _main CLI
# ---------------------------------------------------------------------------


def _fake_vcenter_session(si: Any):
    @contextmanager
    def _ctx(**kwargs: Any):
        yield si

    return _ctx


def _fake_result(*, dry_run: bool = True, applied: bool = False) -> ReconfigureResult:
    return ReconfigureResult(
        dry_run=dry_run,
        name="vm1",
        cpus=4,
        memory_mb=None,
        grow_disk=None,
        changes=["cpus: 4"],
        applied=applied,
    )


class TestMain:
    def _patch_session_and_reconfigure(
        self, monkeypatch: Any, result: ReconfigureResult
    ) -> MagicMock:
        si = MagicMock()
        monkeypatch.setattr("vcenter.reconfigure.vcenter_session", _fake_vcenter_session(si))
        reconfig_spy = MagicMock(return_value=result)
        monkeypatch.setattr("vcenter.reconfigure.reconfigure", reconfig_spy)
        return reconfig_spy

    # --- arg parsing ---

    def test_missing_name_raises_system_exit(self, monkeypatch: Any) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.reconfigure.vcenter_session", _fake_vcenter_session(si))
        monkeypatch.setattr("vcenter.reconfigure.reconfigure", MagicMock())

        with pytest.raises(SystemExit):
            _main([])

    def test_cpus_passed_through(self, monkeypatch: Any) -> None:
        spy = self._patch_session_and_reconfigure(monkeypatch, _fake_result())

        _main(["--name", "vm1", "--cpus", "8"])

        _, kwargs = spy.call_args
        assert kwargs["cpus"] == 8

    def test_memory_mb_passed_through(self, monkeypatch: Any) -> None:
        spy = self._patch_session_and_reconfigure(monkeypatch, _fake_result())

        _main(["--name", "vm1", "--memory-mb", "16384"])

        _, kwargs = spy.call_args
        assert kwargs["memory_mb"] == 16384

    def test_grow_disk_parsed_and_passed(self, monkeypatch: Any) -> None:
        spy = self._patch_session_and_reconfigure(monkeypatch, _fake_result())

        _main(["--name", "vm1", "--grow-disk", "Hard disk 1:120"])

        _, kwargs = spy.call_args
        assert kwargs["grow_disk"] == ("Hard disk 1", 120)

    def test_malformed_grow_disk_raises_system_exit(self, monkeypatch: Any) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.reconfigure.vcenter_session", _fake_vcenter_session(si))

        with pytest.raises(SystemExit):
            _main(["--name", "vm1", "--grow-disk", "nocolon"])

    # --- dry-run default ---

    def test_dry_run_default_submit_false(self, monkeypatch: Any) -> None:
        spy = self._patch_session_and_reconfigure(monkeypatch, _fake_result())

        rc = _main(["--name", "vm1", "--cpus", "4"])

        assert rc == 0
        _, kwargs = spy.call_args
        assert kwargs["submit"] is False

    # --- --submit passes through ---

    def test_submit_flag_passed_to_reconfigure(self, monkeypatch: Any) -> None:
        spy = self._patch_session_and_reconfigure(
            monkeypatch, _fake_result(dry_run=False, applied=True)
        )
        # Bypass safety guard — vm1 is unclassified; guard is tested separately.
        monkeypatch.setattr("vcenter.reconfigure.run_safety_check", MagicMock())

        rc = _main(["--name", "vm1", "--cpus", "4", "--submit"])

        assert rc == 0
        _, kwargs = spy.call_args
        assert kwargs["submit"] is True

    # --- human output ---

    def test_dry_run_output_contains_dry_run_tag(self, monkeypatch: Any, capsys: Any) -> None:
        self._patch_session_and_reconfigure(monkeypatch, _fake_result(dry_run=True))
        # Bypass safety guard — dry-run but avoid printing [SAFETY] line in test output.
        monkeypatch.setattr("vcenter.reconfigure.run_safety_check", MagicMock())

        _main(["--name", "vm1", "--cpus", "4"])

        assert "[DRY RUN]" in capsys.readouterr().out

    def test_submit_output_contains_reconfigured_tag(self, monkeypatch: Any, capsys: Any) -> None:
        self._patch_session_and_reconfigure(monkeypatch, _fake_result(dry_run=False, applied=True))
        # Bypass safety guard — vm1 is unclassified; guard is tested separately.
        monkeypatch.setattr("vcenter.reconfigure.run_safety_check", MagicMock())

        _main(["--name", "vm1", "--cpus", "4", "--submit"])

        assert "[RECONFIGURED]" in capsys.readouterr().out

    # --- --json output ---

    def test_json_output_mode(self, monkeypatch: Any, capsys: Any) -> None:
        self._patch_session_and_reconfigure(monkeypatch, _fake_result())

        _main(["--name", "vm1", "--cpus", "4", "--json"])

        out = capsys.readouterr().out
        payload = json.loads(out)
        assert payload["name"] == "vm1"
        assert isinstance(payload["applied"], bool)

    def test_json_output_is_machine_readable(self, monkeypatch: Any, capsys: Any) -> None:
        result = ReconfigureResult(
            dry_run=True,
            name="vm1",
            cpus=4,
            memory_mb=8192,
            grow_disk=("Hard disk 1", 120),
            changes=["cpus: 4", "memory_mb: 8192"],
            applied=False,
        )
        self._patch_session_and_reconfigure(monkeypatch, result)

        _main(["--name", "vm1", "--cpus", "4", "--json"])

        payload = json.loads(capsys.readouterr().out)
        assert payload["cpus"] == 4
        assert payload["memory_mb"] == 8192
        # grow_disk is a tuple → serialised as a list by dataclasses.asdict
        assert payload["grow_disk"] == ["Hard disk 1", 120]


# ---------------------------------------------------------------------------
# --json contract: stdout must be a single line of valid JSON, and nothing
# else — no [PREFLIGHT]/[DRY RUN] banner leaking from reconfigure() itself.
# ---------------------------------------------------------------------------


class TestJsonContract:
    def _setup(self, monkeypatch: Any) -> MagicMock:
        vm = _make_vm()
        monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
        si = _make_si(vm)
        monkeypatch.setattr("vcenter.reconfigure.vcenter_session", _fake_vcenter_session(si))
        return si

    def test_ro_preflight_json_stdout_is_single_json_line(
        self, monkeypatch: Any, capsys: Any
    ) -> None:
        self._setup(monkeypatch)

        rc = _main(["--name", "vm1", "--cpus", "4", "--json", "--ro"])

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

        rc = _main(["--name", "vm1", "--cpus", "4", "--json"])

        assert rc == 0
        out = capsys.readouterr().out
        lines = out.strip("\n").splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["dry_run"] is True

    def test_value_error_returns_1_plain(self, monkeypatch: Any, capsys: Any) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.reconfigure.vcenter_session", _fake_vcenter_session(si))
        monkeypatch.setattr(
            "vcenter.reconfigure.reconfigure",
            MagicMock(side_effect=ValueError("VM 'x' not found")),
        )

        rc = _main(["--name", "x", "--cpus", "4"])

        assert rc == 1
        assert "error: VM 'x' not found" in capsys.readouterr().out

    def test_value_error_returns_1_json(self, monkeypatch: Any, capsys: Any) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.reconfigure.vcenter_session", _fake_vcenter_session(si))
        monkeypatch.setattr(
            "vcenter.reconfigure.reconfigure",
            MagicMock(side_effect=ValueError("VM 'x' not found")),
        )

        rc = _main(["--name", "x", "--cpus", "4", "--json"])

        assert rc == 1
        out = capsys.readouterr().out
        lines = out.strip("\n").splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["error"] == "VM 'x' not found"


# ---------------------------------------------------------------------------
# Guard enforcement boundary — vcenter_session not entered when guard denies
# ---------------------------------------------------------------------------


def test_reconfigure_off_limits_submit_exit4_no_session(monkeypatch: Any, tmp_path: Any) -> None:
    """Off-limits VM with --submit must return 4 and never open a vCenter session."""
    cfg = tmp_path / "safety.yaml"
    cfg.write_text("version: 1\nvalidation_test_patterns: []\nowned: {}\n")

    session_spy = MagicMock()
    monkeypatch.setattr("vcenter.reconfigure.vcenter_session", session_spy)

    rc = _main(
        [
            "--name",
            "unclassified-vm",
            "--cpus",
            "4",
            "--submit",
            "--safety-config",
            str(cfg),
        ]
    )

    assert rc == 4
    session_spy.assert_not_called()


# ---------------------------------------------------------------------------
# Shares and memory reservation
# ---------------------------------------------------------------------------


def _shares_setup(monkeypatch: Any) -> tuple[MagicMock, MagicMock]:
    vm = _make_vm()
    monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
    monkeypatch.setattr("vcenter.reconfigure.run_task", MagicMock())
    return _make_si(vm), vm


def test_cpu_shares_sets_custom_allocation(monkeypatch: Any) -> None:
    si, vm = _shares_setup(monkeypatch)

    result = reconfigure(si, "my-vm", cpu_shares=500, submit=True)

    spec = vm.ReconfigVM_Task.call_args.kwargs["spec"]
    assert isinstance(spec.cpuAllocation, vim.ResourceAllocationInfo)
    assert spec.cpuAllocation.shares.level == "custom"
    assert spec.cpuAllocation.shares.shares == 500
    assert result.cpu_shares == 500
    assert "cpu_shares: custom 500" in result.changes


def test_mem_shares_and_reservation_merge(monkeypatch: Any) -> None:
    si, vm = _shares_setup(monkeypatch)

    result = reconfigure(si, "my-vm", mem_shares=2048, mem_reservation_mb=65536, submit=True)

    spec = vm.ReconfigVM_Task.call_args.kwargs["spec"]
    assert isinstance(spec.memoryAllocation, vim.ResourceAllocationInfo)
    assert spec.memoryAllocation.shares.level == "custom"
    assert spec.memoryAllocation.shares.shares == 2048
    assert spec.memoryAllocation.reservation == 65536
    assert "mem_shares: custom 2048" in result.changes
    assert "mem_reservation_mb: 65536" in result.changes


def test_mem_reservation_zero_allowed(monkeypatch: Any) -> None:
    si, vm = _shares_setup(monkeypatch)

    result = reconfigure(si, "my-vm", mem_reservation_mb=0, submit=True)

    spec = vm.ReconfigVM_Task.call_args.kwargs["spec"]
    assert spec.memoryAllocation.reservation == 0
    assert "mem_reservation_mb: 0" in result.changes
    assert result.mem_reservation_mb == 0


@pytest.mark.parametrize("kwarg", ["cpu_shares", "mem_shares"])
def test_zero_shares_raises(monkeypatch: Any, kwarg: str) -> None:
    kwargs: dict[str, Any] = {kwarg: 0}
    si, _ = _shares_setup(monkeypatch)

    with pytest.raises(ValueError, match="my-vm"):
        reconfigure(si, "my-vm", **kwargs)


def test_negative_reservation_raises(monkeypatch: Any) -> None:
    si, _ = _shares_setup(monkeypatch)

    with pytest.raises(ValueError, match="my-vm"):
        reconfigure(si, "my-vm", mem_reservation_mb=-1)


def test_shares_only_counts_as_a_change(monkeypatch: Any) -> None:
    si, _ = _shares_setup(monkeypatch)

    result = reconfigure(si, "my-vm", mem_shares=100)

    assert result.dry_run is True
    assert result.changes == ["mem_shares: custom 100"]


def test_nothing_error_lists_new_flags(monkeypatch: Any) -> None:
    si, _ = _shares_setup(monkeypatch)

    with pytest.raises(ValueError, match="--mem-reservation-mb"):
        reconfigure(si, "my-vm")


def test_cli_flags_parse(monkeypatch: Any, capsys: Any) -> None:
    vm = _make_vm()
    monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
    monkeypatch.setattr("vcenter.reconfigure.vcenter_session", _fake_vcenter_session(_make_si(vm)))

    rc = _main(
        [
            "--name",
            "x",
            "--cpu-shares",
            "500",
            "--mem-shares",
            "2048",
            "--mem-reservation-mb",
            "0",
            "--json",
        ]
    )

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["cpu_shares"] == 500
    assert payload["mem_shares"] == 2048
    assert payload["mem_reservation_mb"] == 0


def test_human_line_shows_shares_and_reservation(monkeypatch: Any, capsys: Any) -> None:
    vm = _make_vm()
    monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
    monkeypatch.setattr("vcenter.reconfigure.vcenter_session", _fake_vcenter_session(_make_si(vm)))
    monkeypatch.setattr("vcenter.reconfigure.run_safety_check", MagicMock())

    rc = _main(
        ["--name", "x", "--cpu-shares", "500", "--mem-shares", "2048", "--mem-reservation-mb", "0"]
    )

    assert rc == 0
    out = capsys.readouterr().out
    assert "cpu_shares=500" in out
    assert "mem_shares=2048" in out
    assert "mem_reservation_mb=0" in out


def test_current_cpu_and_memory_are_not_reported_as_applied(monkeypatch: Any) -> None:
    vm = _make_vm()
    vm.config.hardware.numCPU = 4
    vm.config.hardware.memoryMB = 8192
    monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
    monkeypatch.setattr("vcenter.reconfigure.run_task", MagicMock())

    result = reconfigure(_make_si(vm), "my-vm", cpus=4, memory_mb=8192, submit=True)

    assert result.applied is False
    assert result.changes == []
    vm.ReconfigVM_Task.assert_not_called()


def test_only_the_changed_value_reaches_the_config_spec(monkeypatch: Any) -> None:
    vm = _make_vm()
    vm.config.hardware.numCPU = 4
    vm.config.hardware.memoryMB = 8192
    monkeypatch.setattr("vcenter.reconfigure.find_vm", lambda c, n: vm)
    monkeypatch.setattr("vcenter.reconfigure.run_task", MagicMock())

    result = reconfigure(_make_si(vm), "my-vm", cpus=4, memory_mb=4096, submit=True)

    spec = vm.ReconfigVM_Task.call_args.kwargs["spec"]
    assert spec.numCPUs is None
    assert spec.memoryMB == 4096
    assert result.applied is True
