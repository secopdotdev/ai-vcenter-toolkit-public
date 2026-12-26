"""Hermetic tests for vcenter.destroy — no live vCenter required."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, call

import pytest
from pyVmomi import vim

from vcenter.destroy import DestroyResult, _main, destroy
from vcenter.guest import sshconfig
from vcenter.guest.keys import ensure_keypair
from vcenter.tasks import TaskTimeout

pytestmark = pytest.mark.usefixtures("library_safety_config")


@pytest.fixture(autouse=True)
def _temp_home(monkeypatch: Any, tmp_path: Path) -> None:
    """A live destroy edits ~/.ssh and ~/.vcenter-creds; never the real ones here."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))


# ---------------------------------------------------------------------------
# Helpers — fake si / vm
# ---------------------------------------------------------------------------


def _make_si(vm_obj: Any) -> MagicMock:
    """Return a fake ServiceInstance whose content.find_vm resolves to *vm_obj*.

    Note: find_vm is patched at the module level; RetrieveContent only needs to
    return a recognisable fake content object.
    """
    si = MagicMock()
    si.RetrieveContent.return_value = MagicMock()
    return si


def _make_vm(power_state: Any) -> MagicMock:
    """Return a fake VirtualMachine with a real power-state enum value."""
    vm = MagicMock()
    vm.runtime.powerState = power_state
    return vm


# Convenience shorthands for the three power states we test
_POWERED_ON = vim.VirtualMachinePowerState.poweredOn  # type: ignore[attr-defined]
_POWERED_OFF = vim.VirtualMachinePowerState.poweredOff  # type: ignore[attr-defined]
_SUSPENDED = vim.VirtualMachinePowerState.suspended  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Missing VM → ValueError, no tasks
# ---------------------------------------------------------------------------


class TestMissingVM:
    def test_missing_vm_raises_value_error(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: None)
        si = _make_si(None)

        with pytest.raises(ValueError, match="not found"):
            destroy(si, "ghost-vm")

    def test_missing_vm_names_the_vm(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: None)
        si = _make_si(None)

        with pytest.raises(ValueError, match="ghost-vm"):
            destroy(si, "ghost-vm")

    def test_missing_vm_no_task_calls(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: None)
        wait_mock = MagicMock()
        monkeypatch.setattr("vcenter.destroy.run_task", wait_mock)
        si = _make_si(None)

        with pytest.raises(ValueError):
            destroy(si, "ghost-vm")

        wait_mock.assert_not_called()


# ---------------------------------------------------------------------------
# Powered-OFF VM dry-run
# ---------------------------------------------------------------------------


class TestPoweredOffDryRun:
    def test_dry_run_returns_dry_run_true(self, monkeypatch: Any) -> None:
        vm = _make_vm(_POWERED_OFF)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.destroy.run_task", MagicMock())
        si = _make_si(vm)

        result = destroy(si, "my-vm", submit=False)

        assert result.dry_run is True

    def test_dry_run_result_fields(self, monkeypatch: Any) -> None:
        vm = _make_vm(_POWERED_OFF)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.destroy.run_task", MagicMock())
        si = _make_si(vm)

        result = destroy(si, "my-vm", submit=False)

        assert result.name == "my-vm"
        assert result.was_powered_on is False
        assert result.powered_off is False
        assert result.destroyed is False

    def test_dry_run_no_task_calls(self, monkeypatch: Any) -> None:
        vm = _make_vm(_POWERED_OFF)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.destroy.run_task", MagicMock())
        si = _make_si(vm)

        destroy(si, "my-vm", submit=False)

        vm.Destroy_Task.assert_not_called()
        vm.PowerOffVM_Task.assert_not_called()


# ---------------------------------------------------------------------------
# Powered-OFF VM submit
# ---------------------------------------------------------------------------


class TestPoweredOffSubmit:
    def test_submit_destroys_vm(self, monkeypatch: Any) -> None:
        vm = _make_vm(_POWERED_OFF)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        wait_mock = MagicMock()
        monkeypatch.setattr("vcenter.destroy.run_task", wait_mock)
        si = _make_si(vm)

        result = destroy(si, "my-vm", submit=True)

        vm.Destroy_Task.assert_called_once()
        assert result.destroyed is True

    def test_submit_does_not_power_off(self, monkeypatch: Any) -> None:
        vm = _make_vm(_POWERED_OFF)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.destroy.run_task", MagicMock())
        si = _make_si(vm)

        result = destroy(si, "my-vm", submit=True)

        vm.PowerOffVM_Task.assert_not_called()
        assert result.powered_off is False

    def test_submit_returns_dry_run_false(self, monkeypatch: Any) -> None:
        vm = _make_vm(_POWERED_OFF)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.destroy.run_task", MagicMock())
        si = _make_si(vm)

        result = destroy(si, "my-vm", submit=True)

        assert result.dry_run is False
        assert result.was_powered_on is False


# ---------------------------------------------------------------------------
# Powered-ON VM without force — refused in BOTH modes
# ---------------------------------------------------------------------------


class TestPoweredOnNoForce:
    @pytest.mark.parametrize("submit", [False, True])
    def test_raises_value_error(self, monkeypatch: Any, submit: bool) -> None:
        vm = _make_vm(_POWERED_ON)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        wait_mock = MagicMock()
        monkeypatch.setattr("vcenter.destroy.run_task", wait_mock)
        si = _make_si(vm)

        with pytest.raises(ValueError, match="--force"):
            destroy(si, "live-vm", submit=submit, force=False)

    @pytest.mark.parametrize("submit", [False, True])
    def test_no_task_calls(self, monkeypatch: Any, submit: bool) -> None:
        vm = _make_vm(_POWERED_ON)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        wait_mock = MagicMock()
        monkeypatch.setattr("vcenter.destroy.run_task", wait_mock)
        si = _make_si(vm)

        with pytest.raises(ValueError):
            destroy(si, "live-vm", submit=submit, force=False)

        wait_mock.assert_not_called()
        vm.PowerOffVM_Task.assert_not_called()
        vm.Destroy_Task.assert_not_called()


# ---------------------------------------------------------------------------
# Powered-ON VM WITH force, submit=True
# ---------------------------------------------------------------------------


class TestPoweredOnForceSubmit:
    def test_power_off_then_destroy_called(self, monkeypatch: Any) -> None:
        vm = _make_vm(_POWERED_ON)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.destroy.run_task", MagicMock())
        si = _make_si(vm)

        result = destroy(si, "live-vm", submit=True, force=True)

        vm.PowerOffVM_Task.assert_called_once()
        vm.Destroy_Task.assert_called_once()
        assert result.powered_off is True
        assert result.destroyed is True
        assert result.was_powered_on is True
        assert result.dry_run is False

    def test_power_off_called_before_destroy(self, monkeypatch: Any) -> None:
        """PowerOffVM_Task must be issued before Destroy_Task."""
        vm = _make_vm(_POWERED_ON)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.destroy.run_task", MagicMock())
        si = _make_si(vm)

        destroy(si, "live-vm", submit=True, force=True)

        # mock_calls captures attribute reads only when they're calls; task method
        # calls appear as call.PowerOffVM_Task() and call.Destroy_Task()
        task_calls = [c for c in vm.mock_calls if "Task" in str(c)]
        assert task_calls == [call.PowerOffVM_Task(), call.Destroy_Task()]


# ---------------------------------------------------------------------------
# Powered-ON VM WITH force, submit=False (dry-run preview — no mutation)
# ---------------------------------------------------------------------------


class TestPoweredOnForceDryRun:
    def test_returns_dry_run_true(self, monkeypatch: Any) -> None:
        vm = _make_vm(_POWERED_ON)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.destroy.run_task", MagicMock())
        si = _make_si(vm)

        result = destroy(si, "live-vm", submit=False, force=True)

        assert result.dry_run is True

    def test_result_fields_no_mutation(self, monkeypatch: Any) -> None:
        vm = _make_vm(_POWERED_ON)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.destroy.run_task", MagicMock())
        si = _make_si(vm)

        result = destroy(si, "live-vm", submit=False, force=True)

        assert result.was_powered_on is True
        assert result.powered_off is False  # preview only — no actual power-off
        assert result.destroyed is False

    def test_no_task_calls(self, monkeypatch: Any) -> None:
        vm = _make_vm(_POWERED_ON)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        wait_mock = MagicMock()
        monkeypatch.setattr("vcenter.destroy.run_task", wait_mock)
        si = _make_si(vm)

        destroy(si, "live-vm", submit=False, force=True)

        wait_mock.assert_not_called()
        vm.PowerOffVM_Task.assert_not_called()
        vm.Destroy_Task.assert_not_called()


# ---------------------------------------------------------------------------
# Suspended VM — treated as non-poweredOff; requires --force
# ---------------------------------------------------------------------------


class TestSuspendedVM:
    """A suspended VM is not poweredOff, so it must require force=True."""

    @pytest.mark.parametrize("submit", [False, True])
    def test_suspended_without_force_raises_value_error(
        self, monkeypatch: Any, submit: bool
    ) -> None:
        vm = _make_vm(_SUSPENDED)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.destroy.run_task", MagicMock())
        si = _make_si(vm)

        with pytest.raises(ValueError, match="--force"):
            destroy(si, "suspended-vm", submit=submit, force=False)

    @pytest.mark.parametrize("submit", [False, True])
    def test_suspended_without_force_no_task_calls(self, monkeypatch: Any, submit: bool) -> None:
        vm = _make_vm(_SUSPENDED)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        wait_mock = MagicMock()
        monkeypatch.setattr("vcenter.destroy.run_task", wait_mock)
        si = _make_si(vm)

        with pytest.raises(ValueError):
            destroy(si, "suspended-vm", submit=submit, force=False)

        wait_mock.assert_not_called()
        vm.PowerOffVM_Task.assert_not_called()
        vm.Destroy_Task.assert_not_called()

    def test_suspended_with_force_submit_powers_off_then_destroys(self, monkeypatch: Any) -> None:
        """Force+submit on a suspended VM: PowerOffVM_Task then Destroy_Task."""
        vm = _make_vm(_SUSPENDED)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.destroy.run_task", MagicMock())
        si = _make_si(vm)

        result = destroy(si, "suspended-vm", submit=True, force=True)

        vm.PowerOffVM_Task.assert_called_once()
        vm.Destroy_Task.assert_called_once()
        assert result.powered_off is True
        assert result.destroyed is True
        assert result.was_powered_on is True
        assert result.dry_run is False

    def test_suspended_with_force_dry_run_returns_dry_run_true(self, monkeypatch: Any) -> None:
        """Force + dry-run on suspended: preview only, no mutation."""
        vm = _make_vm(_SUSPENDED)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        wait_mock = MagicMock()
        monkeypatch.setattr("vcenter.destroy.run_task", wait_mock)
        si = _make_si(vm)

        result = destroy(si, "suspended-vm", submit=False, force=True)

        assert result.dry_run is True
        assert result.was_powered_on is True
        assert result.powered_off is False
        assert result.destroyed is False
        wait_mock.assert_not_called()
        vm.PowerOffVM_Task.assert_not_called()
        vm.Destroy_Task.assert_not_called()


# ---------------------------------------------------------------------------
# DestroyResult — dataclass invariants
# ---------------------------------------------------------------------------


class TestDestroyResult:
    def test_is_frozen_dataclass(self) -> None:
        result = DestroyResult(
            dry_run=True,
            name="vm",
            was_powered_on=False,
            powered_off=False,
            destroyed=False,
        )
        with pytest.raises((TypeError, AttributeError)):
            result.dry_run = False  # type: ignore[misc]

    def test_fields_accessible(self) -> None:
        result = DestroyResult(
            dry_run=False,
            name="prod-vm",
            was_powered_on=True,
            powered_off=True,
            destroyed=True,
        )
        assert result.dry_run is False
        assert result.name == "prod-vm"
        assert result.was_powered_on is True
        assert result.powered_off is True
        assert result.destroyed is True


# ---------------------------------------------------------------------------
# SUBMIT fault handlers — PowerOffVM_Task faults
# ---------------------------------------------------------------------------


class TestSubmitPowerOffFaults:
    """WaitForTask raised during PowerOffVM_Task path must produce ValueError."""

    def _setup_powered_on(
        self, monkeypatch: Any, wait_side_effect: Any
    ) -> tuple[MagicMock, MagicMock]:
        """Return (si, vm) wired up for submit+force on a powered-ON vm,
        with WaitForTask patched to raise *wait_side_effect*."""
        vm = _make_vm(_POWERED_ON)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        monkeypatch.setattr(
            "vcenter.destroy.run_task",
            MagicMock(side_effect=wait_side_effect),
        )
        si = _make_si(vm)
        return si, vm

    def test_invalid_power_state_raises_value_error(self, monkeypatch: Any) -> None:
        fault = vim.fault.InvalidPowerState()
        si, vm = self._setup_powered_on(monkeypatch, fault)

        with pytest.raises(ValueError, match="power state is invalid"):
            destroy(si, "live-vm", submit=True, force=True)

    def test_invalid_power_state_names_vm(self, monkeypatch: Any) -> None:
        fault = vim.fault.InvalidPowerState()
        si, vm = self._setup_powered_on(monkeypatch, fault)

        with pytest.raises(ValueError) as exc_info:
            destroy(si, "live-vm", submit=True, force=True)

        assert "live-vm" in str(exc_info.value)

    def test_invalid_power_state_chained_cause(self, monkeypatch: Any) -> None:
        fault = vim.fault.InvalidPowerState()
        si, vm = self._setup_powered_on(monkeypatch, fault)

        with pytest.raises(ValueError) as exc_info:
            destroy(si, "live-vm", submit=True, force=True)

        assert exc_info.value.__cause__ is fault

    def test_invalid_power_state_no_destroy_called(self, monkeypatch: Any) -> None:
        """Power-off fault must short-circuit before Destroy_Task."""
        fault = vim.fault.InvalidPowerState()
        si, vm = self._setup_powered_on(monkeypatch, fault)

        with pytest.raises(ValueError):
            destroy(si, "live-vm", submit=True, force=True)

        vm.Destroy_Task.assert_not_called()

    def test_invalid_state_raises_value_error(self, monkeypatch: Any) -> None:
        fault = vim.fault.InvalidState()
        si, vm = self._setup_powered_on(monkeypatch, fault)

        with pytest.raises(ValueError, match="invalid VM state"):
            destroy(si, "live-vm", submit=True, force=True)

    def test_invalid_state_names_vm(self, monkeypatch: Any) -> None:
        fault = vim.fault.InvalidState()
        si, vm = self._setup_powered_on(monkeypatch, fault)

        with pytest.raises(ValueError) as exc_info:
            destroy(si, "live-vm", submit=True, force=True)

        assert "live-vm" in str(exc_info.value)

    def test_invalid_state_no_destroy_called(self, monkeypatch: Any) -> None:
        fault = vim.fault.InvalidState()
        si, vm = self._setup_powered_on(monkeypatch, fault)

        with pytest.raises(ValueError):
            destroy(si, "live-vm", submit=True, force=True)

        vm.Destroy_Task.assert_not_called()

    def test_generic_runtime_error_raises_value_error(self, monkeypatch: Any) -> None:
        si, vm = self._setup_powered_on(monkeypatch, RuntimeError("boom"))

        with pytest.raises(ValueError, match="boom"):
            destroy(si, "live-vm", submit=True, force=True)

    def test_generic_runtime_error_names_vm(self, monkeypatch: Any) -> None:
        si, vm = self._setup_powered_on(monkeypatch, RuntimeError("boom"))

        with pytest.raises(ValueError) as exc_info:
            destroy(si, "live-vm", submit=True, force=True)

        assert "live-vm" in str(exc_info.value)

    def test_generic_runtime_error_chained_cause(self, monkeypatch: Any) -> None:
        inner = RuntimeError("boom")
        si, vm = self._setup_powered_on(monkeypatch, inner)

        with pytest.raises(ValueError) as exc_info:
            destroy(si, "live-vm", submit=True, force=True)

        assert exc_info.value.__cause__ is inner

    def test_generic_runtime_error_no_destroy_called(self, monkeypatch: Any) -> None:
        si, vm = self._setup_powered_on(monkeypatch, RuntimeError("boom"))

        with pytest.raises(ValueError):
            destroy(si, "live-vm", submit=True, force=True)

        vm.Destroy_Task.assert_not_called()


# ---------------------------------------------------------------------------
# SUBMIT fault handlers — Destroy_Task faults (powered-OFF VM)
# ---------------------------------------------------------------------------


class TestSubmitDestroyFaults:
    """WaitForTask raised during Destroy_Task path must produce ValueError.

    Use a powered-OFF VM so the power-off path is skipped; WaitForTask is
    called exactly once (the destroy call), so a flat side_effect works.
    """

    def _setup_powered_off(
        self, monkeypatch: Any, wait_side_effect: Any
    ) -> tuple[MagicMock, MagicMock]:
        vm = _make_vm(_POWERED_OFF)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        monkeypatch.setattr(
            "vcenter.destroy.run_task",
            MagicMock(side_effect=wait_side_effect),
        )
        si = _make_si(vm)
        return si, vm

    def test_destroy_invalid_state_raises_value_error(self, monkeypatch: Any) -> None:
        fault = vim.fault.InvalidState()
        si, vm = self._setup_powered_off(monkeypatch, fault)

        with pytest.raises(ValueError, match="Destroy failed"):
            destroy(si, "off-vm", submit=True)

    def test_destroy_invalid_state_names_vm(self, monkeypatch: Any) -> None:
        fault = vim.fault.InvalidState()
        si, vm = self._setup_powered_off(monkeypatch, fault)

        with pytest.raises(ValueError) as exc_info:
            destroy(si, "off-vm", submit=True)

        assert "off-vm" in str(exc_info.value)

    def test_destroy_invalid_state_chained_cause(self, monkeypatch: Any) -> None:
        fault = vim.fault.InvalidState()
        si, vm = self._setup_powered_off(monkeypatch, fault)

        with pytest.raises(ValueError) as exc_info:
            destroy(si, "off-vm", submit=True)

        assert exc_info.value.__cause__ is fault

    def test_destroy_generic_exception_raises_value_error(self, monkeypatch: Any) -> None:
        si, vm = self._setup_powered_off(monkeypatch, Exception("kaboom"))

        with pytest.raises(ValueError, match="Destroy task"):
            destroy(si, "off-vm", submit=True)

    def test_destroy_generic_exception_names_vm(self, monkeypatch: Any) -> None:
        si, vm = self._setup_powered_off(monkeypatch, Exception("kaboom"))

        with pytest.raises(ValueError) as exc_info:
            destroy(si, "off-vm", submit=True)

        assert "off-vm" in str(exc_info.value)

    def test_destroy_generic_exception_chained_cause(self, monkeypatch: Any) -> None:
        inner = Exception("kaboom")
        si, vm = self._setup_powered_off(monkeypatch, inner)

        with pytest.raises(ValueError) as exc_info:
            destroy(si, "off-vm", submit=True)

        assert exc_info.value.__cause__ is inner


# ---------------------------------------------------------------------------
# _main CLI
# ---------------------------------------------------------------------------


class TestMain:
    """Hermetic CLI tests — patch vcenter_session and destroy."""

    def _make_session_patch(self, monkeypatch: Any, si: Any) -> None:
        """Patch vcenter_session as a contextmanager yielding *si*."""
        from contextlib import contextmanager

        @contextmanager
        def _fake_session(**kwargs: Any) -> Any:
            yield si

        monkeypatch.setattr("vcenter.destroy.vcenter_session", _fake_session)

    def _make_vault_patch(self, monkeypatch: Any, vault: Any) -> None:
        """Patch guest_vault as a contextmanager yielding *vault*."""
        from contextlib import contextmanager

        @contextmanager
        def _fake_guest_vault(role: str) -> Any:
            yield vault

        monkeypatch.setattr("vcenter.destroy.guest_vault", _fake_guest_vault)

    def test_dry_run_default_submit_false(self, monkeypatch: Any) -> None:
        """--name only → destroy called with submit=False."""
        si = MagicMock()
        self._make_session_patch(monkeypatch, si)
        destroy_spy = MagicMock(
            return_value=DestroyResult(
                dry_run=True,
                name="vm1",
                was_powered_on=False,
                powered_off=False,
                destroyed=False,
            )
        )
        monkeypatch.setattr("vcenter.destroy.destroy", destroy_spy)

        rc = _main(["--name", "vm1"])

        assert rc == 0
        destroy_spy.assert_called_once()
        _, kwargs = destroy_spy.call_args
        assert kwargs["submit"] is False

    def test_dry_run_output_contains_dry_run_tag(self, monkeypatch: Any, capsys: Any) -> None:
        si = MagicMock()
        self._make_session_patch(monkeypatch, si)
        monkeypatch.setattr(
            "vcenter.destroy.destroy",
            MagicMock(
                return_value=DestroyResult(
                    dry_run=True,
                    name="vm1",
                    was_powered_on=False,
                    powered_off=False,
                    destroyed=False,
                )
            ),
        )

        _main(["--name", "vm1"])

        out = capsys.readouterr().out
        assert "[DRY RUN]" in out

    def test_submit_flag_passed_to_destroy(self, monkeypatch: Any) -> None:
        si = MagicMock()
        self._make_session_patch(monkeypatch, si)
        vault = MagicMock()
        self._make_vault_patch(monkeypatch, vault)
        destroy_spy = MagicMock(
            return_value=DestroyResult(
                dry_run=False,
                name="vm1",
                was_powered_on=False,
                powered_off=False,
                destroyed=True,
            )
        )
        monkeypatch.setattr("vcenter.destroy.destroy", destroy_spy)
        monkeypatch.setattr("vcenter.destroy.run_safety_check", MagicMock())

        rc = _main(["--name", "vm1", "--submit"])

        assert rc == 0
        _, kwargs = destroy_spy.call_args
        assert kwargs["submit"] is True
        vault.delete.assert_called_once_with("vm1")

    def test_force_flag_passed_to_destroy(self, monkeypatch: Any) -> None:
        si = MagicMock()
        self._make_session_patch(monkeypatch, si)
        vault = MagicMock()
        self._make_vault_patch(monkeypatch, vault)
        destroy_spy = MagicMock(
            return_value=DestroyResult(
                dry_run=False,
                name="vm1",
                was_powered_on=True,
                powered_off=True,
                destroyed=True,
            )
        )
        monkeypatch.setattr("vcenter.destroy.destroy", destroy_spy)
        # Bypass safety guard — vm1 is unclassified; guard is tested separately.
        monkeypatch.setattr("vcenter.destroy.run_safety_check", MagicMock())

        rc = _main(["--name", "vm1", "--submit", "--force"])

        assert rc == 0
        _, kwargs = destroy_spy.call_args
        assert kwargs["submit"] is True
        assert kwargs["force"] is True
        vault.delete.assert_called_once_with("vm1")

    def test_missing_name_raises_system_exit(self, monkeypatch: Any) -> None:
        """argparse must reject a call with no --name → SystemExit."""
        si = MagicMock()
        self._make_session_patch(monkeypatch, si)
        monkeypatch.setattr("vcenter.destroy.destroy", MagicMock())

        with pytest.raises(SystemExit):
            _main([])

    def test_value_error_from_destroy_returns_1_no_traceback(
        self, monkeypatch: Any, capsys: Any
    ) -> None:
        """A ValueError (e.g. VM not found) must be caught, not a bare traceback."""
        si = MagicMock()
        self._make_session_patch(monkeypatch, si)
        monkeypatch.setattr(
            "vcenter.destroy.destroy",
            MagicMock(side_effect=ValueError("VM 'ghost' not found")),
        )

        rc = _main(["--name", "ghost"])

        assert rc == 1
        assert "error: VM 'ghost' not found" in capsys.readouterr().out

    def test_dry_run_does_not_touch_guest_vault(self, monkeypatch: Any) -> None:
        si = MagicMock()
        self._make_session_patch(monkeypatch, si)
        vault_ctx = MagicMock()
        monkeypatch.setattr("vcenter.destroy.guest_vault", vault_ctx)
        monkeypatch.setattr(
            "vcenter.destroy.destroy",
            MagicMock(
                return_value=DestroyResult(
                    dry_run=True,
                    name="vm1",
                    was_powered_on=False,
                    powered_off=False,
                    destroyed=False,
                )
            ),
        )

        rc = _main(["--name", "vm1"])

        assert rc == 0
        vault_ctx.assert_not_called()

    def test_guest_vault_failure_does_not_fail_destroy(self, monkeypatch: Any, capsys: Any) -> None:
        si = MagicMock()
        self._make_session_patch(monkeypatch, si)
        monkeypatch.setattr(
            "vcenter.destroy.destroy",
            MagicMock(
                return_value=DestroyResult(
                    dry_run=False,
                    name="vm1",
                    was_powered_on=False,
                    powered_off=False,
                    destroyed=True,
                )
            ),
        )
        monkeypatch.setattr("vcenter.destroy.run_safety_check", MagicMock())

        from contextlib import contextmanager

        from vcenter.guest.vault import GuestVaultError

        @contextmanager
        def _raising_guest_vault(role: str) -> Any:
            raise GuestVaultError("no credential store access")
            yield  # pragma: no cover -- unreachable, satisfies generator shape

        monkeypatch.setattr("vcenter.destroy.guest_vault", _raising_guest_vault)

        rc = _main(["--name", "vm1", "--submit"])

        assert rc == 0  # the VM is already destroyed; this must not fail the command
        assert "remove its Bitwarden item `toolkit-guest: vm1` by hand" in capsys.readouterr().err

    def test_real_guest_vault_names_item_to_operator(self, monkeypatch: Any, caplog: Any) -> None:
        """Real GuestVault (only subprocess.run mocked): delete() logs the item name."""
        si = MagicMock()
        self._make_session_patch(monkeypatch, si)
        monkeypatch.setattr(
            "vcenter.destroy.destroy",
            MagicMock(
                return_value=DestroyResult(
                    dry_run=False,
                    name="web 1|x",
                    was_powered_on=False,
                    powered_off=False,
                    destroyed=True,
                )
            ),
        )
        monkeypatch.setattr("vcenter.destroy.run_safety_check", MagicMock())
        run = MagicMock()
        monkeypatch.setattr("vcenter.guest.vault.subprocess.run", run)

        with caplog.at_level("WARNING", logger="vcenter.guest.vault"):
            rc = _main(["--name", "web 1|x", "--submit"])

        assert rc == 0
        run.assert_not_called()  # the wrapper contract has no delete command
        assert "toolkit-guest: web 1|x" in caplog.text

    def test_guest_vault_not_touched_when_destroy_reports_not_destroyed(
        self, monkeypatch: Any
    ) -> None:
        # e.g. a powered-on VM refused without --force -- destroy() raises
        # ValueError before returning a result at all, so guest_vault must
        # never be reached. Covered by the existing TestPoweredOnNoForce-style
        # _main tests already asserting rc == 1; this test only needs the
        # vault spy to prove it stays untouched.
        si = MagicMock()
        self._make_session_patch(monkeypatch, si)
        vault_ctx = MagicMock()
        monkeypatch.setattr("vcenter.destroy.guest_vault", vault_ctx)
        monkeypatch.setattr("vcenter.destroy.run_safety_check", MagicMock())
        monkeypatch.setattr(
            "vcenter.destroy.destroy", MagicMock(side_effect=ValueError("powered on"))
        )

        rc = _main(["--name", "vm1", "--submit"])

        assert rc == 1
        vault_ctx.assert_not_called()


# ---------------------------------------------------------------------------
# destroy passes timeout to run_task
# ---------------------------------------------------------------------------


def test_destroy_passes_timeout_to_run_task_destroy_only(monkeypatch: Any) -> None:
    """destroy passes timeout to run_task for powered-off VM (destroy task only)."""
    si = MagicMock()
    si.RetrieveContent.return_value = MagicMock()

    vm = MagicMock()
    vm.runtime.powerState = vim.VirtualMachinePowerState.poweredOff  # type: ignore[attr-defined]

    calls: list[float] = []

    def fake_run_task(task: object, *, timeout: float) -> None:
        calls.append(timeout)

    monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
    monkeypatch.setattr("vcenter.destroy.run_task", fake_run_task)

    destroy(si, "vm", submit=True, timeout=42)
    assert 42.0 in calls


def test_destroy_passes_timeout_to_run_task_power_off(monkeypatch: Any) -> None:
    """destroy passes timeout to run_task for powered-on VM (power-off + destroy)."""
    si = MagicMock()
    si.RetrieveContent.return_value = MagicMock()

    vm = MagicMock()
    vm.runtime.powerState = vim.VirtualMachinePowerState.poweredOn  # type: ignore[attr-defined]

    calls: list[float] = []

    def fake_run_task(task: object, *, timeout: float) -> None:
        calls.append(timeout)

    monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
    monkeypatch.setattr("vcenter.destroy.run_task", fake_run_task)

    destroy(si, "vm", submit=True, force=True, timeout=99)
    # Both power-off and destroy tasks should pass timeout
    assert all(t == 99.0 for t in calls)
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# Guard enforcement — vcenter_session must NOT be entered when guard denies
# ---------------------------------------------------------------------------


class TestGuardEnforcement:
    """End-to-end tests: when guard denies a --submit, vCenter is never contacted."""

    def _make_config(self, tmp_path: Any, content: str) -> str:
        cfg = tmp_path / "safety.yaml"
        cfg.write_text(content)
        return str(cfg)

    def test_off_limits_vm_submit_returns_exit4(self, monkeypatch: Any, tmp_path: Any) -> None:
        """An off-limits VM with --submit must return exit 4 without opening vCenter."""
        cfg_path = self._make_config(
            tmp_path,
            "version: 1\nvalidation_test_patterns: []\nowned: {}\n",
        )
        session_spy = MagicMock()
        monkeypatch.setattr("vcenter.destroy.vcenter_session", session_spy)

        rc = _main(["--name", "unclassified-vm", "--submit", "--safety-config", cfg_path])

        assert rc == 4
        session_spy.assert_not_called()

    def test_off_limits_vm_submit_prints_to_stderr(
        self, monkeypatch: Any, tmp_path: Any, capsys: Any
    ) -> None:
        """SAFETY DENIED message goes to stderr, stdout is clean."""
        cfg_path = self._make_config(
            tmp_path,
            "version: 1\nvalidation_test_patterns: []\nowned: {}\n",
        )
        monkeypatch.setattr("vcenter.destroy.vcenter_session", MagicMock())

        _main(["--name", "unclassified-vm", "--submit", "--safety-config", cfg_path])

        captured = capsys.readouterr()
        assert "[SAFETY DENIED]" in captured.err
        assert "unclassified-vm" in captured.err
        assert "[SAFETY DENIED]" not in captured.out

    def test_approval_required_vm_submit_no_approve_returns_exit3(
        self, monkeypatch: Any, tmp_path: Any
    ) -> None:
        """A REQUIRE_APPROVAL VM without --approve must return exit 3 without vCenter."""
        cfg_path = self._make_config(
            tmp_path,
            "version: 1\nvalidation_test_patterns: []\nowned:\n  myproject:\n    - prod-vm-01\n",
        )
        session_spy = MagicMock()
        monkeypatch.setattr("vcenter.destroy.vcenter_session", session_spy)

        rc = _main(["--name", "prod-vm-01", "--submit", "--safety-config", cfg_path])

        assert rc == 3
        session_spy.assert_not_called()

    def test_approval_required_vm_submit_with_approve_opens_session(
        self, monkeypatch: Any, tmp_path: Any
    ) -> None:
        """A REQUIRE_APPROVAL VM WITH --approve must proceed to open vCenter."""
        from contextlib import contextmanager

        cfg_path = self._make_config(
            tmp_path,
            "version: 1\nvalidation_test_patterns: []\nowned:\n  myproject:\n    - prod-vm-01\n",
        )
        si = MagicMock()

        @contextmanager
        def _fake_session(**kwargs: Any) -> Any:
            yield si

        monkeypatch.setattr("vcenter.destroy.vcenter_session", _fake_session)
        monkeypatch.setattr(
            "vcenter.destroy.destroy",
            MagicMock(
                return_value=DestroyResult(
                    dry_run=False,
                    name="prod-vm-01",
                    was_powered_on=False,
                    powered_off=False,
                    destroyed=True,
                )
            ),
        )

        rc = _main(["--name", "prod-vm-01", "--submit", "--approve", "--safety-config", cfg_path])

        assert rc == 0

    def test_missing_config_submit_returns_exit4(self, monkeypatch: Any, tmp_path: Any) -> None:
        """Missing safety config file → fail-closed → exit 4 without vCenter."""
        session_spy = MagicMock()
        monkeypatch.setattr("vcenter.destroy.vcenter_session", session_spy)

        rc = _main(
            [
                "--name",
                "any-vm",
                "--submit",
                "--safety-config",
                str(tmp_path / "does-not-exist.yaml"),
            ]
        )

        assert rc == 4
        session_spy.assert_not_called()


# ---------------------------------------------------------------------------
# De-onboarding: SSH block, host keys and local credential copies.
# ---------------------------------------------------------------------------


class TestDeonboard:
    @pytest.fixture
    def onboarded(self, monkeypatch: Any, tmp_path: Path) -> SimpleNamespace:
        """'web1' and 'db1' onboarded under a temp HOME; 'web1' is about to be destroyed."""
        sshconfig.onboard_vm("web1", "192.0.2.50", tmp_path / "key")
        sshconfig.onboard_vm("db1", "192.0.2.12", tmp_path / "key")
        pub = ensure_keypair(tmp_path / "hostkey")
        known = sshconfig.known_hosts_path()
        known.parent.mkdir(parents=True)
        known.write_text(
            "".join(f"{ip} {pub}\n" for ip in ("192.0.2.50", "192.0.2.60", "192.0.2.12"))
        )
        creds = tmp_path / ".vcenter-creds"
        creds.mkdir()
        for name in ("web1.password", "web1.ip", "db1.password"):
            (creds / name).write_text("x")

        vm = _make_vm(_POWERED_OFF)
        vm.guest.ipAddress = "192.0.2.60"  # DHCP moved it since it was onboarded
        vm.guest.net = []
        si = _make_si(vm)

        @contextmanager
        def _session(**kwargs: Any) -> Any:
            yield si

        vault = MagicMock()

        @contextmanager
        def _vault(role: str) -> Any:
            yield vault

        monkeypatch.setattr("vcenter.destroy.vcenter_session", _session)
        monkeypatch.setattr("vcenter.destroy.guest_vault", _vault)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.destroy.run_task", MagicMock())
        monkeypatch.setattr("vcenter.destroy.run_safety_check", MagicMock())
        return SimpleNamespace(
            include=tmp_path / ".ssh" / "config.d" / "vcenter-vms",
            known=known,
            creds=creds,
            vault=vault,
            vm=vm,
            si=si,
            key=tmp_path / "key",
        )

    @pytest.mark.parametrize("reported", ["192.0.2.60", "192.0.2.50"])
    def test_deonboard_keeps_the_host_key_of_another_managed_block(
        self, onboarded: SimpleNamespace, reported: str, capsys: Any
    ) -> None:
        """DHCP gave web1's old address to db1: db1's pinned key must survive."""
        sshconfig.onboard_vm("db1", "192.0.2.50", onboarded.key)
        onboarded.vm.guest.ipAddress = reported

        assert _main(["--name", "web1", "--submit"]) == 0

        hosts = [line.split()[0] for line in onboarded.known.read_text().splitlines()]
        assert "192.0.2.50" in hosts
        assert ("192.0.2.60" in hosts) is (reported != "192.0.2.60")
        assert "192.0.2.50" in capsys.readouterr().err

    @pytest.mark.parametrize("submit", [True, False])
    def test_deonboard_shared_name_leaves_name_keyed_traces(
        self, onboarded: SimpleNamespace, submit: bool, capsys: Any
    ) -> None:
        """Another VM is also named web1: the block, copies and item may be its own."""
        onboarded.vm.name = "web1"
        view = onboarded.si.RetrieveContent().viewManager.CreateContainerView()
        view.view = [onboarded.vm, SimpleNamespace(name="web1")]
        before = onboarded.include.read_text()

        assert _main(["--name", "web1", *(["--submit"] if submit else [])]) == 0

        assert onboarded.include.read_text() == before
        assert len(list(onboarded.creds.iterdir())) == 3
        onboarded.vault.delete.assert_not_called()
        captured = capsys.readouterr()
        assert "more than one VM is named 'web1'" in (captured.err if submit else captured.out)
        hosts = [line.split()[0] for line in onboarded.known.read_text().splitlines()]
        # Only the destroyed VM's own reported address is forgotten.
        expected = (
            ["192.0.2.50", "192.0.2.12"] if submit else ["192.0.2.50", "192.0.2.60", "192.0.2.12"]
        )
        assert hosts == expected

    def test_deonboard_removes_block_host_keys_and_credentials(
        self, onboarded: SimpleNamespace
    ) -> None:
        assert _main(["--name", "web1", "--submit"]) == 0

        block = onboarded.include.read_text()
        assert "web1" not in block and "Host db1" in block
        hosts = [line.split()[0] for line in onboarded.known.read_text().splitlines()]
        assert hosts == ["192.0.2.12"]
        assert sorted(p.name for p in onboarded.creds.iterdir()) == ["db1.password"]
        onboarded.vault.delete.assert_called_once_with("web1")

    def test_deonboard_dry_run_changes_nothing(
        self, onboarded: SimpleNamespace, capsys: Any
    ) -> None:
        before = (onboarded.include.read_text(), onboarded.known.read_text())
        assert _main(["--name", "web1"]) == 0
        assert (onboarded.include.read_text(), onboarded.known.read_text()) == before
        assert len(list(onboarded.creds.iterdir())) == 3
        assert "would remove" in capsys.readouterr().out

    @pytest.mark.parametrize("shared", [False, True], ids=["own_address", "address_reused"])
    def test_deonboard_rerun_after_the_vm_is_gone_says_what_is_left(
        self, onboarded: SimpleNamespace, monkeypatch: Any, capsys: Any, shared: bool
    ) -> None:
        """A destroy that timed out and then finished: the re-run cannot find the VM."""
        if shared:
            sshconfig.onboard_vm("db1", "192.0.2.50", onboarded.key)
        monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: None)
        before = (onboarded.include.read_text(), onboarded.known.read_text())

        assert _main(["--name", "web1", "--submit"]) == 1

        err = capsys.readouterr().err
        assert "# >>> vcenter-toolkit web1 >>>" in err
        assert (f"ssh-keygen -R 192.0.2.50 -f {onboarded.known}" in err) is not shared
        for name in ("web1.password", "web1.ip"):
            assert f"rm {onboarded.creds / name}" in err
        assert "toolkit-guest: web1" in err
        assert "db1" not in err
        # Reported only: the VM may instead be renamed or invisible to this account.
        assert (onboarded.include.read_text(), onboarded.known.read_text()) == before
        assert len(list(onboarded.creds.iterdir())) == 3

    def test_deonboard_destroy_timeout_says_how_to_finish(
        self, onboarded: SimpleNamespace, monkeypatch: Any, capsys: Any
    ) -> None:
        monkeypatch.setattr(
            "vcenter.destroy.run_task", MagicMock(side_effect=TaskTimeout("still running"))
        )

        assert _main(["--name", "web1", "--submit"]) == 1

        out = capsys.readouterr().out
        assert "re-run this destroy" in out
        assert "192.0.2.60" in out  # unreadable once the VM is gone

    def test_deonboard_corrupt_block_warns_and_still_evicts(
        self, onboarded: SimpleNamespace, capsys: Any
    ) -> None:
        onboarded.include.write_text("# >>> vcenter-toolkit web1 >>>\nHost web1\n")
        assert _main(["--name", "web1", "--submit"]) == 0
        assert "by hand" in capsys.readouterr().err
        assert "192.0.2.60" not in onboarded.known.read_text()
        assert not (onboarded.creds / "web1.password").exists()


# ---------------------------------------------------------------------------
# A failure after power-off says the VM was powered off
# ---------------------------------------------------------------------------


def test_partial_mutation_destroy_reports_the_power_off(monkeypatch: Any, capsys: Any) -> None:
    vm = _make_vm(_POWERED_ON)
    monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: vm)
    monkeypatch.setattr(
        "vcenter.destroy.run_task", MagicMock(side_effect=[None, RuntimeError("host busy")])
    )
    monkeypatch.setattr("vcenter.destroy.run_safety_check", MagicMock())

    @contextmanager
    def _session(**kwargs: Any) -> Any:
        yield _make_si(vm)

    monkeypatch.setattr("vcenter.destroy.vcenter_session", _session)

    assert _main(["--name", "vm1", "--submit", "--force"]) == 1

    out = capsys.readouterr().out
    assert "host busy" in out
    assert "was powered off" in out
    assert "powered_off=True" in out and "destroyed=False" in out


def test_partial_mutation_destroy_that_changed_nothing_claims_nothing(monkeypatch: Any) -> None:
    monkeypatch.setattr("vcenter.destroy.find_vm", lambda c, n: _make_vm(_POWERED_OFF))
    monkeypatch.setattr(
        "vcenter.destroy.run_task", MagicMock(side_effect=RuntimeError("host busy"))
    )
    with pytest.raises(ValueError) as excinfo:
        destroy(_make_si(None), "vm1", submit=True)
    assert "was powered off" not in str(excinfo.value)


@pytest.mark.parametrize("submit", [False, True])
def test_destroy_refuses_a_duplicate_name(submit: bool, monkeypatch: Any) -> None:
    """Two VMs named web1: destroying "the first" could remove the wrong one."""
    monkeypatch.setattr("vcenter.destroy.run_safety_check", MagicMock())
    twins = [_make_vm(_POWERED_OFF), _make_vm(_POWERED_OFF)]
    for vm in twins:
        vm.name = "web1"
    si = MagicMock()
    si.RetrieveContent.return_value.viewManager.CreateContainerView.return_value.view = twins
    with pytest.raises(ValueError, match="2 VirtualMachine objects are named 'web1'"):
        destroy(si, "web1", submit=submit)
    for vm in twins:
        vm.Destroy_Task.assert_not_called()
