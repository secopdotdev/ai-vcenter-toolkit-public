"""Hermetic tests for vcenter.power — no live vCenter required.

Coverage target: ≥95 % of vcenter/power.py.

Patch targets (module-level):
  vcenter.power.find_vm
  vcenter.power.run_task
  vcenter.power.vcenter_session  (for _main tests only)
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any
from unittest.mock import ANY, MagicMock

import pytest
from pyVmomi import vim

from vcenter.power import PowerResult, PowerUnconfirmedError, _main, power
from vcenter.tasks import TaskError, TaskTimeout

pytestmark = pytest.mark.usefixtures("library_safety_config")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_POWERED_ON = vim.VirtualMachinePowerState.poweredOn  # type: ignore[attr-defined]
_POWERED_OFF = vim.VirtualMachinePowerState.poweredOff  # type: ignore[attr-defined]
_SUSPENDED = vim.VirtualMachinePowerState.suspended  # type: ignore[attr-defined]


def _make_si() -> MagicMock:
    """Fake ServiceInstance — find_vm is patched separately."""
    si = MagicMock()
    si.RetrieveContent.return_value = MagicMock()
    return si


def _make_vm(
    power_state: Any,
    *,
    tools_status: str = "guestToolsRunning",
    boot_time: Any = None,
) -> MagicMock:
    """Fake VirtualMachine with real power-state enum and configurable tools status."""
    vm = MagicMock()
    vm.runtime.powerState = power_state
    vm.runtime.bootTime = boot_time
    vm.guest.toolsRunningStatus = tools_status
    return vm


def _patch_find_vm(monkeypatch: Any, vm: Any) -> None:
    monkeypatch.setattr("vcenter.power.find_vm", lambda c, n: vm)


def _patch_run_task(monkeypatch: Any, side_effect: Any = None) -> MagicMock:
    """Patch run_task for BOTH call sites: the direct off/suspend call in
    vcenter.power, and the internal call inside run_task_with_selfverify (which
    resolves `run_task` from its own module, vcenter.tasks) used by on/reset."""
    mock = MagicMock(side_effect=side_effect)
    monkeypatch.setattr("vcenter.power.run_task", mock)
    monkeypatch.setattr("vcenter.tasks.run_task", mock)
    return mock


# ---------------------------------------------------------------------------
# PowerResult — dataclass invariants
# ---------------------------------------------------------------------------


class TestPowerResult:
    def test_is_frozen(self) -> None:
        r = PowerResult(
            dry_run=True,
            name="vm",
            action="on",
            previous_state="poweredOff",
            target_state="poweredOn",
            changed=False,
            used_tools=False,
        )
        with pytest.raises((TypeError, AttributeError)):
            r.changed = True  # type: ignore[misc]

    def test_fields_accessible(self) -> None:
        r = PowerResult(
            dry_run=False,
            name="prod-vm",
            action="off",
            previous_state="poweredOn",
            target_state="poweredOff",
            changed=True,
            used_tools=False,
        )
        assert r.dry_run is False
        assert r.name == "prod-vm"
        assert r.action == "off"
        assert r.changed is True
        assert r.used_tools is False


# ---------------------------------------------------------------------------
# Invalid action
# ---------------------------------------------------------------------------


class TestInvalidAction:
    def test_invalid_action_raises_value_error(self, monkeypatch: Any) -> None:
        si = _make_si()
        _patch_find_vm(monkeypatch, _make_vm(_POWERED_ON))
        with pytest.raises(ValueError, match="Unknown power action"):
            power(si, "vm", "fly")

    def test_invalid_action_lists_valid_choices(self, monkeypatch: Any) -> None:
        si = _make_si()
        _patch_find_vm(monkeypatch, _make_vm(_POWERED_ON))
        with pytest.raises(ValueError, match="on"):
            power(si, "vm", "bogus")

    def test_invalid_action_no_vcenter_call(self, monkeypatch: Any) -> None:
        """No RetrieveContent call when action is invalid."""
        si = _make_si()
        _patch_find_vm(monkeypatch, _make_vm(_POWERED_ON))
        with pytest.raises(ValueError):
            power(si, "vm", "bogus")
        si.RetrieveContent.assert_not_called()


# ---------------------------------------------------------------------------
# Missing VM
# ---------------------------------------------------------------------------


class TestMissingVM:
    def test_missing_vm_raises_value_error(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.power.find_vm", lambda c, n: None)
        si = _make_si()
        with pytest.raises(ValueError, match="not found"):
            power(si, "ghost-vm", "on")

    def test_missing_vm_names_the_vm(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.power.find_vm", lambda c, n: None)
        si = _make_si()
        with pytest.raises(ValueError, match="ghost-vm"):
            power(si, "ghost-vm", "on")

    def test_missing_vm_no_run_task_call(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.power.find_vm", lambda c, n: None)
        rt = _patch_run_task(monkeypatch)
        si = _make_si()
        with pytest.raises(ValueError):
            power(si, "ghost-vm", "on")
        rt.assert_not_called()


# ---------------------------------------------------------------------------
# Idempotent no-ops
# ---------------------------------------------------------------------------


class TestIdempotentNoOps:
    def test_on_already_powered_on_returns_no_op(self, monkeypatch: Any) -> None:
        vm = _make_vm(_POWERED_ON)
        _patch_find_vm(monkeypatch, vm)
        rt = _patch_run_task(monkeypatch)
        si = _make_si()

        result = power(si, "my-vm", "on", submit=True)

        assert result.changed is False
        assert result.dry_run is False
        vm.PowerOnVM_Task.assert_not_called()
        rt.assert_not_called()

    def test_off_already_powered_off_returns_no_op(self, monkeypatch: Any) -> None:
        vm = _make_vm(_POWERED_OFF)
        _patch_find_vm(monkeypatch, vm)
        rt = _patch_run_task(monkeypatch)
        si = _make_si()

        result = power(si, "my-vm", "off", submit=True)

        assert result.changed is False
        assert result.dry_run is False
        vm.PowerOffVM_Task.assert_not_called()
        rt.assert_not_called()

    def test_suspend_already_suspended_returns_no_op(self, monkeypatch: Any) -> None:
        vm = _make_vm(_SUSPENDED)
        _patch_find_vm(monkeypatch, vm)
        rt = _patch_run_task(monkeypatch)
        si = _make_si()

        result = power(si, "my-vm", "suspend", submit=True)

        assert result.changed is False
        assert result.dry_run is False
        vm.SuspendVM_Task.assert_not_called()
        rt.assert_not_called()

    def test_no_op_result_fields(self, monkeypatch: Any) -> None:
        vm = _make_vm(_POWERED_ON)
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch)
        si = _make_si()

        result = power(si, "my-vm", "on")

        assert result.name == "my-vm"
        assert result.action == "on"
        assert result.used_tools is False

    def test_no_op_dry_run_on_noop(self, monkeypatch: Any) -> None:
        """dry_run=False for an idempotent no-op (state already satisfies target)."""
        vm = _make_vm(_POWERED_ON)
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch)
        si = _make_si()

        result = power(si, "my-vm", "on")

        assert result.dry_run is False


# ---------------------------------------------------------------------------
# Precondition errors (fire in BOTH dry-run and submit modes)
# ---------------------------------------------------------------------------


class TestPreconditions:
    @pytest.mark.parametrize("action", ["reset", "shutdown", "reboot"])
    @pytest.mark.parametrize("submit", [False, True])
    def test_action_on_powered_off_raises(
        self, monkeypatch: Any, action: str, submit: bool
    ) -> None:
        vm = _make_vm(_POWERED_OFF)
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch)
        si = _make_si()

        with pytest.raises(ValueError, match="must be poweredOn"):
            power(si, "my-vm", action, submit=submit)

    @pytest.mark.parametrize("action", ["reset", "shutdown", "reboot"])
    def test_action_on_powered_off_names_vm(self, monkeypatch: Any, action: str) -> None:
        vm = _make_vm(_POWERED_OFF)
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch)
        si = _make_si()

        with pytest.raises(ValueError, match="my-vm"):
            power(si, "my-vm", action)

    @pytest.mark.parametrize("submit", [False, True])
    def test_suspend_on_powered_off_raises(self, monkeypatch: Any, submit: bool) -> None:
        vm = _make_vm(_POWERED_OFF)
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch)
        si = _make_si()

        with pytest.raises(ValueError, match="must be poweredOn"):
            power(si, "my-vm", "suspend", submit=submit)

    @pytest.mark.parametrize("submit", [False, True])
    def test_suspend_on_suspended_is_noop_not_precondition_error(
        self, monkeypatch: Any, submit: bool
    ) -> None:
        """Idempotency must fire before the 'requires poweredOn' precondition."""
        vm = _make_vm(_SUSPENDED)
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch)
        si = _make_si()

        # Must NOT raise; idempotency rule takes priority
        result = power(si, "my-vm", "suspend", submit=submit)
        assert result.changed is False

    @pytest.mark.parametrize("action", ["shutdown", "reboot"])
    @pytest.mark.parametrize("submit", [False, True])
    def test_guest_action_tools_not_running_raises(
        self, monkeypatch: Any, action: str, submit: bool
    ) -> None:
        vm = _make_vm(_POWERED_ON, tools_status="guestToolsNotRunning")
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch)
        si = _make_si()

        with pytest.raises(ValueError, match="VMware Tools not running"):
            power(si, "my-vm", action, submit=submit)

    @pytest.mark.parametrize("action", ["shutdown", "reboot"])
    def test_guest_action_tools_error_names_vm(self, monkeypatch: Any, action: str) -> None:
        vm = _make_vm(_POWERED_ON, tools_status="guestToolsNotRunning")
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch)
        si = _make_si()

        with pytest.raises(ValueError, match="my-vm"):
            power(si, "my-vm", action)


# ---------------------------------------------------------------------------
# Dry-run — no mutation for any action (valid state, no submit)
# ---------------------------------------------------------------------------


class TestDryRun:
    @pytest.mark.parametrize(
        "action, power_state",
        [
            ("on", _POWERED_OFF),
            ("off", _POWERED_ON),
            ("reset", _POWERED_ON),
            ("suspend", _POWERED_ON),
            ("shutdown", _POWERED_ON),
            ("reboot", _POWERED_ON),
        ],
    )
    def test_dry_run_returns_dry_run_true(
        self, monkeypatch: Any, action: str, power_state: Any
    ) -> None:
        vm = _make_vm(power_state)
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch)
        si = _make_si()

        result = power(si, "my-vm", action, submit=False)

        assert result.dry_run is True
        assert result.changed is False

    @pytest.mark.parametrize(
        "action, power_state",
        [
            ("on", _POWERED_OFF),
            ("off", _POWERED_ON),
            ("reset", _POWERED_ON),
            ("suspend", _POWERED_ON),
            ("shutdown", _POWERED_ON),
            ("reboot", _POWERED_ON),
        ],
    )
    def test_dry_run_issues_no_task_or_guest_call(
        self, monkeypatch: Any, action: str, power_state: Any
    ) -> None:
        vm = _make_vm(power_state)
        _patch_find_vm(monkeypatch, vm)
        rt = _patch_run_task(monkeypatch)
        si = _make_si()

        power(si, "my-vm", action, submit=False)

        rt.assert_not_called()
        vm.PowerOnVM_Task.assert_not_called()
        vm.PowerOffVM_Task.assert_not_called()
        vm.ResetVM_Task.assert_not_called()
        vm.SuspendVM_Task.assert_not_called()
        vm.ShutdownGuest.assert_not_called()
        vm.RebootGuest.assert_not_called()


# ---------------------------------------------------------------------------
# Submit — hard actions (run_task path)
# ---------------------------------------------------------------------------


class TestSubmitHardActions:
    def _run_submit(
        self,
        monkeypatch: Any,
        action: str,
        power_state: Any,
    ) -> tuple[PowerResult, MagicMock, MagicMock]:
        vm = _make_vm(power_state)
        _patch_find_vm(monkeypatch, vm)
        rt = _patch_run_task(monkeypatch)
        si = _make_si()
        result = power(si, "my-vm", action, submit=True)
        return result, vm, rt

    def test_on_calls_power_on_task(self, monkeypatch: Any) -> None:
        result, vm, rt = self._run_submit(monkeypatch, "on", _POWERED_OFF)
        vm.PowerOnVM_Task.assert_called_once()
        # boot_time=None (default) -> pre_marker=None -> run_task_with_selfverify's
        # own short-circuit, no marker-comparison find_vm() call.
        rt.assert_called_once_with(
            vm.PowerOnVM_Task.return_value, timeout=600.0, sleep=ANY, monotonic=ANY
        )
        assert result.changed is True
        assert result.used_tools is False
        assert result.dry_run is False

    def test_off_calls_power_off_task(self, monkeypatch: Any) -> None:
        result, vm, rt = self._run_submit(monkeypatch, "off", _POWERED_ON)
        vm.PowerOffVM_Task.assert_called_once()
        rt.assert_called_once_with(vm.PowerOffVM_Task.return_value, timeout=600.0)
        assert result.changed is True
        assert result.used_tools is False

    def test_reset_calls_reset_task(self, monkeypatch: Any) -> None:
        # reset starts from a poweredOn VM with a real pre-existing bootTime, so the
        # self-verify re-fetch fires a second find_vm() call — fixture must return a
        # vm2 with a distinct (advanced) bootTime to reflect a genuine reboot.
        pre_boot = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        post_boot = datetime(2026, 1, 1, 0, 5, 0, tzinfo=UTC)
        vm = _make_vm(_POWERED_ON, boot_time=pre_boot)
        vm2 = _make_vm(_POWERED_ON, boot_time=post_boot)
        monkeypatch.setattr("vcenter.power.find_vm", MagicMock(side_effect=[vm, vm2]))
        rt = _patch_run_task(monkeypatch)
        si = _make_si()
        result = power(si, "my-vm", "reset", submit=True)
        vm.ResetVM_Task.assert_called_once()
        rt.assert_called_once_with(
            vm.ResetVM_Task.return_value, timeout=600.0, sleep=ANY, monotonic=ANY
        )
        assert result.changed is True
        assert result.used_tools is False

    def test_suspend_calls_suspend_task(self, monkeypatch: Any) -> None:
        result, vm, rt = self._run_submit(monkeypatch, "suspend", _POWERED_ON)
        vm.SuspendVM_Task.assert_called_once()
        rt.assert_called_once_with(vm.SuspendVM_Task.return_value, timeout=600.0)
        assert result.changed is True
        assert result.used_tools is False

    def test_result_target_state_on(self, monkeypatch: Any) -> None:
        result, _, _ = self._run_submit(monkeypatch, "on", _POWERED_OFF)
        assert result.target_state == str(_POWERED_ON)

    def test_result_target_state_off(self, monkeypatch: Any) -> None:
        result, _, _ = self._run_submit(monkeypatch, "off", _POWERED_ON)
        assert result.target_state == str(_POWERED_OFF)

    def test_result_target_state_reset(self, monkeypatch: Any) -> None:
        result, _, _ = self._run_submit(monkeypatch, "reset", _POWERED_ON)
        assert result.target_state == str(_POWERED_ON)

    def test_result_target_state_suspend(self, monkeypatch: Any) -> None:
        result, _, _ = self._run_submit(monkeypatch, "suspend", _POWERED_ON)
        assert result.target_state == str(_SUSPENDED)

    def test_custom_timeout_passed_to_run_task(self, monkeypatch: Any) -> None:
        vm = _make_vm(_POWERED_OFF)
        _patch_find_vm(monkeypatch, vm)
        rt = _patch_run_task(monkeypatch)
        si = _make_si()

        power(si, "my-vm", "on", submit=True, timeout=30.0)

        rt.assert_called_once_with(
            vm.PowerOnVM_Task.return_value, timeout=30.0, sleep=ANY, monotonic=ANY
        )


# ---------------------------------------------------------------------------
# Self-verify (silent no-op detection): bootTime re-fetch, on/reset only
# ---------------------------------------------------------------------------


class TestSelfVerifyPower:
    def test_reset_boottime_changed_returns_changed_true(self, monkeypatch: Any) -> None:
        """Healthy path: bootTime actually advanced on the fresh re-fetch."""
        pre_boot = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        post_boot = datetime(2026, 1, 1, 0, 5, 0, tzinfo=UTC)
        vm = _make_vm(_POWERED_ON, boot_time=pre_boot)
        vm2 = _make_vm(_POWERED_ON, boot_time=post_boot)
        monkeypatch.setattr("vcenter.power.find_vm", MagicMock(side_effect=[vm, vm2]))
        _patch_run_task(monkeypatch)
        si = _make_si()
        result = power(si, "my-vm", "reset", submit=True)
        assert result.changed is True

    def test_reset_boottime_unchanged_self_resolves_during_backoff(self, monkeypatch: Any) -> None:
        """bootTime unchanged on first re-fetch, but self-resolves on the backoff
        re-check — pure reporting race, no retry task issued, changed=True."""
        pre_boot = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        post_boot = datetime(2026, 1, 1, 0, 5, 0, tzinfo=UTC)
        vm = _make_vm(_POWERED_ON, boot_time=pre_boot)
        vm_unchanged = _make_vm(_POWERED_ON, boot_time=pre_boot)
        vm_resolved = _make_vm(_POWERED_ON, boot_time=post_boot)
        monkeypatch.setattr(
            "vcenter.power.find_vm",
            MagicMock(side_effect=[vm, vm_unchanged, vm_resolved]),
        )
        _patch_run_task(monkeypatch)
        sleep = MagicMock()
        monkeypatch.setattr("vcenter.tasks.time.sleep", sleep)
        si = _make_si()
        result = power(si, "my-vm", "reset", submit=True)
        assert result.changed is True
        vm.ResetVM_Task.assert_called_once()
        sleep.assert_called_once_with(5.0)

    def test_reset_boottime_unchanged_retry_succeeds(self, monkeypatch: Any) -> None:
        """bootTime unchanged after backoff, power state still poweredOn (state
        safe) — single bounded retry issued and succeeds."""
        pre_boot = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        post_boot = datetime(2026, 1, 1, 0, 5, 0, tzinfo=UTC)
        vm = _make_vm(_POWERED_ON, boot_time=pre_boot)
        vm_unchanged = _make_vm(_POWERED_ON, boot_time=pre_boot)
        vm_state_safe = _make_vm(_POWERED_ON, boot_time=pre_boot)
        vm_retry_ok = _make_vm(_POWERED_ON, boot_time=post_boot)
        monkeypatch.setattr(
            "vcenter.power.find_vm",
            MagicMock(side_effect=[vm, vm_unchanged, vm_unchanged, vm_state_safe, vm_retry_ok]),
        )
        _patch_run_task(monkeypatch)
        sleep = MagicMock()
        monkeypatch.setattr("vcenter.tasks.time.sleep", sleep)
        si = _make_si()
        result = power(si, "my-vm", "reset", submit=True)
        assert result.changed is True
        assert vm.ResetVM_Task.call_count == 2
        sleep.assert_called_once_with(5.0)

    def test_reset_boottime_unchanged_retry_fails_raises(self, monkeypatch: Any) -> None:
        """State safe, retry issued, but bootTime still never moves — raises,
        exactly the same failure class as the pre-self-heal behavior."""
        pre_boot = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        vm = _make_vm(_POWERED_ON, boot_time=pre_boot)
        vm_unchanged = _make_vm(_POWERED_ON, boot_time=pre_boot)
        vm_state_safe = _make_vm(_POWERED_ON, boot_time=pre_boot)
        monkeypatch.setattr(
            "vcenter.power.find_vm",
            MagicMock(
                side_effect=[
                    vm,
                    vm_unchanged,
                    vm_unchanged,
                    vm_state_safe,
                    vm_unchanged,
                ]
            ),
        )
        _patch_run_task(monkeypatch)
        sleep = MagicMock()
        monkeypatch.setattr("vcenter.tasks.time.sleep", sleep)
        si = _make_si()
        with pytest.raises(ValueError, match="even after one bounded retry"):
            power(si, "my-vm", "reset", submit=True)
        assert vm.ResetVM_Task.call_count == 2
        sleep.assert_called_once_with(5.0)

    def test_reset_boottime_unsafe_state_skips_retry(self, monkeypatch: Any) -> None:
        """Power state changed concurrently between attempts (no longer poweredOn) —
        unsafe to retry, raises immediately without a second ResetVM_Task call."""
        pre_boot = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        vm = _make_vm(_POWERED_ON, boot_time=pre_boot)
        vm_unchanged = _make_vm(_POWERED_ON, boot_time=pre_boot)
        vm_unsafe = _make_vm(_POWERED_OFF, boot_time=pre_boot)  # changed concurrently
        monkeypatch.setattr(
            "vcenter.power.find_vm",
            MagicMock(side_effect=[vm, vm_unchanged, vm_unchanged, vm_unsafe]),
        )
        _patch_run_task(monkeypatch)
        sleep = MagicMock()
        monkeypatch.setattr("vcenter.tasks.time.sleep", sleep)
        si = _make_si()
        with pytest.raises(ValueError, match="no longer safely matches"):
            power(si, "my-vm", "reset", submit=True)
        vm.ResetVM_Task.assert_called_once()
        sleep.assert_called_once_with(5.0)

    def test_on_from_poweredoff_null_guard_skips_check(self, monkeypatch: Any) -> None:
        """Documented KNOWN limitation: a VM powered on from poweredOff has no real
        pre-existing bootTime (None) to compare against, so the self-verify check is
        skipped entirely — this does NOT claim to close the power-on-from-off gap in
        the silent no-op check, only the reset/already-booted case."""
        vm = _make_vm(_POWERED_OFF, boot_time=None)
        vm2 = _make_vm(_POWERED_ON, boot_time=datetime(2026, 1, 1, 0, 5, 0, tzinfo=UTC))
        monkeypatch.setattr("vcenter.power.find_vm", MagicMock(side_effect=[vm, vm2]))
        _patch_run_task(monkeypatch)
        si = _make_si()
        result = power(si, "my-vm", "on", submit=True)
        assert result.changed is True

    def test_off_action_unaffected_no_second_find_vm_call(self, monkeypatch: Any) -> None:
        """Regression-safety: off/suspend submit paths are untouched — no bootTime
        capture/compare, no second find_vm() call, no new ValueError path."""
        vm = _make_vm(_POWERED_ON)
        fv = MagicMock(side_effect=[vm])
        monkeypatch.setattr("vcenter.power.find_vm", fv)
        _patch_run_task(monkeypatch)
        si = _make_si()
        result = power(si, "my-vm", "off", submit=True)
        assert result.changed is True
        fv.assert_called_once()

    def test_suspend_action_unaffected_no_second_find_vm_call(self, monkeypatch: Any) -> None:
        vm = _make_vm(_POWERED_ON)
        fv = MagicMock(side_effect=[vm])
        monkeypatch.setattr("vcenter.power.find_vm", fv)
        _patch_run_task(monkeypatch)
        si = _make_si()
        result = power(si, "my-vm", "suspend", submit=True)
        assert result.changed is True
        fv.assert_called_once()


# ---------------------------------------------------------------------------
# Submit — guest actions (shutdown / reboot)
# ---------------------------------------------------------------------------


def _guest_that_obeys() -> MagicMock:
    """A powered-on VM whose guest really does what ShutdownGuest/RebootGuest ask."""
    vm = _make_vm(_POWERED_ON)

    def _off() -> None:
        vm.runtime.powerState = _POWERED_OFF

    def _restarting() -> None:
        vm.guest.toolsRunningStatus = "guestToolsNotRunning"

    vm.ShutdownGuest.side_effect = _off
    vm.RebootGuest.side_effect = _restarting
    return vm


class TestSubmitGuestActions:
    def test_shutdown_calls_shutdown_guest(self, monkeypatch: Any) -> None:
        vm = _guest_that_obeys()
        _patch_find_vm(monkeypatch, vm)
        rt = _patch_run_task(monkeypatch)
        si = _make_si()

        result = power(si, "my-vm", "shutdown", submit=True)

        vm.ShutdownGuest.assert_called_once()
        rt.assert_not_called()  # guest actions do NOT use run_task
        assert result.changed is True
        assert result.used_tools is True
        assert result.dry_run is False

    def test_reboot_calls_reboot_guest(self, monkeypatch: Any) -> None:
        vm = _guest_that_obeys()
        _patch_find_vm(monkeypatch, vm)
        rt = _patch_run_task(monkeypatch)
        si = _make_si()

        result = power(si, "my-vm", "reboot", submit=True)

        vm.RebootGuest.assert_called_once()
        rt.assert_not_called()
        assert result.changed is True
        assert result.used_tools is True

    def test_shutdown_target_state_is_powered_off(self, monkeypatch: Any) -> None:
        vm = _guest_that_obeys()
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch)
        si = _make_si()

        result = power(si, "my-vm", "shutdown", submit=True)

        assert result.target_state == str(_POWERED_OFF)

    def test_reboot_target_state_is_powered_on(self, monkeypatch: Any) -> None:
        vm = _guest_that_obeys()
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch)
        si = _make_si()

        result = power(si, "my-vm", "reboot", submit=True)

        assert result.target_state == str(_POWERED_ON)


# ---------------------------------------------------------------------------
# Submit fault handling — TaskError / TaskTimeout / generic → ValueError
# ---------------------------------------------------------------------------


class TestSubmitFaults:
    @pytest.mark.parametrize(
        "action, power_state",
        [
            ("on", _POWERED_OFF),
            ("off", _POWERED_ON),
            ("reset", _POWERED_ON),
            ("suspend", _POWERED_ON),
        ],
    )
    def test_task_error_raises_value_error(
        self, monkeypatch: Any, action: str, power_state: Any
    ) -> None:
        fault = vim.fault.InvalidState()
        task_error = TaskError("vCenter task failed: bad state", fault)
        vm = _make_vm(power_state)
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch, side_effect=task_error)
        si = _make_si()

        with pytest.raises(ValueError, match="my-vm"):
            power(si, "my-vm", action, submit=True)

    @pytest.mark.parametrize(
        "action, power_state",
        [
            ("on", _POWERED_OFF),
            ("off", _POWERED_ON),
        ],
    )
    def test_task_error_chained_cause(
        self, monkeypatch: Any, action: str, power_state: Any
    ) -> None:
        fault = vim.fault.InvalidState()
        task_error = TaskError("vCenter task failed", fault)
        vm = _make_vm(power_state)
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch, side_effect=task_error)
        si = _make_si()

        with pytest.raises(ValueError) as exc_info:
            power(si, "my-vm", action, submit=True)

        assert exc_info.value.__cause__ is task_error

    def test_task_timeout_raises_value_error(self, monkeypatch: Any) -> None:
        timeout_err = TaskTimeout("did not finish within 600s (last state: running).")
        vm = _make_vm(_POWERED_ON)
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch, side_effect=timeout_err)
        si = _make_si()

        with pytest.raises(ValueError, match="my-vm"):
            power(si, "my-vm", "reset", submit=True)

    def test_generic_exception_raises_value_error(self, monkeypatch: Any) -> None:
        vm = _make_vm(_POWERED_OFF)
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch, side_effect=RuntimeError("boom"))
        si = _make_si()

        with pytest.raises(ValueError, match="boom"):
            power(si, "my-vm", "on", submit=True)

    def test_generic_exception_names_vm(self, monkeypatch: Any) -> None:
        vm = _make_vm(_POWERED_OFF)
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch, side_effect=RuntimeError("boom"))
        si = _make_si()

        with pytest.raises(ValueError) as exc_info:
            power(si, "my-vm", "on", submit=True)

        assert "my-vm" in str(exc_info.value)

    def test_generic_exception_chained_cause(self, monkeypatch: Any) -> None:
        inner = RuntimeError("boom")
        vm = _make_vm(_POWERED_OFF)
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch, side_effect=inner)
        si = _make_si()

        with pytest.raises(ValueError) as exc_info:
            power(si, "my-vm", "on", submit=True)

        assert exc_info.value.__cause__ is inner

    @pytest.mark.parametrize("action", ["shutdown", "reboot"])
    def test_guest_action_generic_fault_raises_value_error(
        self, monkeypatch: Any, action: str
    ) -> None:
        vm = _make_vm(_POWERED_ON)
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch)
        si = _make_si()

        # Simulate a synchronous fault from ShutdownGuest/RebootGuest
        fault = vim.fault.InvalidState()
        if action == "shutdown":
            vm.ShutdownGuest.side_effect = fault
        else:
            vm.RebootGuest.side_effect = fault

        with pytest.raises(ValueError, match="my-vm"):
            power(si, "my-vm", action, submit=True)

    @pytest.mark.parametrize("action", ["shutdown", "reboot"])
    def test_guest_action_fault_chained_cause(self, monkeypatch: Any, action: str) -> None:
        vm = _make_vm(_POWERED_ON)
        _patch_find_vm(monkeypatch, vm)
        _patch_run_task(monkeypatch)
        si = _make_si()

        exc = RuntimeError("guest fault")
        if action == "shutdown":
            vm.ShutdownGuest.side_effect = exc
        else:
            vm.RebootGuest.side_effect = exc

        with pytest.raises(ValueError) as exc_info:
            power(si, "my-vm", action, submit=True)

        assert exc_info.value.__cause__ is exc


# ---------------------------------------------------------------------------
# _main CLI
# ---------------------------------------------------------------------------


def _make_fake_session(monkeypatch: Any, si: Any) -> None:
    """Patch vcenter_session as a contextmanager yielding *si*."""

    @contextmanager
    def _fake(**kwargs: Any):
        yield si

    monkeypatch.setattr("vcenter.power.vcenter_session", _fake)


class TestMain:
    def _make_result(self, *, dry_run: bool = True, changed: bool = False) -> PowerResult:
        return PowerResult(
            dry_run=dry_run,
            name="vm1",
            action="on",
            previous_state=str(_POWERED_OFF),
            target_state=str(_POWERED_ON),
            changed=changed,
            used_tools=False,
        )

    def test_dry_run_default_submit_false(self, monkeypatch: Any) -> None:
        si = MagicMock()
        _make_fake_session(monkeypatch, si)
        power_spy = MagicMock(return_value=self._make_result())
        monkeypatch.setattr("vcenter.power.power", power_spy)

        rc = _main(["--name", "vm1", "--action", "on"])

        assert rc == 0
        power_spy.assert_called_once()
        _, kwargs = power_spy.call_args
        assert kwargs["submit"] is False

    def test_submit_flag_passed_through(self, monkeypatch: Any) -> None:
        si = MagicMock()
        _make_fake_session(monkeypatch, si)
        power_spy = MagicMock(return_value=self._make_result(dry_run=False, changed=True))
        monkeypatch.setattr("vcenter.power.power", power_spy)
        # Bypass safety guard — vm1 is unclassified; guard is tested separately.
        monkeypatch.setattr("vcenter.power.run_safety_check", MagicMock())

        rc = _main(["--name", "vm1", "--action", "off", "--submit"])

        assert rc == 0
        _, kwargs = power_spy.call_args
        assert kwargs["submit"] is True

    def test_human_output_contains_action(self, monkeypatch: Any, capsys: Any) -> None:
        si = MagicMock()
        _make_fake_session(monkeypatch, si)
        monkeypatch.setattr(
            "vcenter.power.power",
            MagicMock(return_value=self._make_result()),
        )

        _main(["--name", "vm1", "--action", "on"])

        out = capsys.readouterr().out
        assert "on" in out

    def test_json_output_is_valid_json(self, monkeypatch: Any, capsys: Any) -> None:
        si = MagicMock()
        _make_fake_session(monkeypatch, si)
        monkeypatch.setattr(
            "vcenter.power.power",
            MagicMock(return_value=self._make_result()),
        )

        _main(["--name", "vm1", "--action", "on", "--json"])

        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert parsed["action"] == "on"
        assert parsed["name"] == "vm1"
        assert "changed" in parsed
        assert "used_tools" in parsed

    def test_missing_name_raises_system_exit(self, monkeypatch: Any) -> None:
        with pytest.raises(SystemExit):
            _main(["--action", "on"])

    def test_missing_action_raises_system_exit(self, monkeypatch: Any) -> None:
        with pytest.raises(SystemExit):
            _main(["--name", "vm1"])

    def test_invalid_action_choice_raises_system_exit(self, monkeypatch: Any) -> None:
        with pytest.raises(SystemExit):
            _main(["--name", "vm1", "--action", "levitate"])

    def test_no_op_human_output_contains_no_op_tag(self, monkeypatch: Any, capsys: Any) -> None:
        si = MagicMock()
        _make_fake_session(monkeypatch, si)
        no_op_result = PowerResult(
            dry_run=False,
            name="vm1",
            action="on",
            previous_state=str(_POWERED_ON),
            target_state=str(_POWERED_ON),
            changed=False,
            used_tools=False,
        )
        monkeypatch.setattr(
            "vcenter.power.power",
            MagicMock(return_value=no_op_result),
        )

        _main(["--name", "vm1", "--action", "on"])

        out = capsys.readouterr().out
        assert "NO-OP" in out

    def test_dry_run_output_contains_dry_run_tag(self, monkeypatch: Any, capsys: Any) -> None:
        si = MagicMock()
        _make_fake_session(monkeypatch, si)
        monkeypatch.setattr(
            "vcenter.power.power",
            MagicMock(return_value=self._make_result(dry_run=True)),
        )

        _main(["--name", "vm1", "--action", "on"])

        out = capsys.readouterr().out
        assert "DRY RUN" in out


# ---------------------------------------------------------------------------
# --json contract: stdout must be a single line of valid JSON, and nothing
# else — no [PREFLIGHT]/[DRY RUN] banner leaking from power() itself.
# ---------------------------------------------------------------------------


class TestJsonContract:
    def test_ro_preflight_json_stdout_is_single_json_line(
        self, monkeypatch: Any, capsys: Any
    ) -> None:
        vm = _make_vm(_POWERED_OFF)
        _patch_find_vm(monkeypatch, vm)
        si = _make_si()
        _make_fake_session(monkeypatch, si)

        rc = _main(["--name", "p", "--action", "on", "--json", "--ro"])

        assert rc == 0
        out = capsys.readouterr().out
        lines = out.strip("\n").splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["dry_run"] is True

    def test_plain_dry_run_json_stdout_is_single_json_line(
        self, monkeypatch: Any, capsys: Any
    ) -> None:
        vm = _make_vm(_POWERED_OFF)
        _patch_find_vm(monkeypatch, vm)
        si = _make_si()
        _make_fake_session(monkeypatch, si)

        rc = _main(["--name", "p", "--action", "on", "--json"])

        assert rc == 0
        out = capsys.readouterr().out
        lines = out.strip("\n").splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["dry_run"] is True

    def test_value_error_returns_1_plain(self, monkeypatch: Any, capsys: Any) -> None:
        si = MagicMock()
        _make_fake_session(monkeypatch, si)
        monkeypatch.setattr(
            "vcenter.power.power", MagicMock(side_effect=ValueError("VM 'p' not found"))
        )

        rc = _main(["--name", "p", "--action", "on"])

        assert rc == 1
        out = capsys.readouterr().out
        assert "error: VM 'p' not found" in out

    def test_value_error_returns_1_json(self, monkeypatch: Any, capsys: Any) -> None:
        si = MagicMock()
        _make_fake_session(monkeypatch, si)
        monkeypatch.setattr(
            "vcenter.power.power", MagicMock(side_effect=ValueError("VM 'p' not found"))
        )

        rc = _main(["--name", "p", "--action", "on", "--json"])

        assert rc == 1
        out = capsys.readouterr().out
        lines = out.strip("\n").splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["error"] == "VM 'p' not found"


# ---------------------------------------------------------------------------
# Guard enforcement boundary — vcenter_session not entered when guard denies
# ---------------------------------------------------------------------------


def test_power_off_limits_submit_exit4_no_session(monkeypatch: Any, tmp_path: Any) -> None:
    """Off-limits VM with --submit must return 4 and never open a vCenter session."""
    cfg = tmp_path / "safety.yaml"
    cfg.write_text("version: 1\nvalidation_test_patterns: []\nowned: {}\n")

    session_spy = MagicMock()
    monkeypatch.setattr("vcenter.power.vcenter_session", session_spy)

    rc = _main(
        [
            "--name",
            "unclassified-vm",
            "--action",
            "off",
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

        from vcenter import power

        captured: dict[str, object] = {}
        original = power.add_role_flags

        def spy(parser: argparse.ArgumentParser, **kwargs: Any) -> None:
            captured.update(kwargs)
            original(parser, **kwargs)

        monkeypatch.setattr(power, "add_role_flags", spy)

        with pytest.raises(SystemExit):
            power._main(["--help"])

        assert captured["default_role"] == "ops"


@pytest.mark.parametrize("action", ["shutdown", "reboot"])
def test_guest_action_not_observed_is_waiting_not_done(
    monkeypatch: Any, capsys: Any, action: str
) -> None:
    """The guest RPC returns at once; a VM that does not move is never reported changed."""
    vm = _make_vm(_POWERED_ON)
    _patch_find_vm(monkeypatch, vm)
    _make_fake_session(monkeypatch, _make_si())
    monkeypatch.setattr("vcenter.power.run_safety_check", MagicMock())
    clock = iter(range(0, 100_000, 50))
    monkeypatch.setattr("vcenter.power.time.monotonic", lambda: next(clock))
    monkeypatch.setattr("vcenter.power.time.sleep", lambda _s: None)

    with pytest.raises(PowerUnconfirmedError):
        power(_make_si(), "my-vm", action, submit=True)

    assert _main(["--name", "my-vm", "--action", action, "--submit"]) == 3
    assert "changed=True" not in capsys.readouterr().out
