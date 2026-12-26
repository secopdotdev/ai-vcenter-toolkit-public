"""VM power control — STAGE → PAUSE → SUBMIT pattern.

Supported actions
-----------------
Hard (pyVmomi task → run_task):
  on       — PowerOnVM_Task
  off      — PowerOffVM_Task
  reset    — ResetVM_Task
  suspend  — SuspendVM_Task

Guest/graceful (via VMware Tools, no task; the effect is then waited for):
  shutdown — ShutdownGuest  (guest OS shutdown; requires Tools running)
  reboot   — RebootGuest    (guest OS reboot;   requires Tools running)
A guest action not observed in time exits 3 (waiting), never "done".

STAGE → PAUSE → SUBMIT
  submit=False (default): validate everything, print a [DRY RUN] preview,
      return PowerResult(dry_run=True, changed=False).  NO mutation.
  submit=True:  execute the task/guest call, map any fault to ValueError.

Idempotency (no task, changed=False):
  on      when already poweredOn
  off     when already poweredOff
  suspend when already suspended

Preconditions (raise ValueError in BOTH modes, before the dry-run/submit split):
  reset / shutdown / reboot  require the VM to be poweredOn
  suspend                    requires the VM to be poweredOn
  Guest actions (shutdown/reboot) additionally require VMware Tools running
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass

from pyVmomi import vim

from vcenter.cli import (
    add_output_flags,
    add_role_flags,
    add_timeout_flag,
    configure_logging,
    emit,
    is_ro_preflight,
    resolve_role,
)
from vcenter.client import vcenter_session
from vcenter.inventory import find_vm
from vcenter.safety import ApprovalRequiredError, OffLimitsError, add_safety_flags, run_safety_check
from vcenter.tasks import run_task, run_task_with_selfverify

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_VALID_ACTIONS = ("on", "off", "reset", "suspend", "shutdown", "reboot")

_POWERED_ON = vim.VirtualMachinePowerState.poweredOn  # type: ignore[attr-defined]
_POWERED_OFF = vim.VirtualMachinePowerState.poweredOff  # type: ignore[attr-defined]
_SUSPENDED = vim.VirtualMachinePowerState.suspended  # type: ignore[attr-defined]

# target power state for each action (as a human-readable string matching str(enum))
_TARGET_STATE: dict[str, str] = {
    "on": str(_POWERED_ON),
    "off": str(_POWERED_OFF),
    "shutdown": str(_POWERED_OFF),
    "suspend": str(_SUSPENDED),
    "reset": str(_POWERED_ON),
    "reboot": str(_POWERED_ON),
}

# Actions that go through VMware Tools (no vCenter task)
_GUEST_ACTIONS = frozenset({"shutdown", "reboot"})

_GUEST_POLL_S = 2.0

# Actions that require the VM to be powered on
_REQUIRES_POWERED_ON = frozenset({"reset", "suspend", "shutdown", "reboot"})


# ---------------------------------------------------------------------------
# PowerResult
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PowerResult:
    """Outcome of a power() call, returned whether dry-run, no-op, or live."""

    dry_run: bool
    name: str
    action: str
    previous_state: str
    target_state: str
    changed: bool
    used_tools: bool  # True when the guest action path (VMware Tools) was taken


class PowerUnconfirmedError(ValueError):
    """A guest action was sent but its effect was not observed in time."""


def _wait_guest_action(si: object, name: str, action: str, timeout: float) -> None:
    """Wait until the guest RPC visibly took effect.

    ShutdownGuest/RebootGuest return no task, so the VM is the only evidence:
    poweredOff after a shutdown, VMware Tools gone after a reboot.

    Raises:
        PowerUnconfirmedError: not observed within *timeout* seconds.
    """
    deadline = time.monotonic() + timeout
    while True:
        vm = find_vm(si.RetrieveContent(), name)  # type: ignore[attr-defined]
        if vm is not None:
            if action == "shutdown" and vm.runtime.powerState == _POWERED_OFF:  # type: ignore[attr-defined]
                return
            tools = vm.guest.toolsRunningStatus  # type: ignore[attr-defined]
            if action == "reboot" and tools != "guestToolsRunning":
                return
        if time.monotonic() >= deadline:
            expected = "powered off" if action == "shutdown" else "seen restarting"
            raise PowerUnconfirmedError(
                f"'{action}' was sent to the guest of '{name}', but the VM was not "
                f"{expected} within {timeout:g}s. Check it before acting on it."
            )
        time.sleep(_GUEST_POLL_S)


# ---------------------------------------------------------------------------
# power — STAGE → PAUSE → SUBMIT
# ---------------------------------------------------------------------------


def power(
    si: object,
    name: str,
    action: str,
    *,
    submit: bool = False,
    timeout: float = 600.0,
    as_json: bool = False,
    safety_config_path: str | None = None,
    approved: bool = False,
) -> PowerResult:
    """Change the power state of a VM.

    submit=False (default): resolve everything, print a preview of the planned
        action, return PowerResult(dry_run=True).  NO vCenter/guest mutation.
    submit=True: execute the task or guest call; map any fault to ValueError.

    Args:
        si:      pyVmomi ServiceInstance (from vcenter_session).
        name:    Name of the VM.
        action:  One of on, off, reset, suspend, shutdown, reboot.
        submit:  False = preview only (safe default).  True = execute.
        timeout: Maximum seconds to wait for a task, or for a guest action to show.
        as_json: True suppresses the ``[DRY RUN]`` preview print so a ``--json``
                 caller's stdout stays a single JSON line (the preview text
                 itself carries no information not already in the returned
                 ``PowerResult``).

    Raises:
        ValueError: invalid action; VM not found; precondition not met;
                    task fault or guest-call fault.
        PowerUnconfirmedError: the guest action was sent but not observed in time.
    """
    # ---- STAGE 0: validate action (fail-fast before any vCenter call) -------
    if action not in _VALID_ACTIONS:
        raise ValueError(
            f"Unknown power action '{action}'. Valid actions: {', '.join(_VALID_ACTIONS)}."
        )

    # Enforced here as well as in _main(), so an importer cannot skip it.
    if submit:
        run_safety_check(
            name,
            action,
            safety_config_path=safety_config_path,
            approved=approved,
            submit=True,
        )

    # ---- STAGE 1: locate VM --------------------------------------------------
    content = si.RetrieveContent()  # type: ignore[attr-defined]
    vm = find_vm(content, name)
    if vm is None:
        raise ValueError(
            f"VM '{name}' not found in vCenter inventory. "
            "Verify the VM name and that it is visible to the connected account."
        )

    prev_enum = vm.runtime.powerState  # type: ignore[attr-defined]
    previous = str(prev_enum)
    target = _TARGET_STATE[action]
    used_tools = action in _GUEST_ACTIONS

    # ---- STAGE 2: idempotency (before precondition checks) ------------------
    # Check the enum directly to avoid accidentally matching reset/reboot
    # which also target poweredOn but must never be no-ops on a running VM.
    if action == "on" and prev_enum == _POWERED_ON:
        logger.info("Power no-op | name=%s action=%s already poweredOn", name, action)
        return PowerResult(
            dry_run=False,
            name=name,
            action=action,
            previous_state=previous,
            target_state=target,
            changed=False,
            used_tools=False,
        )
    if action == "off" and prev_enum == _POWERED_OFF:
        logger.info("Power no-op | name=%s action=%s already poweredOff", name, action)
        return PowerResult(
            dry_run=False,
            name=name,
            action=action,
            previous_state=previous,
            target_state=target,
            changed=False,
            used_tools=False,
        )
    if action == "suspend" and prev_enum == _SUSPENDED:
        logger.info("Power no-op | name=%s action=%s already suspended", name, action)
        return PowerResult(
            dry_run=False,
            name=name,
            action=action,
            previous_state=previous,
            target_state=target,
            changed=False,
            used_tools=False,
        )

    # ---- STAGE 3: preconditions (fire in BOTH dry-run and submit modes) ------
    if action in _REQUIRES_POWERED_ON and prev_enum != _POWERED_ON:
        raise ValueError(
            f"Cannot '{action}' VM '{name}': current power state is '{previous}'. "
            f"The VM must be poweredOn for this action."
        )

    if used_tools:
        tools_status = vm.guest.toolsRunningStatus  # type: ignore[attr-defined]
        if tools_status != "guestToolsRunning":
            raise ValueError(
                f"Cannot '{action}' VM '{name}': VMware Tools not running "
                f"(status: '{tools_status}'). Start the guest OS with VMware Tools "
                "before using guest-power actions."
            )

    logger.info(
        "Power preview | name=%s action=%s previous=%s target=%s submit=%s",
        name,
        action,
        previous,
        target,
        submit,
    )

    # ---- PAUSE: dry-run preview (BEFORE any mutation) ------------------------
    if not submit:
        if not as_json:
            print(
                f"[DRY RUN] power '{name}'\n"
                f"  action         : {action}\n"
                f"  previous_state : {previous}\n"
                f"  target_state   : {target}\n"
                f"  used_tools     : {used_tools}\n"
                "Pass --submit to execute."
            )
        return PowerResult(
            dry_run=True,
            name=name,
            action=action,
            previous_state=previous,
            target_state=target,
            changed=False,
            used_tools=used_tools,
        )

    # ---- SUBMIT: execute the power transition --------------------------------
    pre_boot_time = None
    if action in ("on", "reset"):
        pre_boot_time = getattr(vm.runtime, "bootTime", None)  # type: ignore[attr-defined]

    def _marker_getter() -> object:
        content2 = si.RetrieveContent()  # type: ignore[attr-defined]
        vm2 = find_vm(content2, name)
        if vm2 is None:
            return None
        return getattr(vm2.runtime, "bootTime", None)  # type: ignore[attr-defined]

    def _state_safe_getter() -> bool:
        content2 = si.RetrieveContent()  # type: ignore[attr-defined]
        vm2 = find_vm(content2, name)
        if vm2 is None:
            return False
        return vm2.runtime.powerState == prev_enum  # type: ignore[attr-defined]

    try:
        if action == "on":
            run_task_with_selfverify(
                lambda: vm.PowerOnVM_Task(),  # type: ignore[attr-defined]
                _marker_getter,
                pre_marker=pre_boot_time,
                timeout=timeout,
                state_safe_getter=_state_safe_getter,
            )
        elif action == "off":
            task = vm.PowerOffVM_Task()  # type: ignore[attr-defined]
            run_task(task, timeout=timeout)
        elif action == "reset":
            run_task_with_selfverify(
                lambda: vm.ResetVM_Task(),  # type: ignore[attr-defined]
                _marker_getter,
                pre_marker=pre_boot_time,
                timeout=timeout,
                state_safe_getter=_state_safe_getter,
            )
        elif action == "suspend":
            task = vm.SuspendVM_Task()  # type: ignore[attr-defined]
            run_task(task, timeout=timeout)
        elif action == "shutdown":
            vm.ShutdownGuest()  # type: ignore[attr-defined]
        elif action == "reboot":
            vm.RebootGuest()  # type: ignore[attr-defined]
        if used_tools:
            _wait_guest_action(si, name, action, timeout)
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 - actionable re-raise; covers TaskError/TaskTimeout/vim.fault.*/generic
        raise ValueError(f"Power action '{action}' for '{name}' failed: {exc}") from exc

    logger.info("Power action '%s' completed for VM '%s'.", action, name)
    return PowerResult(
        dry_run=False,
        name=name,
        action=action,
        previous_state=previous,
        target_state=target,
        changed=True,
        used_tools=used_tools,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main(argv: list[str] | None = None) -> int:
    from vcenter.config import load_env_config

    load_env_config()
    configure_logging()

    parser = argparse.ArgumentParser(
        description="Change the power state of a vCenter VM (dry-run by default)."
    )
    parser.add_argument("--name", required=True, help="Name of the VM to act on.")
    parser.add_argument(
        "--action",
        required=True,
        choices=list(_VALID_ACTIONS),
        help=(
            "Power action: on, off, reset, suspend (hard vCenter tasks), "
            "shutdown, reboot (graceful via VMware Tools)."
        ),
    )
    add_output_flags(parser)
    add_safety_flags(parser)
    add_timeout_flag(parser)
    add_role_flags(parser, default_role="ops")
    args = parser.parse_args(argv)

    role = resolve_role(args, "rw")
    submit = bool(getattr(args, "submit", False)) and not is_ro_preflight(args)
    if is_ro_preflight(args) and not args.as_json:
        print("[PREFLIGHT] read-only validation (role=ro, no mutation)")

    # Safety guard — enforces only for destructive actions (off/reset/suspend/
    # shutdown/reboot); is_destructive("on") == False so power-on passes through.
    try:
        run_safety_check(
            args.name,
            args.action,
            safety_config_path=args.safety_config,
            approved=args.approve,
            submit=submit,
            as_json=args.as_json,
        )
    except ApprovalRequiredError as exc:
        print(f"[SAFETY DENIED] {exc}", file=sys.stderr)
        return 3
    except OffLimitsError as exc:
        print(f"[SAFETY DENIED] {exc}", file=sys.stderr)
        return 4

    try:
        with vcenter_session(role=role) as si:
            result = power(
                si,
                args.name,
                args.action,
                submit=submit,
                timeout=args.timeout,
                as_json=args.as_json,
                safety_config_path=args.safety_config,
                approved=args.approve,
            )
    except ValueError as exc:
        if args.as_json:
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"error: {exc}")
        return 3 if isinstance(exc, PowerUnconfirmedError) else 1

    state_tag = "[DRY RUN]" if result.dry_run else "[DONE]"
    if not result.changed and not result.dry_run:
        state_tag = "[NO-OP]"

    human = (
        f"{state_tag} {result.name} "
        f"action={result.action} "
        f"previous={result.previous_state} "
        f"target={result.target_state} "
        f"changed={result.changed}"
    )
    emit(result, as_json=args.as_json, human=human)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
