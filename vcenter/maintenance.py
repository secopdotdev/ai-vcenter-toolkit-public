# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# Why: pyVmomi's partial stubs misreport managed-object attributes and optional members.
"""Host maintenance mode — STAGE → PAUSE → SUBMIT.

Actions
-------
enter  — HostSystem.EnterMaintenanceMode_Task(timeout, evacuatePoweredOffVms,
         maintenanceModeSpec=None)
exit   — HostSystem.ExitMaintenanceMode_Task(timeout)
status — read-only; HostSystem.runtime.inMaintenanceMode

STAGE → PAUSE → SUBMIT
  submit=False (default): validate, print [DRY RUN] preview, no mutation.
  submit=True:  execute the task via run_task.

VCSA self-defeat guard
  The VCSA VM may have nowhere safe to move. Entering
  maintenance on the host that runs it would sever the vCenter connection
  mid-task with no safe evacuation target. The STAGE detects this via
  si.content.about.instanceUuid matched against
  VirtualMachine.config.instanceUuid on all VMs on the target host.
  When a match is found the module refuses unless force_vcsa_risk=True.
  The probe fails CLOSED: a read error means "the VCSA might be here", so it
  refuses too rather than silently permitting the operation.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass

from pyVmomi import vim  # noqa: F401  # imported for pyright

from vcenter.cli import (
    add_output_flags,
    add_role_flags,
    configure_logging,
    emit,
    is_ro_preflight,
    resolve_role,
)
from vcenter.client import vcenter_session
from vcenter.inventory import find_host
from vcenter.safety import (
    ApprovalRequiredError,
    OffLimitsError,
    add_safety_flags,
    run_safety_check,
)
from vcenter.tasks import run_task

logger = logging.getLogger(__name__)

_VALID_ACTIONS = ("enter", "exit", "status")


@dataclass(frozen=True)
class MaintenanceResult:
    """Outcome of a maintenance() call."""

    dry_run: bool
    host: str
    action: str
    previous_in_maintenance: bool
    changed: bool


def _vcsa_runs_on_host(content: object, host_mo: object) -> bool:
    """Return True if the VCSA VM is registered on host_mo.

    Fails CLOSED. Any read error — an unreadable ``content.about.instanceUuid``, an
    unreadable ``host_mo.vm``, or a single VM whose config cannot be read — leaves the
    answer unknown, and unknown must mean "the VCSA might be here". Returning False on
    a read error would make this guard permit the one operation it exists to refuse.
    True (rather than re-raising) keeps the caller's ``[BLOCKED]`` message, its
    fires-before-``--submit`` ordering, and the ``force_vcsa_risk`` override intact.
    """
    try:
        vcsa_uuid = content.about.instanceUuid
        if not vcsa_uuid:
            logger.warning(
                "VCSA guard: vCenter reported no instanceUuid, so no VM can be matched "
                "against it; treating the VCSA as possibly resident (fail closed)."
            )
            return True
        host_vms = host_mo.vm
        if host_vms is None:
            logger.warning(
                "VCSA guard: host reported no VM list; an absent list is unknown, not "
                "empty, so the VCSA may be resident (fail closed)."
            )
            return True
        for vm in host_vms:
            try:
                if vm.config.instanceUuid == vcsa_uuid:
                    return True
            except Exception:  # noqa: BLE001
                logger.warning(
                    "VCSA guard: a VM on this host has an unreadable instanceUuid; "
                    "treating it as possibly the VCSA (fail closed)."
                )
                return True
    except Exception:  # noqa: BLE001
        logger.warning(
            "VCSA guard: host/vCenter state unreadable; treating the VCSA as possibly "
            "resident on this host (fail closed)."
        )
        return True
    return False


def maintenance(
    si: object,
    host: str,
    action: str,
    *,
    submit: bool = False,
    evacuate_powered_off: bool = False,
    task_timeout: float = 0.0,
    force_vcsa_risk: bool = False,
    as_json: bool = False,
) -> MaintenanceResult:
    """Enter, exit, or report maintenance mode for a named ESXi host.

    submit=False (default): resolve + preview, no mutation.
    submit=True: execute via run_task.

    Args:
        si:                  pyVmomi ServiceInstance.
        host:                Host name or IP as known in vCenter inventory.
        action:              One of enter, exit, status.
        submit:              False = preview only (safe default). True = execute.
        evacuate_powered_off: Pass True to evacuatePoweredOffVms (default False).
        task_timeout:        Seconds for the task. 0 = vCenter default.
        force_vcsa_risk:     Bypass the VCSA self-defeat guard.
        as_json:             True suppresses the ``[STATUS]``/``[DRY RUN]`` prints
                              so a ``--json`` caller's stdout stays a single JSON line.

    Raises:
        ValueError: unknown action; host not found; VCSA self-defeat (unless forced);
                    task fault.
    """
    if action not in _VALID_ACTIONS:
        raise ValueError(
            f"Unknown maintenance action '{action}'. Valid: {', '.join(_VALID_ACTIONS)}."
        )

    content = si.RetrieveContent()
    host_mo = find_host(content, host)
    if host_mo is None:
        raise ValueError(
            f"Host '{host}' not found in vCenter inventory. "
            "Verify the host name/IP and inventory visibility."
        )

    in_maintenance: bool = bool(host_mo.runtime.inMaintenanceMode)

    # ---- status (read-only, no submit gate) ----------------------------------
    if action == "status":
        state = "in maintenance" if in_maintenance else "not in maintenance"
        if not as_json:
            print(f"[STATUS] {host}: {state}")
        return MaintenanceResult(
            dry_run=False,
            host=host,
            action=action,
            previous_in_maintenance=in_maintenance,
            changed=False,
        )

    # ---- idempotency ---------------------------------------------------------
    if action == "enter" and in_maintenance:
        logger.info("Maintenance no-op | host=%s already in maintenance", host)
        return MaintenanceResult(
            dry_run=False,
            host=host,
            action=action,
            previous_in_maintenance=True,
            changed=False,
        )
    if action == "exit" and not in_maintenance:
        logger.info("Maintenance no-op | host=%s already not in maintenance", host)
        return MaintenanceResult(
            dry_run=False,
            host=host,
            action=action,
            previous_in_maintenance=False,
            changed=False,
        )

    # ---- VCSA self-defeat guard (fires in both modes) ------------------------
    if action == "enter" and not force_vcsa_risk:
        if _vcsa_runs_on_host(content, host_mo):
            raise ValueError(
                f"[BLOCKED] Host '{host}' is running the VCSA VM, or its state "
                "could not be read and so cannot be ruled out. "
                "Entering maintenance mode will sever the vCenter connection "
                "with no safe evacuation target. "
                "If you understand the risk, pass --force-vcsa-risk."
            )

    # ---- evacuation warning --------------------------------------------------
    if action == "enter" and evacuate_powered_off:
        try:
            vm_count = len(list(host_mo.vm or []))
        except Exception:  # noqa: BLE001
            vm_count = "?"
        logger.warning(
            "Host '%s' has %s VMs. Ensure evacuation target has sufficient capacity.",
            host,
            vm_count,
        )

    logger.info(
        "Maintenance preview | host=%s action=%s evacuate=%s submit=%s",
        host,
        action,
        evacuate_powered_off,
        submit,
    )

    # ---- PAUSE: dry-run preview -----------------------------------------------
    if not submit:
        if not as_json:
            evac_note = (
                f"  evacuatePoweredOffVms : {evacuate_powered_off}\n" if action == "enter" else ""
            )
            print(
                f"[DRY RUN] maintenance '{host}'\n"
                f"  action              : {action}\n"
                f"  previous_maintenance: {in_maintenance}\n"
                f"{evac_note}"
                "Pass --submit to execute."
            )
        return MaintenanceResult(
            dry_run=True,
            host=host,
            action=action,
            previous_in_maintenance=in_maintenance,
            changed=False,
        )

    # ---- SUBMIT: execute the task --------------------------------------------
    _run_timeout = task_timeout if task_timeout > 0 else 600.0
    try:
        if action == "enter":
            task = host_mo.EnterMaintenanceMode_Task(
                timeout=int(task_timeout),
                evacuatePoweredOffVms=evacuate_powered_off,
                maintenanceModeSpec=None,
            )
        else:  # exit
            task = host_mo.ExitMaintenanceMode_Task(
                timeout=int(task_timeout),
            )
        run_task(task, timeout=_run_timeout)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Maintenance action '{action}' on '{host}' failed: {exc}") from exc

    logger.info("Maintenance action '%s' completed for host '%s'.", action, host)
    return MaintenanceResult(
        dry_run=False,
        host=host,
        action=action,
        previous_in_maintenance=in_maintenance,
        changed=True,
    )


def _main(argv: list[str] | None = None) -> int:
    from vcenter.config import load_env_config

    load_env_config()
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Manage ESXi host maintenance mode (dry-run by default)."
    )
    parser.add_argument("--host", required=True, help="Host name or IP in vCenter.")
    parser.add_argument(
        "--action",
        required=True,
        choices=list(_VALID_ACTIONS),
        help="enter, exit, or status.",
    )
    parser.add_argument(
        "--evacuate-powered-off",
        action="store_true",
        help="Pass evacuatePoweredOffVms=True to EnterMaintenanceMode_Task.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=0.0,
        help="Seconds for the maintenance task (0 = vCenter default).",
    )
    parser.add_argument(
        "--force-vcsa-risk",
        action="store_true",
        help="Bypass the VCSA self-defeat guard. Expert use only.",
    )
    add_output_flags(parser)
    add_safety_flags(parser)
    add_role_flags(parser, default_role="ops")
    args = parser.parse_args(argv)

    role = resolve_role(args, "rw")
    submit = bool(getattr(args, "submit", False)) and not is_ro_preflight(args)
    if is_ro_preflight(args) and not args.as_json:
        print("[PREFLIGHT] read-only validation (role=ro, no mutation)")

    # Safety guard — only "enter" is gated: it can evacuate/strand every VM on
    # the host and, per the VCSA self-defeat guard above, risks severing the
    # vCenter connection outright. "exit" only restores scheduling eligibility
    # to a host already taken out of service — reversible, nothing discarded.
    # Fires before the session opens (mirrors destroy.py): a denied host is
    # never contacted. The target is a host: only an exact ``owned_hosts`` entry
    # (with --approve) permits it; VM globs and VM names never do.
    if args.action == "enter":
        try:
            run_safety_check(
                args.host,
                "maintenance-enter",
                safety_config_path=args.safety_config,
                approved=args.approve,
                submit=submit,
                as_json=args.as_json,
                kind="host",
            )
        except ApprovalRequiredError as exc:
            print(f"[SAFETY DENIED] {exc}", file=sys.stderr)
            return 3
        except OffLimitsError as exc:
            print(f"[SAFETY DENIED] {exc}", file=sys.stderr)
            return 4

    try:
        with vcenter_session(role=role) as si:
            result = maintenance(
                si,
                args.host,
                args.action,
                submit=submit,
                evacuate_powered_off=args.evacuate_powered_off,
                task_timeout=args.timeout,
                force_vcsa_risk=args.force_vcsa_risk,
                as_json=args.as_json,
            )
    except ValueError as exc:
        if args.as_json:
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"error: {exc}")
        return 1

    if result.action == "status":
        state = "in maintenance" if result.previous_in_maintenance else "not in maintenance"
        human = f"[STATUS] {result.host}: {state}"
    elif result.dry_run:
        human = f"[DRY RUN] {result.host} action={result.action}"
    elif not result.changed:
        human = f"[NO-OP] {result.host} action={result.action} (already in target state)"
    else:
        human = f"[DONE] {result.host} action={result.action} changed=True"

    emit(result, as_json=args.as_json, human=human)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
