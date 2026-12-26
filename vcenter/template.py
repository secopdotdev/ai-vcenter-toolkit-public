"""Mark a powered-off VM as a vSphere template (one action, dry-run by default).

Why a separate module: not a ReconfigVM change; separate one-action module, in line
with the small chained scripts.  ``MarkAsTemplate`` is its own synchronous
ManagedObject method, not part of the batched ``ReconfigVM_Task`` that
``vcenter.reconfigure`` builds.

Why it exists: ``vcenter.inventory.find_template`` rejects a VM that is not a
template, and ``vcenter.provision_baseline`` imports ``ubuntu-base`` as a normal
VM, so this converts it before clones can use it.

pyVmomi ``VirtualMachine.MarkAsTemplate`` (read from the installed pyVmomi
signature, ``vim.VirtualMachine.MarkAsTemplate.info``): no parameters, returns ``None``, is
synchronous (no task), faults ``InvalidState`` / ``VmConfigFault`` /
``FileFault``, privilege ``VirtualMachine.Provisioning.MarkAsTemplate``.  The
vSphere API requires the VM to be powered off, so this module refuses a
powered-on or suspended VM and never powers it off itself (use
``python -m vcenter.power --action shutdown``).  No undo flag is provided.

Precheck -> plan -> apply -> postcheck:
  * not found                       -> ValueError (exit 1)
  * already a template              -> no-op pass (exit 0), no call
  * powered on / suspended          -> ValueError (exit 1), no call
  * unknown / unparseable state     -> StateUnknownError (exit 2), never pass
  * submit=False                    -> plan only, no call
  * submit=True                     -> MarkAsTemplate(), re-read config.template
                                       must be True, else ValueError (exit 1)

Safety: ``mark-template`` is listed in vcenter.safety's destructive ops, so DENY
blocks, REQUIRE_APPROVAL needs ``--approve``, and a missing config denies.

Exit codes: 0 pass, 1 check failed, 2 could not check, 3 approval required,
4 denied by the safety guard.
"""

from __future__ import annotations

import argparse
import json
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
from vcenter.inventory import find_vm
from vcenter.safety import ApprovalRequiredError, OffLimitsError, add_safety_flags, run_safety_check

logger = logging.getLogger(__name__)

_POWERED_ON = vim.VirtualMachinePowerState.poweredOn  # type: ignore[attr-defined]
_POWERED_OFF = vim.VirtualMachinePowerState.poweredOff  # type: ignore[attr-defined]
_SUSPENDED = vim.VirtualMachinePowerState.suspended  # type: ignore[attr-defined]

_SAFETY_OP = "mark-template"
_ACTION = "mark-as-template"


class StateUnknownError(Exception):
    """The VM's power or template state could not be read or parsed (exit 2)."""


@dataclass(frozen=True)
class TemplateResult:
    """Outcome of mark_template(): dry-run plan, no-op, or live conversion."""

    dry_run: bool
    name: str
    power_state: str
    is_template: bool  # state after this call (plan: current state)
    action: str  # "mark-as-template" or "none"
    changed: bool


def _template_flag(vm: object, name: str) -> bool:
    """Return config.template as a strict bool; anything else is unknown."""
    config = getattr(vm, "config", None)
    flag = getattr(config, "template", None)
    if type(flag) is not bool:
        raise StateUnknownError(
            f"Cannot read config.template of VM '{name}' (got {flag!r}); refusing to guess."
        )
    return flag


def mark_template(si: object, name: str, *, submit: bool = False) -> TemplateResult:
    """Mark VM *name* as a template (dry-run unless submit=True).

    Raises:
        ValueError: VM not found; VM not powered off; MarkAsTemplate fault;
                    postcheck failed.
        StateUnknownError: power/template state unreadable or unparseable.
    """
    content = si.RetrieveContent()  # type: ignore[attr-defined]
    vm = find_vm(content, name)
    if vm is None:
        raise ValueError(
            f"VM '{name}' not found in vCenter inventory. "
            "Verify the VM name and that it is visible to the connected account."
        )

    # ---- precheck ------------------------------------------------------------
    if _template_flag(vm, name):
        logger.info("Template no-op | name=%s already a template", name)
        return TemplateResult(
            dry_run=False,
            name=name,
            power_state=str(vm.runtime.powerState),  # type: ignore[attr-defined]
            is_template=True,
            action="none",
            changed=False,
        )

    state = vm.runtime.powerState  # type: ignore[attr-defined]
    if state == _POWERED_ON or state == _SUSPENDED:
        raise ValueError(
            f"VM '{name}' is {state}; a template can only be made from a powered-off VM. "
            f"Shut it down first: python -m vcenter.power --name {name} --action shutdown "
            "--submit."
        )
    if state != _POWERED_OFF:
        raise StateUnknownError(
            f"Cannot parse power state of VM '{name}' (got {state!r}); refusing to guess."
        )

    # ---- plan ----------------------------------------------------------------
    if not submit:
        return TemplateResult(
            dry_run=True,
            name=name,
            power_state=str(state),
            is_template=False,
            action=_ACTION,
            changed=False,
        )

    # ---- apply ---------------------------------------------------------------
    try:
        vm.MarkAsTemplate()  # type: ignore[attr-defined]
    except Exception as exc:  # noqa: BLE001 - InvalidState/VmConfigFault/FileFault/transport
        raise ValueError(f"MarkAsTemplate failed for '{name}': {exc}") from exc

    # ---- postcheck -----------------------------------------------------------
    vm2 = find_vm(si.RetrieveContent(), name)  # type: ignore[attr-defined]
    if vm2 is None:
        raise ValueError(f"MarkAsTemplate postcheck failed: VM '{name}' no longer found.")
    if not _template_flag(vm2, name):
        raise ValueError(
            f"MarkAsTemplate postcheck failed: VM '{name}' still reports config.template=False."
        )
    logger.info("VM '%s' marked as a template.", name)
    return TemplateResult(
        dry_run=False,
        name=name,
        power_state=str(state),
        is_template=True,
        action=_ACTION,
        changed=True,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main(argv: list[str] | None = None) -> int:
    from vcenter.config import load_env_config

    load_env_config()
    configure_logging()

    parser = argparse.ArgumentParser(
        description=(
            "Mark a powered-off vCenter VM as a template (dry-run by default). "
            "A powered-on VM is refused; shut it down first."
        )
    )
    parser.add_argument("--name", required=True, help="Name of the VM to mark as a template.")
    add_output_flags(parser)
    add_safety_flags(parser)
    add_role_flags(parser, default_role="rw")
    args = parser.parse_args(argv)

    role = resolve_role(args, "rw")
    submit = bool(args.submit) and not is_ro_preflight(args)
    if is_ro_preflight(args) and not args.as_json:
        print("[PREFLIGHT] read-only validation (role=ro, no mutation)")

    try:
        run_safety_check(
            args.name,
            _SAFETY_OP,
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
            result = mark_template(si, args.name, submit=submit)
    except (ValueError, StateUnknownError) as exc:
        if args.as_json:
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"error: {exc}")
        return 2 if isinstance(exc, StateUnknownError) else 1

    if result.dry_run:
        tag = "[DRY RUN]"
    elif result.changed:
        tag = "[DONE]"
    else:
        tag = "[NO-OP]"
    human = (
        f"{tag} {result.name} action={result.action} power_state={result.power_state} "
        f"is_template={result.is_template} changed={result.changed}"
    )
    if result.dry_run:
        human += "\nPass --submit to execute."
    emit(result, as_json=args.as_json, human=human)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
