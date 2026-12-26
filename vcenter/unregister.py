# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# Why: pyVmomi's partial stubs misreport managed-object attributes and optional members.
"""Remove a stale/orphaned VM's inventory record — files are NEVER deleted.

This is the inventory-cleanup counterpart to ``destroy.py``:

    unregister   Remove a VM's registration from vCenter via the synchronous
                 ``VirtualMachine.UnregisterVM()`` method (NOT a *_Task, no disk
                 I/O). The VMDK/VMX files remain on the datastore untouched, so
                 the operation is reversible by re-registering the .vmx.

An orphaned record can point at files that another VM uses, so it is removed from
inventory only — NEVER with ``Destroy_Task``, which deletes files.

Fail-closed + force-independent: refuses unless the target is in a dead state
(orphaned / inaccessible / invalid) AND poweredOff AND (if --expect-moref given) its
MoRef matches. A ``connected`` (healthy) VM is categorically un-targetable — there is
no --force that bypasses this. Privilege: ``VirtualMachine.Inventory.Unregister``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass

from vcenter.cli import (
    add_output_flags,
    add_role_flags,
    configure_logging,
    emit,
    is_ro_preflight,
    resolve_role,
)
from vcenter.client import vcenter_session
from vcenter.inventory import DuplicateNameError, find_vm, find_vms
from vcenter.safety import ApprovalRequiredError, OffLimitsError, add_safety_flags, run_safety_check

# States that mark a VM record as "dead" — the only ones we will ever unregister.
_DEAD_STATES = ("orphaned", "inaccessible", "invalid")


@dataclass(frozen=True)
class UnregisterResult:
    dry_run: bool
    vm: str
    moref: str
    connection_state: str
    power_state: str
    vmx_path: str
    refused: bool
    refusals: tuple[str, ...]
    applied: bool


def unregister_vm(
    si: object,
    vm_name: str,
    *,
    expect_moref: str | None = None,
    allow_states: tuple[str, ...] = _DEAD_STATES,
    submit: bool = False,
) -> UnregisterResult:
    """Remove a dead VM record from inventory (files untouched). Fail-closed.

    Hard refusals (fire in BOTH dry-run and submit, no --force bypass):
    MoRef mismatch (when *expect_moref* given), connectionState not in
    *allow_states* (i.e. the VM is healthy/connected), or powerState != poweredOff.
    ``UnregisterVM()`` is synchronous — no task to await.
    """
    content = si.RetrieveContent()
    try:
        vm = find_vm(content, vm_name)
    except DuplicateNameError:
        # A stale record often shares the live VM's name; the MoRef says which one is meant.
        vm = next((v for v in find_vms(content, vm_name) if str(v._moId) == expect_moref), None)
        if vm is None:
            raise
    if vm is None:
        raise ValueError(f"VM '{vm_name}' not found in vCenter inventory.")

    moref = str(vm._moId)
    conn = str(vm.runtime.connectionState)
    power = str(vm.runtime.powerState)
    try:
        vmx = vm.config.files.vmPathName if vm.config and vm.config.files else "?"
    except Exception:  # noqa: BLE001 — orphaned VMs can fault on config access
        vmx = "?"

    refusals: list[str] = []
    if expect_moref is not None and moref != expect_moref:
        refusals.append(f"MoRef {moref} != expected {expect_moref}")
    if conn not in allow_states:
        refusals.append(
            f"connectionState={conn} (refusing; only {list(allow_states)} may be unregistered)"
        )
    if power != "poweredOff":
        refusals.append(f"powerState={power} (expected poweredOff)")

    base = {
        "vm": vm_name,
        "moref": moref,
        "connection_state": conn,
        "power_state": power,
        "vmx_path": str(vmx),
    }

    if refusals:
        if submit:
            raise ValueError(f"unregister REFUSED for '{vm_name}': " + "; ".join(refusals))
        return UnregisterResult(
            dry_run=True, refused=True, refusals=tuple(refusals), applied=False, **base
        )

    if not submit:
        return UnregisterResult(dry_run=True, refused=False, refusals=(), applied=False, **base)

    try:
        vm.UnregisterVM()  # synchronous — removes the record, leaves files on disk
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"UnregisterVM for '{vm_name}' failed: {exc}") from exc

    return UnregisterResult(dry_run=False, refused=False, refusals=(), applied=True, **base)


def _main(argv: list[str] | None = None) -> int:
    from vcenter.config import load_env_config

    load_env_config()
    configure_logging()
    parser = argparse.ArgumentParser(
        description=(
            "Remove a stale/orphaned VM's inventory record (files are NEVER deleted; "
            "dry-run by default — pass --submit to act)."
        )
    )
    parser.add_argument("--vm", required=True, help="VM name to unregister (exact match).")
    parser.add_argument(
        "--expect-moref",
        default=None,
        help=(
            "Optional MoRef guard (e.g. vm-100); refuse if resolved VM differs. "
            "Also picks the record when several VMs share the name."
        ),
    )
    add_output_flags(parser)
    add_safety_flags(parser)
    add_role_flags(parser, default_role="rw")
    args = parser.parse_args(argv)

    role = resolve_role(args, "rw")
    submit = bool(getattr(args, "submit", False)) and not is_ro_preflight(args)
    if is_ro_preflight(args) and not args.as_json:
        print("[PREFLIGHT] read-only validation (role=ro, no mutation)")

    # Safety guard — preview disposition on dry-run; enforce on --submit.
    # Unregistering is record-only (files stay on the datastore), but it
    # permanently severs the VM's vCenter identity/inventory membership —
    # not something to allow silently on an unclassified VM.
    try:
        run_safety_check(
            args.vm,
            "unregister",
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
            r = unregister_vm(si, args.vm, expect_moref=args.expect_moref, submit=submit)
            tag = "[DONE]" if r.applied else ("[REFUSED]" if r.refused else "[DRY RUN]")
            human = (
                f"{tag} unregister {r.vm} (MoRef {r.moref}) conn={r.connection_state} "
                f"power={r.power_state} applied={r.applied}\n  vmx: {r.vmx_path}"
            )
            if r.refused:
                human += "\n  REFUSALS: " + "; ".join(r.refusals)
            elif not r.applied:
                human += "\n  Guards pass. Pass --submit to remove the record (files kept)."
            emit(r, as_json=args.as_json, human=human)
            return 0
    except ValueError as exc:
        if args.as_json:
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
