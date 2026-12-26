# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# ^ pyVmomi 9.1 partial stubs (see ovf.py/hardware.py): DataObject attribute
#   access (e.g. VirtualDisk.deviceInfo.label) is correct at runtime but typed
#   Optional/unknown in the stubs. Exercised by tests/test_reconfigure.py.
"""Reconfigure a VM's CPU, memory, CPU/memory shares, memory reservation, and/or grow a disk.

STAGE → PAUSE → SUBMIT. Shares are always ``custom`` level (``--cpu-shares``,
``--mem-shares``, must be > 0); ``--mem-reservation-mb`` sets the memory reservation
(>= 0; 0 clears it) and is merged with memory shares into one ResourceAllocationInfo.

Builds a single ReconfigVM_Task with all requested changes batched so they land
in one vCenter operation.

STAGE → PAUSE → SUBMIT:
  - submit=False (default): validate everything, print a [DRY RUN] preview.
      NO ReconfigVM_Task is issued.
  - submit=True: execute ReconfigVM_Task via run_task; return applied=True.

All guards (disk-not-found, shrink-refusal, no-change-requested) fire in BOTH
dry-run and submit modes, before the PAUSE split — the same safety contract as
destroy's refuse-by-default.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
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
from vcenter.tasks import TaskError, run_task

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# ReconfigureResult
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReconfigureResult:
    """Outcome of a reconfigure() call, returned whether dry-run or live."""

    dry_run: bool
    name: str
    cpus: int | None
    memory_mb: int | None
    grow_disk: tuple[str, int] | None  # (label, new_size_gb)
    changes: list[str]  # human-readable description of each requested change
    applied: bool
    cpu_shares: int | None = None
    mem_shares: int | None = None
    mem_reservation_mb: int | None = None


# ---------------------------------------------------------------------------
# Disk grow (shared)
# ---------------------------------------------------------------------------


def build_disk_grow_change(
    vm: object,
    name: str,
    disk_label: str,
    new_size_gb: int,
    *,
    allow_noop: bool = False,
    mutate: bool = True,
) -> vim.vm.device.VirtualDeviceSpec | None:
    """Build the ``edit`` device change that grows the named disk to *new_size_gb* (PURE).

    The label-based disk-grow implementation: :func:`reconfigure` and ``vcenter.deploy`` (the
    onboard ``disk_gb`` field) both call it. (``vcenter.provision.ovf`` keeps its own
    first-disk grow for a streamed import: different lookup and error contract, pinned by its
    tests.) With ``mutate=True`` (what
    :func:`reconfigure` has always done) the VM's own disk object is edited in place; with
    ``mutate=False`` a copy is edited and the VM's object is left untouched.
    Shrinking is always refused; an equal size is refused unless *allow_noop*, in which
    case ``None`` is returned (nothing to change).

    Raises:
        ValueError: the disk label is not found on *vm*, or the size is a shrink (or an
            equal size when *allow_noop* is false).
    """
    matched: vim.vm.device.VirtualDisk | None = None
    for dev in vm.config.hardware.device:
        if isinstance(dev, vim.vm.device.VirtualDisk) and dev.deviceInfo.label == disk_label:
            matched = dev
            break
    if matched is None:
        raise ValueError(
            f"Disk '{disk_label}' not found on VM '{name}'. "
            "Verify the disk label (e.g. 'Hard disk 1')."
        )

    new_kb = new_size_gb * 1024 * 1024
    current_kb = matched.capacityInKB
    current_gib = current_kb / (1024 * 1024)
    if new_kb == current_kb and allow_noop:
        return None
    if new_kb <= current_kb:
        raise ValueError(
            f"Cannot shrink or no-op disk '{disk_label}' on VM '{name}': "
            f"current size is {current_gib:.0f} GiB, requested {new_size_gb} GiB. "
            "Specify a size larger than the current disk to grow it."
        )

    grown = matched if mutate else copy.deepcopy(matched)
    grown.capacityInKB = new_kb
    # Set both: vSphere 8.x may prefer capacityInBytes when the two disagree, and a live disk
    # still carries the server-filled old capacityInBytes (govmomi#2889).
    grown.capacityInBytes = new_kb * 1024
    dev_spec = vim.vm.device.VirtualDeviceSpec()
    dev_spec.operation = vim.vm.device.VirtualDeviceSpec.Operation.edit
    dev_spec.device = grown
    return dev_spec


def disk_capacity_kb(vm: object, disk_label: str) -> int | None:
    """Live capacityInKB of the named disk on *vm* (a fresh read), or None if absent."""
    for dev in vm.config.hardware.device:
        if isinstance(dev, vim.vm.device.VirtualDisk) and dev.deviceInfo.label == disk_label:
            return dev.capacityInKB
    return None


# ---------------------------------------------------------------------------
# reconfigure — STAGE → PAUSE → SUBMIT
# ---------------------------------------------------------------------------


def reconfigure(
    si: object,
    name: str,
    *,
    cpus: int | None = None,
    memory_mb: int | None = None,
    grow_disk: tuple[str, int] | None = None,
    cpu_shares: int | None = None,
    mem_shares: int | None = None,
    mem_reservation_mb: int | None = None,
    submit: bool = False,
    timeout: float = 600.0,
    as_json: bool = False,
    safety_config_path: str | None = None,
    approved: bool = False,
) -> ReconfigureResult:
    """Reconfigure CPU, memory, and/or grow a named disk in one ReconfigVM_Task.

    submit=False (default): validate, build the spec, print a preview of planned
        changes, return ReconfigureResult(dry_run=True, applied=False).
        ReconfigVM_Task is NEVER called.
    submit=True: execute ReconfigVM_Task via run_task; map faults to ValueError
        naming the VM; return ReconfigureResult(dry_run=False, applied=True).

    Args:
        si:        pyVmomi ServiceInstance (from vcenter_session).
        name:      Name of the VM to reconfigure.
        cpus:      New vCPU count (must be > 0 if given).
        memory_mb: New memory in MB (must be > 0 if given).
        grow_disk: ``(disk_label, new_size_gb)`` — find the named VirtualDisk
            and resize it.  Shrinking or a no-op grow are always refused.
        cpu_shares: Custom CPU shares (must be > 0 if given).
        mem_shares: Custom memory shares (must be > 0 if given).
        mem_reservation_mb: Memory reservation in MB (>= 0; 0 clears it).
        submit:    If False (default), preview only.  If True, execute.
        timeout:   Maximum seconds to wait for ReconfigVM_Task (default 600).
        as_json:   True suppresses the ``[DRY RUN]`` preview print so a
                   ``--json`` caller's stdout stays a single JSON line.

    Raises:
        ValueError: VM not found; no change requested; invalid cpus/memory_mb;
            disk label not found; shrink attempted; task fault.
        SafetyError: submit=True and the safety config does not allow this VM.
    """
    # Enforced here as well as in _main(), so an importer cannot skip it.
    if submit:
        run_safety_check(
            name,
            "reconfigure",
            safety_config_path=safety_config_path,
            approved=approved,
            submit=True,
        )
    # ---- STAGE: locate VM ---------------------------------------------------
    content = si.RetrieveContent()
    vm = find_vm(content, name)
    if vm is None:
        raise ValueError(
            f"VM '{name}' not found in vCenter inventory. "
            "Verify the VM name and that it is visible to the connected account."
        )

    # ---- STAGE: require at least one change ---------------------------------
    if (
        cpus is None
        and memory_mb is None
        and grow_disk is None
        and cpu_shares is None
        and mem_shares is None
        and mem_reservation_mb is None
    ):
        raise ValueError(
            f"Nothing to reconfigure for VM '{name}': specify at least one of "
            "--cpus, --memory-mb, --grow-disk, --cpu-shares, --mem-shares, "
            "or --mem-reservation-mb."
        )

    # ---- STAGE: validate scalar inputs --------------------------------------
    if cpus is not None and cpus <= 0:
        raise ValueError(f"Invalid cpus value {cpus!r} for VM '{name}': must be > 0.")
    if memory_mb is not None and memory_mb <= 0:
        raise ValueError(f"Invalid memory_mb value {memory_mb!r} for VM '{name}': must be > 0.")

    if cpu_shares is not None and cpu_shares <= 0:
        raise ValueError(f"Invalid cpu_shares value {cpu_shares!r} for VM '{name}': must be > 0.")
    if mem_shares is not None and mem_shares <= 0:
        raise ValueError(f"Invalid mem_shares value {mem_shares!r} for VM '{name}': must be > 0.")
    if mem_reservation_mb is not None and mem_reservation_mb < 0:
        raise ValueError(
            f"Invalid mem_reservation_mb value {mem_reservation_mb!r} for VM '{name}': "
            "must be >= 0."
        )

    # ---- STAGE: build ConfigSpec (all guards fire here, before PAUSE) --------
    spec = vim.vm.ConfigSpec()
    changes: list[str] = []

    # A value the VM already has is not a change: it is neither sent nor reported applied.
    if cpus is not None and cpus != vm.config.hardware.numCPU:
        spec.numCPUs = cpus
        changes.append(f"cpus: {cpus}")

    if memory_mb is not None and memory_mb != vm.config.hardware.memoryMB:
        spec.memoryMB = memory_mb
        changes.append(f"memory_mb: {memory_mb}")

    if cpu_shares is not None:
        spec.cpuAllocation = vim.ResourceAllocationInfo(
            shares=vim.SharesInfo(level="custom", shares=cpu_shares)  # pyright: ignore[reportCallIssue]
        )
        changes.append(f"cpu_shares: custom {cpu_shares}")

    if mem_shares is not None or mem_reservation_mb is not None:
        mem_alloc = vim.ResourceAllocationInfo()
        if mem_shares is not None:
            mem_alloc.shares = vim.SharesInfo(level="custom", shares=mem_shares)  # pyright: ignore[reportCallIssue]
            changes.append(f"mem_shares: custom {mem_shares}")
        if mem_reservation_mb is not None:
            mem_alloc.reservation = mem_reservation_mb
            changes.append(f"mem_reservation_mb: {mem_reservation_mb}")
        spec.memoryAllocation = mem_alloc

    if grow_disk is not None:
        disk_label, new_size_gb = grow_disk

        change = build_disk_grow_change(vm, name, disk_label, new_size_gb)
        spec.deviceChange = [change]

        changes.append(f"grow disk '{disk_label}' -> {new_size_gb} GiB")

    # ---- PAUSE: dry-run preview (BEFORE any mutation) -----------------------
    logger.info(
        "Reconfigure preview | name=%s changes=%s submit=%s",
        name,
        changes,
        submit,
    )

    if not submit:
        if not as_json:
            print(
                f"[DRY RUN] reconfigure '{name}'\n"
                + "\n".join(f"  {c}" for c in changes or ["nothing to change"])
                + "\nPass --submit to execute."
            )
        return ReconfigureResult(
            dry_run=True,
            name=name,
            cpus=cpus,
            memory_mb=memory_mb,
            grow_disk=grow_disk,
            changes=changes,
            applied=False,
            cpu_shares=cpu_shares,
            mem_shares=mem_shares,
            mem_reservation_mb=mem_reservation_mb,
        )

    if not changes:
        logger.info("VM '%s' already has the requested values; nothing to reconfigure.", name)
        return ReconfigureResult(
            dry_run=False,
            name=name,
            cpus=cpus,
            memory_mb=memory_mb,
            grow_disk=grow_disk,
            changes=changes,
            applied=False,
            cpu_shares=cpu_shares,
            mem_shares=mem_shares,
            mem_reservation_mb=mem_reservation_mb,
        )

    # ---- SUBMIT: execute ReconfigVM_Task ------------------------------------
    logger.info("Submitting ReconfigVM_Task for VM '%s' ...", name)
    try:
        task = vm.ReconfigVM_Task(spec=spec)
        run_task(task, timeout=timeout)
    except TaskError as exc:
        raise ValueError(f"Reconfigure task for '{name}' failed: {exc}") from exc
    except vim.fault.InvalidState as exc:
        raise ValueError(f"Reconfigure failed for '{name}': invalid VM state — {exc}") from exc
    except vim.fault.VimFault as exc:
        raise ValueError(f"Reconfigure failed for '{name}': vCenter fault — {exc}") from exc
    except Exception as exc:  # noqa: BLE001 - actionable re-raise; covers vim.fault.* + generic
        raise ValueError(f"Reconfigure task for '{name}' failed: {exc}") from exc

    logger.info("VM '%s' reconfigured successfully.", name)
    return ReconfigureResult(
        dry_run=False,
        name=name,
        cpus=cpus,
        memory_mb=memory_mb,
        grow_disk=grow_disk,
        changes=changes,
        applied=True,
        cpu_shares=cpu_shares,
        mem_shares=mem_shares,
        mem_reservation_mb=mem_reservation_mb,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_grow_disk(value: str) -> tuple[str, int]:
    """Parse ``"Label:SIZE_GB"`` into ``(label, size_gb)``.

    The split uses ``rsplit(":", 1)`` so labels containing colons are handled
    correctly (the size is always the final token).

    Raises:
        argparse.ArgumentTypeError: the value is malformed (wrong format or
            non-integer size).
    """
    parts = value.rsplit(":", 1)
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"--grow-disk must be in 'Label:SIZE_GB' format, got: {value!r}"
        )
    label, size_str = parts
    if not label:
        raise argparse.ArgumentTypeError(f"--grow-disk label is empty in: {value!r}")
    try:
        size_gb = int(size_str)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"--grow-disk size must be an integer (GiB), got: {size_str!r}"
        ) from None
    return (label, size_gb)


def _main(argv: list[str] | None = None) -> int:
    from vcenter.config import load_env_config

    load_env_config()
    configure_logging()

    parser = argparse.ArgumentParser(
        description="Reconfigure a vCenter VM's CPU, memory, and/or disk (dry-run by default)."
    )
    parser.add_argument("--name", required=True, help="Name of the VM to reconfigure.")
    parser.add_argument(
        "--cpus",
        type=int,
        default=None,
        help="New vCPU count (must be > 0).",
    )
    parser.add_argument(
        "--memory-mb",
        type=int,
        default=None,
        dest="memory_mb",
        help="New memory in MB (must be > 0).",
    )
    parser.add_argument(
        "--grow-disk",
        type=_parse_grow_disk,
        default=None,
        dest="grow_disk",
        metavar="LABEL:SIZE_GB",
        help=(
            "Grow a named disk to SIZE_GB GiB, e.g. 'Hard disk 1:120'. "
            "Only growing is permitted; shrinking or a no-op are refused."
        ),
    )
    parser.add_argument(
        "--cpu-shares",
        type=int,
        default=None,
        dest="cpu_shares",
        help="Custom CPU shares (must be > 0).",
    )
    parser.add_argument(
        "--mem-shares",
        type=int,
        default=None,
        dest="mem_shares",
        help="Custom memory shares (must be > 0).",
    )
    parser.add_argument(
        "--mem-reservation-mb",
        type=int,
        default=None,
        dest="mem_reservation_mb",
        help="Memory reservation in MB (>= 0; 0 clears it).",
    )
    add_output_flags(parser)
    add_safety_flags(parser)
    add_timeout_flag(parser)
    add_role_flags(parser, default_role="rw")
    args = parser.parse_args(argv)

    role = resolve_role(args, "rw")
    submit = bool(getattr(args, "submit", False)) and not is_ro_preflight(args)
    if is_ro_preflight(args) and not args.as_json:
        print("[PREFLIGHT] read-only validation (role=ro, no mutation)")

    # Safety guard — preview on dry-run, enforce on --submit.
    try:
        run_safety_check(
            args.name,
            "reconfigure",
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
            result = reconfigure(
                si,
                args.name,
                cpus=args.cpus,
                memory_mb=args.memory_mb,
                grow_disk=args.grow_disk,
                cpu_shares=args.cpu_shares,
                mem_shares=args.mem_shares,
                mem_reservation_mb=args.mem_reservation_mb,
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
        return 1

    state = "[DRY RUN]" if result.dry_run else "[RECONFIGURED]"
    if not result.dry_run and not result.applied:
        state = "[NO-OP]"
    human = (
        f"{state} {result.name} "
        f"(cpus={result.cpus}, memory_mb={result.memory_mb}, "
        f"grow_disk={result.grow_disk}, cpu_shares={result.cpu_shares}, "
        f"mem_shares={result.mem_shares}, "
        f"mem_reservation_mb={result.mem_reservation_mb}, applied={result.applied})"
    )
    emit(result, as_json=args.as_json, human=human)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
