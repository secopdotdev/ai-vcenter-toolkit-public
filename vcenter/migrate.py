# pyright: reportAttributeAccessIssue=false
# Why: pyVmomi's partial stubs misreport managed-object attributes.
"""vMotion a VM via a single RelocateVM_Task — STAGE → PAUSE → SUBMIT pattern.

STAGE → PAUSE → SUBMIT:
  - submit=False (default): resolve targets, print a [DRY RUN] preview. NO mutation.
  - submit=True:            build RelocateSpec and call RelocateVM_Task.

At least one of host, datastore, or pool must be provided; any combination is valid.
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
    add_timeout_flag,
    configure_logging,
    emit,
    is_ro_preflight,
    resolve_role,
)
from vcenter.client import vcenter_session
from vcenter.inventory import find_datastore, find_host, find_resource_pool, find_vm
from vcenter.safety import ApprovalRequiredError, OffLimitsError, add_safety_flags, run_safety_check
from vcenter.tasks import TaskError, run_task

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# MigrateResult
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MigrateResult:
    """Outcome of a migrate() call, returned whether dry-run or live."""

    dry_run: bool
    name: str
    target_host: str | None
    target_datastore: str | None
    target_pool: str | None
    migrated: bool


# ---------------------------------------------------------------------------
# migrate — STAGE → PAUSE → SUBMIT
# ---------------------------------------------------------------------------


def migrate(
    si: object,
    name: str,
    *,
    host: str | None = None,
    datastore: str | None = None,
    pool: str | None = None,
    submit: bool = False,
    timeout: float = 600.0,
    as_json: bool = False,
    safety_config_path: str | None = None,
    approved: bool = False,
) -> MigrateResult:
    """vMotion a VM to a new compute host, datastore, resource pool, or any combination.

    submit=False (default): resolve all requested targets, print a preview of the
        planned migration, return MigrateResult(dry_run=True, migrated=False).
        RelocateVM_Task is NEVER called.
    submit=True: build a vim.vm.RelocateSpec and call RelocateVM_Task; wait for
        completion via run_task; return MigrateResult(dry_run=False, migrated=True).

    Args:
        si:        pyVmomi ServiceInstance (from vcenter_session).
        name:      Name of the VM to migrate.
        host:      Target ESXi host name (optional).
        datastore: Target datastore name (optional).
        pool:      Target resource pool name (optional).
        submit:    If False (default), preview only.  If True, execute the migration.
        timeout:   Maximum seconds to wait for the RelocateVM_Task (default 600).
        as_json:   True suppresses the ``[DRY RUN]`` preview print so a
                   ``--json`` caller's stdout stays a single JSON line.

    Raises:
        ValueError: VM not found; no target specified; any named target not found;
                    RelocateVM_Task fault or unexpected error.
        SafetyError: submit=True and the safety config does not allow this VM.
    """
    # Enforced here as well as in _main(), so an importer cannot skip it.
    if submit:
        run_safety_check(
            name,
            "migrate",
            safety_config_path=safety_config_path,
            approved=approved,
            submit=True,
        )
    content = si.RetrieveContent()

    # ---- STAGE: locate VM ----------------------------------------------------
    vm = find_vm(content, name)
    if vm is None:
        raise ValueError(
            f"VM '{name}' not found in vCenter inventory. "
            "Verify the VM name and that it is visible to the connected account."
        )

    # ---- STAGE: require at least one target ----------------------------------
    if host is None and datastore is None and pool is None:
        raise ValueError("nothing to migrate: specify --host, --datastore, and/or --resource-pool")

    # ---- STAGE: resolve each provided target ---------------------------------
    resolved_host: object = None
    if host is not None:
        resolved_host = find_host(content, host)
        if resolved_host is None:
            raise ValueError(
                f"Host '{host}' not found in vCenter inventory. "
                "Verify the host name and that it is visible to the connected account."
            )

    resolved_datastore: object = None
    if datastore is not None:
        resolved_datastore = find_datastore(content, datastore)
        if resolved_datastore is None:
            raise ValueError(
                f"Datastore '{datastore}' not found in vCenter inventory. "
                "Verify the datastore name and that it is visible to the connected account."
            )

    resolved_pool: object = None
    if pool is not None:
        resolved_pool = find_resource_pool(content, pool)
        if resolved_pool is None:
            raise ValueError(
                f"Resource pool '{pool}' not found in vCenter inventory. "
                "Verify the resource pool name and that it is visible to the connected account."
            )

    # ---- PAUSE: dry-run preview -----------------------------------------------
    logger.info(
        "Migrate preview | name=%s host=%s datastore=%s pool=%s",
        name,
        host,
        datastore,
        pool,
    )

    if not submit:
        if not as_json:
            lines = [f"[DRY RUN] migrate '{name}'"]
            if host is not None:
                lines.append(f"  host       : {host}")
            if datastore is not None:
                lines.append(f"  datastore  : {datastore}")
            if pool is not None:
                lines.append(f"  pool       : {pool}")
            lines.append("Pass --submit to execute.")
            print("\n".join(lines))
        return MigrateResult(
            dry_run=True,
            name=name,
            target_host=host,
            target_datastore=datastore,
            target_pool=pool,
            migrated=False,
        )

    # ---- SUBMIT: build spec and execute RelocateVM_Task ----------------------
    spec = vim.vm.RelocateSpec()
    if resolved_host is not None:
        spec.host = resolved_host
    if resolved_datastore is not None:
        spec.datastore = resolved_datastore
        # RelocateSpec.datastore alone only moves the VM's home/config directory —
        # each VirtualDisk needs its own DiskLocator or it stays on its current
        # datastore while the task still reports success (silent no-op on storage).
        disk_locators = []
        for dev in vm.config.hardware.device:
            if not isinstance(dev, vim.vm.device.VirtualDisk):
                continue
            locator = vim.vm.RelocateSpec.DiskLocator()
            locator.diskId = dev.key
            locator.datastore = resolved_datastore
            disk_locators.append(locator)
        spec.disk = disk_locators
    if resolved_pool is not None:
        spec.pool = resolved_pool

    logger.info("Submitting RelocateVM_Task for VM '%s' ...", name)
    try:
        task = vm.RelocateVM_Task(spec=spec)
        run_task(task, timeout=timeout)
    except TaskError as exc:
        raise ValueError(f"Migration task for '{name}' failed: {exc}") from exc
    except vim.fault.InvalidState as exc:
        raise ValueError(f"Migration failed for '{name}': invalid VM state — {exc}") from exc
    except vim.fault.VimFault as exc:
        raise ValueError(f"Migration failed for '{name}': vCenter fault — {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Migration task for '{name}' failed: {exc}") from exc

    logger.info("VM '%s' migrated successfully.", name)
    return MigrateResult(
        dry_run=False,
        name=name,
        target_host=host,
        target_datastore=datastore,
        target_pool=pool,
        migrated=True,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main(argv: list[str] | None = None) -> int:
    from vcenter.config import load_env_config

    load_env_config()
    configure_logging()

    parser = argparse.ArgumentParser(
        description="vMotion a VM to a new host/datastore/resource pool (dry-run by default)."
    )
    parser.add_argument("--name", required=True, help="Name of the VM to migrate")
    parser.add_argument("--host", default=None, help="Target ESXi host name")
    parser.add_argument("--datastore", default=None, help="Target datastore name")
    parser.add_argument(
        "--resource-pool",
        default=None,
        dest="pool",
        help="Target resource pool name",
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

    # Safety guard — preview on dry-run, enforce on --submit.
    try:
        run_safety_check(
            args.name,
            "migrate",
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
            result = migrate(
                si,
                args.name,
                host=args.host,
                datastore=args.datastore,
                pool=args.pool,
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

    state = "[DRY RUN]" if result.dry_run else "[MIGRATED]"
    human = (
        f"{state} {result.name} "
        f"(host={result.target_host}, "
        f"datastore={result.target_datastore}, "
        f"pool={result.target_pool}, "
        f"migrated={result.migrated})"
    )
    emit(result, as_json=args.as_json, human=human)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
