"""ISO source strategy — create a blank VM and boot an installer ISO.

STAGE -> PAUSE -> SUBMIT, mirroring vcenter.deploy:
  * submit=False (default): resolve placement, build the ConfigSpec, print a
    preview, return IsoResult(dry_run=True). CreateVM is NEVER called.
  * submit=True: Folder.CreateVM_Task + run_task (bounded wait), then (optional)
    PowerOnVM_Task + run_task.

Unlike clone, an ISO build has no template to inherit placement from, so the
datastore and resource pool are REQUIRED; folder defaults to the first
datacenter's VM folder.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pyVmomi import vim

from vcenter.inventory import (
    all_of,
    find_datastore,
    find_folder,
    find_network,
    find_resource_pool,
    find_vm,
)
from vcenter.provision import hardware
from vcenter.provision.spec import IsoSource, VmSpec
from vcenter.tasks import run_task


@dataclass(frozen=True)
class IsoResult:
    """Outcome of a provision_iso() call (dry-run or live)."""

    dry_run: bool
    name: str
    iso_path: str
    datastore: str
    pool: str
    folder: str | None
    cpu: int
    memory_mb: int
    firmware: str
    disk_count: int
    nic_count: int
    powered_on: bool
    disks_gb: list[int] = field(default_factory=list)


def _default_vm_folder(content: object) -> object:
    """First datacenter's VM folder (CreateVM_Task target when none specified)."""
    datacenters = all_of(content, vim.Datacenter)
    if not datacenters:
        raise ValueError("No datacenter found in inventory; cannot place the VM.")
    return datacenters[0].vmFolder


def provision_iso(
    si: object,
    spec: VmSpec,
    *,
    submit: bool = False,
    timeout: int = 600,
) -> IsoResult:
    """Create a blank VM that boots an installer ISO, per *spec*.

    Raises:
        TypeError: spec.source is not an IsoSource.
        ValueError: name already exists; datastore/resource_pool missing or
            unresolved; a NIC portgroup is unresolved; or a CreateVM/PowerOn fault.
    """
    if not isinstance(spec.source, IsoSource):
        raise TypeError(f"provision_iso requires an iso source, got {spec.source.kind}")

    content = si.RetrieveContent()  # type: ignore[attr-defined]

    # ---- STAGE: duplicate guard -------------------------------------------
    if find_vm(content, spec.name) is not None:
        raise ValueError(
            f"VM '{spec.name}' already exists in the inventory. "
            "Choose a different name or remove the existing VM first."
        )

    # ---- STAGE: required placement (no template to inherit from) ----------
    if spec.datastore is None:
        raise ValueError("An ISO deployment requires 'datastore' (where the VM files are created).")
    datastore = find_datastore(content, spec.datastore)
    if datastore is None:
        raise ValueError(f"Datastore '{spec.datastore}' not found in vCenter inventory.")

    if spec.resource_pool is None:
        raise ValueError("An ISO deployment requires 'resource_pool'.")
    pool = find_resource_pool(content, spec.resource_pool)
    if pool is None:
        raise ValueError(f"Resource pool '{spec.resource_pool}' not found in vCenter inventory.")

    if spec.folder is not None:
        folder = find_folder(content, spec.folder)
        if folder is None:
            raise ValueError(f"Folder '{spec.folder}' not found in vCenter inventory.")
    else:
        folder = _default_vm_folder(content)

    # ---- STAGE: resolve NIC networks (fail-fast) + build backings ---------
    nic_backings: list[object] = []
    for nic in spec.nics:
        net = find_network(content, nic.portgroup)
        if net is None:
            raise ValueError(f"Network '{nic.portgroup}' not found in vCenter inventory.")
        nic_backings.append(hardware.build_nic_backing(net))

    config = hardware.build_iso_config_spec(
        spec, datastore_name=spec.datastore, nic_backings=nic_backings
    )

    result = IsoResult(
        dry_run=not submit,
        name=spec.name,
        iso_path=spec.source.iso_path,
        datastore=spec.datastore,
        pool=spec.resource_pool,
        folder=spec.folder,
        cpu=spec.cpu,
        memory_mb=spec.memory_mb,
        firmware=spec.firmware,
        disk_count=len(spec.disks),
        nic_count=len(spec.nics),
        powered_on=False,
        disks_gb=[d.size_gb for d in spec.disks],
    )

    # ---- PAUSE ------------------------------------------------------------
    if not submit:
        _print_preview(result, power_on=spec.power_on)
        return result

    # ---- SUBMIT -----------------------------------------------------------
    try:
        task = folder.CreateVM_Task(config=config, pool=pool)  # type: ignore[attr-defined]
        vm = run_task(task, timeout=timeout)
    except vim.fault.DuplicateName as exc:
        raise ValueError(f"VM '{spec.name}' already exists (raced during create).") from exc
    except vim.fault.InsufficientResourcesFault as exc:
        raise ValueError(
            f"Insufficient resources to create '{spec.name}' on the target host/pool."
        ) from exc
    except vim.fault.InvalidDeviceSpec as exc:
        raise ValueError(
            f"Invalid device spec creating '{spec.name}': {getattr(exc, 'msg', exc)}"
        ) from exc
    except Exception as exc:  # noqa: BLE001 - re-raised as actionable ValueError
        raise ValueError(f"Failed to create VM '{spec.name}': {exc}") from exc

    powered_on = False
    if spec.power_on:
        try:
            run_task(vm.PowerOnVM_Task(), timeout=timeout)  # type: ignore[attr-defined]
            powered_on = True
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"VM '{spec.name}' was created but failed to power on: {exc}") from exc

    from dataclasses import replace

    return replace(result, dry_run=False, powered_on=powered_on)


def _print_preview(r: IsoResult, *, power_on: bool) -> None:
    print(f"[DRY-RUN] would create VM '{r.name}' from ISO {r.iso_path}")
    print(f"  placement: datastore={r.datastore} pool={r.pool} folder={r.folder or '(default)'}")
    print(f"  hardware:  {r.cpu} vCPU / {r.memory_mb} MB / firmware={r.firmware}")
    print(f"  disks:     {r.disks_gb or '(none)'} GiB    nics: {r.nic_count}")
    print(f"  power_on:  {power_on}  (use --submit to create)")
