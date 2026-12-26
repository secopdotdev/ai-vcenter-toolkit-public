# pyright: reportCallIssue=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# ^ This module is pure pyVmomi DataObject assembly. pyVmomi 9.1 ships only
#   partial stubs (its DataObjects take dynamic **kwargs / attrs the stubs don't
#   model), so kwargs construction and attribute access trip reportCallIssue /
#   reportAttributeAccessIssue despite being correct at runtime. Per the
#   pyproject note ("treat pyVmomi dynamic objects as Unknown"), suppress those
#   two checks for this assembly module; every builder is exercised at 100%
#   branch coverage by tests/test_provision_hardware.py.
"""Pure pyVmomi hardware/device-spec builders for the ISO (blank-VM) path.

Every function here is pure: it takes a validated `VmSpec` (and resolved network
objects) and returns real ``vim.*`` DataObjects — no ManagedObject method calls,
no inventory I/O. That keeps it hermetically unit-testable (assert on the built
objects) and reusable across source strategies.

Device-key plan (deterministic, so tests can assert):
  * SCSI/NVMe/SATA disk controllers: 1000 + n (one per distinct controller type)
  * disks:   2000 + i
  * cdrom IDE controller: 200 ; cdrom: 3000
  * nics:    4000 + i
"""

from __future__ import annotations

from typing import Any

from pyVmomi import vim

from vcenter.provision.spec import DiskSpec, NicSpec, VmSpec

_DeviceSpec = vim.vm.device.VirtualDeviceSpec

_DISK_CONTROLLER_BASE_KEY = 1000
_DISK_BASE_KEY = 2000
_IDE_CONTROLLER_KEY = 200
_CDROM_KEY = 3000
_NIC_BASE_KEY = 4000

_CONTROLLER_CLASSES: dict[str, type] = {
    "paravirtual": vim.vm.device.ParaVirtualSCSIController,
    "lsilogicsas": vim.vm.device.VirtualLsiLogicSASController,
    "nvme": vim.vm.device.VirtualNVMEController,
    "sata": vim.vm.device.VirtualAHCIController,
}

_NIC_CLASSES: dict[str, type] = {
    "vmxnet3": vim.vm.device.VirtualVmxnet3,
    "e1000e": vim.vm.device.VirtualE1000e,
    "e1000": vim.vm.device.VirtualE1000,
}

# (thinProvisioned, eagerlyScrub)
_PROVISIONING: dict[str, tuple[bool, bool]] = {
    "thin": (True, False),
    "thick_lazy": (False, False),
    "thick_eager": (False, True),
}

_ADD = vim.vm.device.VirtualDeviceSpec.Operation.add
_CREATE = vim.vm.device.VirtualDeviceSpec.FileOperation.create


def _connectable(connected: bool) -> vim.vm.device.VirtualDevice.ConnectInfo:
    return vim.vm.device.VirtualDevice.ConnectInfo(
        startConnected=connected, allowGuestControl=True, connected=connected
    )


def build_nic_backing(network: Any) -> vim.vm.device.VirtualDevice.BackingInfo:
    """Resolve a NIC backing from an inventory network object.

    Distributed portgroup -> DistributedVirtualPortBackingInfo; standard
    portgroup/network -> NetworkBackingInfo(deviceName).
    """
    if isinstance(network, vim.dvs.DistributedVirtualPortgroup):
        return vim.vm.device.VirtualEthernetCard.DistributedVirtualPortBackingInfo(
            port=vim.dvs.PortConnection(
                portgroupKey=network.key,
                switchUuid=network.config.distributedVirtualSwitch.uuid,
            )
        )
    return vim.vm.device.VirtualEthernetCard.NetworkBackingInfo(deviceName=network.name)


def _controller_device(controller_type: str, key: int, bus_number: int) -> Any:
    ctrl = _CONTROLLER_CLASSES[controller_type]()
    ctrl.key = key
    ctrl.busNumber = bus_number
    if isinstance(ctrl, vim.vm.device.VirtualSCSIController):
        ctrl.sharedBus = vim.vm.device.VirtualSCSIController.Sharing.noSharing
    return ctrl


def _disk_controller_specs(
    disks: list[DiskSpec],
) -> tuple[list[Any], dict[str, int]]:
    """One controller per distinct controller type used by the disks.

    Returns the add-specs and a {controller_type: controller_key} map.
    """
    specs: list[Any] = []
    key_for: dict[str, int] = {}
    for i, ctype in enumerate(dict.fromkeys(d.controller for d in disks)):
        key = _DISK_CONTROLLER_BASE_KEY + i
        key_for[ctype] = key
        specs.append(
            _DeviceSpec(operation=_ADD, device=_controller_device(ctype, key, bus_number=i))
        )
    return specs, key_for


def _disk_spec(disk: DiskSpec, key: int, controller_key: int, datastore_name: str) -> Any:
    thin, eager = _PROVISIONING[disk.provisioning]
    ds = disk.datastore or datastore_name
    backing = vim.vm.device.VirtualDisk.FlatVer2BackingInfo(
        fileName=f"[{ds}]",
        diskMode="persistent",
        thinProvisioned=thin,
        eagerlyScrub=eager,
    )
    return _DeviceSpec(
        operation=_ADD,
        fileOperation=_CREATE,
        device=vim.vm.device.VirtualDisk(
            key=key,
            capacityInKB=disk.size_gb * 1024 * 1024,
            controllerKey=controller_key,
            unitNumber=disk.unit_number,
            backing=backing,
        ),
    )


def _nic_spec(nic: NicSpec, key: int, backing: Any) -> Any:
    card = _NIC_CLASSES[nic.adapter_type]()
    card.key = key
    card.backing = backing
    card.connectable = _connectable(nic.connected)
    return _DeviceSpec(operation=_ADD, device=card)


def _cdrom_specs(iso_path: str) -> list[Any]:
    """An IDE controller + a CD-ROM backed by the installer ISO."""
    ide = vim.vm.device.VirtualIDEController(key=_IDE_CONTROLLER_KEY, busNumber=0)
    cdrom = vim.vm.device.VirtualCdrom(
        key=_CDROM_KEY,
        controllerKey=_IDE_CONTROLLER_KEY,
        unitNumber=0,
        backing=vim.vm.device.VirtualCdrom.IsoBackingInfo(fileName=iso_path),
        connectable=_connectable(connected=True),
    )
    return [
        _DeviceSpec(operation=_ADD, device=ide),
        _DeviceSpec(operation=_ADD, device=cdrom),
    ]


def _boot_options(spec: VmSpec, first_disk_key: int | None) -> vim.vm.BootOptions:
    order: list[Any] = [vim.vm.BootOptions.BootableCdromDevice()]
    if first_disk_key is not None:
        order.append(vim.vm.BootOptions.BootableDiskDevice(deviceKey=first_disk_key))
    opts = vim.vm.BootOptions(bootOrder=order)
    if spec.firmware == "efi":
        opts.efiSecureBootEnabled = spec.efi_secure_boot
    return opts


def build_iso_config_spec(
    spec: VmSpec, *, datastore_name: str, nic_backings: list[Any]
) -> vim.vm.ConfigSpec:
    """Build the full `ConfigSpec` to create a blank VM that boots an installer ISO.

    `nic_backings[i]` is the resolved backing for `spec.nics[i]` (see
    `build_nic_backing`). The source must be an `IsoSource`.
    """
    from vcenter.provision.spec import IsoSource

    if not isinstance(spec.source, IsoSource):
        raise TypeError(f"build_iso_config_spec requires an iso source, got {spec.source.kind}")
    if len(nic_backings) != len(spec.nics):
        raise ValueError("nic_backings length must match spec.nics")

    device_change: list[Any] = []

    controller_specs, key_for = _disk_controller_specs(spec.disks)
    device_change.extend(controller_specs)

    first_disk_key: int | None = None
    for i, disk in enumerate(spec.disks):
        key = _DISK_BASE_KEY + i
        if first_disk_key is None:
            first_disk_key = key
        device_change.append(_disk_spec(disk, key, key_for[disk.controller], datastore_name))

    device_change.extend(_cdrom_specs(spec.source.iso_path))

    for i, (nic, backing) in enumerate(zip(spec.nics, nic_backings, strict=True)):
        device_change.append(_nic_spec(nic, _NIC_BASE_KEY + i, backing))

    config = vim.vm.ConfigSpec(
        name=spec.name,
        guestId=spec.guest_id,
        numCPUs=spec.cpu,
        numCoresPerSocket=spec.cores_per_socket,
        memoryMB=spec.memory_mb,
        firmware=spec.firmware,
        nestedHVEnabled=spec.nested_hv,
        files=vim.vm.FileInfo(vmPathName=f"[{datastore_name}]"),
        deviceChange=device_change,
        bootOptions=_boot_options(spec, first_disk_key),
    )
    if spec.annotation:
        config.annotation = spec.annotation
    return config
