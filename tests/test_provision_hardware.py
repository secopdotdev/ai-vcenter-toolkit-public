# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportCallIssue=false
# ^ tests introspect pyVmomi DataObject subclass attributes (e.g. disk.backing.
#   thinProvisioned) and Optional-typed fields (cfg.bootOptions.*) that the
#   partial 9.1 stubs don't model on the base types.
"""Hermetic tests for vcenter.provision.hardware — pure device-spec builders."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

from vcenter.provision import hardware
from vcenter.provision.spec import VmSpec


def _iso_spec(**fields: Any) -> VmSpec:
    data: dict[str, Any] = {"name": "vm", "source": {"kind": "iso", "iso_path": "[ds1] x.iso"}}
    data.update(fields)
    return VmSpec.model_validate(data)


# ---------------------------------------------------------------------------
# build_nic_backing
# ---------------------------------------------------------------------------


class TestNicBacking:
    def test_standard_network_backing(self):
        net = MagicMock(spec=vim.Network)
        net.name = "VM Network"
        backing = hardware.build_nic_backing(net)
        assert isinstance(backing, vim.vm.device.VirtualEthernetCard.NetworkBackingInfo)
        assert backing.deviceName == "VM Network"

    def test_distributed_portgroup_backing(self):
        dvpg = MagicMock(spec=vim.dvs.DistributedVirtualPortgroup)
        dvpg.key = "dvportgroup-42"
        dvpg.config.distributedVirtualSwitch.uuid = "aa bb cc"
        backing = hardware.build_nic_backing(dvpg)
        assert isinstance(
            backing, vim.vm.device.VirtualEthernetCard.DistributedVirtualPortBackingInfo
        )
        assert backing.port.portgroupKey == "dvportgroup-42"
        assert backing.port.switchUuid == "aa bb cc"


# ---------------------------------------------------------------------------
# build_iso_config_spec
# ---------------------------------------------------------------------------


class TestBuildIsoConfigSpec:
    def test_top_level_fields(self):
        spec = _iso_spec(
            name="web01", guest_id="ubuntu64Guest", cpu=4, cores_per_socket=2, memory_mb=8192
        )
        cfg = hardware.build_iso_config_spec(spec, datastore_name="ds1", nic_backings=[])
        assert cfg.name == "web01"
        assert cfg.guestId == "ubuntu64Guest"
        assert cfg.numCPUs == 4
        assert cfg.numCoresPerSocket == 2
        assert cfg.memoryMB == 8192
        assert cfg.firmware == "efi"
        assert cfg.files.vmPathName == "[ds1]"

    def test_requires_iso_source(self):
        spec = VmSpec.model_validate({"name": "vm", "source": {"kind": "clone", "template": "t"}})
        with pytest.raises(TypeError, match="iso source"):
            hardware.build_iso_config_spec(spec, datastore_name="ds1", nic_backings=[])

    def test_nic_backings_length_mismatch_raises(self):
        spec = _iso_spec(nics=[{"portgroup": "VM Network"}])
        with pytest.raises(ValueError, match="nic_backings"):
            hardware.build_iso_config_spec(spec, datastore_name="ds1", nic_backings=[])

    def test_cdrom_device_present_with_iso(self):
        spec = _iso_spec(source={"kind": "iso", "iso_path": "[ds1] iso/u.iso"})
        cfg = hardware.build_iso_config_spec(spec, datastore_name="ds1", nic_backings=[])
        cdroms = [
            d.device for d in cfg.deviceChange if isinstance(d.device, vim.vm.device.VirtualCdrom)
        ]
        assert len(cdroms) == 1
        assert isinstance(cdroms[0].backing, vim.vm.device.VirtualCdrom.IsoBackingInfo)
        assert cdroms[0].backing.fileName == "[ds1] iso/u.iso"
        assert cdroms[0].connectable.connected is True
        # an IDE controller hosts the cdrom
        ides = [
            d.device
            for d in cfg.deviceChange
            if isinstance(d.device, vim.vm.device.VirtualIDEController)
        ]
        assert len(ides) == 1
        assert cdroms[0].controllerKey == ides[0].key

    def test_disks_thin_thick_and_controller_grouping(self):
        spec = _iso_spec(
            disks=[
                {"size_gb": 40, "provisioning": "thin", "controller": "paravirtual"},
                {
                    "size_gb": 10,
                    "provisioning": "thick_eager",
                    "controller": "paravirtual",
                    "unit_number": 1,
                },
                {"size_gb": 5, "provisioning": "thick_lazy", "controller": "nvme"},
            ]
        )
        cfg = hardware.build_iso_config_spec(spec, datastore_name="ds1", nic_backings=[])
        disks = [
            d.device for d in cfg.deviceChange if isinstance(d.device, vim.vm.device.VirtualDisk)
        ]
        controllers = [
            d.device
            for d in cfg.deviceChange
            if isinstance(d.device, vim.vm.device.VirtualController)
            and not isinstance(d.device, vim.vm.device.VirtualIDEController)
        ]
        # two distinct disk-controller types -> two controllers
        assert len(controllers) == 2
        assert len(disks) == 3
        # capacity conversion GiB -> KiB
        assert disks[0].capacityInKB == 40 * 1024 * 1024
        # provisioning flags
        assert disks[0].backing.thinProvisioned is True and disks[0].backing.eagerlyScrub is False
        assert disks[1].backing.thinProvisioned is False and disks[1].backing.eagerlyScrub is True
        assert disks[2].backing.thinProvisioned is False and disks[2].backing.eagerlyScrub is False
        # the two paravirtual disks share one controller key; the nvme disk uses the other
        pv_key = disks[0].controllerKey
        assert disks[1].controllerKey == pv_key
        assert disks[2].controllerKey != pv_key
        # file operation create + per-disk datastore default
        create = vim.vm.device.VirtualDeviceSpec.FileOperation.create
        disk_specs = [
            d for d in cfg.deviceChange if isinstance(d.device, vim.vm.device.VirtualDisk)
        ]
        assert all(d.fileOperation == create for d in disk_specs)
        assert disks[0].backing.fileName == "[ds1]"

    def test_per_disk_datastore_override(self):
        spec = _iso_spec(disks=[{"size_gb": 20, "datastore": "fast-ssd"}])
        cfg = hardware.build_iso_config_spec(spec, datastore_name="ds1", nic_backings=[])
        disk = next(
            d.device for d in cfg.deviceChange if isinstance(d.device, vim.vm.device.VirtualDisk)
        )
        assert disk.backing.fileName == "[fast-ssd]"

    def test_nics_built_with_types_and_backings(self):
        spec = _iso_spec(
            nics=[
                {"portgroup": "a", "adapter_type": "vmxnet3"},
                {"portgroup": "b", "adapter_type": "e1000e", "connected": False},
            ]
        )
        b0 = vim.vm.device.VirtualEthernetCard.NetworkBackingInfo(deviceName="a")
        b1 = vim.vm.device.VirtualEthernetCard.NetworkBackingInfo(deviceName="b")
        cfg = hardware.build_iso_config_spec(spec, datastore_name="ds1", nic_backings=[b0, b1])
        nics = [
            d.device
            for d in cfg.deviceChange
            if isinstance(d.device, vim.vm.device.VirtualEthernetCard)
        ]
        assert isinstance(nics[0], vim.vm.device.VirtualVmxnet3)
        assert isinstance(nics[1], vim.vm.device.VirtualE1000e)
        assert nics[0].backing is b0
        assert nics[0].connectable.connected is True
        assert nics[1].connectable.connected is False

    def test_boot_order_cdrom_first_then_first_disk(self):
        spec = _iso_spec(disks=[{"size_gb": 40}, {"size_gb": 10, "unit_number": 1}])
        cfg = hardware.build_iso_config_spec(spec, datastore_name="ds1", nic_backings=[])
        order = cfg.bootOptions.bootOrder
        assert isinstance(order[0], vim.vm.BootOptions.BootableCdromDevice)
        assert isinstance(order[1], vim.vm.BootOptions.BootableDiskDevice)
        first_disk = next(
            d.device for d in cfg.deviceChange if isinstance(d.device, vim.vm.device.VirtualDisk)
        )
        assert order[1].deviceKey == first_disk.key

    def test_boot_order_no_disks_cdrom_only(self):
        spec = _iso_spec()
        cfg = hardware.build_iso_config_spec(spec, datastore_name="ds1", nic_backings=[])
        assert len(cfg.bootOptions.bootOrder) == 1
        assert isinstance(cfg.bootOptions.bootOrder[0], vim.vm.BootOptions.BootableCdromDevice)

    def test_efi_secure_boot_flag(self):
        spec = _iso_spec(firmware="efi", efi_secure_boot=True)
        cfg = hardware.build_iso_config_spec(spec, datastore_name="ds1", nic_backings=[])
        assert cfg.bootOptions.efiSecureBootEnabled is True

    def test_bios_firmware_no_secureboot_set(self):
        spec = _iso_spec(firmware="bios")
        cfg = hardware.build_iso_config_spec(spec, datastore_name="ds1", nic_backings=[])
        assert cfg.firmware == "bios"
        assert cfg.bootOptions.efiSecureBootEnabled is None

    def test_annotation_and_nested_hv(self):
        spec = _iso_spec(annotation="built by toolkit", nested_hv=True)
        cfg = hardware.build_iso_config_spec(spec, datastore_name="ds1", nic_backings=[])
        assert cfg.annotation == "built by toolkit"
        assert cfg.nestedHVEnabled is True
