# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
"""Hermetic tests for the 9 inventory serialiser functions used by the web UI."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

import vcenter.inventory as inv

# ---------------------------------------------------------------------------
# host_summary
# ---------------------------------------------------------------------------


class _FakeHW:
    cpuModel = "Example CPU v1"
    numCpuCores = 32
    memorySize = 192 * 1024**3


class _FakeRuntime:
    powerState = "poweredOn"
    connectionState = "connected"
    inMaintenanceMode = False


class _FakeHostSummary:
    def __init__(self, hw=None, rt=None):
        self.hardware = hw or _FakeHW()
        self.runtime = rt or _FakeRuntime()


class _FakeHost:
    def __init__(self, name="192.0.2.11", hw=None, rt=None, vms=None):
        self.name = name
        self.summary = _FakeHostSummary(hw, rt)
        self.vm = vms if vms is not None else []


class TestHostSummary:
    def test_happy_path(self):
        host = _FakeHost()
        result = inv.host_summary(host)
        assert result["name"] == "192.0.2.11"
        assert result["cpu_model"] == "Example CPU v1"
        assert result["num_cpu_cores"] == 32
        assert result["memory_gb"] == 192
        assert result["power_state"] == "poweredOn"
        assert result["connection_state"] == "connected"
        assert result["in_maintenance"] is False
        assert result["vm_count"] == 0

    def test_vm_count(self):
        vms = [MagicMock(), MagicMock(), MagicMock()]
        result = inv.host_summary(_FakeHost(vms=vms))
        assert result["vm_count"] == 3

    def test_missing_hardware_returns_defaults(self):
        host = _FakeHost()
        host.summary = MagicMock()
        host.summary.hardware = None
        host.summary.runtime = None
        result = inv.host_summary(host)
        assert result["cpu_model"] == "unknown"
        assert result["num_cpu_cores"] == 0
        assert result["memory_gb"] == 0

    def test_summary_exception_returns_safe_defaults(self):
        class _BadHost:
            name = "bad-host"
            vm = []

            @property
            def summary(self) -> None:
                raise AttributeError("boom")

        result = inv.host_summary(_BadHost())
        assert result["name"] == "bad-host"
        assert result["cpu_model"] == "unknown"


# ---------------------------------------------------------------------------
# host_network_detail
# ---------------------------------------------------------------------------


class _FakeIP:
    ipAddress = "192.0.2.11"
    subnetMask = "255.255.255.0"
    dhcp = False


class _FakeVnic:
    device = "vmk0"
    spec = type("S", (), {"ip": _FakeIP()})()
    mac = "00:11:22:33:44:55"


class _FakeNetCfg:
    vnic = [_FakeVnic()]


class _FakeNetHost:
    config = type("C", (), {"network": _FakeNetCfg()})()


class TestHostNetworkDetail:
    def test_returns_vmk_list(self):
        result = inv.host_network_detail(_FakeNetHost())
        assert len(result) == 1
        assert result[0]["device"] == "vmk0"
        assert result[0]["ip"] == "192.0.2.11"
        assert result[0]["subnet_mask"] == "255.255.255.0"
        assert result[0]["dhcp"] is False
        assert result[0]["mac"] == "00:11:22:33:44:55"

    def test_returns_empty_on_exception(self):
        host = MagicMock()
        host.config.network.vnic = MagicMock(side_effect=AttributeError)
        result = inv.host_network_detail(host)
        assert result == []

    def test_no_config_returns_empty(self):
        host = MagicMock()
        type(host).config = property(lambda s: (_ for _ in ()).throw(AttributeError("no config")))
        result = inv.host_network_detail(host)
        assert result == []


# ---------------------------------------------------------------------------
# host_hba_detail
# ---------------------------------------------------------------------------


class _FakeSasHba:
    device = "vmhba0"
    model = "Generic SAS HBA"


class TestHostHbaDetail:
    def test_non_iscsi_hba(self):
        host = MagicMock()
        host.config.storageDevice.hostBusAdapter = [_FakeSasHba()]
        result = inv.host_hba_detail(host)
        assert len(result) == 1
        assert result[0]["device"] == "vmhba0"
        assert result[0]["model"] == "Generic SAS HBA"
        assert result[0]["is_iscsi"] is False
        assert "iscsi_iqn" not in result[0]

    def test_iscsi_hba_flagged(self):
        iscsi = MagicMock(spec=vim.host.InternetScsiHba)
        iscsi.device = "vmhba64"
        iscsi.model = "iSCSI Software Adapter"
        iscsi.iScsiName = "iqn.1998-01.com.vmware:test"
        host = MagicMock()
        host.config.storageDevice.hostBusAdapter = [iscsi]
        result = inv.host_hba_detail(host)
        assert result[0]["is_iscsi"] is True
        assert result[0]["iscsi_iqn"] == "iqn.1998-01.com.vmware:test"

    def test_empty_on_exception(self):
        host = MagicMock()
        host.config.storageDevice.hostBusAdapter = MagicMock(
            side_effect=AttributeError("no storage")
        )
        result = inv.host_hba_detail(host)
        assert result == []

    def test_multiple_hbas(self):
        hba1 = _FakeSasHba()
        hba2 = _FakeSasHba()
        hba2.device = "vmhba1"
        host = MagicMock()
        host.config.storageDevice.hostBusAdapter = [hba1, hba2]
        result = inv.host_hba_detail(host)
        assert len(result) == 2


# ---------------------------------------------------------------------------
# host_scsi_lun_detail
# ---------------------------------------------------------------------------


class _FakeLun:
    lunType = "disk"
    displayName = "Local Generic Disk"
    canonicalName = "naa.600508e000000000"


class TestHostScsiLunDetail:
    def test_returns_lun_list(self):
        host = MagicMock()
        host.config.storageDevice.scsiLun = [_FakeLun()]
        result = inv.host_scsi_lun_detail(host)
        assert len(result) == 1
        assert result[0]["lun_type"] == "disk"
        assert result[0]["display_name"] == "Local Generic Disk"
        assert result[0]["canonical"] == "naa.600508e000000000"

    def test_empty_on_exception(self):
        host = MagicMock()
        host.config.storageDevice.scsiLun = MagicMock(side_effect=AttributeError)
        assert inv.host_scsi_lun_detail(host) == []

    def test_empty_lun_list(self):
        host = MagicMock()
        host.config.storageDevice.scsiLun = []
        assert inv.host_scsi_lun_detail(host) == []


# ---------------------------------------------------------------------------
# host_filesystem_detail
# ---------------------------------------------------------------------------


class _FakeMountInfo:
    mounted = True
    accessible = True
    path = "/vmfs/volumes/abc"


class _FakeMountEntry:
    def __init__(self, vol):
        self.volume = vol
        self.mountInfo = _FakeMountInfo()


class _FakePlainVol:
    name = "NFS-vol"
    capacity = 2_000_000_000


class TestHostFilesystemDetail:
    def test_non_vmfs_volume(self):
        mi = _FakeMountEntry(_FakePlainVol())
        host = MagicMock()
        host.config.fileSystemVolume.mountInfo = [mi]
        result = inv.host_filesystem_detail(host)
        assert len(result) == 1
        assert result[0]["name"] == "NFS-vol"
        assert result[0]["mounted"] is True
        assert result[0]["extents"] == []

    def test_vmfs_volume_with_extents(self):
        vol = vim.host.VmfsVolume()
        vol.name = "datastore1"
        vol.capacity = 10_000_000_000
        ext = vim.host.ScsiDisk.Partition()
        ext.diskName = "naa.abc"
        ext.partition = 1
        vol.extent = [ext]
        mi = _FakeMountEntry(vol)
        host = MagicMock()
        host.config.fileSystemVolume.mountInfo = [mi]
        result = inv.host_filesystem_detail(host)
        assert len(result) == 1
        assert result[0]["extents"] == [{"disk": "naa.abc", "partition": 1}]

    def test_empty_on_exception(self):
        host = MagicMock()
        host.config.fileSystemVolume.mountInfo = MagicMock(side_effect=AttributeError)
        assert inv.host_filesystem_detail(host) == []


# ---------------------------------------------------------------------------
# vm_summary
# ---------------------------------------------------------------------------


class _FakeVmConfig:
    hardware = type("H", (), {"numCPU": 4, "memoryMB": 4096})()
    guestFullName = "Ubuntu 22.04 LTS"


class _FakeVmRuntime:
    powerState = "poweredOn"
    host = type("H", (), {"name": "192.0.2.14"})()


class _FakeVm:
    name = "test-vm"
    runtime = _FakeVmRuntime()
    datastore = [type("D", (), {"name": "datastore-big"})()] * 1
    config = _FakeVmConfig()
    guest = type("G", (), {"ipAddress": "198.51.100.100"})()


class TestVmSummary:
    def test_happy_path(self):
        result = inv.vm_summary(_FakeVm())
        assert result["name"] == "test-vm"
        assert result["power_state"] == "poweredOn"
        assert result["host"] == "192.0.2.14"
        assert result["datastores"] == ["datastore-big"]
        assert result["num_cpu"] == 4
        assert result["memory_mb"] == 4096
        assert result["memory_gb"] == 4.0
        assert result["guest_os"] == "Ubuntu 22.04 LTS"
        assert result["ip"] == "198.51.100.100"

    def test_no_host_returns_none(self):
        vm = MagicMock()
        vm.name = "orphan"
        vm.runtime.host = None
        vm.runtime.powerState = "poweredOff"
        vm.datastore = []
        vm.config = None
        vm.guest.ipAddress = None
        result = inv.vm_summary(vm)
        assert result["host"] is None

    def test_no_config_returns_zero_cpu(self):
        vm = MagicMock()
        vm.name = "no-config"
        vm.config = None
        vm.runtime.host = None
        vm.runtime.powerState = "unknown"
        vm.datastore = []
        vm.guest.ipAddress = None
        result = inv.vm_summary(vm)
        assert result["num_cpu"] == 0
        assert result["memory_mb"] == 0

    def test_missing_guest_ip_returns_none(self):
        vm = _FakeVm()
        vm.guest = type("G", (), {"ipAddress": None})()
        result = inv.vm_summary(vm)
        assert result["ip"] is None


# ---------------------------------------------------------------------------
# datastore_summary
# ---------------------------------------------------------------------------


class _FakeDsSummary:
    name = "datastore-big"
    type = "VMFS"
    capacity = 20_000_000_000
    freeSpace = 5_000_000_000
    accessible = True
    maintenanceMode = "normal"
    url = "ds:///vmfs/volumes/abc/"


class _FakeDs:
    summary = _FakeDsSummary()
    host = [MagicMock(), MagicMock()]  # two hosts → multi_host


class TestDatastoreSummary:
    def test_usage_math(self):
        result = inv.datastore_summary(_FakeDs())
        assert result["name"] == "datastore-big"
        assert result["ds_type"] == "VMFS"
        assert result["capacity_gb"] == pytest.approx(20.0, abs=0.2)
        assert result["free_gb"] == pytest.approx(5.0, abs=0.2)
        assert result["used_gb"] == pytest.approx(15.0, abs=0.2)
        assert result["used_pct"] == 75
        assert result["accessible"] is True
        assert result["multi_host"] is True

    def test_zero_capacity_no_divide_by_zero(self):
        ds = MagicMock()
        ds.summary.name = "empty"
        ds.summary.capacity = 0
        ds.summary.freeSpace = 0
        ds.summary.accessible = False
        ds.summary.maintenanceMode = "normal"
        ds.summary.url = ""
        ds.summary.type = "NFS"
        ds.host = []
        result = inv.datastore_summary(ds)
        assert result["used_pct"] == 0

    def test_inaccessible_ds(self):
        ds = _FakeDs()
        ds.summary = MagicMock()
        ds.summary.name = "bad-ds"
        ds.summary.capacity = 1_000_000_000
        ds.summary.freeSpace = 500_000_000
        ds.summary.accessible = False
        ds.summary.maintenanceMode = "entering"
        ds.summary.url = ""
        ds.summary.type = "VMFS"
        result = inv.datastore_summary(ds)
        assert result["accessible"] is False
        assert result["maintenance_mode"] == "entering"


# ---------------------------------------------------------------------------
# datastore_host_mounts
# ---------------------------------------------------------------------------


class _FakeMI:
    accessible = True
    mounted = True
    readOnly = False


class _FakeHM:
    key = type("K", (), {"name": "192.0.2.14"})()
    mountInfo = _FakeMI()


class TestDatastoreHostMounts:
    def test_returns_mount_entries(self):
        ds = MagicMock()
        ds.host = [_FakeHM()]
        result = inv.datastore_host_mounts(ds)
        assert len(result) == 1
        assert result[0]["host"] == "192.0.2.14"
        assert result[0]["accessible"] is True
        assert result[0]["mounted"] is True
        assert result[0]["read_only"] is False

    def test_no_mounts_returns_empty(self):
        ds = MagicMock()
        ds.host = None
        assert inv.datastore_host_mounts(ds) == []

    def test_bad_key_falls_back_to_question_mark(self):
        class _BadKeyHM:
            mountInfo = _FakeMI()

            @property
            def key(self) -> None:
                raise AttributeError("no key")

        ds = MagicMock()
        ds.host = [_BadKeyHM()]
        result = inv.datastore_host_mounts(ds)
        assert result[0]["host"] == "?"

    def test_bad_mountinfo_returns_safe_defaults(self):
        class _BadMountHM:
            key = type("K", (), {"name": "192.0.2.14"})()

            @property
            def mountInfo(self) -> None:
                raise AttributeError("no mount info")

        ds = MagicMock()
        ds.host = [_BadMountHM()]
        result = inv.datastore_host_mounts(ds)
        assert result[0]["accessible"] is False
        assert result[0]["mounted"] is False


# ---------------------------------------------------------------------------
# cluster_summary
# ---------------------------------------------------------------------------


class _FakeDas:
    enabled = True


class _FakeDrs:
    enabled = True
    defaultVmBehavior = "fullyAutomated"


class _FakeVsan:
    enabled = False


class _FakeClusterCfg:
    dasConfig = _FakeDas()
    drsConfig = _FakeDrs()

    def __init__(self) -> None:
        self.vsanConfigInfo = _FakeVsan()


class _FakeCluster:
    name = "lab-cluster"
    host = [
        type("H", (), {"name": "192.0.2.14"})(),
        type("H", (), {"name": "192.0.2.11"})(),
    ]

    def __init__(self) -> None:
        self.configurationEx = _FakeClusterCfg()


class TestClusterSummary:
    def test_ha_drs_enabled(self):
        result = inv.cluster_summary(_FakeCluster())
        assert result["name"] == "lab-cluster"
        assert result["ha_enabled"] is True
        assert result["drs_enabled"] is True
        assert result["drs_behavior"] == "fullyAutomated"
        assert result["vsan_enabled"] is False
        assert result["host_count"] == 2
        assert "192.0.2.14" in result["hosts"]

    def test_vsan_enabled(self):
        cluster = _FakeCluster()
        cluster.configurationEx.vsanConfigInfo.enabled = True
        result = inv.cluster_summary(cluster)
        assert result["vsan_enabled"] is True

    def test_config_exception_returns_safe_defaults(self):
        class _BrokenCluster:
            name = "broken"
            host: list = []

            @property
            def configurationEx(self) -> None:
                raise AttributeError("no cfg")

        result = inv.cluster_summary(_BrokenCluster())
        assert result["name"] == "broken"
        assert result["ha_enabled"] is False
        assert result["host_count"] == 0

    def test_no_hosts_returns_empty_list(self):
        cluster = _FakeCluster()
        cluster.host = None
        result = inv.cluster_summary(cluster)
        assert result["hosts"] == []
        assert result["host_count"] == 0


# ---------------------------------------------------------------------------
# Failed property reads
# ---------------------------------------------------------------------------


class _Unreadable:
    """A MoRef where every property not given here raises the fault a deleted object does."""

    def __init__(self, **readable):
        self.__dict__.update(readable)

    def __getattr__(self, name):
        raise vim.fault.NotFound()


class TestUnreadableProperties:
    def test_host_summary_falls_back_on_every_property(self):
        assert inv.host_summary(_Unreadable(name="gone")) == {
            "name": "gone",
            "cpu_model": "unknown",
            "num_cpu_cores": 0,
            "memory_gb": 0,
            "power_state": "unknown",
            "connection_state": "unknown",
            "in_maintenance": False,
            "vm_count": 0,
        }

    @pytest.mark.parametrize(
        "serialise",
        [
            inv.host_network_detail,
            inv.host_hba_detail,
            inv.host_scsi_lun_detail,
            inv.host_filesystem_detail,
            inv.datastore_host_mounts,
        ],
    )
    def test_list_serialisers_return_nothing(self, serialise):
        assert serialise(_Unreadable()) == []

    def test_vm_summary_falls_back_on_every_property(self):
        result = inv.vm_summary(_Unreadable(name="gone", runtime=None))
        assert result["name"] == "gone"
        assert result["host"] is None
        assert result["datastores"] == []
        assert (result["num_cpu"], result["memory_mb"], result["guest_os"]) == (0, 0, "")
        assert result["ip"] is None

    def test_cluster_summary_falls_back_on_config_and_hosts(self):
        result = inv.cluster_summary(_Unreadable(name="gone"))
        assert result["name"] == "gone"
        assert result["ha_enabled"] is False
        assert result["hosts"] == []


class _UnreadableMount:
    def __getattr__(self, name):
        raise vim.fault.NotFound()


@pytest.mark.parametrize(
    ("serialise", "readable", "failed_reads"),
    [
        (inv.host_summary, {"name": "gone"}, 3),
        (inv.host_network_detail, {}, 1),
        (inv.host_hba_detail, {}, 1),
        (inv.host_scsi_lun_detail, {}, 1),
        (inv.host_filesystem_detail, {}, 1),
        (inv.vm_summary, {"name": "gone", "runtime": None}, 4),
        (inv.datastore_summary, {"name": "gone"}, 1),
        (inv.datastore_host_mounts, {}, 1),
        (inv.datastore_host_mounts, {"host": [_UnreadableMount()]}, 2),
        (inv.cluster_summary, {"name": "gone"}, 2),
    ],
)
def test_every_failed_read_is_logged_at_debug(serialise, readable, failed_reads, caplog):
    caplog.set_level(logging.DEBUG, logger="vcenter.inventory")

    serialise(_Unreadable(**readable))

    assert [r.levelno for r in caplog.records] == [logging.DEBUG] * failed_reads
    assert all(r.exc_info for r in caplog.records)  # the cause is kept with each line


def test_count_inventory_ignores_other_entity_types():
    content = MagicMock()
    view = content.viewManager.CreateContainerView.return_value
    view.view = [MagicMock(spec=vim.Folder), MagicMock(spec=vim.HostSystem)]

    assert inv.count_inventory(content) == {"datacenters": 0, "clusters": 0, "hosts": 1, "vms": 0}
    view.Destroy.assert_called_once_with()
