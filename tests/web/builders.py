# pyright: reportAttributeAccessIssue=false, reportCallIssue=false
"""Populated inventory stand-ins for the web-UI route tests.

The original route tests patch every inventory helper to return ``[]`` and
assert only a status code, so a serialiser or a template that mangles real data
passes them.  These builders go the other way: a route test patches only
``get_content`` and ``all_of``, the real ``vcenter.inventory`` serialisers run
against the MoRefs built here, and the assertions are made against ``r.text``.

ManagedObjects are ``MagicMock``s — the inventory helpers only ever read
attributes off them — while every DataObject hung off one is a real ``vim.*``
object, per the repo's testing conventions.
"""

from __future__ import annotations

from collections.abc import Sequence
from unittest.mock import MagicMock

from pyVmomi import vim, vmodl

HOST_NAME = "192.0.2.11"
DS_NAME = "datastore1"
DEGRADED_DS_NAME = "datastore-big"
CLUSTER_NAME = "lab-cluster"

# datastore_host_mounts() walks ds.host and reads hm.key.name off a HostSystem
# MoRef, which only resolves against a live session.  That helper has its own
# unit tests in tests/test_inventory_serializers.py; the web tests patch it with
# the shape it returns.
MOUNTS = [{"host": HOST_NAME, "accessible": True, "mounted": True, "read_only": False}]


def build_host(name: str = HOST_NAME, vms: Sequence[object] = ()) -> MagicMock:
    """A HostSystem MoRef carrying a real ``vim.host.Summary``."""
    hardware = vim.host.Summary.HardwareSummary()
    hardware.cpuModel = "Intel(R) Xeon(R) Gold 6226R"
    hardware.numCpuCores = 32
    hardware.memorySize = 274_877_906_944  # 256 GiB
    runtime = vim.host.RuntimeInfo()
    runtime.powerState = "poweredOn"
    runtime.connectionState = "connected"
    runtime.inMaintenanceMode = False
    summary = vim.host.Summary()
    summary.hardware = hardware
    summary.runtime = runtime

    host = MagicMock()
    host.name = name
    host.summary = summary
    host.vm = list(vms)
    return host


def build_vm(
    name: str,
    power_state: str = "poweredOn",
    ip: str = "192.0.2.51",
    datastore_names: Sequence[str] = (DS_NAME,),
) -> MagicMock:
    """A VirtualMachine MoRef carrying real runtime/config/guest DataObjects.

    ``runtime.host`` is left unset: the field is typed ``vim.HostSystem`` and
    pyVmomi rejects any stand-in for it, so ``vm_summary`` resolves the host to
    ``None`` here (its own except branch).  VM→host association is covered by
    tests/test_inventory_serializers.py, not by these route tests.
    """
    runtime = vim.vm.RuntimeInfo()
    runtime.powerState = power_state
    hardware = vim.vm.VirtualHardware()
    hardware.numCPU = 4
    hardware.memoryMB = 8192
    config = vim.vm.ConfigInfo()
    config.hardware = hardware
    config.guestFullName = "Ubuntu Linux (64-bit)"
    guest = vim.vm.GuestInfo()
    guest.ipAddress = ip

    datastores = []
    for ds_name in datastore_names:
        ds = MagicMock()
        ds.name = ds_name
        datastores.append(ds)

    vm = MagicMock()
    vm.name = name
    vm.runtime = runtime
    vm.config = config
    vm.guest = guest
    vm.datastore = datastores
    return vm


def build_datastore(
    name: str = DS_NAME,
    capacity: int = 2_000_000_000_000,
    free: int = 500_000_000_000,
    vms: Sequence[object] = (),
) -> MagicMock:
    """A Datastore MoRef carrying a real ``vim.Datastore.Summary`` (75% used)."""
    summary = vim.Datastore.Summary()
    summary.name = name
    summary.type = "VMFS"
    summary.capacity = capacity
    summary.freeSpace = free
    summary.accessible = True
    summary.maintenanceMode = "normal"
    summary.url = "ds:///vmfs/volumes/5f9a/"

    ds = MagicMock()
    ds.name = name
    ds.summary = summary
    ds.host = [MagicMock()]
    ds.vm = list(vms)
    return ds


def build_cluster(name: str = CLUSTER_NAME, host_names: Sequence[str] = (HOST_NAME,)) -> MagicMock:
    """A ClusterComputeResource MoRef carrying a real ``vim.cluster.ConfigInfoEx``."""
    das = vim.cluster.DasConfigInfo()
    das.enabled = False
    drs = vim.cluster.DrsConfigInfo()
    drs.enabled = True
    drs.defaultVmBehavior = "fullyAutomated"
    config = vim.cluster.ConfigInfoEx()
    config.dasConfig = das
    config.drsConfig = drs

    hosts = []
    for host_name in host_names:
        host = MagicMock()
        host.name = host_name
        hosts.append(host)

    cluster = MagicMock()
    cluster.name = name
    cluster.configurationEx = config
    cluster.host = hosts
    return cluster


class UnreadableDatastore:
    """A Datastore MoRef whose ``summary`` property read fails.

    This is what a stale or unreachable MoRef does against a live vCenter: the
    property fetch round-trips and raises a vmodl fault.  A fault is *not* an
    AttributeError, so ``getattr(ds, "summary", default)`` does not swallow it —
    which is why an error handler that re-reads ``ds.summary`` re-raises and
    503s every page that lists datastores.
    """

    name = DEGRADED_DS_NAME
    host: list[object] = []
    vm: list[object] = []

    @property
    def summary(self) -> object:
        raise vmodl.fault.ManagedObjectNotFound(msg="The object has already been deleted")
