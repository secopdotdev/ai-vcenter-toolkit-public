# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
"""Hermetic tests for vcenter.report — no live vCenter required.

All pyVmomi ManagedObject interactions are mocked; real vim.* DataObject types
and enum values are constructed as the project's testing convention requires.
"""

from __future__ import annotations

import dataclasses
import json
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

from vcenter.report import (
    DatastoreReport,
    HostReport,
    InventoryReport,
    VmReport,
    _bytes_to_gib,
    _main,
    _render_human,
    build_report,
    collect_datastores,
    collect_hosts,
    collect_vms,
)

# ---------------------------------------------------------------------------
# Real enum shorthands (per project convention — never mock vim.* types)
# ---------------------------------------------------------------------------

_VM_POWERED_ON = vim.VirtualMachinePowerState.poweredOn
_VM_POWERED_OFF = vim.VirtualMachinePowerState.poweredOff
_HOST_CONNECTED = vim.HostSystem.ConnectionState.connected
_HOST_DISCONNECTED = vim.HostSystem.ConnectionState.disconnected
_HOST_POWERED_ON = vim.HostSystem.PowerState.poweredOn


# ---------------------------------------------------------------------------
# Fake ManagedObject factories
# ---------------------------------------------------------------------------


def _make_vm(
    *,
    name: str = "vm-1",
    power_state: Any = _VM_POWERED_ON,
    guest_os: str | None = "Ubuntu Linux (64-bit)",
    ip: str | None = "192.0.2.10",
    num_cpu: int | None = 4,
    memory_mb: int | None = 8192,
    committed_bytes: int | None = 53_687_091_200,  # 50 GiB
    has_config: bool = True,
    has_guest: bool = True,
    has_storage: bool = True,
) -> MagicMock:
    """Return a fake VirtualMachine MagicMock with the requested attributes."""
    vm = MagicMock()
    vm.name = name
    vm.runtime.powerState = power_state

    if has_config:
        vm.config.guestFullName = guest_os
        if num_cpu is not None:
            vm.config.hardware.numCPU = num_cpu
        else:
            vm.config.hardware.numCPU = None
        if memory_mb is not None:
            vm.config.hardware.memoryMB = memory_mb
        else:
            vm.config.hardware.memoryMB = None
    else:
        vm.config = None

    if has_guest:
        vm.guest.ipAddress = ip
    else:
        vm.guest = None

    if has_storage:
        if committed_bytes is not None:
            vm.summary.storage.committed = committed_bytes
        else:
            vm.summary.storage.committed = None
    else:
        vm.summary.storage = None

    return vm


def _make_host(
    *,
    name: str = "host-1",
    connection_state: Any = _HOST_CONNECTED,
    power_state: Any = _HOST_POWERED_ON,
    cpu_cores: int | None = 16,
    memory_bytes: int | None = 137_438_953_472,  # 128 GiB
    num_vms: int = 5,
    has_hardware: bool = True,
) -> MagicMock:
    """Return a fake HostSystem MagicMock."""
    host = MagicMock()
    host.name = name
    host.runtime.connectionState = connection_state
    host.runtime.powerState = power_state

    if has_hardware:
        host.hardware.cpuInfo.numCpuCores = cpu_cores
        host.hardware.memorySize = memory_bytes
    else:
        host.hardware = None

    host.vm = [MagicMock() for _ in range(num_vms)]
    return host


def _make_ds(
    *,
    name: str = "ds-1",
    ds_type: str | None = "VMFS",
    capacity_bytes: int | None = 1_099_511_627_776,  # 1 TiB
    free_bytes: int | None = 549_755_813_888,  # 512 GiB
) -> MagicMock:
    """Return a fake Datastore MagicMock."""
    ds = MagicMock()
    ds.name = name
    ds.summary.type = ds_type
    ds.summary.capacity = capacity_bytes
    ds.summary.freeSpace = free_bytes
    return ds


# ---------------------------------------------------------------------------
# Fake content + session helpers
# ---------------------------------------------------------------------------


def _make_content() -> MagicMock:
    """Return a recognisable fake content object.

    all_of dispatch is controlled by patching ``vcenter.report.all_of`` at the
    call site; this stub is only needed as a handle to pass to collector functions.
    """
    return MagicMock(name="content")


def _patch_all_of(
    monkeypatch: Any,
    *,
    vms: list[Any] | None = None,
    hosts: list[Any] | None = None,
    datastores: list[Any] | None = None,
) -> None:
    """Patch vcenter.report.all_of to dispatch on vimtype."""
    _vms = vms or []
    _hosts = hosts or []
    _ds = datastores or []

    def _fake_all_of(content: Any, vimtype: Any) -> list[Any]:
        if vimtype is vim.VirtualMachine:
            return _vms
        if vimtype is vim.HostSystem:
            return _hosts
        if vimtype is vim.Datastore:
            return _ds
        return []

    monkeypatch.setattr("vcenter.report.all_of", _fake_all_of)


def _make_session_patch(monkeypatch: Any, si: Any) -> None:
    """Patch vcenter.report.vcenter_session as a contextmanager yielding *si*."""

    @contextmanager
    def _fake_session(**kwargs: Any) -> Any:
        yield si

    monkeypatch.setattr("vcenter.report.vcenter_session", _fake_session)


# ---------------------------------------------------------------------------
# _bytes_to_gib
# ---------------------------------------------------------------------------


class TestBytesToGib:
    def test_none_returns_none(self) -> None:
        assert _bytes_to_gib(None) is None

    def test_zero_returns_zero(self) -> None:
        assert _bytes_to_gib(0) == 0.0

    def test_one_gib(self) -> None:
        assert _bytes_to_gib(1024**3) == 1.0

    def test_50_gib(self) -> None:
        assert _bytes_to_gib(53_687_091_200) == 50.0

    def test_128_gib(self) -> None:
        assert _bytes_to_gib(137_438_953_472) == 128.0

    def test_rounds_to_two_decimals(self) -> None:
        result = _bytes_to_gib(1_500_000_000)
        assert result is not None
        # 1_500_000_000 / 1024**3 ≈ 1.397 — should be rounded to 2dp
        assert result == round(1_500_000_000 / 1024**3, 2)


# ---------------------------------------------------------------------------
# collect_vms — fully populated
# ---------------------------------------------------------------------------


class TestCollectVms:
    def test_fully_populated_vm(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        _patch_all_of(monkeypatch, vms=[vm])
        content = _make_content()

        result = collect_vms(content)

        assert len(result) == 1
        r = result[0]
        assert r.name == "vm-1"
        assert r.power_state == str(_VM_POWERED_ON)
        assert r.guest_os == "Ubuntu Linux (64-bit)"
        assert r.ip == "192.0.2.10"
        assert r.num_cpu == 4
        assert r.memory_mb == 8192
        assert r.used_storage_gb == 50.0

    def test_multiple_vms_returned(self, monkeypatch: Any) -> None:
        vms = [_make_vm(name="a"), _make_vm(name="b"), _make_vm(name="c")]
        _patch_all_of(monkeypatch, vms=vms)
        content = _make_content()

        result = collect_vms(content)

        assert len(result) == 3
        assert [r.name for r in result] == ["a", "b", "c"]

    def test_powered_off_vm(self, monkeypatch: Any) -> None:
        vm = _make_vm(power_state=_VM_POWERED_OFF)
        _patch_all_of(monkeypatch, vms=[vm])
        content = _make_content()

        result = collect_vms(content)

        assert result[0].power_state == str(_VM_POWERED_OFF)

    def test_empty_inventory(self, monkeypatch: Any) -> None:
        _patch_all_of(monkeypatch, vms=[])
        content = _make_content()

        result = collect_vms(content)

        assert result == []


# ---------------------------------------------------------------------------
# collect_vms — None / missing attribute paths
# ---------------------------------------------------------------------------


class TestCollectVmsNonePaths:
    def test_no_config_yields_none_fields(self, monkeypatch: Any) -> None:
        vm = _make_vm(has_config=False)
        _patch_all_of(monkeypatch, vms=[vm])
        content = _make_content()

        result = collect_vms(content)

        r = result[0]
        assert r.guest_os is None
        assert r.num_cpu is None
        assert r.memory_mb is None

    def test_no_guest_yields_none_ip(self, monkeypatch: Any) -> None:
        vm = _make_vm(has_guest=False)
        _patch_all_of(monkeypatch, vms=[vm])
        content = _make_content()

        result = collect_vms(content)

        assert result[0].ip is None

    def test_no_ip_on_powered_off_vm(self, monkeypatch: Any) -> None:
        vm = _make_vm(power_state=_VM_POWERED_OFF, ip=None)
        _patch_all_of(monkeypatch, vms=[vm])
        content = _make_content()

        result = collect_vms(content)

        assert result[0].ip is None

    def test_none_committed_bytes_yields_none_storage(self, monkeypatch: Any) -> None:
        vm = _make_vm(committed_bytes=None)
        _patch_all_of(monkeypatch, vms=[vm])
        content = _make_content()

        result = collect_vms(content)

        assert result[0].used_storage_gb is None

    def test_no_storage_attribute_yields_none(self, monkeypatch: Any) -> None:
        vm = _make_vm(has_storage=False)
        _patch_all_of(monkeypatch, vms=[vm])
        content = _make_content()

        result = collect_vms(content)

        assert result[0].used_storage_gb is None

    def test_none_cpu_and_memory(self, monkeypatch: Any) -> None:
        vm = _make_vm(num_cpu=None, memory_mb=None)
        _patch_all_of(monkeypatch, vms=[vm])
        content = _make_content()

        result = collect_vms(content)

        assert result[0].num_cpu is None
        assert result[0].memory_mb is None


# ---------------------------------------------------------------------------
# collect_hosts — fully populated
# ---------------------------------------------------------------------------


class TestCollectHosts:
    def test_fully_populated_host(self, monkeypatch: Any) -> None:
        host = _make_host()
        _patch_all_of(monkeypatch, hosts=[host])
        content = _make_content()

        result = collect_hosts(content)

        assert len(result) == 1
        h = result[0]
        assert h.name == "host-1"
        assert h.connection_state == str(_HOST_CONNECTED)
        assert h.power_state == str(_HOST_POWERED_ON)
        assert h.cpu_cores == 16
        assert h.memory_gb == 128.0
        assert h.num_vms == 5

    def test_multiple_hosts(self, monkeypatch: Any) -> None:
        hosts = [_make_host(name="h1"), _make_host(name="h2")]
        _patch_all_of(monkeypatch, hosts=hosts)
        content = _make_content()

        result = collect_hosts(content)

        assert len(result) == 2
        assert [h.name for h in result] == ["h1", "h2"]

    def test_disconnected_state(self, monkeypatch: Any) -> None:
        host = _make_host(connection_state=_HOST_DISCONNECTED)
        _patch_all_of(monkeypatch, hosts=[host])
        content = _make_content()

        result = collect_hosts(content)

        assert result[0].connection_state == str(_HOST_DISCONNECTED)

    def test_zero_vms(self, monkeypatch: Any) -> None:
        host = _make_host(num_vms=0)
        _patch_all_of(monkeypatch, hosts=[host])
        content = _make_content()

        result = collect_hosts(content)

        assert result[0].num_vms == 0

    def test_empty_inventory(self, monkeypatch: Any) -> None:
        _patch_all_of(monkeypatch, hosts=[])
        content = _make_content()

        result = collect_hosts(content)

        assert result == []


# ---------------------------------------------------------------------------
# collect_hosts — None / disconnected host paths
# ---------------------------------------------------------------------------


class TestCollectHostsNonePaths:
    def test_no_hardware_yields_none_fields(self, monkeypatch: Any) -> None:
        host = _make_host(has_hardware=False)
        _patch_all_of(monkeypatch, hosts=[host])
        content = _make_content()

        result = collect_hosts(content)

        h = result[0]
        assert h.cpu_cores is None
        assert h.memory_gb is None

    def test_none_memory_bytes(self, monkeypatch: Any) -> None:
        host = _make_host(memory_bytes=None)
        _patch_all_of(monkeypatch, hosts=[host])
        content = _make_content()

        result = collect_hosts(content)

        assert result[0].memory_gb is None

    def test_none_cpu_cores(self, monkeypatch: Any) -> None:
        host = _make_host(cpu_cores=None)
        _patch_all_of(monkeypatch, hosts=[host])
        content = _make_content()

        result = collect_hosts(content)

        assert result[0].cpu_cores is None

    def test_none_vm_list_yields_none_num_vms(self, monkeypatch: Any) -> None:
        host = _make_host(num_vms=0)
        host.vm = None  # explicitly simulate absent vm attribute
        _patch_all_of(monkeypatch, hosts=[host])
        content = _make_content()

        result = collect_hosts(content)

        assert result[0].num_vms is None


# ---------------------------------------------------------------------------
# collect_datastores — fully populated
# ---------------------------------------------------------------------------


class TestCollectDatastores:
    def test_fully_populated_datastore(self, monkeypatch: Any) -> None:
        ds = _make_ds()
        _patch_all_of(monkeypatch, datastores=[ds])
        content = _make_content()

        result = collect_datastores(content)

        assert len(result) == 1
        d = result[0]
        assert d.name == "ds-1"
        assert d.ds_type == "VMFS"
        assert d.capacity_gb == 1024.0
        assert d.free_gb == 512.0
        assert d.free_pct is not None
        assert round(d.free_pct, 1) == 50.0

    def test_multiple_datastores(self, monkeypatch: Any) -> None:
        datastores = [_make_ds(name="a"), _make_ds(name="b")]
        _patch_all_of(monkeypatch, datastores=datastores)
        content = _make_content()

        result = collect_datastores(content)

        assert len(result) == 2
        assert [d.name for d in result] == ["a", "b"]

    def test_empty_inventory(self, monkeypatch: Any) -> None:
        _patch_all_of(monkeypatch, datastores=[])
        content = _make_content()

        result = collect_datastores(content)

        assert result == []


# ---------------------------------------------------------------------------
# collect_datastores — None / edge-case paths
# ---------------------------------------------------------------------------


class TestCollectDatastoresNonePaths:
    def test_zero_capacity_yields_none_free_pct(self, monkeypatch: Any) -> None:
        ds = _make_ds(capacity_bytes=0, free_bytes=0)
        _patch_all_of(monkeypatch, datastores=[ds])
        content = _make_content()

        result = collect_datastores(content)

        assert result[0].free_pct is None

    def test_none_capacity_yields_none_free_pct_and_capacity(self, monkeypatch: Any) -> None:
        ds = _make_ds(capacity_bytes=None, free_bytes=None)
        _patch_all_of(monkeypatch, datastores=[ds])
        content = _make_content()

        result = collect_datastores(content)

        d = result[0]
        assert d.capacity_gb is None
        assert d.free_gb is None
        assert d.free_pct is None

    def test_none_free_space_yields_none_free_gb_and_pct(self, monkeypatch: Any) -> None:
        ds = _make_ds(free_bytes=None)
        _patch_all_of(monkeypatch, datastores=[ds])
        content = _make_content()

        result = collect_datastores(content)

        d = result[0]
        assert d.free_gb is None
        assert d.free_pct is None

    def test_none_ds_type(self, monkeypatch: Any) -> None:
        ds = _make_ds(ds_type=None)
        _patch_all_of(monkeypatch, datastores=[ds])
        content = _make_content()

        result = collect_datastores(content)

        assert result[0].ds_type is None


# ---------------------------------------------------------------------------
# build_report — scope branching
# ---------------------------------------------------------------------------


class TestBuildReport:
    def _populate_all(self, monkeypatch: Any) -> None:
        _patch_all_of(
            monkeypatch,
            vms=[_make_vm()],
            hosts=[_make_host()],
            datastores=[_make_ds()],
        )

    def test_scope_all_populates_everything(self, monkeypatch: Any) -> None:
        self._populate_all(monkeypatch)
        content = _make_content()

        report = build_report(content, scope="all")

        assert len(report.vms) == 1
        assert len(report.hosts) == 1
        assert len(report.datastores) == 1

    def test_scope_vms_only(self, monkeypatch: Any) -> None:
        self._populate_all(monkeypatch)
        content = _make_content()

        report = build_report(content, scope="vms")

        assert len(report.vms) == 1
        assert report.hosts == []
        assert report.datastores == []

    def test_scope_hosts_only(self, monkeypatch: Any) -> None:
        self._populate_all(monkeypatch)
        content = _make_content()

        report = build_report(content, scope="hosts")

        assert report.vms == []
        assert len(report.hosts) == 1
        assert report.datastores == []

    def test_scope_datastores_only(self, monkeypatch: Any) -> None:
        self._populate_all(monkeypatch)
        content = _make_content()

        report = build_report(content, scope="datastores")

        assert report.vms == []
        assert report.hosts == []
        assert len(report.datastores) == 1

    def test_invalid_scope_raises_value_error(self, monkeypatch: Any) -> None:
        _patch_all_of(monkeypatch)
        content = _make_content()

        with pytest.raises(ValueError, match="Invalid scope"):
            build_report(content, scope="garbage")

    def test_default_scope_is_all(self, monkeypatch: Any) -> None:
        self._populate_all(monkeypatch)
        content = _make_content()

        report = build_report(content)

        assert len(report.vms) == 1
        assert len(report.hosts) == 1
        assert len(report.datastores) == 1


# ---------------------------------------------------------------------------
# Frozen dataclass invariants
# ---------------------------------------------------------------------------


class TestFrozenDataclasses:
    def test_vm_report_is_frozen(self) -> None:
        r = VmReport(
            name="x",
            power_state="poweredOn",
            guest_os=None,
            ip=None,
            num_cpu=None,
            memory_mb=None,
            used_storage_gb=None,
        )
        with pytest.raises((TypeError, AttributeError)):
            r.name = "y"

    def test_host_report_is_frozen(self) -> None:
        r = HostReport(
            name="x",
            connection_state="connected",
            power_state="poweredOn",
            cpu_cores=None,
            memory_gb=None,
            num_vms=None,
        )
        with pytest.raises((TypeError, AttributeError)):
            r.name = "y"

    def test_datastore_report_is_frozen(self) -> None:
        r = DatastoreReport(
            name="x",
            ds_type=None,
            capacity_gb=None,
            free_gb=None,
            free_pct=None,
        )
        with pytest.raises((TypeError, AttributeError)):
            r.name = "y"

    def test_inventory_report_is_frozen(self) -> None:
        r = InventoryReport(vms=[], hosts=[], datastores=[])
        with pytest.raises((TypeError, AttributeError)):
            r.vms = []


# ---------------------------------------------------------------------------
# _render_human — output format
# ---------------------------------------------------------------------------


class TestRenderHuman:
    def _full_report(self) -> InventoryReport:
        return InventoryReport(
            vms=[
                VmReport(
                    name="vm-1",
                    power_state="poweredOn",
                    guest_os="Ubuntu",
                    ip="192.0.2.10",
                    num_cpu=4,
                    memory_mb=8192,
                    used_storage_gb=50.0,
                )
            ],
            hosts=[
                HostReport(
                    name="host-1",
                    connection_state="connected",
                    power_state="poweredOn",
                    cpu_cores=16,
                    memory_gb=128.0,
                    num_vms=5,
                )
            ],
            datastores=[
                DatastoreReport(
                    name="ds-1",
                    ds_type="VMFS",
                    capacity_gb=1024.0,
                    free_gb=512.0,
                    free_pct=50.0,
                )
            ],
        )

    def test_vm_name_in_output(self) -> None:
        report = self._full_report()
        out = _render_human(report)
        assert "vm-1" in out

    def test_host_name_in_output(self) -> None:
        report = self._full_report()
        out = _render_human(report)
        assert "host-1" in out

    def test_datastore_name_in_output(self) -> None:
        report = self._full_report()
        out = _render_human(report)
        assert "ds-1" in out

    def test_section_headers_present(self) -> None:
        report = self._full_report()
        out = _render_human(report)
        assert "VMs" in out
        assert "Hosts" in out
        assert "Datastores" in out

    def test_none_fields_render_as_dash(self) -> None:
        report = InventoryReport(
            vms=[
                VmReport(
                    name="off-vm",
                    power_state="poweredOff",
                    guest_os=None,
                    ip=None,
                    num_cpu=None,
                    memory_mb=None,
                    used_storage_gb=None,
                )
            ],
            hosts=[],
            datastores=[],
        )
        out = _render_human(report)
        # The dash placeholder appears for None fields
        assert "-" in out

    def test_empty_report_yields_no_items_message(self) -> None:
        report = InventoryReport(vms=[], hosts=[], datastores=[])
        out = _render_human(report)
        assert "no items" in out.lower()


# ---------------------------------------------------------------------------
# _main CLI — JSON output
# ---------------------------------------------------------------------------


class TestMainJson:
    def _make_fake_si(self, monkeypatch: Any) -> None:
        """Wire all_of + vcenter_session for _main tests."""
        vm = _make_vm()
        host = _make_host()
        ds = _make_ds()
        _patch_all_of(monkeypatch, vms=[vm], hosts=[host], datastores=[ds])

        si = MagicMock()
        content = _make_content()
        si.RetrieveContent.return_value = content
        _make_session_patch(monkeypatch, si)

    def test_json_output_is_valid_json(self, monkeypatch: Any, capsys: Any) -> None:
        self._make_fake_si(monkeypatch)

        rc = _main(["--json"])

        assert rc == 0
        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert isinstance(parsed, dict)

    def test_json_output_has_expected_top_level_keys(self, monkeypatch: Any, capsys: Any) -> None:
        self._make_fake_si(monkeypatch)

        _main(["--json"])

        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert set(parsed.keys()) == {"vms", "hosts", "datastores"}

    def test_json_output_vms_populated(self, monkeypatch: Any, capsys: Any) -> None:
        self._make_fake_si(monkeypatch)

        _main(["--json"])

        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert len(parsed["vms"]) == 1
        assert parsed["vms"][0]["name"] == "vm-1"

    def test_json_scope_vms_only(self, monkeypatch: Any, capsys: Any) -> None:
        self._make_fake_si(monkeypatch)

        _main(["--scope", "vms", "--json"])

        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert len(parsed["vms"]) == 1
        assert parsed["hosts"] == []
        assert parsed["datastores"] == []

    def test_json_sorted_keys(self, monkeypatch: Any, capsys: Any) -> None:
        self._make_fake_si(monkeypatch)

        _main(["--json"])

        out = capsys.readouterr().out
        # JSON must be deterministically ordered (sort_keys=True)
        reparsed = json.dumps(json.loads(out), sort_keys=True)
        assert out.strip() == reparsed.strip()

    def test_returns_zero_exit_code(self, monkeypatch: Any) -> None:
        self._make_fake_si(monkeypatch)

        rc = _main(["--json"])

        assert rc == 0


# ---------------------------------------------------------------------------
# _main CLI — human output
# ---------------------------------------------------------------------------


class TestMainHuman:
    def _wire(self, monkeypatch: Any) -> None:
        vm = _make_vm()
        host = _make_host()
        ds = _make_ds()
        _patch_all_of(monkeypatch, vms=[vm], hosts=[host], datastores=[ds])

        si = MagicMock()
        si.RetrieveContent.return_value = _make_content()
        _make_session_patch(monkeypatch, si)

    def test_human_output_contains_vm_name(self, monkeypatch: Any, capsys: Any) -> None:
        self._wire(monkeypatch)

        _main([])

        out = capsys.readouterr().out
        assert "vm-1" in out

    def test_human_output_contains_host_name(self, monkeypatch: Any, capsys: Any) -> None:
        self._wire(monkeypatch)

        _main([])

        out = capsys.readouterr().out
        assert "host-1" in out

    def test_human_output_contains_datastore_name(self, monkeypatch: Any, capsys: Any) -> None:
        self._wire(monkeypatch)

        _main([])

        out = capsys.readouterr().out
        assert "ds-1" in out

    def test_human_output_with_none_fields_does_not_crash(
        self, monkeypatch: Any, capsys: Any
    ) -> None:
        """A VM with no config/guest/storage must render without TypeError."""
        vm_none = _make_vm(has_config=False, has_guest=False, has_storage=False)
        _patch_all_of(monkeypatch, vms=[vm_none], hosts=[], datastores=[])

        si = MagicMock()
        si.RetrieveContent.return_value = _make_content()
        _make_session_patch(monkeypatch, si)

        rc = _main([])

        assert rc == 0
        out = capsys.readouterr().out
        assert "-" in out  # None rendered as dash

    def test_scope_flag_passed_to_build_report(self, monkeypatch: Any, capsys: Any) -> None:
        self._wire(monkeypatch)

        _main(["--scope", "hosts"])

        out = capsys.readouterr().out
        assert "host-1" in out

    def test_returns_zero_exit_code(self, monkeypatch: Any) -> None:
        self._wire(monkeypatch)

        rc = _main([])

        assert rc == 0


# ---------------------------------------------------------------------------
# _main CLI — argument parsing edge cases
# ---------------------------------------------------------------------------


class TestMainArgParsing:
    def test_invalid_scope_exits_nonzero(self, monkeypatch: Any) -> None:
        si = MagicMock()
        si.RetrieveContent.return_value = _make_content()
        _make_session_patch(monkeypatch, si)
        _patch_all_of(monkeypatch)

        with pytest.raises(SystemExit) as exc_info:
            _main(["--scope", "invalid"])

        assert exc_info.value.code != 0

    def test_default_scope_is_all(self, monkeypatch: Any, capsys: Any) -> None:
        vm = _make_vm()
        host = _make_host()
        ds = _make_ds()
        _patch_all_of(monkeypatch, vms=[vm], hosts=[host], datastores=[ds])

        si = MagicMock()
        si.RetrieveContent.return_value = _make_content()
        _make_session_patch(monkeypatch, si)

        _main([])

        out = capsys.readouterr().out
        # All three section headers present
        assert "VMs" in out
        assert "Hosts" in out
        assert "Datastores" in out


# ---------------------------------------------------------------------------
# dataclasses.asdict round-trip (JSON serialisation fidelity)
# ---------------------------------------------------------------------------


class TestAsdictRoundTrip:
    def test_vm_report_asdict_fields(self) -> None:
        r = VmReport(
            name="x",
            power_state="poweredOn",
            guest_os="Ubuntu",
            ip="192.0.2.1",
            num_cpu=2,
            memory_mb=1024,
            used_storage_gb=10.0,
        )
        d = dataclasses.asdict(r)
        assert d["name"] == "x"
        assert d["power_state"] == "poweredOn"
        assert d["guest_os"] == "Ubuntu"
        assert d["ip"] == "192.0.2.1"
        assert d["num_cpu"] == 2
        assert d["memory_mb"] == 1024
        assert d["used_storage_gb"] == 10.0

    def test_inventory_report_asdict_nested(self) -> None:
        report = InventoryReport(
            vms=[
                VmReport(
                    name="v",
                    power_state="poweredOff",
                    guest_os=None,
                    ip=None,
                    num_cpu=None,
                    memory_mb=None,
                    used_storage_gb=None,
                )
            ],
            hosts=[],
            datastores=[],
        )
        d = dataclasses.asdict(report)
        assert d["vms"][0]["name"] == "v"
        assert d["hosts"] == []
        assert d["datastores"] == []

    def test_json_roundtrip_none_values(self) -> None:
        report = InventoryReport(
            vms=[
                VmReport(
                    name="v",
                    power_state="poweredOff",
                    guest_os=None,
                    ip=None,
                    num_cpu=None,
                    memory_mb=None,
                    used_storage_gb=None,
                )
            ],
            hosts=[],
            datastores=[],
        )
        serialised = json.dumps(dataclasses.asdict(report), sort_keys=True, default=str)
        parsed = json.loads(serialised)
        assert parsed["vms"][0]["ip"] is None
        assert parsed["vms"][0]["guest_os"] is None
