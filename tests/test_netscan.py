# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
"""Hermetic tests for vcenter.netscan — no live vCenter and no real packets.

All pyVmomi ManagedObject interactions are mocked; the active sweep's pinger is
always injected as a Mock so no ICMP is ever sent. Real vim.* types are used as
the project's convention requires (never mock vim.* classes themselves).
"""

from __future__ import annotations

import json
import urllib.error
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock, Mock

import pytest
from pyVmomi import vim

from vcenter.netscan import (
    IN_DHCP_RANGE,
    SAFE,
    UNVERIFIED,
    AssignedIp,
    FreeCandidate,
    NetscanReport,
    NetworkReport,
    _is_ipv4,
    _main,
    _parse_dhcp_pool,
    _parse_pool_arg,
    _ping_command,
    _render_human,
    assigned_ip_set,
    build_report,
    collect_assigned,
    collect_networks,
    compute_free_candidates,
    sweep_cidr,
)

# ---------------------------------------------------------------------------
# Real enum shorthands (per project convention — never mock vim.* types)
# ---------------------------------------------------------------------------

_VM_POWERED_ON = vim.VirtualMachinePowerState.poweredOn
_VM_POWERED_OFF = vim.VirtualMachinePowerState.poweredOff


# ---------------------------------------------------------------------------
# Fake ManagedObject factories
# ---------------------------------------------------------------------------


def _make_net(*, name: str = "VM Network", vm_names: list[str] | None = None) -> MagicMock:
    """Standard vim.Network MagicMock with attached VMs.

    spec=vim.Network so isinstance(net, vim.Network) is True but
    isinstance(net, vim.dvs.DistributedVirtualPortgroup) is False — matching how
    collect_networks classifies objects from a single Network container view.
    """
    net = MagicMock(spec=vim.Network)
    net.name = name
    net.vm = []
    for n in vm_names or []:
        mvm = MagicMock()
        mvm.name = n  # MagicMock(name=...) sets repr, not .name; set explicitly.
        net.vm.append(mvm)
    return net


def _make_dvpg(
    *,
    name: str = "dvpg-prod",
    vlan_id: Any = 100,
    vm_names: list[str] | None = None,
) -> MagicMock:
    """DVS portgroup MagicMock with a VLAN id and attached VMs.

    spec=vim.dvs.DistributedVirtualPortgroup so it is an instance of BOTH that
    type and its vim.Network superclass — exactly how live vCenter returns DVS
    portgroups inside a vim.Network container view.
    """
    pg = MagicMock(spec=vim.dvs.DistributedVirtualPortgroup)
    pg.name = name
    pg.config.defaultPortConfig.vlan.vlanId = vlan_id
    pg.vm = []
    for n in vm_names or []:
        mvm = MagicMock()
        mvm.name = n
        pg.vm.append(mvm)
    return pg


def _make_vm_with_ips(
    *,
    name: str = "vm-1",
    primary_ip: str | None = "192.0.2.10",
    nic_ips: list[str] | None = None,
    has_guest: bool = True,
) -> MagicMock:
    """VirtualMachine MagicMock exposing guest.ipAddress + guest.net[].ipConfig."""
    vm = MagicMock()
    vm.name = name
    if not has_guest:
        vm.guest = None
        return vm
    vm.guest.ipAddress = primary_ip
    nics = []
    for ip in nic_ips or []:
        nic = MagicMock()
        entry = MagicMock()
        entry.ipAddress = ip
        nic.ipConfig.ipAddress = [entry]
        nics.append(nic)
    vm.guest.net = nics
    return vm


def _make_host(*, name: str = "host-1") -> MagicMock:
    """HostSystem MagicMock; vmkernel IPs come via the mocked host_network_detail."""
    host = MagicMock()
    host.name = name
    return host


def _make_content() -> MagicMock:
    """Handle to pass to collectors; dispatch is via patched all_of."""
    return MagicMock(name="content")


def _patch_all_of(
    monkeypatch: Any,
    *,
    networks: list[Any] | None = None,
    dvpgs: list[Any] | None = None,
    vms: list[Any] | None = None,
    hosts: list[Any] | None = None,
) -> None:
    """Patch vcenter.netscan.all_of to dispatch on vimtype."""
    _networks = networks or []
    _dvpgs = dvpgs or []
    _vms = vms or []
    _hosts = hosts or []

    def _fake_all_of(content: Any, vimtype: Any) -> list[Any]:
        if vimtype is vim.Network:
            # A single vim.Network container view returns BOTH standard networks
            # and DVS portgroups (the latter being a Network subclass) — exactly
            # as live vCenter does. collect_networks classifies via isinstance.
            return list(_networks) + list(_dvpgs)
        if vimtype is vim.dvs.DistributedVirtualPortgroup:
            return _dvpgs
        if vimtype is vim.VirtualMachine:
            return _vms
        if vimtype is vim.HostSystem:
            return _hosts
        return []

    monkeypatch.setattr("vcenter.netscan.all_of", _fake_all_of)


def _patch_host_net(monkeypatch: Any, mapping: dict[str, list[dict]]) -> None:
    """Patch host_network_detail to return vmkernel dicts keyed by host name."""

    def _fake(host: Any) -> list[dict]:
        return mapping.get(host.name, [])

    monkeypatch.setattr("vcenter.netscan.host_network_detail", _fake)


def _make_session_patch(monkeypatch: Any, si: Any, captured: dict[str, Any] | None = None) -> None:
    """Patch vcenter.netscan.vcenter_session as a contextmanager yielding *si*.

    Accepts (and optionally records) the ``role=`` kwarg netscan now passes for
    least-privilege session selection.
    """

    @contextmanager
    def _fake_session(*_args: Any, **kwargs: Any) -> Any:
        if captured is not None:
            captured.update(kwargs)
        yield si

    monkeypatch.setattr("vcenter.netscan.vcenter_session", _fake_session)


# ---------------------------------------------------------------------------
# _is_ipv4
# ---------------------------------------------------------------------------


class TestIsIpv4:
    def test_valid(self) -> None:
        assert _is_ipv4("192.0.2.5") is True

    def test_none(self) -> None:
        assert _is_ipv4(None) is False

    def test_empty(self) -> None:
        assert _is_ipv4("") is False

    def test_garbage(self) -> None:
        assert _is_ipv4("not-an-ip") is False

    def test_ipv6_rejected(self) -> None:
        assert _is_ipv4("fe80::1") is False

    def test_non_string(self) -> None:
        assert _is_ipv4(12345) is False


# ---------------------------------------------------------------------------
# compute_free_candidates — the pure, fully-tested core
# ---------------------------------------------------------------------------


class TestComputeFreeCandidates:
    def test_unverified_without_pool(self) -> None:
        cands = compute_free_candidates("192.0.2.0/24", assigned=set())
        assert cands  # non-empty
        assert all(c.label == UNVERIFIED for c in cands)

    def test_network_and_broadcast_excluded(self) -> None:
        cands = compute_free_candidates("192.0.2.0/24", assigned=set())
        ips = {c.ip for c in cands}
        assert "192.0.2.0" not in ips  # network address
        assert "192.0.2.255" not in ips  # broadcast address

    def test_gateway_excluded_default_first_host(self) -> None:
        cands = compute_free_candidates("192.0.2.0/24", assigned=set())
        ips = {c.ip for c in cands}
        assert "192.0.2.1" not in ips  # default gateway = first usable host

    def test_gateway_excluded_explicit_override(self) -> None:
        cands = compute_free_candidates("192.0.2.0/24", assigned=set(), gateway="192.0.2.254")
        ips = {c.ip for c in cands}
        assert "192.0.2.254" not in ips
        # With explicit gateway, the first usable host is now a candidate.
        assert "192.0.2.1" in ips

    def test_assigned_excluded(self) -> None:
        cands = compute_free_candidates("192.0.2.0/24", assigned={"192.0.2.10", "192.0.2.20"})
        ips = {c.ip for c in cands}
        assert "192.0.2.10" not in ips
        assert "192.0.2.20" not in ips

    def test_sweep_responders_excluded(self) -> None:
        cands = compute_free_candidates(
            "192.0.2.0/24", assigned=set(), sweep_responders={"192.0.2.50"}
        )
        ips = {c.ip for c in cands}
        assert "192.0.2.50" not in ips

    def test_dhcp_labelling_safe_vs_in_range(self) -> None:
        cands = compute_free_candidates(
            "192.0.2.0/24",
            assigned=set(),
            dhcp_pool=("192.0.2.100", "192.0.2.200"),
        )
        by_ip = {c.ip: c.label for c in cands}
        assert by_ip["192.0.2.50"] == SAFE  # outside pool
        assert by_ip["192.0.2.150"] == IN_DHCP_RANGE  # inside pool
        assert by_ip["192.0.2.220"] == SAFE  # outside pool (above)

    def test_dhcp_pool_boundaries_inclusive(self) -> None:
        cands = compute_free_candidates(
            "192.0.2.0/24",
            assigned=set(),
            dhcp_pool=("192.0.2.100", "192.0.2.200"),
        )
        by_ip = {c.ip: c.label for c in cands}
        assert by_ip["192.0.2.100"] == IN_DHCP_RANGE  # start boundary inclusive
        assert by_ip["192.0.2.200"] == IN_DHCP_RANGE  # end boundary inclusive
        assert by_ip["192.0.2.99"] == SAFE
        assert by_ip["192.0.2.201"] == SAFE

    def test_numeric_sort_not_string_sort(self) -> None:
        cands = compute_free_candidates("192.0.2.0/24", assigned=set())
        ips = [c.ip for c in cands]
        # .2 must precede .10 (string sort would put "10" before "2").
        assert ips.index("192.0.2.2") < ips.index("192.0.2.10")
        # Output is globally numerically sorted.
        from vcenter.netscan import _ip_key

        assert ips == sorted(ips, key=_ip_key)

    def test_slash_29_determinism(self) -> None:
        # 192.0.2.0/29 -> usable .1-.6; .1 is gateway (default) -> .2-.6 candidates.
        cands = compute_free_candidates("192.0.2.0/29", assigned=set())
        assert [c.ip for c in cands] == [
            "192.0.2.2",
            "192.0.2.3",
            "192.0.2.4",
            "192.0.2.5",
            "192.0.2.6",
        ]

    def test_slash_29_all_assigned_yields_empty(self) -> None:
        cands = compute_free_candidates(
            "192.0.2.0/29",
            assigned={"192.0.2.2", "192.0.2.3", "192.0.2.4", "192.0.2.5", "192.0.2.6"},
        )
        assert cands == []

    def test_combined_assigned_sweep_and_pool(self) -> None:
        cands = compute_free_candidates(
            "192.0.2.0/24",
            assigned={"192.0.2.10"},
            sweep_responders={"192.0.2.11"},
            dhcp_pool=("192.0.2.100", "192.0.2.150"),
        )
        by_ip = {c.ip: c.label for c in cands}
        assert "192.0.2.10" not in by_ip
        assert "192.0.2.11" not in by_ip
        assert by_ip["192.0.2.120"] == IN_DHCP_RANGE
        assert by_ip["192.0.2.20"] == SAFE

    def test_non_ipv4_cidr_raises(self) -> None:
        with pytest.raises(ValueError, match="IPv4"):
            compute_free_candidates("fe80::/64", assigned=set())

    def test_cidr_with_host_bits_set_normalised(self) -> None:
        # strict=False allows 192.0.2.5/24 -> network 192.0.2.0/24.
        cands = compute_free_candidates("192.0.2.5/24", assigned=set())
        assert any(c.ip == "192.0.2.5" for c in cands)


# ---------------------------------------------------------------------------
# _parse_dhcp_pool
# ---------------------------------------------------------------------------


class TestParseDhcpPool:
    def test_none(self) -> None:
        assert _parse_dhcp_pool(None) is None

    def test_valid_range(self) -> None:
        result = _parse_dhcp_pool(("192.0.2.100", "192.0.2.200"))
        assert result is not None
        assert result[0] < result[1]

    def test_start_after_end_raises(self) -> None:
        with pytest.raises(ValueError, match="after end"):
            _parse_dhcp_pool(("192.0.2.200", "192.0.2.100"))

    def test_single_address_pool_ok(self) -> None:
        result = _parse_dhcp_pool(("192.0.2.5", "192.0.2.5"))
        assert result is not None
        assert result[0] == result[1]

    def test_ipv6_endpoint_raises(self) -> None:
        with pytest.raises(ValueError, match="IPv4"):
            _parse_dhcp_pool(("fe80::1", "fe80::2"))


# ---------------------------------------------------------------------------
# collect_networks
# ---------------------------------------------------------------------------


class TestCollectNetworks:
    def test_standard_network(self, monkeypatch: Any) -> None:
        net = _make_net(name="VM Network", vm_names=["a", "b"])
        _patch_all_of(monkeypatch, networks=[net])
        result = collect_networks(_make_content())
        assert len(result) == 1
        r = result[0]
        assert r.name == "VM Network"
        assert r.net_type == "standard"
        assert r.vlan_id is None
        assert r.vm_count == 2
        assert r.vm_names == ["a", "b"]

    def test_dvs_portgroup_with_vlan(self, monkeypatch: Any) -> None:
        pg = _make_dvpg(name="dvpg-100", vlan_id=100, vm_names=["x"])
        _patch_all_of(monkeypatch, dvpgs=[pg])
        result = collect_networks(_make_content())
        assert len(result) == 1
        r = result[0]
        assert r.name == "dvpg-100"
        assert r.net_type == "dvs"
        assert r.vlan_id == 100
        assert r.vm_names == ["x"]

    def test_dvpg_not_double_listed(self, monkeypatch: Any) -> None:
        # _patch_all_of returns the dvpg in BOTH the Network view and the DVPG
        # view (as real vCenter does); it must appear exactly once, as dvs.
        net = _make_net(name="std")
        pg = _make_dvpg(name="dvs-pg")
        _patch_all_of(monkeypatch, networks=[net], dvpgs=[pg])
        result = collect_networks(_make_content())
        names = [r.name for r in result]
        assert names.count("dvs-pg") == 1
        assert {r.net_type for r in result if r.name == "dvs-pg"} == {"dvs"}

    def test_dvpg_trunk_vlan_list_yields_none(self, monkeypatch: Any) -> None:
        # A TrunkVlanSpec exposes a list of ranges, not a single int.
        pg = _make_dvpg(name="trunk", vlan_id=[MagicMock()])
        _patch_all_of(monkeypatch, dvpgs=[pg])
        result = collect_networks(_make_content())
        assert result[0].vlan_id is None

    def test_dvpg_raising_vlan_handled(self, monkeypatch: Any) -> None:
        # config access raises -> _dvpg_vlan_id swallows it -> vlan_id None.
        # Must classify as dvs, so use a spec'd mock with a raising config attr.
        pg = _make_dvpg(name="broken")
        type(pg).config = property(lambda self: (_ for _ in ()).throw(RuntimeError("boom")))
        try:
            _patch_all_of(monkeypatch, dvpgs=[pg])
            result = collect_networks(_make_content())
            assert result[0].vlan_id is None
            assert result[0].name == "broken"
            assert result[0].net_type == "dvs"
        finally:
            del type(pg).config  # restore the MagicMock class for other tests

    def test_network_vm_attr_raises_handled(self, monkeypatch: Any) -> None:
        net = _make_net(name="no-vm-attr")
        type(net).vm = property(lambda self: (_ for _ in ()).throw(RuntimeError("nope")))
        try:
            _patch_all_of(monkeypatch, networks=[net])
            result = collect_networks(_make_content())
            assert result[0].vm_count == 0
            assert result[0].vm_names == []
        finally:
            del type(net).vm

    def test_sorted_by_name(self, monkeypatch: Any) -> None:
        _patch_all_of(
            monkeypatch,
            networks=[_make_net(name="zeta"), _make_net(name="alpha")],
        )
        result = collect_networks(_make_content())
        assert [r.name for r in result] == ["alpha", "zeta"]

    def test_empty_inventory(self, monkeypatch: Any) -> None:
        _patch_all_of(monkeypatch)
        assert collect_networks(_make_content()) == []


# ---------------------------------------------------------------------------
# collect_assigned
# ---------------------------------------------------------------------------


class TestCollectAssigned:
    def test_vm_primary_ip(self, monkeypatch: Any) -> None:
        vm = _make_vm_with_ips(name="vm-a", primary_ip="192.0.2.10")
        _patch_all_of(monkeypatch, vms=[vm])
        _patch_host_net(monkeypatch, {})
        result = collect_assigned(_make_content())
        assert AssignedIp(ip="192.0.2.10", holder="vm-a", source="vm-guest") in result

    def test_vm_multi_nic(self, monkeypatch: Any) -> None:
        vm = _make_vm_with_ips(
            name="vm-multi", primary_ip="192.0.2.10", nic_ips=["192.0.2.11", "192.0.2.12"]
        )
        _patch_all_of(monkeypatch, vms=[vm])
        _patch_host_net(monkeypatch, {})
        result = collect_assigned(_make_content())
        ips = {a.ip for a in result}
        assert {"192.0.2.10", "192.0.2.11", "192.0.2.12"} <= ips
        assert any(a.source == "vm-nic" for a in result)

    def test_powered_off_vm_no_guest_yields_nothing(self, monkeypatch: Any) -> None:
        vm = _make_vm_with_ips(name="off", has_guest=False)
        _patch_all_of(monkeypatch, vms=[vm])
        _patch_host_net(monkeypatch, {})
        assert collect_assigned(_make_content()) == []

    def test_vm_none_primary_ip_skipped(self, monkeypatch: Any) -> None:
        vm = _make_vm_with_ips(name="no-ip", primary_ip=None, nic_ips=[])
        _patch_all_of(monkeypatch, vms=[vm])
        _patch_host_net(monkeypatch, {})
        assert collect_assigned(_make_content()) == []

    def test_vm_ipv6_primary_filtered(self, monkeypatch: Any) -> None:
        vm = _make_vm_with_ips(name="v6", primary_ip="fe80::1", nic_ips=[])
        _patch_all_of(monkeypatch, vms=[vm])
        _patch_host_net(monkeypatch, {})
        assert collect_assigned(_make_content()) == []

    def test_vm_nic_raising_handled(self, monkeypatch: Any) -> None:
        vm = MagicMock()
        vm.name = "raiser"
        vm.guest.ipAddress = "192.0.2.5"
        type(vm.guest).net = property(lambda self: (_ for _ in ()).throw(RuntimeError("boom")))
        _patch_all_of(monkeypatch, vms=[vm])
        _patch_host_net(monkeypatch, {})
        result = collect_assigned(_make_content())
        # Primary still collected despite NIC iteration raising.
        assert any(a.ip == "192.0.2.5" for a in result)

    def test_vm_nic_without_ipconfig_skipped(self, monkeypatch: Any) -> None:
        vm = MagicMock()
        vm.name = "nic-no-ipconfig"
        vm.guest.ipAddress = None
        nic = MagicMock()
        nic.ipConfig = None  # NIC present but no IP config
        vm.guest.net = [nic]
        _patch_all_of(monkeypatch, vms=[vm])
        _patch_host_net(monkeypatch, {})
        assert collect_assigned(_make_content()) == []

    def test_vm_nic_non_ipv4_entry_skipped(self, monkeypatch: Any) -> None:
        vm = MagicMock()
        vm.name = "nic-v6"
        vm.guest.ipAddress = None
        nic = MagicMock()
        entry = MagicMock()
        entry.ipAddress = "fe80::abcd"  # IPv6 — must be filtered
        nic.ipConfig.ipAddress = [entry]
        vm.guest.net = [nic]
        _patch_all_of(monkeypatch, vms=[vm])
        _patch_host_net(monkeypatch, {})
        assert collect_assigned(_make_content()) == []

    def test_host_vmk_ips(self, monkeypatch: Any) -> None:
        host = _make_host(name="esx-1")
        _patch_all_of(monkeypatch, hosts=[host])
        _patch_host_net(
            monkeypatch,
            {"esx-1": [{"ip": "192.0.2.11"}, {"ip": "192.0.2.12"}]},
        )
        result = collect_assigned(_make_content())
        ips = {a.ip for a in result}
        assert {"192.0.2.11", "192.0.2.12"} <= ips
        assert all(a.source == "host-vmk" for a in result)

    def test_host_vmk_non_ip_filtered(self, monkeypatch: Any) -> None:
        host = _make_host(name="esx-2")
        _patch_all_of(monkeypatch, hosts=[host])
        _patch_host_net(monkeypatch, {"esx-2": [{"ip": "?"}, {"ip": "192.0.2.71"}]})
        result = collect_assigned(_make_content())
        assert {a.ip for a in result} == {"192.0.2.71"}

    def test_dedup_same_ip_holder_source(self, monkeypatch: Any) -> None:
        vm = _make_vm_with_ips(name="dup", primary_ip="192.0.2.9", nic_ips=["192.0.2.9"])
        _patch_all_of(monkeypatch, vms=[vm])
        _patch_host_net(monkeypatch, {})
        result = collect_assigned(_make_content())
        # Same IP via guest + nic = distinct sources, both kept; no exact dup.
        keys = [(a.ip, a.holder, a.source) for a in result]
        assert len(keys) == len(set(keys))

    def test_numeric_sort(self, monkeypatch: Any) -> None:
        vms = [
            _make_vm_with_ips(name="a", primary_ip="192.0.2.10"),
            _make_vm_with_ips(name="b", primary_ip="192.0.2.2"),
        ]
        _patch_all_of(monkeypatch, vms=vms)
        _patch_host_net(monkeypatch, {})
        result = collect_assigned(_make_content())
        assert [a.ip for a in result] == ["192.0.2.2", "192.0.2.10"]

    def test_assigned_ip_set(self) -> None:
        assigned = [
            AssignedIp(ip="192.0.2.1", holder="h", source="host-vmk"),
            AssignedIp(ip="192.0.2.2", holder="v", source="vm-guest"),
        ]
        assert assigned_ip_set(assigned) == {"192.0.2.1", "192.0.2.2"}


# ---------------------------------------------------------------------------
# sweep_cidr — mocked pinger, NEVER real ICMP
# ---------------------------------------------------------------------------


class TestPingOnce:
    """_ping_once with subprocess.run mocked — never sends real ICMP."""

    def test_responds_returncode_zero(self, monkeypatch: Any) -> None:
        from vcenter import netscan

        fake_run = Mock(return_value=Mock(returncode=0))
        monkeypatch.setattr(netscan.subprocess, "run", fake_run)
        assert netscan._ping_once("192.0.2.5") is True
        fake_run.assert_called_once()

    def test_no_response_returncode_nonzero(self, monkeypatch: Any) -> None:
        from vcenter import netscan

        monkeypatch.setattr(netscan.subprocess, "run", Mock(return_value=Mock(returncode=1)))
        assert netscan._ping_once("192.0.2.5") is False

    def test_subprocess_error_returns_false(self, monkeypatch: Any) -> None:
        import subprocess

        from vcenter import netscan

        monkeypatch.setattr(
            netscan.subprocess,
            "run",
            Mock(side_effect=subprocess.TimeoutExpired(cmd="ping", timeout=1)),
        )
        assert netscan._ping_once("192.0.2.5") is False

    def test_os_error_returns_false(self, monkeypatch: Any) -> None:
        from vcenter import netscan

        monkeypatch.setattr(netscan.subprocess, "run", Mock(side_effect=OSError("no ping binary")))
        assert netscan._ping_once("192.0.2.5") is False

    def test_ping_command_windows(self, monkeypatch: Any) -> None:
        """Windows ping uses -n (count) and -w (timeout in MILLIseconds)."""
        monkeypatch.setattr("vcenter.netscan.platform.system", lambda: "Windows")
        assert _ping_command("192.0.2.5", 1) == ["ping", "-n", "1", "-w", "1000", "192.0.2.5"]

    def test_ping_command_posix(self, monkeypatch: Any) -> None:
        """POSIX ping uses -c (count) and -W (timeout in SECONDS)."""
        monkeypatch.setattr("vcenter.netscan.platform.system", lambda: "Linux")
        assert _ping_command("192.0.2.5", 2) == ["ping", "-c", "1", "-W", "2", "192.0.2.5"]


class TestSweepCidr:
    def test_responders_collected(self) -> None:
        def fake_ping(ip: str) -> bool:
            return ip in {"192.0.2.2", "192.0.2.4"}

        responders = sweep_cidr("192.0.2.0/29", pinger=fake_ping)
        assert responders == {"192.0.2.2", "192.0.2.4"}

    def test_no_responders(self) -> None:
        pinger = Mock(return_value=False)
        responders = sweep_cidr("192.0.2.0/30", pinger=pinger)
        assert responders == set()
        assert pinger.called  # it pinged, just got no replies

    def test_pinger_called_per_host(self) -> None:
        pinger = Mock(return_value=False)
        sweep_cidr("192.0.2.0/29", pinger=pinger)
        # /29 -> 6 usable hosts.
        assert pinger.call_count == 6


# ---------------------------------------------------------------------------
# build_report
# ---------------------------------------------------------------------------


class TestBuildReport:
    def _wire(self, monkeypatch: Any) -> None:
        _patch_all_of(
            monkeypatch,
            networks=[_make_net(name="VM Network", vm_names=["w"])],
            dvpgs=[_make_dvpg(name="dvpg", vlan_id=10)],
            vms=[_make_vm_with_ips(name="vm-a", primary_ip="192.0.2.10")],
            hosts=[_make_host(name="esx-1")],
        )
        _patch_host_net(monkeypatch, {"esx-1": [{"ip": "192.0.2.11"}]})

    def test_no_cidr_no_candidates(self, monkeypatch: Any) -> None:
        self._wire(monkeypatch)
        report = build_report(_make_content())
        assert report.candidates == []
        assert report.cidr is None
        assert len(report.networks) == 2
        assert any(a.ip == "192.0.2.10" for a in report.assigned)

    def test_with_cidr_computes_candidates(self, monkeypatch: Any) -> None:
        self._wire(monkeypatch)
        report = build_report(_make_content(), cidr="192.0.2.0/24")
        ips = {c.ip for c in report.candidates}
        assert "192.0.2.10" not in ips  # assigned excluded
        assert "192.0.2.11" not in ips  # host vmk excluded
        assert all(c.label == UNVERIFIED for c in report.candidates)

    def test_with_dhcp_pool_labels(self, monkeypatch: Any) -> None:
        self._wire(monkeypatch)
        report = build_report(
            _make_content(),
            cidr="192.0.2.0/24",
            dhcp_pool=("192.0.2.100", "192.0.2.200"),
        )
        by_ip = {c.ip: c.label for c in report.candidates}
        assert by_ip["192.0.2.150"] == IN_DHCP_RANGE
        assert by_ip["192.0.2.50"] == SAFE
        assert report.dhcp_pool == "192.0.2.100-192.0.2.200"

    def test_sweep_off_does_not_call_pinger(self, monkeypatch: Any) -> None:
        self._wire(monkeypatch)
        pinger = Mock(return_value=True)
        report = build_report(_make_content(), cidr="192.0.2.0/24", sweep=False, pinger=pinger)
        pinger.assert_not_called()
        assert report.swept is False

    def test_sweep_on_calls_pinger_and_excludes(self, monkeypatch: Any) -> None:
        self._wire(monkeypatch)
        pinger = Mock(side_effect=lambda ip: ip == "192.0.2.55")
        report = build_report(_make_content(), cidr="192.0.2.0/24", sweep=True, pinger=pinger)
        assert pinger.called
        assert report.swept is True
        ips = {c.ip for c in report.candidates}
        assert "192.0.2.55" not in ips  # sweep responder excluded

    def test_gateway_override(self, monkeypatch: Any) -> None:
        self._wire(monkeypatch)
        report = build_report(_make_content(), cidr="192.0.2.0/24", gateway="192.0.2.254")
        ips = {c.ip for c in report.candidates}
        assert "192.0.2.254" not in ips
        assert "192.0.2.1" in ips


# ---------------------------------------------------------------------------
# _render_human
# ---------------------------------------------------------------------------


class TestRenderHuman:
    def _report(self, *, with_candidates: bool = True) -> NetscanReport:
        return NetscanReport(
            networks=[
                NetworkReport(
                    name="VM Network",
                    net_type="standard",
                    vlan_id=None,
                    vm_count=1,
                    vm_names=["app-1"],
                ),
                NetworkReport(
                    name="dvpg",
                    net_type="dvs",
                    vlan_id=100,
                    vm_count=0,
                    vm_names=[],
                ),
            ],
            assigned=[AssignedIp(ip="192.0.2.10", holder="app-1", source="vm-guest")],
            candidates=([FreeCandidate(ip="192.0.2.50", label=SAFE)] if with_candidates else []),
            cidr="192.0.2.0/24" if with_candidates else None,
            dhcp_pool="192.0.2.100-192.0.2.200" if with_candidates else None,
            swept=False,
        )

    def test_dhcp_constraint_note_in_header(self) -> None:
        out = _render_human(self._report())
        assert "DHCP dynamic-pool boundary" in out

    def test_network_rows(self) -> None:
        out = _render_human(self._report())
        assert "VM Network" in out
        assert "dvpg" in out
        assert "100" in out  # VLAN id
        assert "app-1" in out  # attached VM

    def test_assigned_rows(self) -> None:
        out = _render_human(self._report())
        assert "192.0.2.10" in out
        assert "vm-guest" in out

    def test_candidate_rows_with_label(self) -> None:
        out = _render_human(self._report())
        assert "192.0.2.50" in out
        assert SAFE in out
        assert "192.0.2.100-192.0.2.200" in out

    def test_no_cidr_omits_candidate_section(self) -> None:
        out = _render_human(self._report(with_candidates=False))
        assert "Free candidates" not in out

    def test_no_pool_shows_unverified_hint(self) -> None:
        report = NetscanReport(
            networks=[],
            assigned=[],
            candidates=[FreeCandidate(ip="192.0.2.2", label=UNVERIFIED)],
            cidr="192.0.2.0/24",
            dhcp_pool=None,
            swept=False,
        )
        out = _render_human(report)
        assert "UNVERIFIED" in out
        assert "none supplied" in out

    def test_empty_network_attached_dash(self) -> None:
        out = _render_human(self._report())
        # dvpg has no attached VMs -> dash placeholder.
        assert "-" in out


# ---------------------------------------------------------------------------
# _parse_pool_arg (argparse type)
# ---------------------------------------------------------------------------


class TestParsePoolArg:
    def test_valid(self) -> None:
        assert _parse_pool_arg("192.0.2.100-192.0.2.200") == ("192.0.2.100", "192.0.2.200")

    def test_strips_whitespace(self) -> None:
        assert _parse_pool_arg(" 192.0.2.1 - 192.0.2.5 ") == ("192.0.2.1", "192.0.2.5")

    def test_missing_dash_raises(self) -> None:
        import argparse

        with pytest.raises(argparse.ArgumentTypeError, match="START-END"):
            _parse_pool_arg("192.0.2.100")

    def test_start_after_end_raises(self) -> None:
        import argparse

        with pytest.raises(argparse.ArgumentTypeError, match="after end"):
            _parse_pool_arg("192.0.2.200-192.0.2.100")


# ---------------------------------------------------------------------------
# _main — CLI happy paths with vcenter_session + RetrieveContent mocked
# ---------------------------------------------------------------------------


class TestMain:
    def _wire_session(self, monkeypatch: Any, captured: dict[str, Any] | None = None) -> Mock:
        _patch_all_of(
            monkeypatch,
            networks=[_make_net(name="VM Network", vm_names=["w"])],
            dvpgs=[_make_dvpg(name="dvpg", vlan_id=10)],
            vms=[_make_vm_with_ips(name="vm-a", primary_ip="192.0.2.10")],
            hosts=[_make_host(name="esx-1")],
        )
        _patch_host_net(monkeypatch, {"esx-1": [{"ip": "192.0.2.11"}]})
        si = MagicMock()
        si.RetrieveContent.return_value = _make_content()
        _make_session_patch(monkeypatch, si, captured)
        # Guard: a global pinger patch so even a logic slip cannot ping for real.
        pinger = Mock(return_value=False)
        monkeypatch.setattr("vcenter.netscan._ping_once", pinger)
        return pinger

    def test_human_no_cidr(self, monkeypatch: Any, capsys: Any) -> None:
        self._wire_session(monkeypatch)
        rc = _main([])
        assert rc == 0
        out = capsys.readouterr().out
        assert "VM Network" in out
        assert "192.0.2.10" in out
        assert "Free candidates" not in out

    def test_json_shape_and_sorted(self, monkeypatch: Any, capsys: Any) -> None:
        self._wire_session(monkeypatch)
        rc = _main(["--cidr", "192.0.2.0/24", "--json"])
        assert rc == 0
        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert set(parsed.keys()) == {
            "networks",
            "assigned",
            "candidates",
            "cidr",
            "dhcp_pool",
            "swept",
            "unaccounted_vms",
            "not_checked",
        }
        # Deterministic: re-dumping sorted matches the emitted output.
        reparsed = json.dumps(parsed, sort_keys=True)
        assert out.strip() == reparsed.strip()

    def test_json_candidates_unverified_without_pool(self, monkeypatch: Any, capsys: Any) -> None:
        self._wire_session(monkeypatch)
        _main(["--cidr", "192.0.2.0/24", "--json"])
        parsed = json.loads(capsys.readouterr().out)
        assert parsed["candidates"]
        assert all(c["label"] == UNVERIFIED for c in parsed["candidates"])

    def test_json_with_dhcp_pool(self, monkeypatch: Any, capsys: Any) -> None:
        self._wire_session(monkeypatch)
        _main(["--cidr", "192.0.2.0/24", "--dhcp-pool", "192.0.2.100-192.0.2.200", "--json"])
        parsed = json.loads(capsys.readouterr().out)
        labels = {c["ip"]: c["label"] for c in parsed["candidates"]}
        assert labels["192.0.2.150"] == IN_DHCP_RANGE
        assert labels["192.0.2.50"] == SAFE

    def test_sweep_off_by_default_no_ping(self, monkeypatch: Any, capsys: Any) -> None:
        pinger = self._wire_session(monkeypatch)
        _main(["--cidr", "192.0.2.0/24", "--json"])
        pinger.assert_not_called()

    def test_sweep_flag_invokes_pinger(self, monkeypatch: Any, capsys: Any) -> None:
        pinger = self._wire_session(monkeypatch)
        _main(["--cidr", "192.0.2.0/24", "--sweep", "--json"])
        assert pinger.called

    def test_sweep_without_cidr_errors(self, monkeypatch: Any) -> None:
        self._wire_session(monkeypatch)
        with pytest.raises(SystemExit) as exc:
            _main(["--sweep"])
        assert exc.value.code != 0

    def test_invalid_dhcp_pool_arg_exits(self, monkeypatch: Any) -> None:
        self._wire_session(monkeypatch)
        with pytest.raises(SystemExit) as exc:
            _main(["--cidr", "192.0.2.0/24", "--dhcp-pool", "garbage"])
        assert exc.value.code != 0

    def test_returns_zero(self, monkeypatch: Any) -> None:
        self._wire_session(monkeypatch)
        assert _main(["--cidr", "192.0.2.0/24"]) == 0

    def test_default_role_is_ro(self, monkeypatch: Any) -> None:
        """Read-only discovery defaults to the least-privilege ro account."""
        captured: dict[str, Any] = {}
        self._wire_session(monkeypatch, captured)
        _main(["--cidr", "192.0.2.0/24"])
        assert captured.get("role") == "ro"

    def test_role_flag_passthrough(self, monkeypatch: Any) -> None:
        """An explicit --role is passed through to the session."""
        captured: dict[str, Any] = {}
        self._wire_session(monkeypatch, captured)
        _main(["--cidr", "192.0.2.0/24", "--role", "rw"])
        assert captured.get("role") == "rw"


# ---------------------------------------------------------------------------
# Frozen dataclass invariants
# ---------------------------------------------------------------------------


class TestFrozenDataclasses:
    def test_network_report_frozen(self) -> None:
        r = NetworkReport(name="n", net_type="standard", vlan_id=None, vm_count=0)
        with pytest.raises((TypeError, AttributeError)):
            r.name = "x"

    def test_assigned_ip_frozen(self) -> None:
        r = AssignedIp(ip="192.0.2.1", holder="h", source="vm-guest")
        with pytest.raises((TypeError, AttributeError)):
            r.ip = "x"

    def test_free_candidate_frozen(self) -> None:
        r = FreeCandidate(ip="192.0.2.1", label=SAFE)
        with pytest.raises((TypeError, AttributeError)):
            r.label = "x"

    def test_netscan_report_frozen(self) -> None:
        r = NetscanReport(
            networks=[],
            assigned=[],
            candidates=[],
            cidr=None,
            dhcp_pool=None,
            swept=False,
        )
        with pytest.raises((TypeError, AttributeError)):
            r.cidr = "x"


# ---------------------------------------------------------------------------
# A VM with no known address may own a "free" one; the sweep is capped
# ---------------------------------------------------------------------------


def _off_vm(name: str, *devices: Any, template: bool = False) -> MagicMock:
    vm = _make_vm_with_ips(name=name, primary_ip=None)
    vm.config.template = template
    vm.config.hardware.device = list(devices) or [vim.vm.device.VirtualVmxnet3()]
    return vm


def _labels(monkeypatch: Any, *vms: Any) -> tuple[dict[str, str], Any]:
    _patch_all_of(monkeypatch, vms=list(vms))
    _patch_host_net(monkeypatch, {})
    report = build_report(
        _make_content(), cidr="192.0.2.0/24", dhcp_pool=("192.0.2.100", "192.0.2.200")
    )
    return {c.ip: c.label for c in report.candidates}, report


def test_powered_off_vm_with_unknown_address_means_nothing_is_safe(monkeypatch: Any) -> None:
    labels, report = _labels(monkeypatch, _off_vm("parked-db"))
    assert labels["192.0.2.50"] == UNVERIFIED
    assert labels["192.0.2.150"] == IN_DHCP_RANGE
    assert SAFE not in labels.values()
    assert report.unaccounted_vms == ["parked-db"]
    assert "parked-db" in _render_human(report)


def test_powered_off_template_or_nicless_vm_does_not_block_safe(monkeypatch: Any) -> None:
    labels, report = _labels(
        monkeypatch,
        _off_vm("template", template=True),
        _off_vm("no-nic", vim.vm.device.VirtualDisk()),
    )
    assert labels["192.0.2.50"] == SAFE
    assert report.unaccounted_vms == []


def test_powered_off_vm_that_cannot_be_read_counts_as_unaccounted(monkeypatch: Any) -> None:
    broken = _off_vm("orphaned")
    broken.config = None
    labels, report = _labels(monkeypatch, broken)
    assert labels["192.0.2.50"] == UNVERIFIED
    assert report.unaccounted_vms == ["orphaned"]


@pytest.mark.parametrize("cidr", ["192.0.2.0/21", "192.0.2.0/8"])
def test_sweep_refuses_a_large_network(cidr: str) -> None:
    pinger = Mock(return_value=False)
    with pytest.raises(ValueError, match="1024"):
        sweep_cidr(cidr, pinger=pinger)
    pinger.assert_not_called()


def test_cli_refuses_a_large_sweep_before_connecting(monkeypatch: Any) -> None:
    session = MagicMock()
    pinger = Mock(return_value=False)
    monkeypatch.setattr("vcenter.netscan.vcenter_session", session)
    monkeypatch.setattr("vcenter.netscan._ping_once", pinger)  # no real packet, ever
    with pytest.raises(SystemExit) as caught:
        _main(["--cidr", "192.0.2.0/21", "--sweep"])
    assert caught.value.code == 2
    session.assert_not_called()
    pinger.assert_not_called()


def test_output_says_netbox_and_kea_leases_are_not_checked(monkeypatch: Any, capsys: Any) -> None:
    TestMain()._wire_session(monkeypatch)
    note = "NetBox and Kea leases are not checked"
    args = ["--cidr", "192.0.2.0/24", "--dhcp-pool", "192.0.2.100-192.0.2.200"]
    _main(args)
    assert note in capsys.readouterr().out
    _main([*args, "--json"])
    assert note in json.loads(capsys.readouterr().out)["not_checked"]
    with pytest.raises(SystemExit):
        _main(["--help"])
    assert note in " ".join(capsys.readouterr().out.split())


# ---------------------------------------------------------------------------
# --netbox: NetBox's addresses are not free, and an unread NetBox is never SAFE
# ---------------------------------------------------------------------------

_POOL_ARGS = ["--cidr", "192.0.2.0/24", "--dhcp-pool", "192.0.2.100-192.0.2.200"]


def _wire_netbox(monkeypatch: Any, reply: Any) -> list[Any]:
    """Fake vCenter and the NetBox opener; *reply* is the one page, or the error raised."""
    TestMain()._wire_session(monkeypatch)
    monkeypatch.setenv("NETBOX_API_URL", "http://127.0.0.1:18080/api")
    monkeypatch.setenv("NETBOX_API_KEY", "k")
    monkeypatch.setenv("NETBOX_API_TOKEN", "t")
    sent: list[Any] = []

    def urlopen(req: Any, timeout: float) -> MagicMock:
        sent.append(req)
        if isinstance(reply, Exception):
            raise reply
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(reply).encode()
        return response

    monkeypatch.setattr("vcenter.netbox._OPENER.open", urlopen)
    return sent


_HELD = {
    "count": 1,
    "next": None,
    "previous": None,
    "results": [
        {
            "id": 3,
            "address": "192.0.2.50/24",
            "status": {"value": "dhcp", "label": "DHCP"},
            "dns_name": "parked.lan",
            "description": "",
        }
    ],
}


def test_netbox_address_is_listed_as_assigned_and_is_no_candidate(
    monkeypatch: Any, capsys: Any
) -> None:
    sent = _wire_netbox(monkeypatch, _HELD)
    assert _main([*_POOL_ARGS, "--netbox", "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    labels = {c["ip"]: c["label"] for c in parsed["candidates"]}
    assert "192.0.2.50" not in labels
    assert labels["192.0.2.51"] == SAFE
    held = {"ip": "192.0.2.50", "holder": "parked.lan (dhcp)", "source": "netbox"}
    assert held in parsed["assigned"]
    assert [a["ip"] for a in parsed["assigned"]] == ["192.0.2.10", "192.0.2.11", "192.0.2.50"]
    assert parsed["not_checked"] == ["Kea's own leases are not checked"]
    assert parsed["netbox_error"] is None
    assert [req.get_method() for req in sent] == ["GET"]


def test_netbox_checked_tables_name_only_kea(monkeypatch: Any, capsys: Any) -> None:
    _wire_netbox(monkeypatch, _HELD)
    assert _main([*_POOL_ARGS, "--netbox"]) == 0
    out = capsys.readouterr().out
    assert "parked.lan (dhcp)" in out
    assert "Kea's own leases are not checked" in out
    assert "NetBox and Kea leases are not checked" not in out
    assert "known to vCenter or NetBox" in out


@pytest.mark.parametrize(
    "reply",
    [urllib.error.URLError("connection refused"), {"detail": "not a list"}],
    ids=["unreachable", "unparseable"],
)
def test_unread_netbox_labels_nothing_safe_and_exits_2(
    monkeypatch: Any, capsys: Any, reply: Any
) -> None:
    _wire_netbox(monkeypatch, reply)
    assert _main([*_POOL_ARGS, "--netbox", "--json"]) == 2
    parsed = json.loads(capsys.readouterr().out)
    labels = {c["label"] for c in parsed["candidates"]}
    assert labels == {UNVERIFIED, IN_DHCP_RANGE}
    assert parsed["netbox_error"]
    assert parsed["not_checked"] == ["NetBox and Kea leases are not checked"]
    assert _main([*_POOL_ARGS, "--netbox"]) == 2
    out = capsys.readouterr().out
    assert "COULD NOT CHECK NetBox" in out
    assert SAFE not in [line.split()[-1] for line in out.splitlines() if line.startswith("  192.")]


def test_unconfigured_netbox_exits_2_without_a_request(monkeypatch: Any, capsys: Any) -> None:
    sent = _wire_netbox(monkeypatch, _HELD)
    monkeypatch.delenv("NETBOX_API_URL")
    assert _main([*_POOL_ARGS, "--netbox", "--json"]) == 2
    assert "NETBOX_API_URL" in json.loads(capsys.readouterr().out)["netbox_error"]
    assert sent == []


def test_without_the_flag_netbox_is_not_contacted(monkeypatch: Any, capsys: Any) -> None:
    sent = _wire_netbox(monkeypatch, _HELD)
    assert _main([*_POOL_ARGS, "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert {c["ip"]: c["label"] for c in parsed["candidates"]}["192.0.2.50"] == SAFE
    assert "netbox_error" not in parsed
    assert sent == []


def test_netbox_without_cidr_errors_before_connecting(monkeypatch: Any) -> None:
    session = MagicMock()
    monkeypatch.setattr("vcenter.netscan.vcenter_session", session)
    with pytest.raises(SystemExit) as caught:
        _main(["--netbox"])
    assert caught.value.code == 2
    session.assert_not_called()
