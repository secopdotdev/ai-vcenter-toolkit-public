# pyright: reportCallIssue=false
# ^ Tests construct REAL pyVmomi DataObjects via keyword args (vim.host.PhysicalNic(
#   device=..., linkSpeed=...), etc.). pyVmomi 9.1 ships only partial stubs that do
#   not declare these constructor params, so pyright reports reportCallIssue despite
#   the calls being correct at runtime. Suppressed for this builder-style test file.
"""Hermetic tests for vcenter.uplinks — no live vCenter required.

Network config is built from REAL ``vim.*`` DataObjects (vim.host.PhysicalNic,
vim.host.VirtualSwitch, vim.host.HostProxySwitch, vim.host.PortGroup,
vim.host.VirtualNic). Only the host ManagedObject and the QueryNetworkHint
*method* are mocked — never a DataObject type (avoids the MagicMock(spec=vim...)
dynamic-attr trap documented for this codebase).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any
from unittest.mock import MagicMock

from pyVmomi import vim

from vcenter import uplinks as mod
from vcenter.uplinks import (
    HostUplinkAudit,
    _main,
    _management_switch_names,
    _management_vmk_devices,
    _nic_group,
    _query_network_hints,
    _render_human,
    _service_map,
    _strip_pnic_key,
    audit_host,
)

# ---------------------------------------------------------------------------
# Real vim.* DataObject builders
# ---------------------------------------------------------------------------


def _pnic(
    device: str, driver: str, mac: str, *, speed_mb: int | None = 1000, pci: str | None = None
) -> vim.host.PhysicalNic:
    link = (
        vim.host.PhysicalNic.LinkSpeedDuplex(speedMb=speed_mb, duplex=True)
        if speed_mb is not None
        else None
    )
    return vim.host.PhysicalNic(
        device=device,
        driver=driver,
        mac=mac,
        pci=pci or f"0000:0{device[-1]}:00.0",
        linkSpeed=link,
    )


def _vswitch(
    name: str,
    *,
    uplinks: list[str] | None,
    policy: str = "loadbalance_srcid",
    active: list[str] | None = None,
    standby: list[str] | None = None,
    mtu: int = 1500,
) -> vim.host.VirtualSwitch:
    bridge = vim.host.VirtualSwitch.BondBridge(nicDevice=uplinks) if uplinks else None
    net_policy = vim.host.NetworkPolicy(
        nicTeaming=vim.host.NetworkPolicy.NicTeamingPolicy(
            policy=policy,
            nicOrder=vim.host.NetworkPolicy.NicOrderPolicy(
                activeNic=active or [], standbyNic=standby or []
            ),
        )
    )
    spec = vim.host.VirtualSwitch.Specification(bridge=bridge, policy=net_policy)
    return vim.host.VirtualSwitch(name=name, numPorts=128, mtu=mtu, spec=spec)


def _proxy(dvs_name: str, pnics: list[str]) -> vim.host.HostProxySwitch:
    keys = [f"key-vim.host.PhysicalNic-{n}" for n in pnics]
    return vim.host.HostProxySwitch(dvsName=dvs_name, pnic=keys)


def _portgroup(name: str, vswitch: str, vlan: int = 0) -> vim.host.PortGroup:
    spec = vim.host.PortGroup.Specification(
        name=name, vswitchName=vswitch, vlanId=vlan, policy=vim.host.NetworkPolicy()
    )
    return vim.host.PortGroup(spec=spec)


def _vmk(device: str, portgroup: str | None, *, on_dvs: bool = False) -> vim.host.VirtualNic:
    dvp = vim.dvs.PortConnection(portgroupKey="dvportgroup-1") if on_dvs else None
    spec = vim.host.VirtualNic.Specification(distributedVirtualPort=dvp)
    return vim.host.VirtualNic(
        device=device, key=f"key-vim.host.VirtualNic-{device}", portgroup=portgroup or "", spec=spec
    )


def _netconfig(nic_type: str, selected: list[str]) -> vim.host.VirtualNicManager.NetConfig:
    return vim.host.VirtualNicManager.NetConfig(nicType=nic_type, selectedVnic=selected)


def _hint(
    device: str, *, cdp: bool = False, lldp: bool = False
) -> vim.host.PhysicalNic.NetworkHint:
    return vim.host.PhysicalNic.NetworkHint(
        device=device,
        connectedSwitchPort=(
            vim.host.PhysicalNic.CdpInfo(devId="phys-switch-1", portId="Gi0/3") if cdp else None
        ),
        lldpInfo=(
            vim.host.PhysicalNic.LldpInfo(chassisId="aa:bb:cc", portId="ge-0/0/3") if lldp else None
        ),
    )


def _make_host(
    *,
    pnics: Sequence[Any] = (),
    vswitches: Sequence[Any] = (),
    proxyswitches: Sequence[Any] = (),
    portgroups: Sequence[Any] = (),
    vnics: Sequence[Any] = (),
    netconfig: Sequence[Any] = (),
    connected: bool = True,
    query_hint: list[Any] | None = None,
    query_raises: bool = False,
    no_network_system: bool = False,
) -> MagicMock:
    """A HostSystem ManagedObject mock wrapping real vim.* DataObjects."""
    host = MagicMock()
    host.name = "192.0.2.11"
    host.runtime.connectionState = "connected" if connected else "disconnected"
    host.config.network.pnic = list(pnics)
    host.config.network.vswitch = list(vswitches)
    host.config.network.proxySwitch = list(proxyswitches)
    host.config.network.portgroup = list(portgroups)
    host.config.network.vnic = list(vnics)
    host.config.virtualNicManagerInfo.netConfig = list(netconfig)
    if no_network_system:
        host.configManager.networkSystem = None
    else:
        ns = host.configManager.networkSystem
        if query_raises:
            ns.QueryNetworkHint.side_effect = RuntimeError("not supported")
        else:
            ns.QueryNetworkHint.return_value = list(query_hint or [])
    return host


def _multi_nic_host(**kwargs: Any) -> MagicMock:
    """An invented multi-NIC topology: one host with every finding type."""
    return _make_host(
        pnics=[
            _pnic("vmnic0", "ntg3", "00:00:5e:00:53:61", speed_mb=None, pci="0000:04:00.0"),
            _pnic("vmnic1", "i40en", "00:00:5e:00:53:21", speed_mb=2500, pci="0000:18:00.0"),
            _pnic("vmnic2", "nmlx5_core", "00:00:5e:00:53:41", speed_mb=25000, pci="0000:5e:00.0"),
            _pnic("vmnic3", "nmlx5_core", "00:00:5e:00:53:42", speed_mb=25000, pci="0000:5e:00.1"),
            _pnic("vmnic4", "nmlx5_core", "00:00:5e:00:53:43", speed_mb=25000, pci="0000:af:00.0"),
            # link-up, unassigned
            _pnic("vmnic5", "i40en", "00:00:5e:00:53:22", speed_mb=2500, pci="0000:3b:00.0"),
        ],
        vswitches=[
            _vswitch("vSwitch0", uplinks=["vmnic1"], active=["vmnic1"]),
            _vswitch("vSwitch-spare", uplinks=None),  # zero uplinks
        ],
        proxyswitches=[_proxy("dvs-fabric", ["vmnic2", "vmnic3", "vmnic4"])],
        portgroups=[
            _portgroup("Management Network", "vSwitch0"),
            _portgroup("VM Network", "vSwitch0"),
        ],
        vnics=[_vmk("vmk0", "Management Network"), _vmk("vmk1", None, on_dvs=True)],
        netconfig=[_netconfig("management", ["key-vim.host.VirtualNic-vmk0"])],
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


class TestSmallHelpers:
    def test_strip_pnic_key_with_prefix(self) -> None:
        assert _strip_pnic_key("key-vim.host.PhysicalNic-vmnic2") == "vmnic2"

    def test_strip_pnic_key_without_prefix_is_noop(self) -> None:
        assert _strip_pnic_key("vmnic2") == "vmnic2"

    def test_nic_group_uses_driver_and_oui(self) -> None:
        assert _nic_group("i40en", "00:00:5e:00:53:98") == "i40en/00:00:5e"

    def test_nic_group_handles_missing_mac(self) -> None:
        assert _nic_group("i40en", None) == "i40en/?"
        assert _nic_group(None, None) == "?/?"

    def test_service_map_direct_key(self) -> None:
        host = _make_host(
            vnics=[_vmk("vmk0", "Management Network")],
            netconfig=[_netconfig("management", ["key-vim.host.VirtualNic-vmk0"])],
        )
        assert _service_map(host) == {"vmk0": "management"}

    def test_service_map_nictype_dot_key_fallback(self) -> None:
        host = _make_host(
            vnics=[_vmk("vmk0", "Management Network")],
            netconfig=[_netconfig("vmotion", ["vmotion.key-vim.host.VirtualNic-vmk0"])],
        )
        assert _service_map(host) == {"vmk0": "vmotion"}

    def test_management_vmk_devices(self) -> None:
        host = _multi_nic_host()
        assert _management_vmk_devices(host) == {"vmk0"}

    def test_management_switch_names_excludes_dvs_backed_mgmt_vmk(self) -> None:
        # A mgmt vmk that rides a DVS must NOT register a standard switch.
        host = _make_host(
            vswitches=[_vswitch("vSwitch0", uplinks=["vmnic0"])],
            vnics=[_vmk("vmk0", None, on_dvs=True)],
            netconfig=[_netconfig("management", ["key-vim.host.VirtualNic-vmk0"])],
        )
        assert _management_switch_names(host) == set()

    def test_management_switch_names_includes_std_mgmt_switch(self) -> None:
        assert _management_switch_names(_multi_nic_host()) == {"vSwitch0"}


# ---------------------------------------------------------------------------
# QueryNetworkHint (best-effort)
# ---------------------------------------------------------------------------


class TestQueryNetworkHints:
    def test_none_network_system_returns_empty(self) -> None:
        assert _query_network_hints(None) == {}

    def test_raises_returns_empty(self) -> None:
        ns = MagicMock()
        ns.QueryNetworkHint.side_effect = RuntimeError("unsupported")
        assert _query_network_hints(ns) == {}

    def test_empty_list_returns_empty(self) -> None:
        ns = MagicMock()
        ns.QueryNetworkHint.return_value = []
        assert _query_network_hints(ns) == {}

    def test_cdp_and_lldp_parsed(self) -> None:
        ns = MagicMock()
        ns.QueryNetworkHint.return_value = [
            _hint("vmnic0", cdp=True),
            _hint("vmnic1", lldp=True),
        ]
        out = _query_network_hints(ns)
        assert out["vmnic0"]["cdp_switch"] == "phys-switch-1"
        assert out["vmnic0"]["cdp_port"] == "Gi0/3"
        assert out["vmnic1"]["lldp_chassis"] == "aa:bb:cc"
        assert out["vmnic1"]["lldp_port"] == "ge-0/0/3"


# ---------------------------------------------------------------------------
# audit_host — the multi-NIC topology and findings
# ---------------------------------------------------------------------------


class TestAuditHost:
    def test_pnic_switch_assignment(self) -> None:
        audit = audit_host(_multi_nic_host(), MagicMock())
        by_dev = {p.device: p for p in audit.pnics}
        assert by_dev["vmnic1"].assigned_to == "vSwitch0"
        assert by_dev["vmnic1"].switch_kind == "standard"
        assert by_dev["vmnic5"].assigned_to is None  # orphan
        assert by_dev["vmnic2"].assigned_to == "dvs-fabric"
        assert by_dev["vmnic2"].switch_kind == "dvs"

    def test_dvs_uplinks_reported(self) -> None:
        audit = audit_host(_multi_nic_host(), MagicMock())
        assert audit.dvs_uplinks == {"dvs-fabric": ("vmnic2", "vmnic3", "vmnic4")}

    def test_switch_audit_fields(self) -> None:
        audit = audit_host(_multi_nic_host(), MagicMock())
        by_name = {s.name: s for s in audit.standard_switches}
        assert by_name["vSwitch0"].uplinks == ("vmnic1",)
        assert by_name["vSwitch0"].carries_mgmt_vmk is True
        assert by_name["vSwitch0"].teaming_policy == "loadbalance_srcid"
        assert set(by_name["vSwitch0"].portgroups) == {"Management Network", "VM Network"}
        assert by_name["vSwitch-spare"].uplinks == ()
        assert by_name["vSwitch-spare"].carries_mgmt_vmk is False

    def test_findings_orphan_zero_and_single_uplink(self) -> None:
        findings = audit_host(_multi_nic_host(), MagicMock()).findings
        joined = "\n".join(findings)
        assert "ORPHAN-UPLINK: vmnic5" in joined
        assert "ZERO-UPLINK-SWITCH: vSwitch-spare" in joined
        assert "SINGLE-UPLINK-MGMT: vSwitch0" in joined

    def test_speed_note_for_10gbe_class_below_10gb(self) -> None:
        findings = audit_host(_multi_nic_host(), MagicMock()).findings
        # vmnic1/vmnic5 are i40en (10GbE-class) linked at 2500Mb.
        assert any("SPEED-NOTE: vmnic1" in f for f in findings)

    def test_down_unassigned_nic_is_not_orphan(self) -> None:
        host = _make_host(
            pnics=[_pnic("vmnic9", "igbn", "00:11:22:33:44:55", speed_mb=None)],
            vswitches=[],
        )
        audit = audit_host(host, MagicMock())
        assert audit.pnics[0].link_up is False
        assert all("ORPHAN-UPLINK" not in f for f in audit.findings)

    def test_single_uplink_non_mgmt_switch_is_not_flagged(self) -> None:
        # A single-uplink switch that carries no mgmt vmk is fine (not a SPOF finding).
        host = _make_host(
            pnics=[_pnic("vmnic0", "igbn", "00:11:22:33:44:55")],
            vswitches=[_vswitch("vSwitchData", uplinks=["vmnic0"], active=["vmnic0"])],
        )
        findings = audit_host(host, MagicMock()).findings
        assert all("SINGLE-UPLINK-MGMT" not in f for f in findings)

    def test_cdp_hint_threaded_into_pnic(self) -> None:
        host = _multi_nic_host(query_hint=[_hint("vmnic1", cdp=True)])
        audit = audit_host(host, MagicMock())
        by_dev = {p.device: p for p in audit.pnics}
        assert by_dev["vmnic1"].cdp_switch == "phys-switch-1"
        assert by_dev["vmnic0"].cdp_switch is None  # silent for vmnic0

    def test_audit_survives_silent_switch(self) -> None:
        audit = audit_host(_multi_nic_host(query_raises=True), MagicMock())
        assert all(p.cdp_switch is None for p in audit.pnics)
        assert audit.connection_state == "connected"

    def test_simple_bridge_scalar_nicdevice_is_not_char_split(self) -> None:
        # A SimpleBridge.nicDevice is a SCALAR str, not a list. The mapping must
        # treat it as one uplink ("vmnic7"), not characters ("v","m","n",...).
        sw = vim.host.VirtualSwitch(
            name="vSwitchSimple",
            numPorts=128,
            mtu=1500,
            spec=vim.host.VirtualSwitch.Specification(
                bridge=vim.host.VirtualSwitch.SimpleBridge(nicDevice="vmnic7")
            ),
        )
        host = _make_host(pnics=[_pnic("vmnic7", "igbn", "00:aa:bb:cc:dd:ee")], vswitches=[sw])
        audit = audit_host(host, MagicMock())
        assert audit.standard_switches[0].uplinks == ("vmnic7",)
        assert audit.pnics[0].assigned_to == "vSwitchSimple"
        assert all("ORPHAN-UPLINK" not in f for f in audit.findings)

    def test_clean_redundant_host_has_no_findings(self) -> None:
        # Two link-up NICs both teamed on one mgmt switch -> nothing to flag.
        sw = _vswitch(
            "vSwitch0", uplinks=["vmnic0", "vmnic1"], active=["vmnic0"], standby=["vmnic1"]
        )
        host = _make_host(
            pnics=[
                _pnic("vmnic0", "igbn", "00:11:22:33:44:50"),
                _pnic("vmnic1", "igbn", "00:11:22:33:44:51"),
            ],
            vswitches=[sw],
            portgroups=[_portgroup("Management Network", "vSwitch0")],
            vnics=[_vmk("vmk0", "Management Network")],
            netconfig=[_netconfig("management", ["key-vim.host.VirtualNic-vmk0"])],
        )
        assert audit_host(host, MagicMock()).findings == ()

    def test_mgmt_vmk_on_zero_uplink_switch_is_severe(self) -> None:
        sw = _vswitch("vSwitch0", uplinks=None)  # zero uplinks, carries mgmt vmk
        host = _make_host(
            vswitches=[sw],
            portgroups=[_portgroup("Management Network", "vSwitch0")],
            vnics=[_vmk("vmk0", "Management Network")],
            netconfig=[_netconfig("management", ["key-vim.host.VirtualNic-vmk0"])],
        )
        findings = audit_host(host, MagicMock()).findings
        zero = next(f for f in findings if f.startswith("ZERO-UPLINK-SWITCH"))
        assert "severe SPOF" in zero

    def test_disconnected_host_preserves_state(self) -> None:
        audit = audit_host(_make_host(connected=False), MagicMock())
        assert audit.connection_state == "disconnected"


# ---------------------------------------------------------------------------
# Human renderer
# ---------------------------------------------------------------------------


class TestRenderHuman:
    def test_render_topology(self) -> None:
        text = _render_human(audit_host(_multi_nic_host(), MagicMock()))
        assert "Physical-uplink audit for host '192.0.2.11'" in text
        assert "vmnic5" in text
        assert "(unassigned)" in text
        assert "dvs-fabric" in text
        assert "ORPHAN-UPLINK" in text

    def test_render_no_findings_no_dvs(self) -> None:
        empty = HostUplinkAudit(
            host="h", connection_state="connected", pnics=(), standard_switches=()
        )
        text = _render_human(empty)
        assert "(none)" in text
        assert "DVS proxy uplinks" not in text


# ---------------------------------------------------------------------------
# CLI _main
# ---------------------------------------------------------------------------


def _patch_session(monkeypatch: Any, host: MagicMock | None) -> Any:
    content = MagicMock()
    si = MagicMock()
    si.RetrieveContent.return_value = content
    session_cm = MagicMock()
    session_cm.__enter__.return_value = si
    session_cm.__exit__.return_value = False
    monkeypatch.setattr(mod, "vcenter_session", lambda **_kw: session_cm)
    monkeypatch.setattr(mod, "find_by_name", lambda _c, _t, _n: host)
    return content


class TestMain:
    def test_host_found_human(self, monkeypatch: Any, capsys: Any) -> None:
        _patch_session(monkeypatch, _multi_nic_host())
        rc = _main(["--host", "192.0.2.11", "--role", "admin"])
        out = capsys.readouterr().out
        assert rc == 0
        assert "ORPHAN-UPLINK: vmnic5" in out

    def test_host_found_json(self, monkeypatch: Any, capsys: Any) -> None:
        _patch_session(monkeypatch, _multi_nic_host())
        rc = _main(["--host", "192.0.2.11", "--json"])
        out = capsys.readouterr().out
        assert rc == 0
        payload = json.loads(out)
        assert payload["host"] == "192.0.2.11"
        assert any(f.startswith("ORPHAN-UPLINK") for f in payload["findings"])
        assert payload["dvs_uplinks"]["dvs-fabric"] == ["vmnic2", "vmnic3", "vmnic4"]

    def test_host_not_found_returns_1(self, monkeypatch: Any, capsys: Any) -> None:
        _patch_session(monkeypatch, None)
        rc = _main(["--host", "192.0.2.99"])
        captured = capsys.readouterr()
        assert rc == 1
        assert "not found" in captured.err  # diagnostics go to stderr
        assert captured.out == ""  # stdout stays clean

    def test_host_not_found_json_keeps_stdout_clean(self, monkeypatch: Any, capsys: Any) -> None:
        _patch_session(monkeypatch, None)
        rc = _main(["--host", "192.0.2.99", "--json"])
        captured = capsys.readouterr()
        assert rc == 1
        assert captured.out == ""  # a --json consumer must not get a stray text line on stdout
        assert "not found" in captured.err


# ---------------------------------------------------------------------------
# Portgroup teaming overrides beat the vSwitch policy and are reported
# ---------------------------------------------------------------------------


def _overridden_portgroup(name: str, active: list[str]) -> vim.host.PortGroup:
    pg = _portgroup(name, "vSwitch0", vlan=10)
    pg.spec.policy = vim.host.NetworkPolicy(
        nicTeaming=vim.host.NetworkPolicy.NicTeamingPolicy(
            nicOrder=vim.host.NetworkPolicy.NicOrderPolicy(activeNic=active, standbyNic=[])
        )
    )
    return pg


def _two_uplink_host(*portgroups: vim.host.PortGroup) -> MagicMock:
    return _make_host(
        vswitches=[
            _vswitch(
                "vSwitch0", uplinks=["vmnic0", "vmnic1"], active=["vmnic0"], standby=["vmnic1"]
            )
        ],
        portgroups=portgroups,
        vnics=[_vmk("vmk0", "Management Network")],
        netconfig=[_netconfig("management", ["key-vim.host.VirtualNic-vmk0"])],
    )


def test_override_on_management_portgroup_is_reported() -> None:
    host = _two_uplink_host(
        _overridden_portgroup("Management Network", ["vmnic0"]),
        _portgroup("VM Network", "vSwitch0"),
    )
    audit = audit_host(host, MagicMock())
    (override,) = audit.standard_switches[0].portgroup_overrides
    assert (override.name, override.vlan_id) == ("Management Network", 10)
    assert override.active_nics == ("vmnic0",)
    assert override.excluded_uplinks == ("vmnic1",)
    (finding,) = [f for f in audit.findings if f.startswith("PORTGROUP-OVERRIDE")]
    assert "Management Network" in finding and "vmnic1" in finding
    assert "management-plane SPOF" in finding
    assert "Management Network" in _render_human(audit)


def test_override_using_every_uplink_is_reported_without_exclusion() -> None:
    host = _two_uplink_host(_overridden_portgroup("VM Network", ["vmnic1", "vmnic0"]))
    audit = audit_host(host, MagicMock())
    (override,) = audit.standard_switches[0].portgroup_overrides
    assert override.excluded_uplinks == ()
    (finding,) = [f for f in audit.findings if f.startswith("PORTGROUP-OVERRIDE")]
    assert "excludes" not in finding and "SPOF" not in finding


def test_inherited_teaming_is_not_an_override() -> None:
    audit = audit_host(_two_uplink_host(_portgroup("VM Network", "vSwitch0")), MagicMock())
    assert audit.standard_switches[0].portgroup_overrides == ()
    assert not any(f.startswith("PORTGROUP-OVERRIDE") for f in audit.findings)
