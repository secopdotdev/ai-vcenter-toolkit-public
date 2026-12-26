# pyright: reportAttributeAccessIssue=false
# ^ pyVmomi ships only partial stubs; attribute access on its DataObjects and
#   ManagedObject properties triggers reportAttributeAccessIssue despite being
#   correct at runtime. Suppress for this read-only audit module only.
"""READ-ONLY physical-NIC (vmnic) / virtual-switch / NIC-teaming audit.

Enumerates a host's physical uplinks, maps each to the standard vSwitch or DVS
proxy switch it is bound to (if any), reads standard-vSwitch teaming policy and
failover order, and best-effort reads CDP/LLDP upstream-switch hints. Derives
human-readable findings: orphaned (link-up but unassigned) uplinks, zero-uplink
standard switches, single-uplink management switches (SPOF), and a speed note.

**No mutation, no Tasks, no --submit gate.** Pure property reads. This module is
the physical-NIC/vmnic and standard-vSwitch-uplink layer. Reconfiguring
uplinks/teaming is separate and operator-gated (see
``vcenter.uplink_remediation``).

Honesty boundary: vCenter config alone cannot prove what a physical cable is for.
An "ORPHAN-UPLINK" is *unassigned*, not necessarily *free* ("unassigned != unused").
CDP/LLDP is the only automated discriminator and is often silent on simple switches.

Usage::

    python -m vcenter.uplinks --host 192.0.2.11 [--json]

Exit codes: 0 = success, 1 = host not found / unhandled error.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, field
from typing import Any

from pyVmomi import vim

from vcenter.cli import add_role_flags, configure_logging, emit, resolve_role
from vcenter.client import vcenter_session
from vcenter.inventory import find_by_name

logger = logging.getLogger(__name__)

# Host proxy-switch pnic entries are switch-port keys, e.g.
# "key-vim.host.PhysicalNic-vmnic2"; strip the prefix to recover "vmnic2".
_PNIC_KEY_PREFIX = "key-vim.host.PhysicalNic-"

# Driver names for 10GbE-class Intel/Mellanox/Broadcom NICs. Used only for the
# informational SPEED-NOTE finding (a 10GbE-class card linked < 10 Gb is usually
# just a 1GbE switch port/cable — noted, never treated as a fault to "fix").
_TEN_GBE_DRIVERS = frozenset(
    {"ixgben", "ixgbe", "i40en", "i40e", "nmlx5_core", "nmlx4_core", "bnxtnet", "qedentv"}
)
_TEN_GBE_MB = 10000


# ---------------------------------------------------------------------------
# Read-only helpers
# ---------------------------------------------------------------------------


def _attr(obj: Any, *path: str, default: Any = None) -> Any:
    """Walk ``obj.path[0].path[1]...`` returning *default* on any None/missing link."""
    cur = obj
    for name in path:
        if cur is None:
            return default
        cur = getattr(cur, name, None)
    return default if cur is None else cur


def _strip_pnic_key(key: str) -> str:
    """Recover the ``vmnicN`` device name from a proxy-switch port key."""
    return key.removeprefix(_PNIC_KEY_PREFIX)


def _bridge_nics(bridge: Any) -> tuple[str, ...]:
    """Return a vSwitch bridge's uplink pnic names, scalar-safe.

    ``HostVirtualSwitchBondBridge.nicDevice`` is a ``string[]``, but the
    single-uplink ``HostVirtualSwitchSimpleBridge.nicDevice`` is a SCALAR string
    — iterating it directly would walk individual characters. A ``None`` /
    auto bridge (zero uplinks) yields ``()``.
    """
    nics = _attr(bridge, "nicDevice", default=None)
    if nics is None:
        return ()
    if isinstance(nics, str):
        return (nics,)
    return tuple(nics)


def _explicit_nic_order(portgroup: Any) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
    """A portgroup's own (active, standby) teaming order; None when it inherits.

    An explicit ``nicOrder`` beats the vSwitch policy, empty lists included.
    """
    order = _attr(portgroup, "spec", "policy", "nicTeaming", "nicOrder")
    if order is None:
        return None
    return (
        tuple(_attr(order, "activeNic", default=[]) or []),
        tuple(_attr(order, "standbyNic", default=[]) or []),
    )


def _service_map(host: Any) -> dict[str, str]:
    """Return {vmk device: comma-joined enabled service nicTypes} for tagged vmks.

    ``selectedVnic`` entries are ``<nicType>.<vnicKey>``; map the key back to a
    device via ``HostVirtualNic.key``.
    """
    vnics = list(_attr(host, "config", "network", "vnic", default=[]) or [])
    key_to_device = {_attr(v, "key"): _attr(v, "device") for v in vnics}
    services: dict[str, list[str]] = {}
    netcfg = list(_attr(host, "config", "virtualNicManagerInfo", "netConfig", default=[]) or [])
    for nc in netcfg:
        nic_type = _attr(nc, "nicType", default="?")
        for entry in _attr(nc, "selectedVnic", default=[]) or []:
            device = key_to_device.get(entry)
            if device is None:
                _, _, vnic_key = str(entry).partition(".")
                device = key_to_device.get(vnic_key)
            if device is not None:
                services.setdefault(device, []).append(nic_type)
    return {dev: ",".join(sorted(svcs)) for dev, svcs in services.items()}


def _management_vmk_devices(host: Any) -> set[str]:
    """Return vmk devices carrying the 'management' service."""
    return {dev for dev, svcs in _service_map(host).items() if "management" in svcs.split(",")}


def _pnic_switch_map(host: Any) -> dict[str, tuple[str, str]]:
    """Return {pnic device: (switch_name, kind)} where kind is 'standard' | 'dvs'.

    A pnic absent from the map is unassigned (an orphan candidate).
    """
    net = _attr(host, "config", "network")
    mapping: dict[str, tuple[str, str]] = {}
    for sw in _attr(net, "vswitch", default=[]) or []:
        for nic in _bridge_nics(_attr(sw, "spec", "bridge")):
            mapping[nic] = (_attr(sw, "name", default="?"), "standard")
    for px in _attr(net, "proxySwitch", default=[]) or []:
        for key in _attr(px, "pnic", default=[]) or []:
            mapping[_strip_pnic_key(key)] = (_attr(px, "dvsName", default="?"), "dvs")
    return mapping


def _management_switch_names(host: Any) -> set[str]:
    """Return standard-vSwitch names that carry a management vmk.

    Only standard switches are considered (the host cannot reconfigure DVS
    uplinks, so a mgmt vmk on a DVS is out of scope for the SPOF finding).
    """
    net = _attr(host, "config", "network")
    mgmt_devices = _management_vmk_devices(host)
    pg_to_switch = {
        _attr(pg, "spec", "name"): _attr(pg, "spec", "vswitchName")
        for pg in _attr(net, "portgroup", default=[]) or []
    }
    switches: set[str] = set()
    for vnic in _attr(net, "vnic", default=[]) or []:
        if _attr(vnic, "device") not in mgmt_devices:
            continue
        if _attr(vnic, "spec", "distributedVirtualPort") is not None:
            continue  # DVS-backed mgmt vmk — not a standard switch
        switch = pg_to_switch.get(_attr(vnic, "portgroup"))
        if switch:
            switches.add(switch)
    return switches


def _management_portgroup_names(host: Any) -> set[str]:
    """Return standard portgroup names that carry a management vmk."""
    mgmt_devices = _management_vmk_devices(host)
    return {
        _attr(vnic, "portgroup")
        for vnic in _attr(host, "config", "network", "vnic", default=[]) or []
        if _attr(vnic, "device") in mgmt_devices
        and _attr(vnic, "spec", "distributedVirtualPort") is None
    }


def _query_network_hints(network_system: Any) -> dict[str, dict[str, str | None]]:
    """Best-effort CDP/LLDP hints per pnic. Empty on a silent switch / failure.

    Read-only ``QueryNetworkHint``. Never raises into the audit — a dumb or
    silent upstream switch (no CDP/LLDP) must not break a read-only audit.
    """
    if network_system is None:
        return {}
    try:
        hints = network_system.QueryNetworkHint()
    except Exception as exc:  # noqa: BLE001 - absence of hints is not an audit failure
        logger.debug("QueryNetworkHint unavailable: %s", exc)
        return {}
    out: dict[str, dict[str, str | None]] = {}
    for hint in hints or []:
        cdp = _attr(hint, "connectedSwitchPort")
        lldp = _attr(hint, "lldpInfo")
        out[_attr(hint, "device", default="?")] = {
            "cdp_switch": _attr(cdp, "devId"),
            "cdp_port": _attr(cdp, "portId"),
            "lldp_chassis": _attr(lldp, "chassisId"),
            "lldp_port": _attr(lldp, "portId"),
        }
    return out


def _nic_group(driver: str | None, mac: str | None) -> str:
    """Group same-card NICs by driver + MAC OUI (first 3 octets)."""
    oui = ":".join(str(mac).split(":")[:3]) if mac else "?"
    return f"{driver or '?'}/{oui}"


# ---------------------------------------------------------------------------
# Audit dataclasses (frozen)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PnicAudit:
    """Read-only audit of a single physical NIC (vmnic)."""

    device: str
    driver: str | None
    mac: str | None
    pci: str | None
    link_up: bool
    speed_mb: int | None
    duplex: bool | None  # True == full duplex
    assigned_to: str | None  # switch/DVS name, or None == orphan (unassigned)
    switch_kind: str | None  # "standard" | "dvs" | None
    cdp_switch: str | None  # CDP/LLDP upstream hints (None if switch is silent)
    cdp_port: str | None
    lldp_chassis: str | None
    lldp_port: str | None
    nic_group: str  # driver+OUI heuristic to group NICs on the same card


@dataclass(frozen=True)
class PortgroupOverride:
    """A portgroup with its own teaming order, which beats the vSwitch policy."""

    name: str
    vlan_id: int | None
    active_nics: tuple[str, ...]
    standby_nics: tuple[str, ...]
    excluded_uplinks: tuple[str, ...]  # switch uplinks this portgroup will never use
    carries_mgmt_vmk: bool


@dataclass(frozen=True)
class SwitchAudit:
    """Read-only audit of a single standard vSwitch."""

    name: str
    kind: str  # "standard" (DVS uplinks are reported via HostUplinkAudit.dvs_uplinks)
    mtu: int | None
    num_ports: int | None
    uplinks: tuple[str, ...]  # spec.bridge.nicDevice
    teaming_policy: str | None
    active_nics: tuple[str, ...]
    standby_nics: tuple[str, ...]
    carries_mgmt_vmk: bool
    portgroups: tuple[str, ...]
    portgroup_overrides: tuple[PortgroupOverride, ...] = ()


@dataclass(frozen=True)
class HostUplinkAudit:
    """Aggregated read-only physical-uplink audit for one host."""

    host: str
    connection_state: str
    pnics: tuple[PnicAudit, ...]
    standard_switches: tuple[SwitchAudit, ...]
    dvs_uplinks: dict[str, tuple[str, ...]] = field(default_factory=dict)
    findings: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Audit
# ---------------------------------------------------------------------------


def _derive_findings(pnics: list[PnicAudit], switches: list[SwitchAudit]) -> list[str]:
    """Derive stable, prefixed human-readable findings from the audited objects."""
    findings: list[str] = []
    for p in pnics:
        if p.link_up and p.assigned_to is None:
            findings.append(
                f"ORPHAN-UPLINK: {p.device} is link-up ({p.speed_mb}Mb) but bound to no "
                f"switch (unassigned != unused -- confirm its cabling before assigning it)"
            )
        if (
            p.link_up
            and p.driver in _TEN_GBE_DRIVERS
            and p.speed_mb is not None
            and p.speed_mb < _TEN_GBE_MB
        ):
            findings.append(
                f"SPEED-NOTE: {p.device} ({p.driver}, 10GbE-class) negotiated only "
                f"{p.speed_mb}Mb -- almost certainly a 1GbE switch port/cable (informational)"
            )
    for sw in switches:
        if len(sw.uplinks) == 0:
            mgmt = (
                " -- this switch carries a management vmk, so the mgmt plane has NO uplink "
                "(severe SPOF)"
                if sw.carries_mgmt_vmk
                else ""
            )
            findings.append(
                f"ZERO-UPLINK-SWITCH: {sw.name} has no uplinks -- VMs on it have no physical "
                f"egress (intentional only if isolated-by-design){mgmt}"
            )
        elif len(sw.uplinks) == 1 and sw.carries_mgmt_vmk:
            findings.append(
                f"SINGLE-UPLINK-MGMT: {sw.name} carries a management vmk on a single configured "
                f"uplink ({sw.uplinks[0]}) -- management-plane SPOF; redundancy needs a spare NIC "
                f"(counts configured uplinks; cross-check per-pnic link state above)"
            )
        for o in sw.portgroup_overrides:
            excluded = (
                f" -- excludes uplink(s) {', '.join(o.excluded_uplinks)}, which give it no failover"
                if o.excluded_uplinks
                else ""
            )
            spof = (
                " -- it carries a management vmk on fewer than two NICs (management-plane SPOF)"
                if o.carries_mgmt_vmk and len({*o.active_nics, *o.standby_nics}) < 2
                else ""
            )
            findings.append(
                f"PORTGROUP-OVERRIDE: {o.name} on {sw.name} overrides the switch teaming "
                f"(active={list(o.active_nics)} standby={list(o.standby_nics)}){excluded}{spof}"
            )
    return findings


def audit_host(host: Any, content: Any) -> HostUplinkAudit:  # noqa: ARG001 - content kept for API symmetry
    """Return a read-only physical-uplink audit of *host*.

    *content* is accepted for signature symmetry with the other audit modules
    (and future name-resolution needs); the physical-NIC reads are all on *host*.
    """
    net = _attr(host, "config", "network")
    network_system = _attr(host, "configManager", "networkSystem")
    hints = _query_network_hints(network_system)
    switch_map = _pnic_switch_map(host)
    mgmt_switches = _management_switch_names(host)

    pnics: list[PnicAudit] = []
    for p in _attr(net, "pnic", default=[]) or []:
        device = _attr(p, "device", default="?")
        link = _attr(p, "linkSpeed")
        assigned = switch_map.get(device)
        hint = hints.get(device, {})
        pnics.append(
            PnicAudit(
                device=device,
                driver=_attr(p, "driver"),
                mac=_attr(p, "mac"),
                pci=_attr(p, "pci"),
                link_up=link is not None,
                speed_mb=_attr(link, "speedMb"),
                duplex=_attr(link, "duplex"),
                assigned_to=assigned[0] if assigned else None,
                switch_kind=assigned[1] if assigned else None,
                cdp_switch=hint.get("cdp_switch"),
                cdp_port=hint.get("cdp_port"),
                lldp_chassis=hint.get("lldp_chassis"),
                lldp_port=hint.get("lldp_port"),
                nic_group=_nic_group(_attr(p, "driver"), _attr(p, "mac")),
            )
        )

    pg_by_switch: dict[str, list[Any]] = {}
    for pg in _attr(net, "portgroup", default=[]) or []:
        sw_name = _attr(pg, "spec", "vswitchName")
        if sw_name is not None:
            pg_by_switch.setdefault(sw_name, []).append(pg)
    mgmt_portgroups = _management_portgroup_names(host)

    switches: list[SwitchAudit] = []
    for sw in _attr(net, "vswitch", default=[]) or []:
        name = _attr(sw, "name", default="?")
        bridge = _attr(sw, "spec", "bridge")
        nic_teaming = _attr(sw, "spec", "policy", "nicTeaming")
        order = _attr(nic_teaming, "nicOrder")
        overrides: list[PortgroupOverride] = []
        for pg in pg_by_switch.get(name, []):
            explicit = _explicit_nic_order(pg)
            if explicit is None:
                continue
            active, standby = explicit
            pg_name = _attr(pg, "spec", "name", default="?")
            overrides.append(
                PortgroupOverride(
                    name=pg_name,
                    vlan_id=_attr(pg, "spec", "vlanId"),
                    active_nics=active,
                    standby_nics=standby,
                    excluded_uplinks=tuple(
                        n for n in _bridge_nics(bridge) if n not in (*active, *standby)
                    ),
                    carries_mgmt_vmk=pg_name in mgmt_portgroups,
                )
            )
        switches.append(
            SwitchAudit(
                name=name,
                kind="standard",
                mtu=_attr(sw, "mtu"),
                num_ports=_attr(sw, "numPorts"),
                uplinks=_bridge_nics(bridge),
                teaming_policy=_attr(nic_teaming, "policy"),
                active_nics=tuple(_attr(order, "activeNic", default=[]) or []),
                standby_nics=tuple(_attr(order, "standbyNic", default=[]) or []),
                carries_mgmt_vmk=name in mgmt_switches,
                portgroups=tuple(
                    _attr(pg, "spec", "name", default="?") for pg in pg_by_switch.get(name, [])
                ),
                portgroup_overrides=tuple(overrides),
            )
        )

    dvs_uplinks: dict[str, tuple[str, ...]] = {}
    for px in _attr(net, "proxySwitch", default=[]) or []:
        dvs_uplinks[_attr(px, "dvsName", default="?")] = tuple(
            _strip_pnic_key(k) for k in (_attr(px, "pnic", default=[]) or [])
        )

    return HostUplinkAudit(
        host=_attr(host, "name", default="?"),
        connection_state=str(_attr(host, "runtime", "connectionState", default="?")),
        pnics=tuple(pnics),
        standard_switches=tuple(switches),
        dvs_uplinks=dvs_uplinks,
        findings=tuple(_derive_findings(pnics, switches)),
    )


# ---------------------------------------------------------------------------
# Human-readable renderer
# ---------------------------------------------------------------------------

_NA = "-"


def _fmt(value: Any) -> str:
    return _NA if value is None else str(value)


def _render_human(audit: HostUplinkAudit) -> str:
    lines: list[str] = [
        f"Physical-uplink audit for host '{audit.host}' ({audit.connection_state}):",
        "",
    ]

    lines.append("Physical NICs (vmnic):")
    lines.append(
        f"  {'DEVICE':<8} {'LINK':<16} {'DRIVER':<10} {'ASSIGNED TO':<22} {'CDP/LLDP':<20}"
    )
    lines.append("  " + "-" * 78)
    for p in audit.pnics:
        link = f"UP {p.speed_mb}Mb" if p.link_up else "DOWN"
        assigned = f"{p.assigned_to} ({p.switch_kind})" if p.assigned_to else "(unassigned)"
        hint = p.cdp_switch or p.lldp_chassis or "(silent)"
        lines.append(f"  {p.device:<8} {link:<16} {_fmt(p.driver):<10} {assigned:<22} {hint:<20}")
    lines.append("")

    lines.append("Standard vSwitches:")
    for sw in audit.standard_switches:
        mgmt = " [mgmt]" if sw.carries_mgmt_vmk else ""
        lines.append(
            f"  {sw.name}{mgmt}  mtu={_fmt(sw.mtu)} uplinks={list(sw.uplinks)} "
            f"teaming={_fmt(sw.teaming_policy)} active={list(sw.active_nics)} "
            f"standby={list(sw.standby_nics)}"
        )
    lines.append("")

    if audit.dvs_uplinks:
        lines.append("DVS proxy uplinks:")
        for dvs, nics in audit.dvs_uplinks.items():
            lines.append(f"  {dvs}: {list(nics)}")
        lines.append("")

    lines.append("Findings:")
    if audit.findings:
        for f_ in audit.findings:
            lines.append(f"  - {f_}")
    else:
        lines.append("  (none)")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main(argv: list[str] | None = None) -> int:
    configure_logging()

    from vcenter.config import load_env_config

    # Non-secret settings only; the password comes from the process (secret manager).
    load_env_config()

    parser = argparse.ArgumentParser(
        description="Read-only physical-NIC / vSwitch / NIC-teaming audit. No mutations.",
    )
    parser.add_argument("--host", required=True, help="Host name as in inventory (e.g. 192.0.2.11)")
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit a machine-readable JSON object instead of a human-readable report.",
    )
    add_role_flags(parser, default_role="ro", include_preflight=False)
    args = parser.parse_args(argv)

    role = resolve_role(args, "ro")

    with vcenter_session(role=role) as si:
        content = si.RetrieveContent()
        host = find_by_name(content, vim.HostSystem, args.host)
        if host is None:
            # stderr so a --json consumer's stdout stays empty/parseable.
            print(f"Host '{args.host}' not found in inventory.", file=sys.stderr)
            return 1
        audit = audit_host(host, content)

    emit(audit, as_json=args.as_json, human=_render_human(audit))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
