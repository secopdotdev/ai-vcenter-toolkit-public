# pyright: reportAttributeAccessIssue=false
# ^ pyVmomi ships only partial stubs; attribute access on its DataObjects and
#   ManagedObject properties triggers reportAttributeAccessIssue despite being
#   correct at runtime. Suppress for this read-only discovery module only.
"""READ-ONLY network / IP / segmentation discovery.

Enumerates networks and distributed portgroups, collects every IPv4 address
vCenter knows is assigned (VM guests + host vmkernel adapters), and — given an
operator-supplied CIDR — computes candidate **free** IP addresses, labelling
each by how confidently it can be statically assigned.

**No mutation, no Tasks, no --submit gate.** The optional active sweep (``--sweep``)
sends ICMP echo requests but performs no vCenter writes. The optional NetBox check
(``--netbox``) only GETs: every address NetBox holds in the CIDR is taken as assigned.

Hard external-data constraint (also surfaced in --help and the human header):
vCenter does NOT know the gateway/DHCP **dynamic-pool boundary** — that lives on
the gateway (e.g. 192.0.2.1), outside vCenter. An IP that is "free right now" is
NOT necessarily safe to statically assign: an unused address inside the DHCP pool
will collide on the next lease. So this tool REQUIRES the DHCP scope as operator
input (``--dhcp-pool START-END``) to label candidates SAFE vs IN-DHCP-RANGE.
Without it, candidates are reported as UNVERIFIED and the tool refuses to assert
they are safe to statically assign.

Usage::

    python -m vcenter.netscan [--cidr 192.0.2.0/24] [--dhcp-pool 192.0.2.100-192.0.2.200]
                              [--sweep] [--gateway 192.0.2.1] [--netbox] [--json]

Exit codes: 0 = success, 1 = unhandled error, 2 = usage error, or ``--netbox`` was given and
NetBox could not be checked (the report is still printed, with nothing labelled SAFE).
"""

from __future__ import annotations

import argparse
import dataclasses
import ipaddress
import logging
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, TypeGuard

from pyVmomi import vim

from vcenter import netbox
from vcenter.cli import add_role_flags, configure_logging, emit, resolve_role
from vcenter.client import vcenter_session
from vcenter.inventory import all_of, host_network_detail

logger = logging.getLogger(__name__)

# Candidate-safety labels.
SAFE = "SAFE"
IN_DHCP_RANGE = "IN-DHCP-RANGE"
UNVERIFIED = "UNVERIFIED"

# Surfaced in --help and the human header (see module docstring).
DHCP_CONSTRAINT_NOTE = (
    "vCenter cannot reveal the DHCP dynamic-pool boundary (it lives on the "
    "gateway, not in vCenter). Without --dhcp-pool, free candidates are labelled "
    "UNVERIFIED and are NOT asserted safe to statically assign."
)

# Printed in the JSON, the tables and --help: SAFE says nothing about the lease records.
LEASES_NOT_CHECKED = "NetBox and Kea leases are not checked"
LEASE_NOTE = (
    f"{LEASES_NOT_CHECKED}: a SAFE address may be leased to a host vCenter does not know. "
    "Check both before assigning it."
)
# The same two after a successful --netbox.
KEA_NOT_CHECKED = "Kea's own leases are not checked"
KEA_NOTE = (
    f"{KEA_NOT_CHECKED}: a SAFE address may be leased to a host that neither vCenter nor "
    "NetBox knows. Check Kea before assigning it."
)


# ---------------------------------------------------------------------------
# Result dataclasses (frozen)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NetworkReport:
    """Read-only snapshot of a single network or distributed portgroup."""

    name: str
    net_type: str  # "standard" | "dvs"
    vlan_id: int | None
    vm_count: int
    vm_names: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AssignedIp:
    """A single IPv4 address in use (per vCenter, or NetBox), and who holds it."""

    ip: str
    holder: str  # entity name (VM or host), or the NetBox record's name and status
    source: str  # "vm-guest" | "vm-nic" | "host-vmk" | "netbox"


@dataclass(frozen=True)
class FreeCandidate:
    """A candidate free IP and its static-assignment safety label."""

    ip: str
    label: str  # SAFE | IN-DHCP-RANGE | UNVERIFIED


@dataclass(frozen=True)
class NetscanReport:
    """Aggregated read-only network-discovery result."""

    networks: list[NetworkReport]
    assigned: list[AssignedIp]
    candidates: list[FreeCandidate]
    cidr: str | None
    dhcp_pool: str | None
    swept: bool
    unaccounted_vms: list[str] = field(default_factory=list)  # VMs with an unknown address
    not_checked: list[str] = field(default_factory=lambda: [LEASES_NOT_CHECKED])
    netbox_error: str | None = None  # why --netbox could not check; in the JSON only with it


# ---------------------------------------------------------------------------
# Network enumeration (pure collectors, read-only)
# ---------------------------------------------------------------------------


def _network_vm_names(net: object) -> list[str]:
    """Return the names of VMs attached to *net*, tolerant of partial inventory."""
    names: list[str] = []
    try:
        for vm in net.vm or []:
            names.append(getattr(vm, "name", "?"))
    except Exception:  # noqa: BLE001, S110 - partial inventory must never raise
        pass
    return sorted(names)


def _dvpg_vlan_id(pg: object) -> int | None:
    """Return a DVS portgroup's single VLAN id, or None.

    DVS portgroups expose ``config.defaultPortConfig.vlan.vlanId``. That value
    is a plain int for a ``VmwareDistributedVirtualSwitchVlanIdSpec`` but a list
    of ranges for a trunk spec; only a plain int is a meaningful single VLAN id.
    Guarded so a stale/partial inventory never raises.
    """
    try:
        vlan_spec = pg.config.defaultPortConfig.vlan
        raw = getattr(vlan_spec, "vlanId", None)
        if isinstance(raw, int):
            return raw
    except Exception:  # noqa: BLE001, S110 - partial inventory must never raise
        return None
    return None


def collect_networks(content: object) -> list[NetworkReport]:
    """Enumerate standard networks and DVS portgroups from one Network view.

    ``vim.dvs.DistributedVirtualPortgroup`` is a subclass of ``vim.Network``, so
    a single ``vim.Network`` container view returns BOTH kinds. We classify each
    object by ``isinstance`` rather than diffing two separate views — the latter
    would deserialize independent wrapper objects per view (distinct Python
    ``id()`` even for the same server-side MoRef), which cannot be deduped by
    object identity. Standard networks have no VLAN visible via the API, so
    ``vlan_id`` is None for them. Every attribute access is guarded.
    """
    reports: list[NetworkReport] = []

    for net in all_of(content, vim.Network):
        names = _network_vm_names(net)
        if isinstance(net, vim.dvs.DistributedVirtualPortgroup):
            reports.append(
                NetworkReport(
                    name=getattr(net, "name", "?"),
                    net_type="dvs",
                    vlan_id=_dvpg_vlan_id(net),
                    vm_count=len(names),
                    vm_names=names,
                )
            )
        else:
            reports.append(
                NetworkReport(
                    name=getattr(net, "name", "?"),
                    net_type="standard",
                    vlan_id=None,
                    vm_count=len(names),
                    vm_names=names,
                )
            )

    return sorted(reports, key=lambda n: n.name)


# ---------------------------------------------------------------------------
# Assigned-IP collection (pure collectors, read-only)
# ---------------------------------------------------------------------------


def _is_ipv4(addr: Any) -> TypeGuard[str]:
    """Return True iff *addr* is a string that parses as an IPv4 address.

    Typed as a TypeGuard so static analysis narrows *addr* to ``str`` in the
    True branch at every call site.
    """
    if not isinstance(addr, str):
        return False
    try:
        return isinstance(ipaddress.ip_address(addr), ipaddress.IPv4Address)
    except ValueError:
        return False


def _vm_assigned_ips(vm: object) -> list[AssignedIp]:
    """Return every IPv4 address vCenter reports for a single VM.

    Combines the primary ``guest.ipAddress`` with the per-NIC
    ``guest.net[].ipConfig.ipAddress[]`` list when present. Powered-off VMs (no
    guest data) yield nothing. Guarded throughout so partial data never raises.
    """
    holder = getattr(vm, "name", "?")
    out: list[AssignedIp] = []

    guest = getattr(vm, "guest", None)
    if guest is None:
        return out

    primary = getattr(guest, "ipAddress", None)
    if _is_ipv4(primary):
        out.append(AssignedIp(ip=primary, holder=holder, source="vm-guest"))

    try:
        for nic in guest.net or []:
            ip_config = getattr(nic, "ipConfig", None)
            if ip_config is None:
                continue
            for entry in getattr(ip_config, "ipAddress", None) or []:
                addr = getattr(entry, "ipAddress", None)
                if _is_ipv4(addr):
                    out.append(AssignedIp(ip=addr, holder=holder, source="vm-nic"))
    except Exception:  # noqa: BLE001, S110 - partial inventory must never raise
        pass

    return out


def _host_assigned_ips(host: object) -> list[AssignedIp]:
    """Return vmkernel IPv4 addresses for a single host via inventory helper."""
    holder = getattr(host, "name", "?")
    out: list[AssignedIp] = []
    for vmk in host_network_detail(host):
        addr = vmk.get("ip")
        if _is_ipv4(addr):
            out.append(AssignedIp(ip=addr, holder=holder, source="host-vmk"))
    return out


def collect_assigned(content: object) -> list[AssignedIp]:
    """Collect every IPv4 vCenter reports as assigned (VMs + host vmkernels).

    Result is de-duplicated by (ip, holder, source) and sorted numerically by IP.
    """
    seen: set[tuple[str, str, str]] = set()
    out: list[AssignedIp] = []

    def _add(items: list[AssignedIp]) -> None:
        for item in items:
            key = (item.ip, item.holder, item.source)
            if key not in seen:
                seen.add(key)
                out.append(item)

    for vm in all_of(content, vim.VirtualMachine):
        _add(_vm_assigned_ips(vm))
    for host in all_of(content, vim.HostSystem):
        _add(_host_assigned_ips(host))

    return sorted(out, key=lambda a: (_ip_key(a.ip), a.holder, a.source))


def _may_hold_unknown_ip(vm: object) -> bool:
    """True for a VM that could own an address vCenter does not report.

    A powered-off VM (or one without Tools) keeps its static address but shows no
    guest data. Only a template, a VM with a reported IPv4, or one whose device list
    was read and holds no NIC is ruled out; anything unreadable counts.
    """
    if _vm_assigned_ips(vm):
        return False
    try:
        config = vm.config
        if config.template is True:
            return False
        devices = list(config.hardware.device)
    except Exception:  # noqa: BLE001 - an unreadable VM is unaccounted
        return True
    return not devices or any(isinstance(d, vim.vm.device.VirtualEthernetCard) for d in devices)


def collect_unaccounted(content: object) -> list[str]:
    """Names of the VMs whose address is unknown (see _may_hold_unknown_ip)."""
    return sorted(
        str(getattr(vm, "name", "?"))
        for vm in all_of(content, vim.VirtualMachine)
        if _may_hold_unknown_ip(vm)
    )


def assigned_ip_set(assigned: list[AssignedIp]) -> set[str]:
    """Return the bare set of assigned IPv4 strings."""
    return {a.ip for a in assigned}


# ---------------------------------------------------------------------------
# Free-candidate computation (PURE — no vCenter, fully unit-tested)
# ---------------------------------------------------------------------------


def _ip_key(addr: str) -> int:
    """Numeric sort key for an IPv4 string (string sort misorders octets)."""
    return int(ipaddress.ip_address(addr))


def _parse_dhcp_pool(
    pool: tuple[str, str] | None,
) -> tuple[int, int] | None:
    """Convert an (start, end) IP tuple to an inclusive (start_int, end_int) range.

    Returns None when *pool* is None. Raises ValueError if start > end or either
    endpoint is not a valid IPv4 address.
    """
    if pool is None:
        return None
    start = ipaddress.ip_address(pool[0])
    end = ipaddress.ip_address(pool[1])
    if not isinstance(start, ipaddress.IPv4Address) or not isinstance(end, ipaddress.IPv4Address):
        raise ValueError("DHCP pool endpoints must be IPv4 addresses")
    s, e = int(start), int(end)
    if s > e:
        raise ValueError(f"DHCP pool start {pool[0]} is after end {pool[1]}")
    return (s, e)


def compute_free_candidates(
    cidr: str,
    assigned: set[str],
    *,
    sweep_responders: set[str] | None = None,
    dhcp_pool: tuple[str, str] | None = None,
    gateway: str | None = None,
    unaccounted: bool = False,
) -> list[FreeCandidate]:
    """Compute candidate free IPs in *cidr* and label each by safety.

    A host address is a candidate when it is NOT in *assigned*, NOT a
    *sweep_responder*, NOT the network/broadcast address, and NOT the gateway.

    Labelling:
      * ``SAFE``           — free AND a DHCP pool was supplied AND the address is
                             OUTSIDE that pool.
      * ``IN-DHCP-RANGE``  — free but inside the supplied DHCP pool (unsafe to
                             statically assign — collides on the next lease).
      * ``UNVERIFIED``     — free but no DHCP pool was supplied, so safety cannot
                             be asserted (the pool boundary is not visible to vCenter);
                             or *unaccounted*: some address is unknown (a VM's, or the
                             requested NetBox check failed).

    *gateway* defaults to the first usable host of *cidr* when None. Candidates
    are returned sorted numerically by IP address.
    """
    network = ipaddress.ip_network(cidr, strict=False)
    if not isinstance(network, ipaddress.IPv4Network):
        raise ValueError("netscan supports IPv4 CIDRs only")

    responders = sweep_responders or set()
    pool_range = _parse_dhcp_pool(dhcp_pool)

    # Default the gateway to the first usable host unless the operator overrides.
    gw_int: int | None
    if gateway is not None:
        gw_int = int(ipaddress.ip_address(gateway))
    else:
        first_hosts = list(network.hosts())
        gw_int = int(first_hosts[0]) if first_hosts else None

    excluded = assigned | responders

    candidates: list[FreeCandidate] = []
    for host in network.hosts():  # .hosts() already excludes network + broadcast
        host_int = int(host)
        if gw_int is not None and host_int == gw_int:
            continue
        if str(host) in excluded:
            continue

        if pool_range is None:
            label = UNVERIFIED
        elif pool_range[0] <= host_int <= pool_range[1]:
            label = IN_DHCP_RANGE
        elif unaccounted:
            label = UNVERIFIED
        else:
            label = SAFE
        candidates.append(FreeCandidate(ip=str(host), label=label))

    return sorted(candidates, key=lambda c: _ip_key(c.ip))


# ---------------------------------------------------------------------------
# Optional active sweep (live ICMP — OFF unless --sweep; trivially mockable)
# ---------------------------------------------------------------------------


def _ping_command(ip: str, timeout_s: int) -> list[str]:
    """Build a single-echo ``ping`` argv for the current platform.

    Windows ``ping`` uses ``-n`` (count) and ``-w`` (per-reply timeout in
    **milliseconds**); POSIX (Linux/macOS) uses ``-c`` (count) and ``-W``
    (timeout in **seconds**). This MUST branch — a fixed POSIX argv silently
    returns "no responders" on Windows. Pure + unit-tested per platform.
    """
    if platform.system() == "Windows":
        return ["ping", "-n", "1", "-w", str(timeout_s * 1000), ip]
    return ["ping", "-c", "1", "-W", str(timeout_s), ip]


def _ping_once(ip: str, *, timeout_s: int = 1) -> bool:
    """Send a single ICMP echo to *ip*; return True if it responds.

    Thin, injectable wrapper around the system ``ping`` binary so the sweep is
    trivially mockable in tests (which MUST patch this — never ping for real).
    The argv is platform-correct via :func:`_ping_command`.
    """
    cmd = _ping_command(ip, timeout_s)
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell, ip validated upstream
            cmd,
            capture_output=True,
            timeout=timeout_s + 2,
        )
    except (subprocess.SubprocessError, OSError):
        return False
    return result.returncode == 0


#: Largest network one sweep may ping, one address at a time (a /22).
MAX_SWEEP_ADDRESSES = 1024


def _check_sweep_size(network: ipaddress.IPv4Network | ipaddress.IPv6Network) -> None:
    if network.num_addresses > MAX_SWEEP_ADDRESSES:
        raise ValueError(
            f"refusing to sweep {network}: {network.num_addresses} addresses, "
            f"the limit is {MAX_SWEEP_ADDRESSES} (/22 for IPv4)"
        )


def sweep_cidr(
    cidr: str,
    *,
    pinger: Any = None,
) -> set[str]:
    """Ping every host address in *cidr*, returning the set that responds.

    *pinger* is injectable so tests supply a mock and never send real packets;
    when None it is resolved to the module-level :func:`_ping_once` **at call
    time** (so monkeypatching ``vcenter.netscan._ping_once`` is honoured). Off
    by default at the CLI (``--sweep``).
    """
    ping = pinger if pinger is not None else _ping_once
    network = ipaddress.ip_network(cidr, strict=False)
    _check_sweep_size(network)
    responders: set[str] = set()
    for host in network.hosts():
        ip = str(host)
        if ping(ip):
            responders.add(ip)
    return responders


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------


def build_report(
    content: object,
    *,
    cidr: str | None = None,
    dhcp_pool: tuple[str, str] | None = None,
    gateway: str | None = None,
    sweep: bool = False,
    pinger: Any = None,
    netbox_check: bool = False,
) -> NetscanReport:
    """Assemble a NetscanReport from a connected vCenter *content*.

    Network enumeration and assigned-IP collection always run. Free-candidate
    computation runs only when *cidr* is supplied. The active sweep runs only
    when *sweep* is True (its responders are excluded from candidates). With
    *netbox_check* (needs *cidr*), NetBox's addresses count as assigned; if NetBox
    cannot be checked, ``netbox_error`` is set and no candidate is SAFE.
    """
    networks = collect_networks(content)
    assigned = collect_assigned(content)

    netbox_error: str | None = None
    not_checked = [LEASES_NOT_CHECKED]
    if netbox_check:
        if cidr is None:
            raise ValueError("the NetBox check needs a CIDR")
        try:
            held = netbox.addresses_in(cidr)
        except netbox.NetboxError as exc:
            netbox_error = str(exc)
            logger.error("could not check NetBox: %s", netbox_error)
        else:
            assigned += [AssignedIp(ip=ip, holder=name, source="netbox") for ip, name in held]
            assigned.sort(key=lambda a: (_ip_key(a.ip), a.holder, a.source))
            not_checked = [KEA_NOT_CHECKED]

    responders: set[str] = set()
    if sweep and cidr is not None:
        responders = sweep_cidr(cidr, pinger=pinger)

    candidates: list[FreeCandidate] = []
    unaccounted: list[str] = []
    if cidr is not None:
        unaccounted = collect_unaccounted(content)
        candidates = compute_free_candidates(
            cidr,
            assigned_ip_set(assigned),
            sweep_responders=responders,
            dhcp_pool=dhcp_pool,
            gateway=gateway,
            unaccounted=bool(unaccounted) or netbox_error is not None,
        )

    pool_str = f"{dhcp_pool[0]}-{dhcp_pool[1]}" if dhcp_pool else None
    return NetscanReport(
        networks=networks,
        assigned=assigned,
        candidates=candidates,
        cidr=cidr,
        dhcp_pool=pool_str,
        swept=sweep,
        unaccounted_vms=unaccounted,
        not_checked=not_checked,
        netbox_error=netbox_error,
    )


# ---------------------------------------------------------------------------
# Human-readable renderer
# ---------------------------------------------------------------------------

_NA = "-"


def _fmt(value: Any) -> str:
    """Format a potentially-None value for aligned tabular output."""
    return _NA if value is None else str(value)


def _render_human(report: NetscanReport) -> str:
    """Render *report* as aligned plain-text tables with the DHCP caveat header."""
    lines: list[str] = []

    netbox_checked = report.not_checked == [KEA_NOT_CHECKED]
    lines.append("NOTE: " + DHCP_CONSTRAINT_NOTE)
    lines.append("NOTE: " + (KEA_NOTE if netbox_checked else LEASE_NOTE))
    if report.netbox_error is not None:
        lines.append(f"COULD NOT CHECK NetBox, so no candidate is SAFE: {report.netbox_error}")
    lines.append("")

    lines.append("Networks")
    lines.append(f"  {'NAME':<40} {'TYPE':<10} {'VLAN':>6} {'VMs':>5}  ATTACHED")
    lines.append("  " + "-" * 90)
    for net in report.networks:
        attached = ", ".join(net.vm_names) if net.vm_names else _NA
        lines.append(
            f"  {net.name:<40} {net.net_type:<10} {_fmt(net.vlan_id):>6} "
            f"{net.vm_count:>5}  {attached}"
        )
    lines.append("")

    known_to = "vCenter or NetBox" if netbox_checked else "vCenter"
    lines.append(f"Assigned IPs (known to {known_to})")
    lines.append(f"  {'IP':<18} {'SOURCE':<10} HOLDER")
    lines.append("  " + "-" * 60)
    for a in report.assigned:
        lines.append(f"  {a.ip:<18} {a.source:<10} {a.holder}")
    lines.append("")

    if report.cidr is not None:
        pool_desc = report.dhcp_pool or "(none supplied -> candidates UNVERIFIED)"
        sweep_desc = "yes" if report.swept else "no"
        lines.append(
            f"Free candidates in {report.cidr}  "
            f"[dhcp-pool: {pool_desc}; active-sweep: {sweep_desc}]"
        )
        if report.unaccounted_vms:
            lines.append(
                f"  No candidate is SAFE: {len(report.unaccounted_vms)} VM(s) have no known "
                f"address (powered off or no Tools): {', '.join(report.unaccounted_vms)}"
            )
        lines.append(f"  {'IP':<18} LABEL")
        lines.append("  " + "-" * 40)
        for c in report.candidates:
            lines.append(f"  {c.ip:<18} {c.label}")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_pool_arg(raw: str) -> tuple[str, str]:
    """Parse a ``START-END`` DHCP pool argument into a validated (start, end) tuple."""
    if "-" not in raw:
        raise argparse.ArgumentTypeError(
            "--dhcp-pool must be 'START-END' (e.g. 192.0.2.100-192.0.2.200)"
        )
    start, _, end = raw.partition("-")
    start, end = start.strip(), end.strip()
    try:
        _parse_dhcp_pool((start, end))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return (start, end)


def _main(argv: list[str] | None = None) -> int:
    configure_logging()

    parser = argparse.ArgumentParser(
        description=(
            "Read-only vCenter network / IP / segmentation discovery. "
            "No mutations are performed. " + DHCP_CONSTRAINT_NOTE + " " + LEASE_NOTE
        ),
    )
    parser.add_argument(
        "--cidr",
        help="CIDR to compute free-IP candidates for (e.g. 192.0.2.0/24). "
        "Required for candidate mode; omit to only enumerate networks + assigned IPs.",
    )
    parser.add_argument(
        "--dhcp-pool",
        dest="dhcp_pool",
        type=_parse_pool_arg,
        help="DHCP dynamic-pool range START-END (e.g. 192.0.2.100-192.0.2.200). "
        "WITHOUT this, candidates are UNVERIFIED: " + DHCP_CONSTRAINT_NOTE,
    )
    parser.add_argument(
        "--gateway",
        help="Gateway IP to exclude from candidates (default: first usable host of --cidr).",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Active ICMP sweep of --cidr to find responders not known to vCenter "
        "(default: off; no packets are sent without this flag).",
    )
    parser.add_argument(
        "--netbox",
        action="store_true",
        help="Take every address NetBox holds in --cidr as assigned (GET only; needs "
        "NETBOX_API_URL ending in /api and the NETBOX_API_KEY/_TOKEN pair). "
        "If NetBox cannot be checked: nothing is SAFE and the exit code is 2.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON instead of aligned tables.",
    )
    add_role_flags(parser, default_role="ro", include_preflight=False)
    args = parser.parse_args(argv)

    if args.sweep and args.cidr is None:
        parser.error("--sweep requires --cidr")
    if args.netbox and args.cidr is None:
        parser.error("--netbox requires --cidr")
    if args.sweep:
        try:
            _check_sweep_size(ipaddress.ip_network(args.cidr, strict=False))
        except ValueError as exc:
            parser.error(str(exc))

    role = resolve_role(args, "ro")
    with vcenter_session(role=role) as si:
        content = si.RetrieveContent()
        report = build_report(
            content,
            cidr=args.cidr,
            dhcp_pool=args.dhcp_pool,
            gateway=args.gateway,
            sweep=args.sweep,
            netbox_check=args.netbox,
        )

    payload = dataclasses.asdict(report)
    if not args.netbox:
        del payload["netbox_error"]
    emit(payload, as_json=args.as_json, human=_render_human(report))
    return 0 if report.netbox_error is None else 2


if __name__ == "__main__":
    from vcenter.config import load_env_config

    load_env_config()  # NETBOX_API_URL may live in .env; the credentials never do
    raise SystemExit(_main(sys.argv[1:]))
