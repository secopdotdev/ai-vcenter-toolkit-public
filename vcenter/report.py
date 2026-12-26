# pyright: reportAttributeAccessIssue=false
# ^ pyVmomi ships only partial stubs; attribute access on its DataObjects and
#   ManagedObject properties triggers reportAttributeAccessIssue despite being
#   correct at runtime. Suppress for this read-only reporter module only.
"""READ-ONLY inventory reporter.

Enumerates VMs, hosts, and datastores from a connected vCenter and returns
structured dataclass results.  **No mutation, no Tasks, no --submit gate.**

Usage::

    python -m vcenter.report [--scope {vms,hosts,datastores,all}] [--json]

Exit codes: 0 = success, 1 = unhandled error.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from dataclasses import dataclass
from typing import Any

from pyVmomi import vim

from vcenter.cli import add_role_flags, configure_logging, resolve_role
from vcenter.client import vcenter_session
from vcenter.inventory import all_of

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Result dataclasses (frozen)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VmReport:
    """Read-only snapshot of a single VirtualMachine."""

    name: str
    power_state: str
    guest_os: str | None
    ip: str | None
    num_cpu: int | None
    memory_mb: int | None
    used_storage_gb: float | None


@dataclass(frozen=True)
class HostReport:
    """Read-only snapshot of a single HostSystem."""

    name: str
    connection_state: str
    power_state: str
    cpu_cores: int | None
    memory_gb: float | None
    num_vms: int | None


@dataclass(frozen=True)
class DatastoreReport:
    """Read-only snapshot of a single Datastore."""

    name: str
    ds_type: str | None
    capacity_gb: float | None
    free_gb: float | None
    free_pct: float | None


@dataclass(frozen=True)
class InventoryReport:
    """Aggregated inventory report; only requested sections are populated."""

    vms: list[VmReport]
    hosts: list[HostReport]
    datastores: list[DatastoreReport]


# ---------------------------------------------------------------------------
# Private helper
# ---------------------------------------------------------------------------


def _bytes_to_gib(n: Any) -> float | None:
    """Convert *n* bytes to GiB (round 2), returning None when *n* is None."""
    if n is None:
        return None
    return round(n / 1024**3, 2)


# ---------------------------------------------------------------------------
# Collector functions (pure, read-only)
# ---------------------------------------------------------------------------


def collect_vms(content: object) -> list[VmReport]:
    """Enumerate all VirtualMachine objects and return a list of VmReport.

    Handles powered-off VMs (no guest.ipAddress), VMs with no config,
    and any other partially-populated objects without crashing.
    """
    reports: list[VmReport] = []
    for vm in all_of(content, vim.VirtualMachine):
        name: str = vm.name
        power_state: str = str(vm.runtime.powerState)

        config = getattr(vm, "config", None)
        guest_os: str | None = (
            getattr(config, "guestFullName", None) if config is not None else None
        )
        hardware = getattr(config, "hardware", None) if config is not None else None
        num_cpu: int | None = getattr(hardware, "numCPU", None) if hardware is not None else None
        memory_mb: int | None = (
            getattr(hardware, "memoryMB", None) if hardware is not None else None
        )

        guest = getattr(vm, "guest", None)
        ip: str | None = getattr(guest, "ipAddress", None) if guest is not None else None

        summary = getattr(vm, "summary", None)
        storage = getattr(summary, "storage", None) if summary is not None else None
        committed_bytes = getattr(storage, "committed", None) if storage is not None else None
        used_storage_gb = _bytes_to_gib(committed_bytes)

        reports.append(
            VmReport(
                name=name,
                power_state=power_state,
                guest_os=guest_os,
                ip=ip,
                num_cpu=num_cpu,
                memory_mb=memory_mb,
                used_storage_gb=used_storage_gb,
            )
        )
    return reports


def collect_hosts(content: object) -> list[HostReport]:
    """Enumerate all HostSystem objects and return a list of HostReport.

    Handles disconnected hosts (hardware may be None) without crashing.
    """
    reports: list[HostReport] = []
    for host in all_of(content, vim.HostSystem):
        name: str = host.name
        connection_state: str = str(host.runtime.connectionState)
        power_state: str = str(host.runtime.powerState)

        hardware = getattr(host, "hardware", None)
        cpu_info = getattr(hardware, "cpuInfo", None) if hardware is not None else None
        cpu_cores: int | None = (
            getattr(cpu_info, "numCpuCores", None) if cpu_info is not None else None
        )
        memory_size_bytes = getattr(hardware, "memorySize", None) if hardware is not None else None
        memory_gb = _bytes_to_gib(memory_size_bytes)

        vm_list = getattr(host, "vm", None)
        num_vms: int | None = len(vm_list) if vm_list is not None else None

        reports.append(
            HostReport(
                name=name,
                connection_state=connection_state,
                power_state=power_state,
                cpu_cores=cpu_cores,
                memory_gb=memory_gb,
                num_vms=num_vms,
            )
        )
    return reports


def collect_datastores(content: object) -> list[DatastoreReport]:
    """Enumerate all Datastore objects and return a list of DatastoreReport.

    Guards against zero-capacity datastores (avoids divide-by-zero for free_pct).
    """
    reports: list[DatastoreReport] = []
    for ds in all_of(content, vim.Datastore):
        name: str = ds.name

        summary = getattr(ds, "summary", None)
        ds_type: str | None = getattr(summary, "type", None) if summary is not None else None
        capacity_bytes = getattr(summary, "capacity", None) if summary is not None else None
        free_bytes = getattr(summary, "freeSpace", None) if summary is not None else None

        capacity_gb = _bytes_to_gib(capacity_bytes)
        free_gb = _bytes_to_gib(free_bytes)

        if capacity_bytes:
            free_pct: float | None = (
                round(free_bytes / capacity_bytes * 100, 2) if free_bytes is not None else None
            )
        else:
            free_pct = None

        reports.append(
            DatastoreReport(
                name=name,
                ds_type=ds_type,
                capacity_gb=capacity_gb,
                free_gb=free_gb,
                free_pct=free_pct,
            )
        )
    return reports


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------

_VALID_SCOPES = ("vms", "hosts", "datastores", "all")


def build_report(content: object, scope: str = "all") -> InventoryReport:
    """Build an InventoryReport for the requested *scope*.

    *scope* must be one of: ``"vms"``, ``"hosts"``, ``"datastores"``, ``"all"``.
    Sections not included in *scope* are returned as empty lists.

    Raises:
        ValueError: if *scope* is not one of the valid choices.
    """
    if scope not in _VALID_SCOPES:
        raise ValueError(f"Invalid scope {scope!r}; choose from {_VALID_SCOPES}")

    vms = collect_vms(content) if scope in ("vms", "all") else []
    hosts = collect_hosts(content) if scope in ("hosts", "all") else []
    datastores = collect_datastores(content) if scope in ("datastores", "all") else []

    return InventoryReport(vms=vms, hosts=hosts, datastores=datastores)


# ---------------------------------------------------------------------------
# Human-readable renderer
# ---------------------------------------------------------------------------

_NA = "-"


def _fmt(value: Any) -> str:
    """Format a potentially-None value for aligned tabular output."""
    return _NA if value is None else str(value)


def _render_human(report: InventoryReport) -> str:
    """Render *report* as aligned plain-text tables."""
    lines: list[str] = []

    if report.vms:
        lines.append("VMs")
        lines.append(
            f"  {'NAME':<40} {'POWER':<12} {'CPU':>4} {'MEM(MB)':>8}"
            f" {'USED(GB)':>10} {'IP':<18} GUEST OS"
        )
        lines.append("  " + "-" * 100)
        for vm in report.vms:
            lines.append(
                f"  {vm.name:<40} {vm.power_state:<12} {_fmt(vm.num_cpu):>4} "
                f"{_fmt(vm.memory_mb):>8} {_fmt(vm.used_storage_gb):>10} "
                f"{_fmt(vm.ip):<18} {_fmt(vm.guest_os)}"
            )
        lines.append("")

    if report.hosts:
        lines.append("Hosts")
        lines.append(
            f"  {'NAME':<40} {'CONN':<16} {'POWER':<12} {'CORES':>6} {'MEM(GB)':>8} {'VMs':>5}"
        )
        lines.append("  " + "-" * 96)
        for h in report.hosts:
            lines.append(
                f"  {h.name:<40} {h.connection_state:<16} {h.power_state:<12} "
                f"{_fmt(h.cpu_cores):>6} {_fmt(h.memory_gb):>8} {_fmt(h.num_vms):>5}"
            )
        lines.append("")

    if report.datastores:
        lines.append("Datastores")
        lines.append(f"  {'NAME':<40} {'TYPE':<12} {'CAP(GB)':>10} {'FREE(GB)':>10} {'FREE%':>7}")
        lines.append("  " + "-" * 86)
        for ds in report.datastores:
            lines.append(
                f"  {ds.name:<40} {_fmt(ds.ds_type):<12} "
                f"{_fmt(ds.capacity_gb):>10} {_fmt(ds.free_gb):>10} {_fmt(ds.free_pct):>7}"
            )
        lines.append("")

    if not lines:
        lines.append("(no items in selected scope)")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main(argv: list[str] | None = None) -> int:
    configure_logging()

    parser = argparse.ArgumentParser(
        description="Read-only vCenter inventory reporter. No mutations are performed.",
    )
    parser.add_argument(
        "--scope",
        choices=list(_VALID_SCOPES),
        default="all",
        help="Which inventory sections to include (default: all).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON instead of aligned tables.",
    )
    add_role_flags(parser, default_role="ro", include_preflight=False)
    args = parser.parse_args(argv)

    role = resolve_role(args, "ro")

    with vcenter_session(role=role) as si:
        content = si.RetrieveContent()
        report = build_report(content, scope=args.scope)

    if args.as_json:
        print(json.dumps(dataclasses.asdict(report), sort_keys=True, default=str))
    else:
        print(_render_human(report))

    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
