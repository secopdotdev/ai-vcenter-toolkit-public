# pyright: reportAttributeAccessIssue=false
# ^ pyVmomi ships only partial stubs; attribute access on its DataObjects and
#   ManagedObject properties triggers reportAttributeAccessIssue despite being
#   correct at runtime. Suppress for this read-only events module only.
"""READ-ONLY events, alarms, and task diagnostics for a vCenter.

Collects recent events via the EventManager collector, triggered alarms from
Datacenters/Hosts/VMs, and recent tasks from the TaskManager.  **No mutation,
no Tasks, no --submit gate.**

Usage::

    python -m vcenter.events [--scope {events,alarms,tasks,all}]
                             [--hours N] [--entity NAME] [--max N] [--json]

Exit codes: 0 = success, 1 = unhandled error.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from pyVmomi import vim

from vcenter.cli import add_role_flags, configure_logging, resolve_role
from vcenter.client import vcenter_session
from vcenter.inventory import all_of, find_host, find_vm

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Result dataclasses (frozen)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EventRecord:
    """Read-only snapshot of a single vCenter event."""

    time: str | None  # ISO-8601 from createdTime
    event_type: str  # concrete Python class name, e.g. VmPoweredOnEvent
    message: str | None  # fullFormattedMessage
    user: str | None  # userName
    entity: str | None  # best-effort name from vm/host/computeResource/datacenter


@dataclass(frozen=True)
class AlarmRecord:
    """Read-only snapshot of a single triggered alarm state."""

    alarm: str | None  # alarm info.name
    entity: str | None  # entity.name
    status: str | None  # str(overallStatus)
    time: str | None  # ISO-8601 from AlarmState.time
    acknowledged: bool | None


@dataclass(frozen=True)
class TaskRecord:
    """Read-only snapshot of a single recent task."""

    name: str | None  # descriptionId, else key
    state: str | None  # str(info.state)
    entity: str | None  # info.entityName
    user: str | None  # info.reason.userName (best-effort)
    time: str | None  # ISO-8601 from queueTime, else startTime


@dataclass(frozen=True)
class EventReport:
    """Aggregated event/alarm/task report; only requested sections populated."""

    events: list[EventRecord]
    alarms: list[AlarmRecord]
    tasks: list[TaskRecord]


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

# Ordered list of event attribute names to try when resolving entity name.
_ENTITY_ATTRS = ("vm", "host", "computeResource", "datacenter")


def _event_entity_name(event: Any) -> str | None:
    """Extract the best-effort entity name from an event object."""
    for attr in _ENTITY_ATTRS:
        ref = getattr(event, attr, None)
        if ref is not None:
            name = getattr(ref, "name", None)
            if name is not None:
                return str(name)
    return None


def _iso(dt: Any) -> str | None:
    """Return an ISO-8601 string for *dt* if it is not None, else None."""
    if dt is None:
        return None
    return dt.isoformat()


# ---------------------------------------------------------------------------
# Collector functions (pure, read-only)
# ---------------------------------------------------------------------------


def collect_events(
    content: object,
    *,
    hours: int = 24,
    entity_name: str | None = None,
    max_count: int = 100,
) -> list[EventRecord]:
    """Collect recent events from the EventManager.

    Args:
        content:     vCenter ServiceContent (from si.RetrieveContent()).
        hours:       How far back to look (UTC, default 24 h).
        entity_name: If given, attempt to resolve a VM or HostSystem by this
                     name and filter events to that entity.  If unresolvable,
                     falls back to global events (no crash).
        max_count:   Page size cap; collector is always destroyed in finally.
    """
    em = content.eventManager
    begin = datetime.now(UTC) - timedelta(hours=hours)

    # Route construction through an Any alias: pyVmomi ships partial typing for the
    # event-spec classes that rejects these (valid) kwargs under pyright.
    efs: Any = vim.event.EventFilterSpec
    spec = efs()
    spec.time = efs.ByTime(beginTime=begin)

    if entity_name is not None:
        mo = find_vm(content, entity_name) or find_host(content, entity_name)
        if mo is not None:
            spec.entity = efs.ByEntity(
                entity=mo,
                recursion=efs.RecursionOption.self,
            )
        # If unresolvable, ignore the entity filter — return global events.

    collector = em.CreateCollectorForEvents(spec)
    try:
        collector.SetCollectorPageSize(max_count)
        raw_events = collector.latestPage or []
        records: list[EventRecord] = []
        for e in raw_events:
            created = getattr(e, "createdTime", None)
            records.append(
                EventRecord(
                    time=_iso(created),
                    event_type=type(e).__name__,
                    message=getattr(e, "fullFormattedMessage", None),
                    user=getattr(e, "userName", None) or None,
                    entity=_event_entity_name(e),
                )
            )
        return records
    finally:
        collector.DestroyCollector()


def collect_triggered_alarms(content: object) -> list[AlarmRecord]:
    """Collect all triggered alarm states from Datacenters, Hosts, and VMs.

    Iterates triggeredAlarmState on each entity; no de-duplication is
    performed so duplicates across entity types may appear.
    """
    entity_mos: list[Any] = []
    entity_mos.extend(all_of(content, vim.Datacenter))
    entity_mos.extend(all_of(content, vim.HostSystem))
    entity_mos.extend(all_of(content, vim.VirtualMachine))

    records: list[AlarmRecord] = []
    for entity in entity_mos:
        alarm_states = getattr(entity, "triggeredAlarmState", None) or []
        for a in alarm_states:
            alarm_mo = getattr(a, "alarm", None)
            alarm_info = getattr(alarm_mo, "info", None) if alarm_mo is not None else None
            alarm_name: str | None = (
                getattr(alarm_info, "name", None) if alarm_info is not None else None
            )

            entity_mo = getattr(a, "entity", None)
            entity_name: str | None = (
                getattr(entity_mo, "name", None) if entity_mo is not None else None
            )

            raw_status = getattr(a, "overallStatus", None)
            status: str | None = str(raw_status) if raw_status is not None else None

            raw_time = getattr(a, "time", None)
            records.append(
                AlarmRecord(
                    alarm=alarm_name,
                    entity=entity_name,
                    status=status,
                    time=_iso(raw_time),
                    acknowledged=getattr(a, "acknowledged", None),
                )
            )
    return records


def collect_recent_tasks(
    content: object,
    *,
    max_count: int = 100,
) -> list[TaskRecord]:
    """Collect recent tasks from the TaskManager.

    Reads ``taskManager.recentTask``, maps each TaskInfo, and caps the
    returned list at *max_count*.  No mutation, no ``--submit`` gate.
    """
    tm = content.taskManager
    recent = getattr(tm, "recentTask", None) or []

    records: list[TaskRecord] = []
    for t in list(recent)[:max_count]:
        info = getattr(t, "info", None)

        description_id = getattr(info, "descriptionId", None) if info is not None else None
        key = getattr(info, "key", None) if info is not None else None
        name: str | None = description_id or key

        raw_state = getattr(info, "state", None) if info is not None else None
        state: str | None = str(raw_state) if raw_state is not None else None

        entity_name: str | None = getattr(info, "entityName", None) if info is not None else None

        # userName lives under info.reason (a TaskReasonUser/TaskReasonSchedule/…)
        reason = getattr(info, "reason", None) if info is not None else None
        user: str | None = getattr(reason, "userName", None) if reason is not None else None

        queue_time = getattr(info, "queueTime", None) if info is not None else None
        start_time = getattr(info, "startTime", None) if info is not None else None
        task_time = queue_time if queue_time is not None else start_time

        records.append(
            TaskRecord(
                name=name,
                state=state,
                entity=entity_name,
                user=user,
                time=_iso(task_time),
            )
        )
    return records


# ---------------------------------------------------------------------------
# Report builder
# ---------------------------------------------------------------------------

_VALID_SCOPES = ("events", "alarms", "tasks", "all")


def build_event_report(
    content: object,
    scope: str = "all",
    *,
    hours: int = 24,
    entity_name: str | None = None,
    max_count: int = 100,
) -> EventReport:
    """Build an EventReport for the requested *scope*.

    *scope* must be one of: ``"events"``, ``"alarms"``, ``"tasks"``, ``"all"``.
    Sections not included in *scope* are returned as empty lists.

    Raises:
        ValueError: if *scope* is not one of the valid choices.
    """
    if scope not in _VALID_SCOPES:
        raise ValueError(f"Invalid scope {scope!r}; choose from {_VALID_SCOPES}")

    events = (
        collect_events(content, hours=hours, entity_name=entity_name, max_count=max_count)
        if scope in ("events", "all")
        else []
    )
    alarms = collect_triggered_alarms(content) if scope in ("alarms", "all") else []
    tasks = collect_recent_tasks(content, max_count=max_count) if scope in ("tasks", "all") else []

    return EventReport(events=events, alarms=alarms, tasks=tasks)


# ---------------------------------------------------------------------------
# Human-readable renderer
# ---------------------------------------------------------------------------

_NA = "-"


def _fmt(value: Any) -> str:
    """Format a potentially-None value for aligned tabular output."""
    return _NA if value is None else str(value)


def _render_human(report: EventReport) -> str:
    """Render *report* as aligned plain-text tables."""
    lines: list[str] = []

    if report.events:
        lines.append("Events")
        lines.append(f"  {'TIME':<28} {'TYPE':<36} {'USER':<20} {'ENTITY':<24} MESSAGE")
        lines.append("  " + "-" * 120)
        for ev in report.events:
            lines.append(
                f"  {_fmt(ev.time):<28} {ev.event_type:<36} {_fmt(ev.user):<20}"
                f" {_fmt(ev.entity):<24} {_fmt(ev.message)}"
            )
        lines.append("")

    if report.alarms:
        lines.append("Triggered Alarms")
        lines.append(f"  {'ALARM':<40} {'ENTITY':<30} {'STATUS':<12} {'ACK':<6} TIME")
        lines.append("  " + "-" * 100)
        for al in report.alarms:
            ack = str(al.acknowledged) if al.acknowledged is not None else _NA
            lines.append(
                f"  {_fmt(al.alarm):<40} {_fmt(al.entity):<30} {_fmt(al.status):<12}"
                f" {ack:<6} {_fmt(al.time)}"
            )
        lines.append("")

    if report.tasks:
        lines.append("Recent Tasks")
        lines.append(f"  {'NAME':<40} {'STATE':<12} {'USER':<20} {'ENTITY':<24} TIME")
        lines.append("  " + "-" * 108)
        for tk in report.tasks:
            lines.append(
                f"  {_fmt(tk.name):<40} {_fmt(tk.state):<12} {_fmt(tk.user):<20}"
                f" {_fmt(tk.entity):<24} {_fmt(tk.time)}"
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
        description=("Read-only vCenter event/alarm/task diagnostics. No mutations are performed."),
    )
    parser.add_argument(
        "--scope",
        choices=list(_VALID_SCOPES),
        default="all",
        help="Which sections to include (default: all).",
    )
    parser.add_argument(
        "--hours",
        type=int,
        default=24,
        help="How many hours back to look for events (default: 24).",
    )
    parser.add_argument(
        "--entity",
        default=None,
        help="Filter events to a VM or host by name (optional).",
    )
    parser.add_argument(
        "--max",
        type=int,
        default=100,
        dest="max_count",
        help="Maximum events/tasks to return per collector (default: 100).",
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
        report = build_event_report(
            content,
            scope=args.scope,
            hours=args.hours,
            entity_name=args.entity,
            max_count=args.max_count,
        )

    if args.as_json:
        print(json.dumps(dataclasses.asdict(report), sort_keys=True, default=str))
    else:
        print(_render_human(report))

    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
