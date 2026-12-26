# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportCallIssue=false
"""Hermetic tests for vcenter.events — no live vCenter required.

All pyVmomi ManagedObject interactions are mocked; real vim.* DataObject types
and enum values are constructed where the project convention requires (alarm
status, entity entity-filter MO).  MagicMock is used for read-target objects
such as event payloads, alarm states, and task records — never for DataObjects
passed into the vim API.
"""

from __future__ import annotations

import dataclasses
import json
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

from vcenter.events import (
    AlarmRecord,
    EventRecord,
    EventReport,
    TaskRecord,
    _main,
    _render_human,
    build_event_report,
    collect_events,
    collect_recent_tasks,
    collect_triggered_alarms,
)

# ---------------------------------------------------------------------------
# Real enum shorthands (per project convention — never mock vim.* types)
# ---------------------------------------------------------------------------

_STATUS_RED = vim.ManagedEntity.Status.red
_STATUS_YELLOW = vim.ManagedEntity.Status.yellow
_STATUS_GREEN = vim.ManagedEntity.Status.green

# ---------------------------------------------------------------------------
# Timestamp helper
# ---------------------------------------------------------------------------

_DT = datetime(2024, 6, 11, 12, 0, 0, tzinfo=UTC)
_DT_ISO = _DT.isoformat()


# ---------------------------------------------------------------------------
# Fake ManagedObject factories
# ---------------------------------------------------------------------------


def _make_event(
    *,
    created_time: Any = _DT,
    message: str | None = "VM powered on",
    user: str | None = "administrator@vsphere.local",
    vm_name: str | None = "test-vm",
    host_name: str | None = None,
) -> MagicMock:
    """Return a fake event MagicMock (type(e).__name__ == 'MagicMock')."""
    e = MagicMock()
    e.createdTime = created_time
    e.fullFormattedMessage = message
    e.userName = user
    # Entity refs: only set the one requested; the others remain MagicMock attributes
    # but name=None signals "not present" to _event_entity_name.
    if vm_name is not None:
        e.vm.name = vm_name
    else:
        e.vm = None

    if host_name is not None:
        e.host.name = host_name
    else:
        e.host = None

    e.computeResource = None
    e.datacenter = None
    return e


def _make_alarm_state(
    *,
    alarm_name: str | None = "CPU Usage Alarm",
    entity_name: str | None = "host-1",
    status: Any = _STATUS_RED,
    alarm_time: Any = _DT,
    acknowledged: bool | None = False,
) -> MagicMock:
    """Return a fake AlarmState MagicMock with chained attributes."""
    a = MagicMock()
    if alarm_name is not None:
        a.alarm.info.name = alarm_name
    else:
        a.alarm = None

    if entity_name is not None:
        a.entity.name = entity_name
    else:
        a.entity = None

    a.overallStatus = status
    a.time = alarm_time
    a.acknowledged = acknowledged
    return a


def _make_task(
    *,
    description_id: str | None = "vim.VirtualMachine.powerOn",
    key: str | None = "task-42",
    state: Any = "success",
    entity_name: str | None = "test-vm",
    user_name: str | None = "administrator@vsphere.local",
    queue_time: Any = _DT,
    start_time: Any = None,
) -> MagicMock:
    """Return a fake Task MO MagicMock with info attribute chain."""
    t = MagicMock()
    t.info.descriptionId = description_id
    t.info.key = key
    t.info.state = state
    t.info.entityName = entity_name
    t.info.reason.userName = user_name
    t.info.queueTime = queue_time
    t.info.startTime = start_time
    return t


# ---------------------------------------------------------------------------
# Fake content + event-manager builder
# ---------------------------------------------------------------------------


def _make_content(
    *,
    events: list[Any] | None = None,
    alarm_states_per_entity: list[list[Any]] | None = None,
    tasks: list[Any] | None = None,
) -> MagicMock:
    """Return a fake content object wired with eventManager and taskManager.

    ``events`` is placed on collector.latestPage.
    ``alarm_states_per_entity`` is a list-of-lists; each inner list is the
      triggeredAlarmState for one entity returned by all_of.
    ``tasks`` is placed on taskManager.recentTask.
    """
    content = MagicMock(name="content")

    # EventManager
    collector = MagicMock(name="collector")
    collector.latestPage = events or []
    content.eventManager.CreateCollectorForEvents.return_value = collector

    # TaskManager
    content.taskManager.recentTask = tasks or []

    return content


def _patch_all_of(
    monkeypatch: Any,
    *,
    datacenters: list[Any] | None = None,
    hosts: list[Any] | None = None,
    vms: list[Any] | None = None,
) -> None:
    """Patch vcenter.events.all_of to dispatch on vimtype."""
    _dc = datacenters or []
    _hosts = hosts or []
    _vms = vms or []

    def _fake_all_of(content: Any, vimtype: Any) -> list[Any]:
        if vimtype is vim.Datacenter:
            return _dc
        if vimtype is vim.HostSystem:
            return _hosts
        if vimtype is vim.VirtualMachine:
            return _vms
        return []

    monkeypatch.setattr("vcenter.events.all_of", _fake_all_of)


def _make_session_patch(monkeypatch: Any, si: Any) -> None:
    """Patch vcenter.events.vcenter_session as a context manager yielding *si*."""

    @contextmanager
    def _fake_session(**kwargs: Any) -> Any:
        yield si

    monkeypatch.setattr("vcenter.events.vcenter_session", _fake_session)


# ---------------------------------------------------------------------------
# collect_events — fully populated
# ---------------------------------------------------------------------------


class TestCollectEvents:
    def test_returns_event_records(self) -> None:
        ev = _make_event()
        content = _make_content(events=[ev])

        result = collect_events(content)

        assert len(result) == 1
        r = result[0]
        assert r.time == _DT_ISO
        assert r.event_type == "MagicMock"
        assert r.message == "VM powered on"
        assert r.user == "administrator@vsphere.local"
        assert r.entity == "test-vm"

    def test_multiple_events_returned(self) -> None:
        content = _make_content(events=[_make_event(), _make_event(vm_name="vm-2")])

        result = collect_events(content)

        assert len(result) == 2

    def test_empty_events_returns_empty_list(self) -> None:
        content = _make_content(events=[])

        result = collect_events(content)

        assert result == []

    def test_collector_page_size_is_set(self) -> None:
        content = _make_content(events=[])

        collect_events(content, max_count=50)

        collector = content.eventManager.CreateCollectorForEvents.return_value
        collector.SetCollectorPageSize.assert_called_once_with(50)

    def test_collector_is_always_destroyed(self) -> None:
        content = _make_content(events=[_make_event()])

        collect_events(content)

        collector = content.eventManager.CreateCollectorForEvents.return_value
        collector.DestroyCollector.assert_called_once()

    def test_collector_destroyed_even_when_page_is_none(self) -> None:
        """collector.latestPage = None must not crash, and DestroyCollector still called."""
        content = _make_content(events=[])
        content.eventManager.CreateCollectorForEvents.return_value.latestPage = None

        result = collect_events(content)

        assert result == []
        collector = content.eventManager.CreateCollectorForEvents.return_value
        collector.DestroyCollector.assert_called_once()

    def test_host_entity_fallback(self) -> None:
        """If vm is None but host.name is set, entity comes from host."""
        ev = _make_event(vm_name=None, host_name="esxi-01")
        content = _make_content(events=[ev])

        result = collect_events(content)

        assert result[0].entity == "esxi-01"

    def test_no_entity_attrs_yields_none(self) -> None:
        """An event with no vm/host/computeResource/datacenter → entity is None."""
        ev = MagicMock()
        ev.createdTime = _DT
        ev.fullFormattedMessage = "msg"
        ev.userName = "user"
        ev.vm = None
        ev.host = None
        ev.computeResource = None
        ev.datacenter = None
        content = _make_content(events=[ev])

        result = collect_events(content)

        assert result[0].entity is None

    def test_none_created_time_yields_none_time(self) -> None:
        ev = _make_event(created_time=None)
        content = _make_content(events=[ev])

        result = collect_events(content)

        assert result[0].time is None

    def test_none_username_yields_none_user(self) -> None:
        """userName=None (falsy) must stay None, not empty string."""
        ev = _make_event(user=None)
        content = _make_content(events=[ev])

        result = collect_events(content)

        assert result[0].user is None

    def test_empty_string_username_yields_none_user(self) -> None:
        """userName="" is falsy, should produce None via 'or None'."""
        ev = _make_event(user="")
        content = _make_content(events=[ev])

        result = collect_events(content)

        assert result[0].user is None

    def test_filter_spec_time_set(self) -> None:
        """The EventFilterSpec.ByTime is passed to CreateCollectorForEvents."""
        content = _make_content(events=[])

        collect_events(content, hours=6)

        content.eventManager.CreateCollectorForEvents.assert_called_once()
        spec = content.eventManager.CreateCollectorForEvents.call_args.args[0]
        assert isinstance(spec, vim.event.EventFilterSpec)
        # ByTime beginTime is timezone-aware UTC
        by_time = spec.time
        assert by_time is not None
        assert by_time.beginTime.tzinfo is not None


# ---------------------------------------------------------------------------
# collect_events — entity filter paths
# ---------------------------------------------------------------------------


class TestCollectEventsEntityFilter:
    def test_entity_filter_resolved_via_find_vm(self, monkeypatch: Any) -> None:
        """find_vm returns a real MO; ByEntity must be set without TypeError."""
        # Use a real vim.VirtualMachine MO so pyVmomi's runtime type-check on
        # ByEntity.entity (a ManagedEntity reference property) passes.
        # Route through Any to suppress pyright reportCallIssue on the constructor.
        _VM: Any = vim.VirtualMachine
        real_vm_mo = _VM("vm-ref-1", None)
        monkeypatch.setattr("vcenter.events.find_vm", lambda *a, **k: real_vm_mo)
        monkeypatch.setattr("vcenter.events.find_host", lambda *a, **k: None)
        content = _make_content(events=[])

        result = collect_events(content, entity_name="test-vm")

        assert result == []
        spec = content.eventManager.CreateCollectorForEvents.call_args.args[0]
        assert spec.entity is not None

    def test_entity_filter_resolved_via_find_host(self, monkeypatch: Any) -> None:
        """find_vm returns None; find_host returns a real MO; ByEntity is set."""
        _HS: Any = vim.HostSystem
        real_host_mo = _HS("host-ref-1", None)
        monkeypatch.setattr("vcenter.events.find_vm", lambda *a, **k: None)
        monkeypatch.setattr("vcenter.events.find_host", lambda *a, **k: real_host_mo)
        content = _make_content(events=[])

        collect_events(content, entity_name="esxi-01")

        spec = content.eventManager.CreateCollectorForEvents.call_args.args[0]
        assert spec.entity is not None

    def test_unresolvable_entity_name_does_not_set_entity_filter(self, monkeypatch: Any) -> None:
        """When both find_vm and find_host return None, spec.entity is not set."""
        monkeypatch.setattr("vcenter.events.find_vm", lambda *a, **k: None)
        monkeypatch.setattr("vcenter.events.find_host", lambda *a, **k: None)
        content = _make_content(events=[])

        collect_events(content, entity_name="does-not-exist")

        spec = content.eventManager.CreateCollectorForEvents.call_args.args[0]
        # entity attribute should not have been assigned
        assert not hasattr(spec, "entity") or spec.entity is None

    def test_no_entity_name_does_not_set_entity_filter(self) -> None:
        """No entity_name → spec.entity not set."""
        content = _make_content(events=[])

        collect_events(content)

        spec = content.eventManager.CreateCollectorForEvents.call_args.args[0]
        assert not hasattr(spec, "entity") or spec.entity is None


# ---------------------------------------------------------------------------
# collect_triggered_alarms — fully populated
# ---------------------------------------------------------------------------


class TestCollectTriggeredAlarms:
    def test_returns_alarm_records_from_host(self, monkeypatch: Any) -> None:
        a = _make_alarm_state()
        host = MagicMock()
        host.triggeredAlarmState = [a]
        _patch_all_of(monkeypatch, hosts=[host])
        content = _make_content()

        result = collect_triggered_alarms(content)

        assert len(result) == 1
        r = result[0]
        assert r.alarm == "CPU Usage Alarm"
        assert r.entity == "host-1"
        assert r.status == str(_STATUS_RED)
        assert r.time == _DT_ISO
        assert r.acknowledged is False

    def test_returns_alarm_records_from_datacenter(self, monkeypatch: Any) -> None:
        a = _make_alarm_state(alarm_name="DC Alarm", entity_name="dc-1", status=_STATUS_YELLOW)
        dc = MagicMock()
        dc.triggeredAlarmState = [a]
        _patch_all_of(monkeypatch, datacenters=[dc])
        content = _make_content()

        result = collect_triggered_alarms(content)

        assert len(result) == 1
        assert result[0].alarm == "DC Alarm"
        assert result[0].entity == "dc-1"

    def test_returns_alarm_records_from_vm(self, monkeypatch: Any) -> None:
        a = _make_alarm_state(alarm_name="VM Alarm", entity_name="vm-1", status=_STATUS_GREEN)
        vm = MagicMock()
        vm.triggeredAlarmState = [a]
        _patch_all_of(monkeypatch, vms=[vm])
        content = _make_content()

        result = collect_triggered_alarms(content)

        assert len(result) == 1
        assert result[0].alarm == "VM Alarm"

    def test_aggregates_across_entity_types(self, monkeypatch: Any) -> None:
        """Alarms from DCs + Hosts + VMs are all returned."""
        dc = MagicMock()
        dc.triggeredAlarmState = [_make_alarm_state(alarm_name="DC-A")]
        host = MagicMock()
        host.triggeredAlarmState = [_make_alarm_state(alarm_name="H-A")]
        vm = MagicMock()
        vm.triggeredAlarmState = [_make_alarm_state(alarm_name="VM-A")]
        _patch_all_of(monkeypatch, datacenters=[dc], hosts=[host], vms=[vm])
        content = _make_content()

        result = collect_triggered_alarms(content)

        assert len(result) == 3
        names = {r.alarm for r in result}
        assert names == {"DC-A", "H-A", "VM-A"}

    def test_empty_triggered_alarm_state_yields_no_records(self, monkeypatch: Any) -> None:
        host = MagicMock()
        host.triggeredAlarmState = []
        _patch_all_of(monkeypatch, hosts=[host])
        content = _make_content()

        result = collect_triggered_alarms(content)

        assert result == []

    def test_no_entities_returns_empty(self, monkeypatch: Any) -> None:
        _patch_all_of(monkeypatch)
        content = _make_content()

        result = collect_triggered_alarms(content)

        assert result == []


# ---------------------------------------------------------------------------
# collect_triggered_alarms — None / missing attribute paths
# ---------------------------------------------------------------------------


class TestCollectTriggeredAlarmsNonePaths:
    def test_no_triggered_alarm_state_attribute_yields_no_records(self, monkeypatch: Any) -> None:
        """triggeredAlarmState absent on entity — must not crash."""
        host = MagicMock()
        host.triggeredAlarmState = None
        _patch_all_of(monkeypatch, hosts=[host])
        content = _make_content()

        result = collect_triggered_alarms(content)

        assert result == []

    def test_none_alarm_mo_yields_none_alarm_name(self, monkeypatch: Any) -> None:
        a = _make_alarm_state(alarm_name=None)
        # alarm_name=None sets a.alarm = None
        host = MagicMock()
        host.triggeredAlarmState = [a]
        _patch_all_of(monkeypatch, hosts=[host])
        content = _make_content()

        result = collect_triggered_alarms(content)

        assert result[0].alarm is None

    def test_none_entity_mo_yields_none_entity(self, monkeypatch: Any) -> None:
        a = _make_alarm_state(entity_name=None)
        host = MagicMock()
        host.triggeredAlarmState = [a]
        _patch_all_of(monkeypatch, hosts=[host])
        content = _make_content()

        result = collect_triggered_alarms(content)

        assert result[0].entity is None

    def test_none_overall_status_yields_none_status(self, monkeypatch: Any) -> None:
        """overallStatus = None → status should be None (not string 'None')."""
        a = MagicMock()
        a.alarm.info.name = "test"
        a.entity.name = "ent"
        a.overallStatus = None
        a.time = _DT
        a.acknowledged = False
        host = MagicMock()
        host.triggeredAlarmState = [a]
        _patch_all_of(monkeypatch, hosts=[host])
        content = _make_content()

        result = collect_triggered_alarms(content)

        assert result[0].status is None

    def test_none_alarm_time_yields_none_time(self, monkeypatch: Any) -> None:
        a = _make_alarm_state(alarm_time=None)
        host = MagicMock()
        host.triggeredAlarmState = [a]
        _patch_all_of(monkeypatch, hosts=[host])
        content = _make_content()

        result = collect_triggered_alarms(content)

        assert result[0].time is None

    def test_none_acknowledged_yields_none(self, monkeypatch: Any) -> None:
        a = _make_alarm_state(acknowledged=None)
        host = MagicMock()
        host.triggeredAlarmState = [a]
        _patch_all_of(monkeypatch, hosts=[host])
        content = _make_content()

        result = collect_triggered_alarms(content)

        assert result[0].acknowledged is None


# ---------------------------------------------------------------------------
# collect_recent_tasks — fully populated
# ---------------------------------------------------------------------------


class TestCollectRecentTasks:
    def test_returns_task_records(self) -> None:
        t = _make_task()
        content = _make_content(tasks=[t])

        result = collect_recent_tasks(content)

        assert len(result) == 1
        r = result[0]
        assert r.name == "vim.VirtualMachine.powerOn"
        assert r.state == "success"
        assert r.entity == "test-vm"
        assert r.user == "administrator@vsphere.local"
        assert r.time == _DT_ISO

    def test_multiple_tasks_returned(self) -> None:
        content = _make_content(tasks=[_make_task(), _make_task(key="task-99")])

        result = collect_recent_tasks(content)

        assert len(result) == 2

    def test_empty_recent_tasks_returns_empty_list(self) -> None:
        content = _make_content(tasks=[])

        result = collect_recent_tasks(content)

        assert result == []

    def test_max_count_caps_results(self) -> None:
        tasks = [_make_task(key=f"task-{i}") for i in range(10)]
        content = _make_content(tasks=tasks)

        result = collect_recent_tasks(content, max_count=3)

        assert len(result) == 3

    def test_start_time_used_when_queue_time_is_none(self) -> None:
        t = _make_task(queue_time=None, start_time=_DT)
        content = _make_content(tasks=[t])

        result = collect_recent_tasks(content)

        assert result[0].time == _DT_ISO

    def test_no_recent_task_attribute_yields_empty(self) -> None:
        content = _make_content()
        content.taskManager.recentTask = None

        result = collect_recent_tasks(content)

        assert result == []

    def test_key_used_when_description_id_is_none(self) -> None:
        t = _make_task(description_id=None, key="task-fallback")
        content = _make_content(tasks=[t])

        result = collect_recent_tasks(content)

        assert result[0].name == "task-fallback"


# ---------------------------------------------------------------------------
# collect_recent_tasks — None / missing attribute paths
# ---------------------------------------------------------------------------


class TestCollectRecentTasksNonePaths:
    def test_none_info_yields_all_none_fields(self) -> None:
        t = MagicMock()
        t.info = None
        content = _make_content(tasks=[t])

        result = collect_recent_tasks(content)

        r = result[0]
        assert r.name is None
        assert r.state is None
        assert r.entity is None
        assert r.user is None
        assert r.time is None

    def test_none_state_yields_none_state(self) -> None:
        t = _make_task()
        t.info.state = None
        content = _make_content(tasks=[t])

        result = collect_recent_tasks(content)

        assert result[0].state is None

    def test_none_reason_yields_none_user(self) -> None:
        t = _make_task()
        t.info.reason = None
        content = _make_content(tasks=[t])

        result = collect_recent_tasks(content)

        assert result[0].user is None

    def test_none_queue_and_start_time_yields_none_time(self) -> None:
        t = _make_task(queue_time=None, start_time=None)
        content = _make_content(tasks=[t])

        result = collect_recent_tasks(content)

        assert result[0].time is None

    def test_none_description_id_and_key_yields_none_name(self) -> None:
        t = _make_task(description_id=None, key=None)
        content = _make_content(tasks=[t])

        result = collect_recent_tasks(content)

        assert result[0].name is None


# ---------------------------------------------------------------------------
# build_event_report — scope branching
# ---------------------------------------------------------------------------


class TestBuildEventReport:
    def _populate(self, monkeypatch: Any, content: Any) -> None:
        """Wire all_of + alarms so all sections can be populated."""
        a = _make_alarm_state()
        host = MagicMock()
        host.triggeredAlarmState = [a]
        _patch_all_of(monkeypatch, hosts=[host])

    def test_scope_all_populates_everything(self, monkeypatch: Any) -> None:
        ev = _make_event()
        tk = _make_task()
        content = _make_content(events=[ev], tasks=[tk])
        self._populate(monkeypatch, content)

        report = build_event_report(content, scope="all")

        assert len(report.events) == 1
        assert len(report.alarms) == 1
        assert len(report.tasks) == 1

    def test_scope_events_only(self, monkeypatch: Any) -> None:
        ev = _make_event()
        tk = _make_task()
        content = _make_content(events=[ev], tasks=[tk])
        self._populate(monkeypatch, content)

        report = build_event_report(content, scope="events")

        assert len(report.events) == 1
        assert report.alarms == []
        assert report.tasks == []

    def test_scope_alarms_only(self, monkeypatch: Any) -> None:
        ev = _make_event()
        tk = _make_task()
        content = _make_content(events=[ev], tasks=[tk])
        self._populate(monkeypatch, content)

        report = build_event_report(content, scope="alarms")

        assert report.events == []
        assert len(report.alarms) == 1
        assert report.tasks == []

    def test_scope_tasks_only(self, monkeypatch: Any) -> None:
        ev = _make_event()
        tk = _make_task()
        content = _make_content(events=[ev], tasks=[tk])
        self._populate(monkeypatch, content)

        report = build_event_report(content, scope="tasks")

        assert report.events == []
        assert report.alarms == []
        assert len(report.tasks) == 1

    def test_invalid_scope_raises_value_error(self, monkeypatch: Any) -> None:
        _patch_all_of(monkeypatch)
        content = _make_content()

        with pytest.raises(ValueError, match="Invalid scope"):
            build_event_report(content, scope="garbage")

    def test_default_scope_is_all(self, monkeypatch: Any) -> None:
        ev = _make_event()
        tk = _make_task()
        content = _make_content(events=[ev], tasks=[tk])
        self._populate(monkeypatch, content)

        report = build_event_report(content)

        assert len(report.events) == 1
        assert len(report.alarms) == 1
        assert len(report.tasks) == 1

    def test_hours_and_max_count_are_passed(self, monkeypatch: Any) -> None:
        """Ensure keyword args flow through build_event_report → collect_events."""
        _patch_all_of(monkeypatch)
        content = _make_content(events=[])

        build_event_report(content, scope="events", hours=6, max_count=20)

        collector = content.eventManager.CreateCollectorForEvents.return_value
        collector.SetCollectorPageSize.assert_called_once_with(20)


# ---------------------------------------------------------------------------
# Frozen dataclass invariants
# ---------------------------------------------------------------------------


class TestFrozenDataclasses:
    def test_event_record_is_frozen(self) -> None:
        r = EventRecord(time=None, event_type="X", message=None, user=None, entity=None)
        with pytest.raises((TypeError, AttributeError)):
            r.event_type = "Y"

    def test_alarm_record_is_frozen(self) -> None:
        r = AlarmRecord(alarm=None, entity=None, status=None, time=None, acknowledged=None)
        with pytest.raises((TypeError, AttributeError)):
            r.alarm = "Y"

    def test_task_record_is_frozen(self) -> None:
        r = TaskRecord(name=None, state=None, entity=None, user=None, time=None)
        with pytest.raises((TypeError, AttributeError)):
            r.name = "Y"

    def test_event_report_is_frozen(self) -> None:
        r = EventReport(events=[], alarms=[], tasks=[])
        with pytest.raises((TypeError, AttributeError)):
            r.events = []


# ---------------------------------------------------------------------------
# _render_human — output format
# ---------------------------------------------------------------------------


class TestRenderHuman:
    def _full_report(self) -> EventReport:
        return EventReport(
            events=[
                EventRecord(
                    time=_DT_ISO,
                    event_type="VmPoweredOnEvent",
                    message="VM powered on",
                    user="admin",
                    entity="vm-1",
                )
            ],
            alarms=[
                AlarmRecord(
                    alarm="CPU Alarm",
                    entity="host-1",
                    status="red",
                    time=_DT_ISO,
                    acknowledged=False,
                )
            ],
            tasks=[
                TaskRecord(
                    name="vim.VirtualMachine.powerOn",
                    state="success",
                    entity="vm-1",
                    user="admin",
                    time=_DT_ISO,
                )
            ],
        )

    def test_event_type_in_output(self) -> None:
        out = _render_human(self._full_report())
        assert "VmPoweredOnEvent" in out

    def test_alarm_name_in_output(self) -> None:
        out = _render_human(self._full_report())
        assert "CPU Alarm" in out

    def test_task_name_in_output(self) -> None:
        out = _render_human(self._full_report())
        assert "vim.VirtualMachine.powerOn" in out

    def test_section_headers_present(self) -> None:
        out = _render_human(self._full_report())
        assert "Events" in out
        assert "Triggered Alarms" in out
        assert "Recent Tasks" in out

    def test_none_fields_render_as_dash(self) -> None:
        report = EventReport(
            events=[EventRecord(time=None, event_type="X", message=None, user=None, entity=None)],
            alarms=[],
            tasks=[],
        )
        out = _render_human(report)
        assert "-" in out

    def test_empty_report_yields_no_items_message(self) -> None:
        report = EventReport(events=[], alarms=[], tasks=[])
        out = _render_human(report)
        assert "no items" in out.lower()

    def test_only_events_section_present(self) -> None:
        report = EventReport(
            events=[EventRecord(time=_DT_ISO, event_type="X", message="m", user="u", entity="e")],
            alarms=[],
            tasks=[],
        )
        out = _render_human(report)
        assert "Events" in out
        assert "Triggered Alarms" not in out
        assert "Recent Tasks" not in out

    def test_only_alarms_section_present(self) -> None:
        report = EventReport(
            events=[],
            alarms=[AlarmRecord(alarm="A", entity="e", status="red", time=None, acknowledged=True)],
            tasks=[],
        )
        out = _render_human(report)
        assert "Events" not in out
        assert "Triggered Alarms" in out
        assert "Recent Tasks" not in out

    def test_only_tasks_section_present(self) -> None:
        report = EventReport(
            events=[],
            alarms=[],
            tasks=[TaskRecord(name="powerOn", state="running", entity="v", user="u", time=None)],
        )
        out = _render_human(report)
        assert "Events" not in out
        assert "Triggered Alarms" not in out
        assert "Recent Tasks" in out

    def test_acknowledged_true_rendered(self) -> None:
        report = EventReport(
            events=[],
            alarms=[AlarmRecord(alarm="A", entity="e", status="red", time=None, acknowledged=True)],
            tasks=[],
        )
        out = _render_human(report)
        assert "True" in out


# ---------------------------------------------------------------------------
# _main CLI — JSON output
# ---------------------------------------------------------------------------


class TestMainJson:
    def _wire(self, monkeypatch: Any) -> None:
        a = _make_alarm_state()
        host = MagicMock()
        host.triggeredAlarmState = [a]
        _patch_all_of(monkeypatch, hosts=[host])

        ev = _make_event()
        tk = _make_task()
        content = _make_content(events=[ev], tasks=[tk])

        si = MagicMock(name="si")
        si.RetrieveContent.return_value = content
        _make_session_patch(monkeypatch, si)

    def test_json_output_is_valid_json(self, monkeypatch: Any, capsys: Any) -> None:
        self._wire(monkeypatch)

        rc = _main(["--json"])

        assert rc == 0
        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert isinstance(parsed, dict)

    def test_json_has_expected_top_level_keys(self, monkeypatch: Any, capsys: Any) -> None:
        self._wire(monkeypatch)

        _main(["--json"])

        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert set(parsed.keys()) == {"events", "alarms", "tasks"}

    def test_json_events_populated(self, monkeypatch: Any, capsys: Any) -> None:
        self._wire(monkeypatch)

        _main(["--json"])

        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert len(parsed["events"]) == 1
        assert parsed["events"][0]["entity"] == "test-vm"

    def test_json_scope_events_only(self, monkeypatch: Any, capsys: Any) -> None:
        self._wire(monkeypatch)

        _main(["--scope", "events", "--json"])

        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert len(parsed["events"]) == 1
        assert parsed["alarms"] == []
        assert parsed["tasks"] == []

    def test_json_sorted_keys(self, monkeypatch: Any, capsys: Any) -> None:
        self._wire(monkeypatch)

        _main(["--json"])

        out = capsys.readouterr().out
        reparsed = json.dumps(json.loads(out), sort_keys=True)
        assert out.strip() == reparsed.strip()

    def test_returns_zero_exit_code(self, monkeypatch: Any) -> None:
        self._wire(monkeypatch)

        rc = _main(["--json"])

        assert rc == 0


# ---------------------------------------------------------------------------
# _main CLI — human output
# ---------------------------------------------------------------------------


class TestMainHuman:
    def _wire(self, monkeypatch: Any) -> None:
        a = _make_alarm_state()
        host = MagicMock()
        host.triggeredAlarmState = [a]
        _patch_all_of(monkeypatch, hosts=[host])

        ev = _make_event()
        tk = _make_task()
        content = _make_content(events=[ev], tasks=[tk])

        si = MagicMock(name="si")
        si.RetrieveContent.return_value = content
        _make_session_patch(monkeypatch, si)

    def test_human_output_contains_event_type(self, monkeypatch: Any, capsys: Any) -> None:
        self._wire(monkeypatch)
        _main([])
        assert "MagicMock" in capsys.readouterr().out

    def test_human_output_contains_alarm_name(self, monkeypatch: Any, capsys: Any) -> None:
        self._wire(monkeypatch)
        _main([])
        assert "CPU Usage Alarm" in capsys.readouterr().out

    def test_human_output_contains_task_name(self, monkeypatch: Any, capsys: Any) -> None:
        self._wire(monkeypatch)
        _main([])
        assert "vim.VirtualMachine.powerOn" in capsys.readouterr().out

    def test_returns_zero_exit_code(self, monkeypatch: Any) -> None:
        self._wire(monkeypatch)
        assert _main([]) == 0

    def test_scope_flag_passed_through(self, monkeypatch: Any, capsys: Any) -> None:
        self._wire(monkeypatch)
        _main(["--scope", "alarms"])
        out = capsys.readouterr().out
        assert "CPU Usage Alarm" in out
        assert "Events" not in out


# ---------------------------------------------------------------------------
# _main CLI — argument parsing
# ---------------------------------------------------------------------------


class TestMainArgParsing:
    def test_invalid_scope_exits_nonzero(self, monkeypatch: Any) -> None:
        _patch_all_of(monkeypatch)
        si = MagicMock()
        si.RetrieveContent.return_value = _make_content()
        _make_session_patch(monkeypatch, si)

        with pytest.raises(SystemExit) as exc_info:
            _main(["--scope", "invalid"])

        assert exc_info.value.code != 0

    def test_hours_flag_accepted(self, monkeypatch: Any) -> None:
        _patch_all_of(monkeypatch)
        content = _make_content(events=[])
        si = MagicMock()
        si.RetrieveContent.return_value = content
        _make_session_patch(monkeypatch, si)

        rc = _main(["--scope", "events", "--hours", "6"])

        assert rc == 0

    def test_max_flag_accepted(self, monkeypatch: Any) -> None:
        _patch_all_of(monkeypatch)
        content = _make_content(events=[])
        si = MagicMock()
        si.RetrieveContent.return_value = content
        _make_session_patch(monkeypatch, si)

        rc = _main(["--scope", "events", "--max", "50"])

        assert rc == 0
        collector = content.eventManager.CreateCollectorForEvents.return_value
        collector.SetCollectorPageSize.assert_called_once_with(50)

    def test_entity_flag_accepted(self, monkeypatch: Any) -> None:
        _patch_all_of(monkeypatch)
        monkeypatch.setattr("vcenter.events.find_vm", lambda *a, **k: None)
        monkeypatch.setattr("vcenter.events.find_host", lambda *a, **k: None)
        content = _make_content(events=[])
        si = MagicMock()
        si.RetrieveContent.return_value = content
        _make_session_patch(monkeypatch, si)

        rc = _main(["--scope", "events", "--entity", "test-vm"])

        assert rc == 0

    def test_default_scope_is_all(self, monkeypatch: Any, capsys: Any) -> None:
        a = _make_alarm_state()
        host = MagicMock()
        host.triggeredAlarmState = [a]
        _patch_all_of(monkeypatch, hosts=[host])

        content = _make_content(events=[_make_event()], tasks=[_make_task()])
        si = MagicMock()
        si.RetrieveContent.return_value = content
        _make_session_patch(monkeypatch, si)

        _main([])

        out = capsys.readouterr().out
        assert "Events" in out
        assert "Triggered Alarms" in out
        assert "Recent Tasks" in out


# ---------------------------------------------------------------------------
# dataclasses.asdict round-trip (JSON serialisation fidelity)
# ---------------------------------------------------------------------------


class TestAsdictRoundTrip:
    def test_event_record_asdict_fields(self) -> None:
        r = EventRecord(
            time=_DT_ISO,
            event_type="VmPoweredOnEvent",
            message="m",
            user="u",
            entity="e",
        )
        d = dataclasses.asdict(r)
        assert d["time"] == _DT_ISO
        assert d["event_type"] == "VmPoweredOnEvent"
        assert d["message"] == "m"
        assert d["user"] == "u"
        assert d["entity"] == "e"

    def test_alarm_record_asdict_fields(self) -> None:
        r = AlarmRecord(alarm="A", entity="e", status="red", time=_DT_ISO, acknowledged=True)
        d = dataclasses.asdict(r)
        assert d["alarm"] == "A"
        assert d["status"] == "red"
        assert d["acknowledged"] is True

    def test_task_record_asdict_fields(self) -> None:
        r = TaskRecord(name="powerOn", state="success", entity="vm", user="admin", time=_DT_ISO)
        d = dataclasses.asdict(r)
        assert d["name"] == "powerOn"
        assert d["state"] == "success"

    def test_event_report_asdict_nested(self) -> None:
        report = EventReport(
            events=[EventRecord(time=None, event_type="X", message=None, user=None, entity=None)],
            alarms=[],
            tasks=[],
        )
        d = dataclasses.asdict(report)
        assert d["events"][0]["event_type"] == "X"
        assert d["alarms"] == []
        assert d["tasks"] == []

    def test_json_roundtrip_none_values(self) -> None:
        report = EventReport(
            events=[EventRecord(time=None, event_type="X", message=None, user=None, entity=None)],
            alarms=[],
            tasks=[],
        )
        serialised = json.dumps(dataclasses.asdict(report), sort_keys=True, default=str)
        parsed = json.loads(serialised)
        assert parsed["events"][0]["time"] is None
        assert parsed["events"][0]["message"] is None
