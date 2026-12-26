"""Hermetic tests for vcenter.snapshot — no live vCenter required.

Coverage target: ≥95% of vcenter/snapshot.py.

Patch targets (module-level):
  vcenter.snapshot.find_vm
  vcenter.snapshot.run_task
  vcenter.snapshot.vcenter_session  (for _main tests only)
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, PropertyMock

import pytest
from pyVmomi import vim

from vcenter.snapshot import (
    VLCM_DESC_PREFIX,
    SnapshotInfo,
    SnapshotListResult,
    _build_prune_plan,
    _main,
    classify_snapshots,
    cleanup_vlcm_selective,
    cleanup_vlcm_snapshots,
    create_snapshot,
    delete_all_snapshots,
    delete_snapshot,
    find_snapshot_by_name,
    list_snapshots,
    prune,
    revert_snapshot,
)

_VLCM = VLCM_DESC_PREFIX + " at 2026-01-01"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_snapshot_tree(name: str, desc: str = "") -> MagicMock:
    """Build a fake snapshot tree node using spec=vim.vm.SnapshotTree."""
    node = MagicMock(spec=vim.vm.SnapshotTree)
    node.name = name
    node.description = desc
    node.createTime = datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
    node.state = "poweredOn"
    node.childSnapshotList = []
    node.snapshot = MagicMock()  # the vim.vm.Snapshot MO
    return node


def _make_snapshot_tree_str_time(name: str) -> MagicMock:
    """Snapshot node whose createTime is a plain string (non-datetime fallback path)."""
    node = MagicMock(spec=vim.vm.SnapshotTree)
    node.name = name
    node.description = ""
    node.createTime = "2024-01-01T12:00:00"  # plain string, no astimezone
    node.state = "poweredOn"
    node.childSnapshotList = []
    node.snapshot = MagicMock()
    return node


def _make_snapshot_tree_broken_time(name: str) -> MagicMock:
    """Snapshot node whose createTime access raises (except→'unknown' path)."""
    node = MagicMock(spec=vim.vm.SnapshotTree)
    node.name = name
    node.description = ""
    type(node).createTime = PropertyMock(side_effect=RuntimeError("no time"))
    node.state = "poweredOn"
    node.childSnapshotList = []
    node.snapshot = MagicMock()
    return node


def _make_vm_si(
    *, has_snapshots: bool = True, tools_running: bool = True
) -> tuple[MagicMock, MagicMock, MagicMock]:
    si = MagicMock()
    content = MagicMock()
    si.RetrieveContent.return_value = content

    vm = MagicMock()
    vm.guest.toolsRunningStatus = "guestToolsRunning" if tools_running else "guestToolsNotRunning"

    if has_snapshots:
        snap1 = _make_snapshot_tree("snap1")
        snap2 = _make_snapshot_tree("snap2")
        child = _make_snapshot_tree("child-of-snap1")
        snap1.childSnapshotList = [child]
        snap_info = MagicMock()
        snap_info.rootSnapshotList = [snap1, snap2]
        vm.snapshot = snap_info
    else:
        vm.snapshot = None

    return si, content, vm


_vim_any: Any = vim  # pyVmomi DataObject kwargs ctors are untyped in stubs


def _revert_world(
    monkeypatch: pytest.MonkeyPatch,
    *,
    pre_current: str | None,
    post_current: str | None,
    pre_power: str,
    post_power: str,
    node_state: str = "poweredOff",
) -> tuple[MagicMock, vim.vm.Snapshot]:
    """Real pyVmomi DataObjects/MoRefs; only the VM MO and the snapshot MO stub are mocked.

    run_task is stubbed with a side effect that applies the "after" world to the same
    VM (pyVmomi properties fetch live), so the post-task currentSnapshot is a DISTINCT
    vim.vm.Snapshot instance (same moId when it should match).
    """
    stub = MagicMock()
    stub.InvokeMethod.return_value = MagicMock(name="task")
    target = vim.vm.Snapshot("snapshot-101", stub=stub)
    tree = _vim_any.vm.SnapshotTree(
        name="snap1", snapshot=target, state=node_state, childSnapshotList=[]
    )

    def _info(moid: str | None) -> vim.vm.SnapshotInfo:
        cur = vim.vm.Snapshot(moid, stub=MagicMock()) if moid else None
        return _vim_any.vm.SnapshotInfo(currentSnapshot=cur, rootSnapshotList=[tree])

    vm = MagicMock()  # vim.VirtualMachine ManagedObject
    vm.snapshot = _info(pre_current)
    vm.runtime = _vim_any.vm.RuntimeInfo(powerState=pre_power)

    def _apply(task: object, timeout: float = 0) -> None:
        vm.snapshot = _info(post_current)
        vm.runtime = _vim_any.vm.RuntimeInfo(powerState=post_power)

    monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
    monkeypatch.setattr("vcenter.snapshot.run_task", MagicMock(side_effect=_apply))
    return vm, target


# ---------------------------------------------------------------------------
# Tests: find_snapshot_by_name
# ---------------------------------------------------------------------------


class TestFindSnapshotByName:
    def test_finds_root_level(self) -> None:
        root = _make_snapshot_tree("snap1")
        result = find_snapshot_by_name([root], "snap1")
        assert result is root

    def test_finds_nested(self) -> None:
        child = _make_snapshot_tree("child")
        parent = _make_snapshot_tree("parent")
        parent.childSnapshotList = [child]
        result = find_snapshot_by_name([parent], "child")
        assert result is child

    def test_returns_none_when_missing(self) -> None:
        root = _make_snapshot_tree("snap1")
        result = find_snapshot_by_name([root], "notexist")
        assert result is None

    def test_empty_list(self) -> None:
        assert find_snapshot_by_name([], "any") is None

    def test_multiple_roots(self) -> None:
        s1 = _make_snapshot_tree("s1")
        s2 = _make_snapshot_tree("s2")
        assert find_snapshot_by_name([s1, s2], "s2") is s2

    def test_deeply_nested(self) -> None:
        leaf = _make_snapshot_tree("leaf")
        mid = _make_snapshot_tree("mid")
        mid.childSnapshotList = [leaf]
        root = _make_snapshot_tree("root")
        root.childSnapshotList = [mid]
        assert find_snapshot_by_name([root], "leaf") is leaf

    def test_returns_first_match_multiple_roots(self) -> None:
        s1 = _make_snapshot_tree("dupe")
        s2 = _make_snapshot_tree("dupe")
        result = find_snapshot_by_name([s1, s2], "dupe")
        assert result is s1


# ---------------------------------------------------------------------------
# Tests: SnapshotInfo frozen dataclass
# ---------------------------------------------------------------------------


class TestSnapshotInfo:
    def test_frozen(self) -> None:
        s = SnapshotInfo(
            name="s",
            description="d",
            created_time="2024-01-01T00:00:00+00:00",
            state="poweredOn",
            level=0,
        )
        with pytest.raises((TypeError, AttributeError)):
            s.name = "other"  # type: ignore[misc]

    def test_fields_accessible(self) -> None:
        s = SnapshotInfo(
            name="snap",
            description="my desc",
            created_time="2024-01-01T00:00:00+00:00",
            state="poweredOff",
            level=2,
        )
        assert s.name == "snap"
        assert s.description == "my desc"
        assert s.level == 2
        assert s.state == "poweredOff"


# ---------------------------------------------------------------------------
# Tests: _walk_tree (createTime variations)
# ---------------------------------------------------------------------------


class TestWalkTree:
    def test_str_createtime_used_as_str(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si(has_snapshots=False)
        # Manually build a tree with a plain-string createTime
        node = _make_snapshot_tree_str_time("snap-str")
        snap_info = MagicMock()
        snap_info.rootSnapshotList = [node]
        vm.snapshot = snap_info
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        result = list_snapshots(si, "vm1")
        assert result.snapshots[0].created_time == "2024-01-01T12:00:00"

    def test_broken_createtime_yields_unknown(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si(has_snapshots=False)
        node = _make_snapshot_tree_broken_time("snap-broken")
        snap_info = MagicMock()
        snap_info.rootSnapshotList = [node]
        vm.snapshot = snap_info
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        result = list_snapshots(si, "vm1")
        assert result.snapshots[0].created_time == "unknown"


# ---------------------------------------------------------------------------
# Tests: list_snapshots
# ---------------------------------------------------------------------------


class TestListSnapshots:
    def test_returns_snapshot_list(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si(has_snapshots=True)
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        result = list_snapshots(si, "vm1")
        assert isinstance(result, SnapshotListResult)
        assert result.dry_run is False
        assert result.name == "vm1"
        # snap1, child-of-snap1, snap2
        assert len(result.snapshots) == 3

    def test_tree_levels_correct(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si(has_snapshots=True)
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        result = list_snapshots(si, "vm1")
        levels = [s.level for s in result.snapshots]
        assert levels[0] == 0  # snap1
        assert levels[1] == 1  # child-of-snap1
        assert levels[2] == 0  # snap2

    def test_names_in_order(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si(has_snapshots=True)
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        result = list_snapshots(si, "vm1")
        names = [s.name for s in result.snapshots]
        assert names == ["snap1", "child-of-snap1", "snap2"]

    def test_created_time_is_iso_utc(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si(has_snapshots=True)
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        result = list_snapshots(si, "vm1")
        ct = result.snapshots[0].created_time
        assert "+00:00" in ct or "Z" in ct or "UTC" in ct

    def test_empty_when_no_snapshots(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si(has_snapshots=False)
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        result = list_snapshots(si, "vm1")
        assert result.snapshots == ()

    def test_vm_not_found(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: None)
        with pytest.raises(ValueError, match="not found"):
            list_snapshots(si, "missing")


# ---------------------------------------------------------------------------
# Tests: create_snapshot
# ---------------------------------------------------------------------------


class TestCreateSnapshot:
    def test_dryrun_returns_dry_run_true(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        result = create_snapshot(si, "vm1", "my-snap")
        assert result.dry_run is True
        assert result.applied is False
        assert result.snap_name == "my-snap"
        vm.CreateSnapshot_Task.assert_not_called()

    def test_submit_calls_task(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.snapshot.run_task", MagicMock())
        result = create_snapshot(si, "vm1", "my-snap", submit=True)
        vm.CreateSnapshot_Task.assert_called_once_with(
            name="my-snap", description="", memory=False, quiesce=False
        )
        assert result.applied is True
        assert result.dry_run is False

    def test_submit_with_all_flags(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """description + memory propagate to the task call.

        NOTE: memory and quiesce cannot both be True (see
        test_memory_and_quiesce_both_true_raises), which validation rejects.
        """
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.snapshot.run_task", MagicMock())
        create_snapshot(
            si, "vm1", "my-snap", description="desc", memory=True, quiesce=False, submit=True
        )
        vm.CreateSnapshot_Task.assert_called_once_with(
            name="my-snap", description="desc", memory=True, quiesce=False
        )

    def test_quiesce_requires_tools_running(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si(tools_running=False)
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        with pytest.raises(ValueError, match="VMware Tools not running"):
            create_snapshot(si, "vm1", "snap", quiesce=True)

    def test_quiesce_dryrun_also_checks_tools(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si(tools_running=False)
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        with pytest.raises(ValueError, match="VMware Tools not running"):
            create_snapshot(si, "vm1", "snap", quiesce=True, submit=False)

    def test_task_fault_raises_value_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.snapshot.run_task", MagicMock(side_effect=Exception("fault")))
        with pytest.raises(ValueError, match="fault"):
            create_snapshot(si, "vm1", "snap", submit=True)

    def test_vm_not_found(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: None)
        with pytest.raises(ValueError, match="not found"):
            create_snapshot(si, "missing", "snap")

    def test_custom_timeout_passed_to_run_task(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        rt = MagicMock()
        monkeypatch.setattr("vcenter.snapshot.run_task", rt)
        create_snapshot(si, "vm1", "snap", submit=True, timeout=30.0)
        rt.assert_called_once_with(vm.CreateSnapshot_Task.return_value, timeout=30.0)

    # -- Idempotent create (name-collision skip) -----------------------------

    def test_dryrun_skips_when_name_already_exists(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A same-named snapshot already exists (fixture has 'snap1') -> skip."""
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        result = create_snapshot(si, "vm1", "snap1")
        assert result.applied is False
        assert result.dry_run is True
        vm.CreateSnapshot_Task.assert_not_called()

    def test_submit_skips_when_name_already_exists(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Even with submit=True, a name collision is a genuine no-op."""
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.snapshot.run_task", MagicMock())
        result = create_snapshot(si, "vm1", "child-of-snap1", submit=True)
        assert result.applied is False
        assert result.dry_run is False
        vm.CreateSnapshot_Task.assert_not_called()

    def test_submit_creates_when_name_is_new(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Regression pin: a non-matching name still proceeds to CreateSnapshot_Task."""
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.snapshot.run_task", MagicMock())
        result = create_snapshot(si, "vm1", "brand-new", submit=True)
        assert result.applied is True
        vm.CreateSnapshot_Task.assert_called_once_with(
            name="brand-new", description="", memory=False, quiesce=False
        )

    def test_memory_and_quiesce_both_true_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si(tools_running=False)
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        with pytest.raises(ValueError, match="memory.*quiesce|quiesce.*memory"):
            create_snapshot(si, "vm1", "snap", memory=True, quiesce=True)
        # Fires before the Tools-running precondition (tools_running=False above
        # would otherwise raise a different ValueError first).
        vm.CreateSnapshot_Task.assert_not_called()


# ---------------------------------------------------------------------------
# Tests: _build_prune_plan (pure planner)
# ---------------------------------------------------------------------------


def _info(name: str, level: int, *, days_old: int, desc: str = "") -> SnapshotInfo:
    created = datetime.now(UTC) - timedelta(days=days_old)
    return SnapshotInfo(
        name=name,
        description=desc,
        created_time=created.isoformat(),
        state="poweredOn",
        level=level,
    )


class TestBuildPrunePlan:
    def test_days_selects_older_than_n(self) -> None:
        infos = (
            _info("old1", 0, days_old=10),
            _info("new1", 0, days_old=1),
            _info("old2", 0, days_old=30),
        )
        plan = _build_prune_plan(infos, days=5)
        names = {e.info.name for e in plan}
        assert names == {"old1", "old2"}

    def test_keep_keeps_n_newest(self) -> None:
        infos = (
            _info("newest", 0, days_old=1),
            _info("middle", 0, days_old=5),
            _info("oldest", 0, days_old=10),
        )
        plan = _build_prune_plan(infos, keep=1)
        names = {e.info.name for e in plan}
        assert names == {"middle", "oldest"}

    def test_days_and_keep_both_set_raises(self) -> None:
        with pytest.raises(ValueError, match="mutually exclusive"):
            _build_prune_plan((), days=5, keep=2)

    def test_neither_set_returns_empty_plan(self) -> None:
        infos = (_info("snap1", 0, days_old=10),)
        plan = _build_prune_plan(infos, days=None, keep=None)
        assert plan == ()

    def test_leaf_first_ordering_and_remove_children(self) -> None:
        # snap1 (level 0, old) -> child-of-snap1 (level 1, old); snap2 (level 0, old)
        infos = (
            _info("snap1", 0, days_old=10),
            _info("child-of-snap1", 1, days_old=10),
            _info("snap2", 0, days_old=10),
        )
        plan = _build_prune_plan(infos, days=1)
        # leaf-first: child-of-snap1 before snap1; snap2 can be anywhere relative
        names_in_order = [e.info.name for e in plan]
        assert names_in_order.index("child-of-snap1") < names_in_order.index("snap1")
        # snap1's only descendant (child-of-snap1) is also removed -> removeChildren=True
        snap1_entry = next(e for e in plan if e.info.name == "snap1")
        assert snap1_entry.remove_children is True
        # snap2 is a leaf -> removeChildren=False
        snap2_entry = next(e for e in plan if e.info.name == "snap2")
        assert snap2_entry.remove_children is False

    def test_parent_removed_child_kept_yields_remove_children_false(self) -> None:
        # snap1 (old, candidate) has child-of-snap1 (new, NOT a candidate under --days).
        infos = (
            _info("snap1", 0, days_old=10),
            _info("child-of-snap1", 1, days_old=0),
        )
        plan = _build_prune_plan(infos, days=5)
        names = {e.info.name for e in plan}
        assert names == {"snap1"}
        snap1_entry = next(e for e in plan if e.info.name == "snap1")
        assert snap1_entry.remove_children is False


# ---------------------------------------------------------------------------
# Tests: prune() public function
# ---------------------------------------------------------------------------


class TestPrune:
    def test_dryrun_does_not_call_remove_snapshot_task(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        result = prune(si, "vm1", keep=0)
        assert result.dry_run is True
        assert result.applied is False
        for node in vm.snapshot.rootSnapshotList:
            node.snapshot.RemoveSnapshot_Task.assert_not_called()
            for child in node.childSnapshotList:
                child.snapshot.RemoveSnapshot_Task.assert_not_called()

    def test_submit_calls_remove_snapshot_task_leaf_first(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        rt = MagicMock()
        monkeypatch.setattr("vcenter.snapshot.run_task", rt)
        result = prune(si, "vm1", keep=0, submit=True)
        assert result.applied is True
        # All 3 fixture snapshots (snap1, child-of-snap1, snap2) are pruned under keep=0.
        assert set(result.removed) == {"snap1", "child-of-snap1", "snap2"}
        assert rt.call_count == 3

    def test_vm_not_found_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: None)
        with pytest.raises(ValueError, match="not found"):
            prune(si, "missing", keep=1)

    def test_both_days_and_keep_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        with pytest.raises(ValueError, match="mutually exclusive"):
            prune(si, "vm1", days=5, keep=2)

    def test_negative_keep_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        with pytest.raises(ValueError, match=r"--keep must be >= 0"):
            prune(si, "vm1", keep=-1)

    def test_vanished_node_not_overreported_as_removed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A planned entry that vanishes mid-submit must not appear in
        the reported `removed` tuple, and `remaining` must come from a live
        re-read, not from `len(infos) - len(removed_names)` arithmetic on the
        pre-computed plan."""
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.snapshot.run_task", MagicMock())

        # child-of-snap1 "vanishes" (simulating removal as a side effect of an
        # earlier removeChildren=True call in the same submit loop) — only
        # snap1 and snap2 are still findable by name when the loop looks them up.
        real_find = find_snapshot_by_name

        def _find_with_one_vanished(root_list: list, name: str) -> object | None:
            if name == "child-of-snap1":
                return None
            return real_find(root_list, name)

        monkeypatch.setattr("vcenter.snapshot.find_snapshot_by_name", _find_with_one_vanished)
        # Live re-read after submit reports 1 snapshot left (not derivable from
        # the plan's own arithmetic) — proves remaining comes from the re-read.
        monkeypatch.setattr("vcenter.snapshot._remaining_snapshots", lambda c, n: 1)

        result = prune(si, "vm1", keep=0, submit=True)

        assert "child-of-snap1" not in result.removed
        assert set(result.removed) == {"snap1", "snap2"}
        assert result.remaining == 1
        assert result.applied is True


# ---------------------------------------------------------------------------
# Tests: revert_snapshot
# ---------------------------------------------------------------------------


class TestRevertSnapshot:
    def test_dryrun_returns_dry_run_true(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        result = revert_snapshot(si, "vm1", "snap1")
        assert result.dry_run is True
        assert result.applied is False

    def test_submit_calls_revert_task(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _, target = _revert_world(
            monkeypatch,
            pre_current="snapshot-202",
            post_current="snapshot-101",
            pre_power="poweredOn",
            post_power="poweredOff",
        )
        result = revert_snapshot(MagicMock(), "vm1", "snap1", submit=True)
        assert result.applied is True
        assert target._stub.InvokeMethod.call_count == 1
        assert target._stub.InvokeMethod.call_args.args[2] == [None, False]

    def test_snapshot_not_found_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        with pytest.raises(ValueError, match="not found"):
            revert_snapshot(si, "vm1", "nonexistent")

    def test_no_snapshots_raises_not_found(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si(has_snapshots=False)
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        with pytest.raises(ValueError, match="not found"):
            revert_snapshot(si, "vm1", "snap1")

    def test_suppress_power_on_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _, target = _revert_world(
            monkeypatch,
            pre_current="snapshot-202",
            post_current="snapshot-101",
            pre_power="poweredOn",
            post_power="poweredOff",
        )
        revert_snapshot(MagicMock(), "vm1", "snap1", suppress_power_on=True, submit=True)
        assert target._stub.InvokeMethod.call_args.args[2] == [None, True]

    def test_vm_not_found(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: None)
        with pytest.raises(ValueError, match="not found"):
            revert_snapshot(si, "missing", "snap1")

    def test_task_fault_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        monkeypatch.setattr(
            "vcenter.snapshot.run_task",
            MagicMock(side_effect=Exception("RevertFault")),
        )
        with pytest.raises(ValueError, match="RevertFault"):
            revert_snapshot(si, "vm1", "snap1", submit=True)

    # -----------------------------------------------------------------------
    # Verification by currentSnapshot + power state: a revert rewinds
    # config, so config.changeVersion can equal or precede the pre-attempt value.
    # -----------------------------------------------------------------------

    def test_revert_distinct_moref_instance_and_power_change_succeeds(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """poweredOn -> poweredOff after revert; post currentSnapshot is a distinct
        vim.vm.Snapshot instance with the same moId (kills an `is not` mutant)."""
        vm, target = _revert_world(
            monkeypatch,
            pre_current="snapshot-202",
            post_current="snapshot-101",
            pre_power="poweredOn",
            post_power="poweredOff",
        )
        with caplog.at_level("WARNING", logger="vcenter.snapshot"):
            result = revert_snapshot(MagicMock(), "vm1", "snap1", submit=True)
        assert result.applied is True
        assert vm.snapshot.currentSnapshot is not target
        assert target._stub.InvokeMethod.call_count == 1
        assert "independently confirmed" not in caplog.text

    def test_revert_target_already_current_but_stayed_on_refuses(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Silent no-op: target already current, VM still poweredOn although the
        snapshot state is poweredOff. Must refuse, without re-issue."""
        _, target = _revert_world(
            monkeypatch,
            pre_current="snapshot-101",
            post_current="snapshot-101",
            pre_power="poweredOn",
            post_power="poweredOn",
        )
        with pytest.raises(ValueError, match="power state"):
            revert_snapshot(MagicMock(), "vm1", "snap1", submit=True)
        assert target._stub.InvokeMethod.call_count == 1

    def test_revert_task_success_but_current_not_target_refuses_without_reissue(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, target = _revert_world(
            monkeypatch,
            pre_current="snapshot-202",
            post_current="snapshot-202",
            pre_power="poweredOn",
            post_power="poweredOff",
        )
        with pytest.raises(ValueError, match="currentSnapshot"):
            revert_snapshot(MagicMock(), "vm1", "snap1", submit=True)
        assert target._stub.InvokeMethod.call_count == 1

    def test_revert_no_current_snapshot_after_refuses(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _revert_world(
            monkeypatch,
            pre_current="snapshot-202",
            post_current=None,
            pre_power="poweredOn",
            post_power="poweredOff",
        )
        with pytest.raises(ValueError, match="currentSnapshot"):
            revert_snapshot(MagicMock(), "vm1", "snap1", submit=True)

    def test_revert_snapshot_info_missing_after_refuses_clearly(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        vm, _ = _revert_world(
            monkeypatch,
            pre_current="snapshot-202",
            post_current="snapshot-101",
            pre_power="poweredOn",
            post_power="poweredOff",
        )

        def _drop(task: object, timeout: float = 0) -> None:
            vm.snapshot = None

        monkeypatch.setattr("vcenter.snapshot.run_task", MagicMock(side_effect=_drop))
        with pytest.raises(ValueError, match="no snapshot info"):
            revert_snapshot(MagicMock(), "vm1", "snap1", submit=True)

    def test_revert_suppress_power_on_skips_power_check(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Snapshot taken poweredOn, revert with suppress_power_on: the VM ends
        poweredOff; the power check is skipped, currentSnapshot still verified."""
        _, target = _revert_world(
            monkeypatch,
            pre_current="snapshot-202",
            post_current="snapshot-101",
            pre_power="poweredOff",
            post_power="poweredOff",
            node_state="poweredOn",
        )
        with caplog.at_level("WARNING", logger="vcenter.snapshot"):
            result = revert_snapshot(
                MagicMock(), "vm1", "snap1", suppress_power_on=True, submit=True
            )
        assert result.applied is True
        assert "independently confirmed" not in caplog.text

    def test_revert_already_in_state_succeeds_with_warning(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Target already current AND VM already in the snapshot's state before the
        task: the API cannot confirm; report success but warn."""
        _, target = _revert_world(
            monkeypatch,
            pre_current="snapshot-101",
            post_current="snapshot-101",
            pre_power="poweredOff",
            post_power="poweredOff",
        )
        with caplog.at_level("WARNING", logger="vcenter.snapshot"):
            result = revert_snapshot(MagicMock(), "vm1", "snap1", submit=True)
        assert result.applied is True
        assert "could not be independently confirmed" in caplog.text
        assert target._stub.InvokeMethod.call_count == 1

    def test_revert_suppress_power_on_poweredoff_snapshot_still_checks_power(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """suppress_power_on only excuses a poweredOn snapshot: for a poweredOff one
        a VM left poweredOn is a silent no-op and must refuse."""
        _, target = _revert_world(
            monkeypatch,
            pre_current="snapshot-101",
            post_current="snapshot-101",
            pre_power="poweredOn",
            post_power="poweredOn",
            node_state="poweredOff",
        )
        with pytest.raises(ValueError, match="power state"):
            revert_snapshot(MagicMock(), "vm1", "snap1", suppress_power_on=True, submit=True)
        assert target._stub.InvokeMethod.call_count == 1

    def test_revert_already_current_with_power_change_succeeds_without_warning(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Target already current but the power state moved poweredOn -> poweredOff:
        that is independent evidence, so no warning."""
        _revert_world(
            monkeypatch,
            pre_current="snapshot-101",
            post_current="snapshot-101",
            pre_power="poweredOn",
            post_power="poweredOff",
        )
        with caplog.at_level("WARNING", logger="vcenter.snapshot"):
            result = revert_snapshot(MagicMock(), "vm1", "snap1", submit=True)
        assert result.applied is True
        assert caplog.text == ""

    def test_revert_already_current_suppressed_poweron_snapshot_warns(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Already current, poweredOn snapshot, suppress_power_on: the power check is
        skipped, so nothing independent confirms the revert -> success with warning."""
        _revert_world(
            monkeypatch,
            pre_current="snapshot-101",
            post_current="snapshot-101",
            pre_power="poweredOff",
            post_power="poweredOff",
            node_state="poweredOn",
        )
        with caplog.at_level("WARNING", logger="vcenter.snapshot"):
            result = revert_snapshot(
                MagicMock(), "vm1", "snap1", suppress_power_on=True, submit=True
            )
        assert result.applied is True
        assert "could not be independently confirmed" in caplog.text


# ---------------------------------------------------------------------------
# Tests: delete_snapshot
# ---------------------------------------------------------------------------


class TestDeleteSnapshot:
    def test_dryrun(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        result = delete_snapshot(si, "vm1", "snap1")
        assert result.dry_run is True
        assert result.applied is False

    def test_submit_calls_remove_task(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.snapshot.run_task", MagicMock())
        result = delete_snapshot(si, "vm1", "snap1", submit=True)
        assert result.applied is True
        vm.snapshot.rootSnapshotList[0].snapshot.RemoveSnapshot_Task.assert_called_once_with(
            removeChildren=False
        )

    def test_remove_children_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.snapshot.run_task", MagicMock())
        delete_snapshot(si, "vm1", "snap1", remove_children=True, submit=True)
        vm.snapshot.rootSnapshotList[0].snapshot.RemoveSnapshot_Task.assert_called_once_with(
            removeChildren=True
        )

    def test_snapshot_not_found_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        with pytest.raises(ValueError, match="not found"):
            delete_snapshot(si, "vm1", "nonexistent")

    def test_no_snapshots_raises_not_found(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si(has_snapshots=False)
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        with pytest.raises(ValueError, match="not found"):
            delete_snapshot(si, "vm1", "snap1")

    def test_vm_not_found(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: None)
        with pytest.raises(ValueError, match="not found"):
            delete_snapshot(si, "missing", "snap1")

    def test_task_fault_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        monkeypatch.setattr(
            "vcenter.snapshot.run_task",
            MagicMock(side_effect=Exception("RemoveFault")),
        )
        with pytest.raises(ValueError, match="RemoveFault"):
            delete_snapshot(si, "vm1", "snap1", submit=True)


# ---------------------------------------------------------------------------
# Tests: delete_all_snapshots
# ---------------------------------------------------------------------------


class TestDeleteAllSnapshots:
    def test_requires_confirm_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        with pytest.raises(ValueError, match="confirm_delete_all"):
            delete_all_snapshots(si, "vm1")

    def test_dryrun_with_confirm(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        result = delete_all_snapshots(si, "vm1", confirm_delete_all=True)
        assert result.dry_run is True
        assert result.applied is False
        assert result.snap_name is None
        vm.RemoveAllSnapshots_Task.assert_not_called()

    def test_submit_calls_remove_all_task(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.snapshot.run_task", MagicMock())
        result = delete_all_snapshots(si, "vm1", confirm_delete_all=True, submit=True)
        assert result.applied is True
        assert result.dry_run is False
        vm.RemoveAllSnapshots_Task.assert_called_once()

    def test_vm_not_found(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: None)
        with pytest.raises(ValueError, match="not found"):
            delete_all_snapshots(si, "missing", confirm_delete_all=True)

    def test_task_fault_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        monkeypatch.setattr(
            "vcenter.snapshot.run_task",
            MagicMock(side_effect=Exception("RemoveAllFault")),
        )
        with pytest.raises(ValueError, match="RemoveAllFault"):
            delete_all_snapshots(si, "vm1", confirm_delete_all=True, submit=True)

    def test_result_action_is_delete_all(self, monkeypatch: pytest.MonkeyPatch) -> None:
        si, _, vm = _make_vm_si()
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        result = delete_all_snapshots(si, "vm1", confirm_delete_all=True)
        assert result.action == "delete-all"


# ---------------------------------------------------------------------------
# Tests: _main CLI
# ---------------------------------------------------------------------------


def _make_fake_session(monkeypatch: pytest.MonkeyPatch, vm: MagicMock) -> MagicMock:
    """Patch vcenter_session as a contextmanager yielding a fake si."""
    si_mock = MagicMock()
    si_mock.RetrieveContent.return_value = MagicMock()

    @contextmanager
    def fake_session(**kwargs: Any):
        yield si_mock

    monkeypatch.setattr("vcenter.snapshot.vcenter_session", fake_session)
    monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
    return si_mock


class TestSnapshotCLIErrors:
    @pytest.mark.parametrize("as_json", [False, True])
    def test_days_with_keep_is_an_error_not_a_traceback(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        library_safety_config: Path,
        as_json: bool,
    ) -> None:
        _, _, vm = _make_vm_si(has_snapshots=True)
        _make_fake_session(monkeypatch, vm)
        argv = ["--name", "vm1", "--action", "prune", "--days", "1", "--keep", "1"]
        assert _main(argv + (["--json"] if as_json else [])) == 1
        out = capsys.readouterr().out
        message = json.loads(out.splitlines()[-1])["error"] if as_json else out
        assert "mutually exclusive" in message

    def test_ro_json_stdout_is_json_only(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _, _, vm = _make_vm_si()
        _make_fake_session(monkeypatch, vm)
        argv = ["--name", "vm1", "--action", "create", "--snap-name", "s", "--ro", "--json"]
        assert _main(argv) == 0
        assert json.loads(capsys.readouterr().out)["dry_run"] is True


class TestSnapshotCLI:
    def test_main_list_no_snapshots(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _, _, vm = _make_vm_si(has_snapshots=False)
        _make_fake_session(monkeypatch, vm)
        rc = _main(["--name", "vm1", "--action", "list"])
        assert rc == 0
        assert "no snapshots" in capsys.readouterr().out

    def test_main_list_with_snapshots(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _, _, vm = _make_vm_si(has_snapshots=True)
        _make_fake_session(monkeypatch, vm)
        rc = _main(["--name", "vm1", "--action", "list"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "snap1" in out

    def test_main_list_json(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _, _, vm = _make_vm_si(has_snapshots=True)
        _make_fake_session(monkeypatch, vm)
        rc = _main(["--name", "vm1", "--action", "list", "--json"])
        assert rc == 0
        data = json.loads(capsys.readouterr().out)
        assert "snapshots" in data

    def test_main_create_dryrun(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _, _, vm = _make_vm_si()
        _make_fake_session(monkeypatch, vm)
        rc = _main(["--name", "vm1", "--action", "create", "--snap-name", "test-snap"])
        assert rc == 0
        assert "DRY RUN" in capsys.readouterr().out

    def test_main_create_requires_snap_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _, _, vm = _make_vm_si()
        _make_fake_session(monkeypatch, vm)
        with pytest.raises(SystemExit):
            _main(["--name", "vm1", "--action", "create"])

    def test_main_revert_dryrun(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _, _, vm = _make_vm_si()
        _make_fake_session(monkeypatch, vm)
        rc = _main(["--name", "vm1", "--action", "revert", "--snap-name", "snap1"])
        assert rc == 0
        assert "DRY RUN" in capsys.readouterr().out

    def test_main_revert_requires_snap_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _, _, vm = _make_vm_si()
        _make_fake_session(monkeypatch, vm)
        with pytest.raises(SystemExit):
            _main(["--name", "vm1", "--action", "revert"])

    def test_main_delete_dryrun(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _, _, vm = _make_vm_si()
        _make_fake_session(monkeypatch, vm)
        rc = _main(["--name", "vm1", "--action", "delete", "--snap-name", "snap1"])
        assert rc == 0
        assert "DRY RUN" in capsys.readouterr().out

    def test_main_delete_requires_snap_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _, _, vm = _make_vm_si()
        _make_fake_session(monkeypatch, vm)
        with pytest.raises(SystemExit):
            _main(["--name", "vm1", "--action", "delete"])

    def test_main_delete_all_dryrun(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _, _, vm = _make_vm_si()
        _make_fake_session(monkeypatch, vm)
        rc = _main(["--name", "vm1", "--action", "delete-all", "--confirm-delete-all"])
        assert rc == 0
        assert "DRY RUN" in capsys.readouterr().out

    def test_main_missing_name_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(SystemExit):
            _main(["--action", "list"])

    def test_main_missing_action_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(SystemExit):
            _main(["--name", "vm1"])

    def test_main_invalid_action_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(SystemExit):
            _main(["--name", "vm1", "--action", "fly"])

    def test_main_json_output_mutate(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """JSON flag on a submit path: emit() produces the JSON line (no DRY RUN prefix)."""
        _, _, vm = _make_vm_si()
        _make_fake_session(monkeypatch, vm)
        monkeypatch.setattr("vcenter.snapshot.run_task", MagicMock())
        rc = _main(
            ["--name", "vm1", "--action", "create", "--snap-name", "snap", "--submit", "--json"]
        )
        assert rc == 0
        # Only the JSON line is printed by emit(); no DRY RUN prefix on submit path
        out = capsys.readouterr().out.strip()
        data = json.loads(out)
        assert data["action"] == "create"
        assert data["name"] == "vm1"
        assert "dry_run" in data
        assert data["dry_run"] is False

    def test_main_submit_create(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _, _, vm = _make_vm_si()
        _make_fake_session(monkeypatch, vm)
        monkeypatch.setattr("vcenter.snapshot.run_task", MagicMock())
        rc = _main(["--name", "vm1", "--action", "create", "--snap-name", "snap", "--submit"])
        assert rc == 0
        vm.CreateSnapshot_Task.assert_called_once()

    def test_main_human_output_done_tag(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _, _, vm = _make_vm_si()
        _make_fake_session(monkeypatch, vm)
        monkeypatch.setattr("vcenter.snapshot.run_task", MagicMock())
        _main(["--name", "vm1", "--action", "create", "--snap-name", "snap", "--submit"])
        out = capsys.readouterr().out
        assert "[DONE]" in out

    def test_main_create_dryrun_json(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """--json without --submit must produce a single parseable JSON line."""
        _, _, vm = _make_vm_si()
        _make_fake_session(monkeypatch, vm)
        rc = _main(["--name", "vm1", "--action", "create", "--snap-name", "test-snap", "--json"])
        assert rc == 0
        out = capsys.readouterr().out
        data = json.loads(out)  # must not raise; output must be valid JSON
        assert data["dry_run"] is True
        assert data["applied"] is False

    def test_main_prune_dryrun(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _, _, vm = _make_vm_si()
        _make_fake_session(monkeypatch, vm)
        rc = _main(["--name", "vm1", "--action", "prune", "--keep", "2"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "DRY RUN" in out
        for node in vm.snapshot.rootSnapshotList:
            node.snapshot.RemoveSnapshot_Task.assert_not_called()

    def test_main_prune_submit(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _, _, vm = _make_vm_si()
        _make_fake_session(monkeypatch, vm)
        rt = MagicMock()
        monkeypatch.setattr("vcenter.snapshot.run_task", rt)
        monkeypatch.setattr("vcenter.snapshot.run_safety_check", MagicMock())
        rc = _main(["--name", "vm1", "--action", "prune", "--keep", "0", "--submit"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "DONE" in out
        assert rt.call_count == 3

    def test_main_prune_submit_denied_by_safety_guard(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Any,
    ) -> None:
        """An unclassified VM with --submit must return exit 4, no task run."""
        _, _, vm = _make_vm_si()
        _make_fake_session(monkeypatch, vm)
        rt = MagicMock()
        monkeypatch.setattr("vcenter.snapshot.run_task", rt)
        cfg = tmp_path / "safety.yaml"
        cfg.write_text("version: 1\nvalidation_test_patterns: []\nowned: {}\n")

        rc = _main(
            [
                "--name",
                "vm1",
                "--action",
                "prune",
                "--keep",
                "0",
                "--submit",
                "--safety-config",
                str(cfg),
            ]
        )

        assert rc == 4
        rt.assert_not_called()

    def test_main_prune_requires_days_or_keep(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _, _, vm = _make_vm_si()
        _make_fake_session(monkeypatch, vm)
        with pytest.raises(SystemExit):
            _main(["--name", "vm1", "--action", "prune"])

    def test_main_prune_json(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        _, _, vm = _make_vm_si()
        _make_fake_session(monkeypatch, vm)
        rc = _main(["--name", "vm1", "--action", "prune", "--keep", "2", "--json"])
        assert rc == 0
        data = json.loads(capsys.readouterr().out)
        assert data["dry_run"] is True
        assert "removed" in data


# ---------------------------------------------------------------------------
# vLCM audit + guarded bulk cleanup
# ---------------------------------------------------------------------------


def _fake_vm(name: str, *, powered_on: bool = False, descs: list[str] | None = None) -> MagicMock:
    """A VM mock with power state and a flat snapshot tree of given descriptions."""
    vm = MagicMock()
    vm.name = name
    vm.runtime.powerState = "poweredOn" if powered_on else "poweredOff"
    if descs is None:
        vm.snapshot = None
    else:
        nodes = [_make_snapshot_tree(f"{name}-s{i}", desc=d) for i, d in enumerate(descs)]
        snap_info = MagicMock()
        snap_info.rootSnapshotList = nodes
        vm.snapshot = snap_info
    return vm


class TestClassifySnapshots:
    def test_classifies_safe_and_mixed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vms = [
            _fake_vm("safe-off", descs=[_VLCM, _VLCM]),  # off + all vLCM -> safe
            _fake_vm("safe-on", powered_on=True, descs=[_VLCM]),  # on -> not safe
            _fake_vm("mixed", descs=[_VLCM, "User checkpoint"]),  # user snap -> not safe
            _fake_vm("none", descs=None),  # no snaps -> excluded
        ]
        monkeypatch.setattr("vcenter.snapshot.all_of", lambda c, t: vms)
        si = MagicMock()

        result = {c.name: c for c in classify_snapshots(si)}

        assert "none" not in result
        assert result["safe-off"].delete_all_safe is True
        assert result["safe-off"].vlcm_count == 2
        assert result["safe-on"].delete_all_safe is False
        assert result["mixed"].delete_all_safe is False
        assert result["mixed"].user_snapshots == ("mixed-s1",)


class TestCleanupVlcmDryRun:
    def _patch(self, monkeypatch: pytest.MonkeyPatch, vms: dict[str, MagicMock]) -> None:
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vms.get(n))

    def test_guards_skip_and_plan(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vms = {
            "safe": _fake_vm("safe", descs=[_VLCM, _VLCM]),
            "on": _fake_vm("on", powered_on=True, descs=[_VLCM]),
            "user": _fake_vm("user", descs=[_VLCM, "deliberate"]),
            "nosnap": _fake_vm("nosnap", descs=None),
        }
        self._patch(monkeypatch, vms)
        si = MagicMock()

        res = {
            r.name: r
            for r in cleanup_vlcm_snapshots(
                si, ["safe", "on", "user", "nosnap", "ghost"], submit=False
            )
        }

        assert res["safe"].action == "delete-all" and res["safe"].dry_run
        assert res["on"].action == "skip" and "powered on" in res["on"].reason
        assert res["user"].action == "skip" and "non-vLCM" in res["user"].reason
        assert res["nosnap"].action == "skip" and "no snapshots" in res["nosnap"].reason
        assert res["ghost"].action == "skip" and "not found" in res["ghost"].reason


class TestCleanupVlcmSubmit:
    def test_success_verified_clear(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vms = {"safe": _fake_vm("safe", descs=[_VLCM])}
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vms.get(n))
        calls = []
        monkeypatch.setattr(
            "vcenter.snapshot.delete_all_snapshots",
            lambda *a, **k: calls.append((a, k)),
        )
        monkeypatch.setattr("vcenter.snapshot._remaining_snapshots", lambda c, n: 0)

        res = cleanup_vlcm_snapshots(MagicMock(), ["safe"], submit=True)[0]

        assert calls and res.applied is True and res.verified_clear is True

    def test_client_timeout_but_verified_clear(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vms = {"big": _fake_vm("big", descs=[_VLCM])}
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vms.get(n))

        def _timeout(*a: Any, **k: Any) -> None:
            raise ValueError(
                "RemoveAllSnapshots_Task for 'big' failed: vCenter task did not finish within 1800s"
            )

        monkeypatch.setattr("vcenter.snapshot.delete_all_snapshots", _timeout)
        monkeypatch.setattr("vcenter.snapshot._remaining_snapshots", lambda c, n: 0)

        res = cleanup_vlcm_snapshots(MagicMock(), ["big"], submit=True)[0]

        assert res.verified_clear is True and "verified clear" in res.reason

    def test_client_timeout_still_consolidating(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vms = {"big": _fake_vm("big", descs=[_VLCM])}
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vms.get(n))

        def _timeout(*a: Any, **k: Any) -> None:
            raise ValueError("did not finish within 1800s")

        monkeypatch.setattr("vcenter.snapshot.delete_all_snapshots", _timeout)
        monkeypatch.setattr("vcenter.snapshot._remaining_snapshots", lambda c, n: 2)

        res = cleanup_vlcm_snapshots(MagicMock(), ["big"], submit=True)[0]

        assert res.verified_clear is False and "still be consolidating" in res.reason

    def test_hard_fault_reported(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vms = {"x": _fake_vm("x", descs=[_VLCM])}
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vms.get(n))

        def _fault(*a: Any, **k: Any) -> None:
            raise ValueError("RemoveAllSnapshots_Task for 'x' failed: NoPermission")

        monkeypatch.setattr("vcenter.snapshot.delete_all_snapshots", _fault)
        monkeypatch.setattr("vcenter.snapshot._remaining_snapshots", lambda c, n: 1)

        res = cleanup_vlcm_snapshots(MagicMock(), ["x"], submit=True)[0]

        assert res.applied is False and res.reason.startswith("FAILED")


class TestAuditCleanupCLI:
    def test_audit_human(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        vms = [_fake_vm("safe-off", descs=[_VLCM]), _fake_vm("mixed", descs=["user"])]
        monkeypatch.setattr("vcenter.snapshot.all_of", lambda c, t: vms)
        _make_fake_session(monkeypatch, MagicMock())

        rc = _main(["--action", "audit"])

        assert rc == 0
        out = capsys.readouterr().out
        assert "DELETE-ALL SAFE" in out and "safe-off" in out and "NEEDS CARE" in out

    def test_audit_json(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr("vcenter.snapshot.all_of", lambda c, t: [_fake_vm("a", descs=[_VLCM])])
        _make_fake_session(monkeypatch, MagicMock())

        rc = _main(["--action", "audit", "--json"])

        assert rc == 0
        data = json.loads(capsys.readouterr().out)
        assert data[0]["name"] == "a" and data[0]["delete_all_safe"] is True

    def test_cleanup_vlcm_requires_names(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _make_fake_session(monkeypatch, MagicMock())
        with pytest.raises(SystemExit):
            _main(["--action", "cleanup-vlcm"])

    def test_cleanup_vlcm_dryrun(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        vms = {"safe": _fake_vm("safe", descs=[_VLCM])}
        _make_fake_session(monkeypatch, MagicMock())
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vms.get(n))

        rc = _main(["--action", "cleanup-vlcm", "--names", "safe"])

        assert rc == 0
        out = capsys.readouterr().out
        assert "DRY RUN" in out and "delete-all" in out


def _mixed_vm(name: str, *, powered_on: bool = False) -> MagicMock:
    """VM with a MIXED, nested tree: root vLCM -> child USER ; plus a duplicate-named
    sibling vLCM. 2 vLCM nodes (same name), 1 user node beneath a vLCM parent."""
    root = _make_snapshot_tree(f"{name}_vm_1", desc=_VLCM)
    user = _make_snapshot_tree("User checkpoint", desc="deliberate manual snapshot")
    root.childSnapshotList = [user]
    dup = _make_snapshot_tree(f"{name}_vm_1", desc=_VLCM)  # duplicate-named vLCM sibling
    snap_info = MagicMock()
    snap_info.rootSnapshotList = [root, dup]
    vm = MagicMock()
    vm.name = name
    vm.runtime.powerState = "poweredOn" if powered_on else "poweredOff"
    vm.snapshot = snap_info
    return vm


class TestCleanupVlcmSelective:
    def test_dryrun_lists_targets_and_keeps_user(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vms = {"mixed": _mixed_vm("mixed")}
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vms.get(n))
        r = cleanup_vlcm_selective(MagicMock(), ["mixed"], submit=False)[0]
        assert r.dry_run and not r.applied
        assert r.vlcm_targets == ("mixed_vm_1", "mixed_vm_1")  # duplicate-named, both targeted
        assert r.user_kept == ("User checkpoint",)
        assert r.remaining_vlcm == 2

    def test_no_vlcm_noop(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vms = {"clean": _fake_vm("clean", descs=["deliberate"])}
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vms.get(n))
        r = cleanup_vlcm_selective(MagicMock(), ["clean"], submit=False)[0]
        assert r.note == "no vLCM snapshots" and r.user_kept == ("clean-s0",)

    def test_not_found(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: None)
        r = cleanup_vlcm_selective(MagicMock(), ["ghost"], submit=False)[0]
        assert r.note == "not found"

    def test_submit_removes_only_vlcm(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vm = _mixed_vm("mixed")
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.snapshot.run_task", lambda *a, **k: None)
        monkeypatch.setattr("vcenter.snapshot._remaining_vlcm", lambda c, n: 0)

        r = cleanup_vlcm_selective(MagicMock(), ["mixed"], submit=True)[0]

        assert r.applied is True and r.deleted == 2 and r.remaining_vlcm == 0
        # Both vLCM nodes removed with removeChildren=False; user node never touched.
        root, dup = vm.snapshot.rootSnapshotList
        root.snapshot.RemoveSnapshot_Task.assert_called_once_with(removeChildren=False)
        dup.snapshot.RemoveSnapshot_Task.assert_called_once_with(removeChildren=False)
        user_node = root.childSnapshotList[0]
        user_node.snapshot.RemoveSnapshot_Task.assert_not_called()

    def test_submit_timeout_verified_clear(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vm = _mixed_vm("big")
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)

        def _timeout(*a: Any, **k: Any) -> None:
            raise ValueError("vCenter task did not finish within 1800s")

        monkeypatch.setattr("vcenter.snapshot.run_task", _timeout)
        monkeypatch.setattr("vcenter.snapshot._remaining_vlcm", lambda c, n: 0)

        r = cleanup_vlcm_selective(MagicMock(), ["big"], submit=True)[0]
        assert r.remaining_vlcm == 0 and "verified clear" in r.note

    def test_cli_selective_requires_names(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _make_fake_session(monkeypatch, MagicMock())
        with pytest.raises(SystemExit):
            _main(["--action", "cleanup-vlcm-selective"])

    def test_cli_selective_dryrun(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        vms = {"mixed": _mixed_vm("mixed")}
        _make_fake_session(monkeypatch, MagicMock())
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vms.get(n))
        rc = _main(["--action", "cleanup-vlcm-selective", "--names", "mixed"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "DRY RUN" in out and "keep_user" in out and "User checkpoint" in out


# ---------------------------------------------------------------------------
# Exit-code contract for cleanup-vlcm/cleanup-vlcm-selective
#
# A per-VM applied=False on a hard task fault (or an unresolved client-timeout)
# must not end in `return 0` -- a total-failure submit would be
# indistinguishable from a clean run by exit code alone.
# ---------------------------------------------------------------------------


class TestCleanupVlcmExitCode:
    def test_cli_submit_hard_fault_returns_nonzero(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        vms = {"x": _fake_vm("x", descs=[_VLCM])}
        _make_fake_session(monkeypatch, MagicMock())
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vms.get(n))
        monkeypatch.setattr("vcenter.snapshot.run_safety_check", MagicMock())

        def _fault(*a: Any, **k: Any) -> None:
            raise ValueError("RemoveAllSnapshots_Task for 'x' failed: NoPermission")

        monkeypatch.setattr("vcenter.snapshot.delete_all_snapshots", _fault)
        monkeypatch.setattr("vcenter.snapshot._remaining_snapshots", lambda c, n: 1)

        rc = _main(["--action", "cleanup-vlcm", "--names", "x", "--submit"])

        assert rc == 1
        assert "FAILED" in capsys.readouterr().out

    def test_cli_submit_partial_failure_still_nonzero(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One VM applies clean, the other hard-faults -- the aggregate must still
        flip non-zero (ANY-failed, not ALL-failed) even though each per-VM result
        is individually correct."""
        vms = {"safe": _fake_vm("safe", descs=[_VLCM]), "bad": _fake_vm("bad", descs=[_VLCM])}
        _make_fake_session(monkeypatch, MagicMock())
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vms.get(n))
        monkeypatch.setattr("vcenter.snapshot.run_safety_check", MagicMock())
        monkeypatch.setattr(
            "vcenter.snapshot._remaining_snapshots", lambda c, n: 0 if n == "safe" else 1
        )

        def _delete_all(si: object, name: str, **kwargs: Any) -> None:
            if name == "bad":
                raise ValueError(f"RemoveAllSnapshots_Task for '{name}' failed: NoPermission")

        monkeypatch.setattr("vcenter.snapshot.delete_all_snapshots", _delete_all)

        rc = _main(["--action", "cleanup-vlcm", "--names", "safe,bad", "--submit"])

        assert rc == 1

    def test_cli_submit_all_applied_returns_zero(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        vms = {"safe": _fake_vm("safe", descs=[_VLCM])}
        _make_fake_session(monkeypatch, MagicMock())
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vms.get(n))
        monkeypatch.setattr("vcenter.snapshot.run_safety_check", MagicMock())
        monkeypatch.setattr("vcenter.snapshot.delete_all_snapshots", lambda *a, **k: None)
        monkeypatch.setattr("vcenter.snapshot._remaining_snapshots", lambda c, n: 0)

        rc = _main(["--action", "cleanup-vlcm", "--names", "safe", "--submit"])

        assert rc == 0
        assert "applied=True" in capsys.readouterr().out

    def test_cli_dryrun_never_fails_even_if_would_be_denied(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A dry-run never actually applies anything, so the new exit-code check
        (gated on `submit`) must never fire on a plain preview."""
        vms = {"on": _fake_vm("on", powered_on=True, descs=[_VLCM])}
        _make_fake_session(monkeypatch, MagicMock())
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vms.get(n))

        rc = _main(["--action", "cleanup-vlcm", "--names", "on"])

        assert rc == 0


class TestCleanupVlcmSelectiveExitCode:
    def test_cli_submit_hard_fault_returns_nonzero(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        vm = _mixed_vm("mixed")
        _make_fake_session(monkeypatch, MagicMock())
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.snapshot.run_safety_check", MagicMock())

        def _fault(*a: Any, **k: Any) -> None:
            raise ValueError("NoPermission")

        monkeypatch.setattr("vcenter.snapshot.run_task", _fault)
        monkeypatch.setattr("vcenter.snapshot._remaining_vlcm", lambda c, n: 2)

        rc = _main(["--action", "cleanup-vlcm-selective", "--names", "mixed", "--submit"])

        assert rc == 1
        assert "deleted=0" in capsys.readouterr().out

    def test_cli_submit_success_returns_zero(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        vm = _mixed_vm("mixed")
        _make_fake_session(monkeypatch, MagicMock())
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.snapshot.run_safety_check", MagicMock())
        monkeypatch.setattr("vcenter.snapshot.run_task", lambda *a, **k: None)
        monkeypatch.setattr("vcenter.snapshot._remaining_vlcm", lambda c, n: 0)

        rc = _main(["--action", "cleanup-vlcm-selective", "--names", "mixed", "--submit"])

        assert rc == 0
        assert "applied=True" in capsys.readouterr().out

    def test_cli_submit_partial_fault_on_multi_node_vm_returns_nonzero(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """`_mixed_vm` has 2 vLCM nodes. If the first RemoveSnapshot_Task succeeds
        and the second raises a genuine hard fault, `deleted=1` makes the
        due-diligence `applied` flag read True even though the removal did NOT
        fully succeed -- the exit code must key on `remaining_vlcm > 0`, not
        `not applied`, or this exact partial failure is silently swallowed."""
        vm = _mixed_vm("mixed")
        _make_fake_session(monkeypatch, MagicMock())
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
        monkeypatch.setattr("vcenter.snapshot.run_safety_check", MagicMock())

        calls = {"n": 0}

        def _one_succeeds_one_faults(*a: Any, **k: Any) -> None:
            calls["n"] += 1
            if calls["n"] == 2:
                raise ValueError("NoPermission: real hard fault on this node")

        monkeypatch.setattr("vcenter.snapshot.run_task", _one_succeeds_one_faults)
        monkeypatch.setattr("vcenter.snapshot._remaining_vlcm", lambda c, n: 1)

        rc = _main(["--action", "cleanup-vlcm-selective", "--names", "mixed", "--submit"])

        out = capsys.readouterr().out
        assert "deleted=1" in out
        assert "applied=True" in out  # the due-diligence flag: due diligence doesn't mean success
        assert rc == 1  # but the aggregate exit code must still catch the fault

    def test_cli_submit_noop_target_is_not_a_failure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A VM with no vLCM snapshots to begin with is a legitimate no-op (empty
        vlcm_targets), not a failed removal -- must not flip the exit code."""
        vms = {"clean": _fake_vm("clean", descs=["deliberate"])}
        _make_fake_session(monkeypatch, MagicMock())
        monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vms.get(n))
        monkeypatch.setattr("vcenter.snapshot.run_safety_check", MagicMock())

        rc = _main(["--action", "cleanup-vlcm-selective", "--names", "clean", "--submit"])

        assert rc == 0


def test_prune_rereads_the_tree_between_removals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A snapshot that is gone by the time its turn comes is not removed again."""
    si, _, vm = _make_vm_si()
    first, second = _make_snapshot_tree("first"), _make_snapshot_tree("second")
    vm.snapshot.rootSnapshotList = [first, second]
    removed: list[object] = []

    def _remove(task: object, timeout: float = 0) -> None:
        removed.append(task)
        vm.snapshot = None  # the first removal took the whole tree with it

    monkeypatch.setattr("vcenter.snapshot.find_vm", lambda c, n: vm)
    monkeypatch.setattr("vcenter.snapshot.run_task", _remove)

    result = prune(si, "vm1", keep=0, submit=True)

    assert len(removed) == 1
    assert len(result.removed) == 1
    assert result.remaining == 0
