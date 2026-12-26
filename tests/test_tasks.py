"""Hermetic tests for vcenter.tasks.run_task — no live vCenter, no real time."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

from vcenter.tasks import TaskError, TaskTimeout, run_task, run_task_with_selfverify

_SUCCESS = vim.TaskInfo.State.success
_ERROR = vim.TaskInfo.State.error
_RUNNING = vim.TaskInfo.State.running
_QUEUED = vim.TaskInfo.State.queued


def _task_with_states(states: list[Any], *, result: Any = None, error: Any = None) -> MagicMock:
    """Return a fake Task whose .info.state yields *states* across successive reads.

    .info is re-read each loop iteration, so we drive a fresh info object per state.
    """
    infos = []
    for st in states:
        info = MagicMock()
        info.state = st
        info.result = result
        info.error = error
        infos.append(info)
    it = iter(infos)
    task = MagicMock()
    type(task).info = property(lambda self: next(it))
    return task


class TestSuccess:
    def test_success_first_poll_returns_result(self) -> None:
        sentinel = object()
        task = _task_with_states([_SUCCESS], result=sentinel)
        sleep = MagicMock()

        out = run_task(task, sleep=sleep)

        assert out is sentinel
        sleep.assert_not_called()

    def test_running_then_success(self) -> None:
        sentinel = object()
        task = _task_with_states([_RUNNING, _QUEUED, _SUCCESS], result=sentinel)
        sleep = MagicMock()

        out = run_task(task, sleep=sleep, poll_interval=3.0)

        assert out is sentinel
        assert sleep.call_count == 2
        sleep.assert_called_with(3.0)

    def test_timeout_zero_but_already_success_returns(self) -> None:
        """A terminal state on the first poll always wins over timeout=0."""
        task = _task_with_states([_SUCCESS], result="done")
        out = run_task(task, timeout=0.0, sleep=MagicMock())
        assert out == "done"


class TestError:
    def test_error_state_raises_task_error(self) -> None:
        fault = vim.fault.InvalidState()
        fault.msg = "bad state"  # type: ignore[attr-defined]
        task = _task_with_states([_ERROR], error=fault)

        with pytest.raises(TaskError, match="bad state") as exc_info:
            run_task(task, sleep=MagicMock())

        assert exc_info.value.fault is fault

    def test_error_after_running(self) -> None:
        fault = vim.fault.InvalidState()
        task = _task_with_states([_RUNNING, _ERROR], error=fault)
        sleep = MagicMock()

        with pytest.raises(TaskError):
            run_task(task, sleep=sleep)

        sleep.assert_called_once()

    def test_error_without_msg_falls_back_to_str(self) -> None:
        fault = MagicMock()
        del fault.msg  # no .msg attribute → str(fault)
        task = _task_with_states([_ERROR], error=fault)

        with pytest.raises(TaskError):
            run_task(task, sleep=MagicMock())


class TestTimeout:
    def test_stuck_running_times_out(self) -> None:
        # Always running; monotonic jumps past the timeout after one sleep.
        task = MagicMock()
        info = MagicMock()
        info.state = _RUNNING
        task.info = info
        clock = iter([0.0, 0.0, 5.0, 10.0])  # start, check1, check2 (>= timeout)
        sleep = MagicMock()

        with pytest.raises(TaskTimeout, match="did not finish"):
            run_task(
                task,
                timeout=5.0,
                sleep=sleep,
                monotonic=lambda: next(clock),
            )

    def test_timeout_message_includes_last_state(self) -> None:
        task = MagicMock()
        info = MagicMock()
        info.state = _QUEUED
        task.info = info
        clock = iter([0.0, 100.0])

        with pytest.raises(TaskTimeout) as exc_info:
            run_task(task, timeout=1.0, sleep=MagicMock(), monotonic=lambda: next(clock))

        assert str(_QUEUED) in str(exc_info.value)


class TestSleepResolvedAtCallTime:
    """Patching ``vcenter.tasks.time.sleep`` must reach callers that pass no ``sleep``."""

    def test_run_task(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sleep = MagicMock()
        monkeypatch.setattr("vcenter.tasks.time.sleep", sleep)
        task = _task_with_states([_RUNNING, _SUCCESS], result="ok")

        assert run_task(task, poll_interval=7.0) == "ok"

        sleep.assert_called_once_with(7.0)

    def test_run_task_with_selfverify(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sleep = MagicMock()
        monkeypatch.setattr("vcenter.tasks.time.sleep", sleep)

        run_task_with_selfverify(
            lambda: _task_with_states([_SUCCESS]),
            MagicMock(side_effect=["v1", "v2"]),
            pre_marker="v1",
            backoff=7.0,
        )

        sleep.assert_called_once_with(7.0)


class TestExceptionTypes:
    def test_task_timeout_is_timeout_error(self) -> None:
        assert issubclass(TaskTimeout, TimeoutError)

    def test_task_error_is_runtime_error(self) -> None:
        assert issubclass(TaskError, RuntimeError)


def _success_task_factory_calls() -> tuple[list[int], Any]:
    """Return (call_log, task_factory) where task_factory() logs a call and returns
    a fresh always-successful task each time."""
    calls: list[int] = []

    def factory() -> MagicMock:
        calls.append(len(calls) + 1)
        return _task_with_states([_SUCCESS], result="ok")

    return calls, factory


class TestRunTaskWithSelfverify:
    def test_a_marker_changes_immediately_no_backoff_no_retry(self) -> None:
        calls, factory = _success_task_factory_calls()
        markers = iter(["v2"])  # first re-fetch already differs from pre_marker="v1"
        sleep = MagicMock()

        result = run_task_with_selfverify(
            factory,
            lambda: next(markers),
            pre_marker="v1",
            sleep=sleep,
        )

        assert result == "ok"
        assert len(calls) == 1
        sleep.assert_not_called()

    def test_b_marker_unchanged_then_changes_during_backoff_no_retry(self) -> None:
        calls, factory = _success_task_factory_calls()
        markers = iter(["v1", "v2"])  # first check unchanged, backoff re-check changed
        sleep = MagicMock()

        result = run_task_with_selfverify(
            factory,
            lambda: next(markers),
            pre_marker="v1",
            backoff=5.0,
            sleep=sleep,
        )

        assert result == "ok"
        assert len(calls) == 1
        sleep.assert_called_once_with(5.0)

    def test_c_unchanged_after_backoff_state_safe_retry_succeeds(self) -> None:
        calls, factory = _success_task_factory_calls()
        # first check unchanged, backoff re-check unchanged, retry re-check changed
        markers = iter(["v1", "v1", "v2"])
        sleep = MagicMock()

        result = run_task_with_selfverify(
            factory,
            lambda: next(markers),
            pre_marker="v1",
            state_safe_getter=lambda: True,
            sleep=sleep,
        )

        assert result == "ok"
        assert len(calls) == 2

    def test_d_unchanged_after_backoff_retry_also_fails_raises(self) -> None:
        calls, factory = _success_task_factory_calls()
        markers = iter(["v1", "v1", "v1"])  # never moves, even after retry
        sleep = MagicMock()

        with pytest.raises(ValueError, match="even after one bounded retry"):
            run_task_with_selfverify(
                factory,
                lambda: next(markers),
                pre_marker="v1",
                state_safe_getter=lambda: True,
                sleep=sleep,
            )

        assert len(calls) == 2

    def test_e_unchanged_after_backoff_state_unsafe_skips_retry(self) -> None:
        calls, factory = _success_task_factory_calls()
        markers = iter(["v1", "v1"])  # pre-check unchanged, backoff re-check unchanged
        sleep = MagicMock()

        with pytest.raises(ValueError, match="no longer safely matches"):
            run_task_with_selfverify(
                factory,
                lambda: next(markers),
                pre_marker="v1",
                state_safe_getter=lambda: False,
                sleep=sleep,
            )

        assert len(calls) == 1

    def test_f_pre_marker_none_short_circuits(self) -> None:
        calls, factory = _success_task_factory_calls()
        marker_getter = MagicMock(side_effect=AssertionError("should not be called"))
        sleep = MagicMock()

        result = run_task_with_selfverify(
            factory,
            marker_getter,
            pre_marker=None,
            sleep=sleep,
        )

        assert result == "ok"
        assert len(calls) == 1
        marker_getter.assert_not_called()
        sleep.assert_not_called()

    def test_g_first_run_task_error_propagates_untouched(self) -> None:
        fault = vim.fault.InvalidState()

        def factory() -> MagicMock:
            return _task_with_states([_ERROR], error=fault)

        marker_getter = MagicMock(side_effect=AssertionError("should not be called"))

        with pytest.raises(TaskError):
            run_task_with_selfverify(
                factory,
                marker_getter,
                pre_marker="v1",
                sleep=MagicMock(),
            )

        marker_getter.assert_not_called()
