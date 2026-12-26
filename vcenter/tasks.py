"""Shared vCenter task execution — a timeout-capable replacement for WaitForTask.

pyVim's ``WaitForTask`` blocks forever: a hung clone/reconfigure/relocate task
has no upper bound. This module polls ``task.info.state`` with an injectable
clock + sleep, so a real wall-clock timeout is enforced and the wait is fully
hermetically testable (no live vCenter, no real time elapsed).

Used by all management-suite modules (power/reconfigure/migrate/maintenance/
snapshot/rbac) and by deploy.py and destroy.py as well, plus
provision/iso.py and provision/ovf.py.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from pyVmomi import vim

logger = logging.getLogger(__name__)


class TaskError(RuntimeError):
    """A vCenter task finished in the ``error`` state.

    ``fault`` carries the original ``task.info.error`` (a ``vim.fault.*`` /
    ``vim.LocalizedMethodFault``) for callers that need to branch on the fault type.
    """

    def __init__(self, message: str, fault: object) -> None:
        super().__init__(message)
        self.fault = fault


class TaskTimeout(TimeoutError):
    """A vCenter task did not reach a terminal state within the timeout window."""


def run_task(
    task: Any,
    *,
    timeout: float = 600.0,
    poll_interval: float = 2.0,
    sleep: Callable[[float], None] | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> object:
    """Block until *task* succeeds, errors, or the timeout elapses.

    Polls ``task.info.state`` every ``poll_interval`` seconds. The ``sleep`` and
    ``monotonic`` callables are injectable so the loop is fully testable without
    real time passing.

    Args:
        task: a vim Task managed object (has ``.info.state`` / ``.info.result`` /
            ``.info.error``).
        timeout: maximum seconds to wait before raising ``TaskTimeout``. A
            terminal state already reached on the first poll always wins over the
            timeout (so ``timeout=0`` still returns an already-finished task).
        poll_interval: seconds to sleep between polls.
        sleep: sleep function (injected in tests); ``None`` means ``time.sleep``,
            looked up at call time so that patching it works.
        monotonic: monotonic clock (injected in tests). Monotonic, not wall-clock,
            so the timeout is immune to system clock adjustments.

    Returns:
        ``task.info.result`` on success.

    Raises:
        TaskError: the task entered the ``error`` state.
        TaskTimeout: the task stayed queued/running past ``timeout``.
    """
    sleep = sleep or time.sleep
    start = monotonic()
    success = vim.TaskInfo.State.success
    error = vim.TaskInfo.State.error
    while True:
        info = task.info
        state = info.state
        if state == success:
            return info.result
        if state == error:
            fault = info.error
            msg = getattr(fault, "msg", None) or str(fault)
            raise TaskError(f"vCenter task failed: {msg}", fault)
        # Still queued/running. Check the deadline before sleeping again so an
        # already-terminal task (checked above) never trips the timeout.
        if monotonic() - start >= timeout:
            raise TaskTimeout(
                f"vCenter task did not finish within {timeout:g}s (last state: {state})."
            )
        sleep(poll_interval)


def run_task_with_selfverify(
    task_factory: Callable[[], Any],
    marker_getter: Callable[[], object],
    *,
    pre_marker: object,
    timeout: float = 600.0,
    backoff: float = 5.0,
    state_safe_getter: Callable[[], bool] | None = None,
    sleep: Callable[[float], None] | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> object:
    """Run a task, then self-heal a marker-unchanged desync with one bounded retry.

    Wraps ``run_task()`` with a self-verify pattern:
    vCenter/ESXi may report a task as
    successful without the underlying hypervisor-side mutation actually completing. A
    monotonic VM field (``pre_marker``) captured before the task is compared against a
    *fresh* re-fetch after reported success; if it never moved, that's the desync.

    This helper adds bounded self-healing on top of pure detection: a fixed backoff
    then one re-check (catches a pure reporting race with zero extra mutation), and —
    only if live state still safely matches the pre-attempt precondition — exactly one
    re-issued task. It never retries more than once and never retries when
    ``state_safe_getter`` says current state no longer provably matches what it was
    before the first attempt.

    Args:
        task_factory: submits a fresh task and returns it. Called once initially, and
            again exactly once if a bounded retry is attempted — never reuses a
            completed task.
        marker_getter: re-fetches the VM fresh and returns its current marker value
            (or ``None``). Never reuse a cached/stale VM object here.
        pre_marker: the marker value captured by the caller before the first
            ``task_factory()`` call.
        timeout: forwarded to each ``run_task()`` call.
        backoff: seconds to sleep (once) before the post-desync re-check.
        state_safe_getter: optional. Returns True iff live VM state still matches the
            pre-attempt precondition. Omit (or always return True) when the caller
            considers a retry always safe. When it returns False, the retry is skipped
            and a ValueError is raised immediately — never blindly re-issue a mutating
            task against unknown concurrent state.
        sleep: sleep function (injected in tests); ``None`` means ``time.sleep``,
            looked up at call time.
        monotonic: monotonic clock (injected in tests, unused directly here but kept
            for signature symmetry with ``run_task`` and future backoff-budget use).

    Returns:
        ``task.info.result`` from whichever attempt (first or retry) verified clean,
        or immediately on the first attempt if ``pre_marker`` is ``None`` or the
        marker already moved.

    Raises:
        TaskError: a task attempt entered the ``error`` state (propagated unchanged
            from ``run_task()``; this helper only adds behavior on reported success).
        TaskTimeout: a task attempt did not reach a terminal state within ``timeout``.
        ValueError: the marker never moved despite reported success, and either a
            retry was unsafe to attempt or the retry also failed to move it.
    """
    sleep = sleep or time.sleep
    task = task_factory()
    result = run_task(task, timeout=timeout, sleep=sleep, monotonic=monotonic)

    if pre_marker is None:
        return result

    marker = marker_getter()
    if marker != pre_marker:
        return result

    # Marker unchanged. Back off once and re-check before considering a retry — this
    # catches the pure reporting-race case with zero extra mutation.
    sleep(backoff)
    marker = marker_getter()
    if marker != pre_marker:
        logger.info(
            "Task self-heal: marker self-resolved after %.1fs backoff, no retry needed "
            "(pre_marker=%r).",
            backoff,
            pre_marker,
        )
        return result

    if state_safe_getter is not None and not state_safe_getter():
        logger.warning(
            "Task self-heal: marker still unchanged after %.1fs backoff and live state "
            "no longer safely matches the pre-attempt precondition — skipping retry "
            "(pre_marker=%r).",
            backoff,
            pre_marker,
        )
        raise ValueError(
            "Task reported success but its marker never changed "
            f"(pre_marker={pre_marker!r}), and live VM state no longer safely matches "
            "the pre-attempt precondition — refusing to re-issue the task against "
            "unknown concurrent state."
        )

    logger.info(
        "Task self-heal: marker still unchanged after %.1fs backoff, state safe — "
        "issuing one bounded retry (pre_marker=%r).",
        backoff,
        pre_marker,
    )
    retry_task = task_factory()
    retry_result = run_task(retry_task, timeout=timeout, sleep=sleep, monotonic=monotonic)
    retry_marker = marker_getter()
    if retry_marker != pre_marker:
        logger.info(
            "Task self-heal: recovered via single retry (pre_marker=%r).",
            pre_marker,
        )
        return retry_result

    raise ValueError(
        "Task reported success but its marker never changed, even after one bounded "
        f"retry (pre_marker={pre_marker!r} before both the original attempt and the "
        "retry) — this indicates vCenter/ESXi reported task success without the "
        "underlying mutation actually completing."
    )
