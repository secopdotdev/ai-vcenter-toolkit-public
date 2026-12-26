"""Hermetic tests for vcenter.maintenance — no live vCenter required.

Coverage target: ≥95% of vcenter/maintenance.py.

Patch targets (module-level):
  vcenter.maintenance.find_host
  vcenter.maintenance.run_task
  vcenter.maintenance.vcenter_session  (for _main tests only)
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock

import pytest

from vcenter.maintenance import MaintenanceResult, _main, _vcsa_runs_on_host, maintenance

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_content(*, vcsa_on_host: bool = False) -> tuple[MagicMock, MagicMock]:
    content = MagicMock()
    content.about.instanceUuid = "VCSA-UUID-0001"
    vcsa_vm = MagicMock()
    vcsa_vm.config.instanceUuid = "VCSA-UUID-0001" if vcsa_on_host else "other-uuid"
    return content, vcsa_vm


def _make_host_mo(
    *,
    in_maintenance: bool = False,
    vcsa_on_host: bool = False,
) -> tuple[MagicMock, MagicMock]:
    content, vcsa_vm = _make_content(vcsa_on_host=vcsa_on_host)
    host_mo = MagicMock()
    host_mo.runtime.inMaintenanceMode = in_maintenance
    host_mo.vm = [vcsa_vm] if vcsa_on_host else []
    return content, host_mo


def _make_si(
    *, in_maintenance: bool = False, vcsa_on_host: bool = False
) -> tuple[MagicMock, MagicMock, MagicMock]:
    content, host_mo = _make_host_mo(in_maintenance=in_maintenance, vcsa_on_host=vcsa_on_host)
    si = MagicMock()
    si.RetrieveContent.return_value = content
    return si, content, host_mo


class _BoomAbout:
    """A ``content.about`` whose instanceUuid cannot be read (permissions/session loss)."""

    @property
    def instanceUuid(self) -> str:
        raise RuntimeError("no access")


def _patch_find_host(monkeypatch: Any, host_mo: Any) -> None:
    monkeypatch.setattr("vcenter.maintenance.find_host", lambda c, n: host_mo)


def _patch_find_host_none(monkeypatch: Any) -> None:
    monkeypatch.setattr("vcenter.maintenance.find_host", lambda c, n: None)


def _patch_run_task(monkeypatch: Any, side_effect: Any = None) -> MagicMock:
    mock = MagicMock(side_effect=side_effect)
    monkeypatch.setattr("vcenter.maintenance.run_task", mock)
    return mock


# ---------------------------------------------------------------------------
# MaintenanceResult — dataclass invariants
# ---------------------------------------------------------------------------


class TestMaintenanceResult:
    def test_frozen(self) -> None:
        r = MaintenanceResult(
            dry_run=True,
            host="h",
            action="enter",
            previous_in_maintenance=False,
            changed=False,
        )
        with pytest.raises((TypeError, AttributeError)):
            r.changed = True  # type: ignore[misc]

    def test_fields(self) -> None:
        r = MaintenanceResult(
            dry_run=False,
            host="192.0.2.14",
            action="exit",
            previous_in_maintenance=True,
            changed=True,
        )
        assert r.dry_run is False
        assert r.host == "192.0.2.14"
        assert r.action == "exit"
        assert r.previous_in_maintenance is True
        assert r.changed is True


# ---------------------------------------------------------------------------
# _vcsa_runs_on_host
# ---------------------------------------------------------------------------


class TestVcsaRunsOnHost:
    def test_matches_vcsa_uuid(self) -> None:
        content = MagicMock()
        content.about.instanceUuid = "UUID-1"
        vm = MagicMock()
        vm.config.instanceUuid = "UUID-1"
        host_mo = MagicMock()
        host_mo.vm = [vm]
        assert _vcsa_runs_on_host(content, host_mo) is True

    def test_no_match(self) -> None:
        content = MagicMock()
        content.about.instanceUuid = "UUID-1"
        vm = MagicMock()
        vm.config.instanceUuid = "UUID-2"
        host_mo = MagicMock()
        host_mo.vm = [vm]
        assert _vcsa_runs_on_host(content, host_mo) is False

    def test_empty_vm_list(self) -> None:
        content = MagicMock()
        content.about.instanceUuid = "UUID-1"
        host_mo = MagicMock()
        host_mo.vm = []
        assert _vcsa_runs_on_host(content, host_mo) is False

    def test_vm_config_raises_fails_closed(self) -> None:
        """An unreadable VM config means "this VM might BE the VCSA" -> True."""
        content = MagicMock()
        content.about.instanceUuid = "UUID-1"

        class _BoomConfig:
            @property
            def instanceUuid(self) -> str:
                raise RuntimeError("boom")

        bad_vm = MagicMock()
        bad_vm.config = _BoomConfig()
        host_mo = MagicMock()
        host_mo.vm = [bad_vm]
        assert _vcsa_runs_on_host(content, host_mo) is True

    def test_content_about_raises_fails_closed(self) -> None:
        """An unreadable VCSA instanceUuid must not read as "the VCSA is elsewhere"."""

        class _BoomAbout:
            @property
            def instanceUuid(self) -> str:
                raise RuntimeError("no access")

        content = MagicMock()
        content.about = _BoomAbout()
        host_mo = MagicMock()
        host_mo.vm = []
        assert _vcsa_runs_on_host(content, host_mo) is True

    def test_host_vm_list_raises_fails_closed(self) -> None:
        """An unreadable host_mo.vm leaves the host's VM set unknown -> True."""

        class _BoomHost:
            @property
            def vm(self) -> list[Any]:
                raise RuntimeError("no inventory access")

        content = MagicMock()
        content.about.instanceUuid = "UUID-1"
        assert _vcsa_runs_on_host(content, _BoomHost()) is True

    def test_host_vm_list_none_fails_closed(self) -> None:
        """An absent host_mo.vm is unknown, not empty -> True.

        ``host_mo.vm or []`` would read None as "this host has no VMs" and permit the
        one operation the guard exists to refuse.
        """
        content = MagicMock()
        content.about.instanceUuid = "UUID-1"
        host_mo = MagicMock()
        host_mo.vm = None
        assert _vcsa_runs_on_host(content, host_mo) is True

    def test_blank_vcsa_uuid_fails_closed(self) -> None:
        """No instanceUuid means no VM can be matched against it -> True."""
        content = MagicMock()
        content.about.instanceUuid = ""
        vm = MagicMock()
        vm.config.instanceUuid = "UUID-2"
        host_mo = MagicMock()
        host_mo.vm = [vm]
        assert _vcsa_runs_on_host(content, host_mo) is True


# ---------------------------------------------------------------------------
# Invalid action
# ---------------------------------------------------------------------------


class TestInvalidAction:
    def test_raises_value_error(self, monkeypatch: Any) -> None:
        si, content, host_mo = _make_si()
        _patch_find_host(monkeypatch, host_mo)
        with pytest.raises(ValueError, match="Unknown maintenance action"):
            maintenance(si, "h", "badaction")


# ---------------------------------------------------------------------------
# Host not found
# ---------------------------------------------------------------------------


class TestHostNotFound:
    def test_raises_value_error(self, monkeypatch: Any) -> None:
        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()
        _patch_find_host_none(monkeypatch)
        with pytest.raises(ValueError, match="not found"):
            maintenance(si, "missing-host", "status")


# ---------------------------------------------------------------------------
# status action
# ---------------------------------------------------------------------------


class TestStatusAction:
    def test_not_in_maintenance(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, host_mo = _make_si(in_maintenance=False)
        _patch_find_host(monkeypatch, host_mo)
        result = maintenance(si, "h", "status")
        assert result.dry_run is False
        assert result.changed is False
        assert result.previous_in_maintenance is False
        assert "not in maintenance" in capsys.readouterr().out

    def test_in_maintenance(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, host_mo = _make_si(in_maintenance=True)
        _patch_find_host(monkeypatch, host_mo)
        result = maintenance(si, "h", "status")
        assert result.previous_in_maintenance is True
        assert "in maintenance" in capsys.readouterr().out

    def test_status_with_submit_flag_is_still_read_only(self, monkeypatch: Any) -> None:
        si, content, host_mo = _make_si(in_maintenance=True)
        _patch_find_host(monkeypatch, host_mo)
        result = maintenance(si, "h", "status", submit=True)
        host_mo.ExitMaintenanceMode_Task.assert_not_called()
        host_mo.EnterMaintenanceMode_Task.assert_not_called()
        assert result.changed is False


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------


class TestIdempotency:
    def test_enter_already_in_maintenance(self, monkeypatch: Any) -> None:
        si, content, host_mo = _make_si(in_maintenance=True)
        _patch_find_host(monkeypatch, host_mo)
        result = maintenance(si, "h", "enter", submit=True)
        assert result.changed is False
        assert result.dry_run is False
        host_mo.EnterMaintenanceMode_Task.assert_not_called()

    def test_exit_already_not_in_maintenance(self, monkeypatch: Any) -> None:
        si, content, host_mo = _make_si(in_maintenance=False)
        _patch_find_host(monkeypatch, host_mo)
        result = maintenance(si, "h", "exit", submit=True)
        assert result.changed is False
        assert result.dry_run is False
        host_mo.ExitMaintenanceMode_Task.assert_not_called()


# ---------------------------------------------------------------------------
# VCSA self-defeat guard
# ---------------------------------------------------------------------------


class TestVcsaSelfDefeatGuard:
    def test_blocks_enter_dryrun(self, monkeypatch: Any) -> None:
        si, content, host_mo = _make_si(in_maintenance=False, vcsa_on_host=True)
        _patch_find_host(monkeypatch, host_mo)
        with pytest.raises(ValueError, match="BLOCKED"):
            maintenance(si, "h", "enter", submit=False)

    def test_blocks_enter_submit(self, monkeypatch: Any) -> None:
        si, content, host_mo = _make_si(in_maintenance=False, vcsa_on_host=True)
        _patch_find_host(monkeypatch, host_mo)
        with pytest.raises(ValueError, match="BLOCKED"):
            maintenance(si, "h", "enter", submit=True)

    def test_unreadable_state_blocks_enter_dryrun(self, monkeypatch: Any) -> None:
        """A read error while probing for the VCSA denies, it does not permit."""
        si, content, host_mo = _make_si(in_maintenance=False)
        content.about = _BoomAbout()
        _patch_find_host(monkeypatch, host_mo)
        with pytest.raises(ValueError, match="BLOCKED"):
            maintenance(si, "h", "enter", submit=False)

    def test_unreadable_state_blocks_enter_submit(self, monkeypatch: Any) -> None:
        si, content, host_mo = _make_si(in_maintenance=False)
        content.about = _BoomAbout()
        _patch_find_host(monkeypatch, host_mo)
        run_task_mock = _patch_run_task(monkeypatch)
        with pytest.raises(ValueError, match="BLOCKED"):
            maintenance(si, "h", "enter", submit=True)
        host_mo.EnterMaintenanceMode_Task.assert_not_called()
        run_task_mock.assert_not_called()

    def test_bypassed_with_force_vcsa_risk(self, monkeypatch: Any) -> None:
        si, content, host_mo = _make_si(in_maintenance=False, vcsa_on_host=True)
        _patch_find_host(monkeypatch, host_mo)
        _patch_run_task(monkeypatch)
        result = maintenance(si, "h", "enter", submit=True, force_vcsa_risk=True)
        assert result.changed is True

    def test_exit_not_blocked_even_when_vcsa_on_host(self, monkeypatch: Any) -> None:
        si, content, host_mo = _make_si(in_maintenance=True, vcsa_on_host=True)
        _patch_find_host(monkeypatch, host_mo)
        _patch_run_task(monkeypatch)
        result = maintenance(si, "h", "exit", submit=True)
        assert result.changed is True

    def test_status_not_blocked_even_when_vcsa_on_host(self, monkeypatch: Any) -> None:
        si, content, host_mo = _make_si(in_maintenance=False, vcsa_on_host=True)
        _patch_find_host(monkeypatch, host_mo)
        result = maintenance(si, "h", "status")
        assert result.changed is False


# ---------------------------------------------------------------------------
# Dry-run preview
# ---------------------------------------------------------------------------


class TestDryRun:
    def test_enter_dryrun_no_task_issued(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, host_mo = _make_si(in_maintenance=False)
        _patch_find_host(monkeypatch, host_mo)
        result = maintenance(si, "h", "enter")
        assert result.dry_run is True
        assert result.changed is False
        out = capsys.readouterr().out
        assert "DRY RUN" in out
        host_mo.EnterMaintenanceMode_Task.assert_not_called()

    def test_exit_dryrun_no_task_issued(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, host_mo = _make_si(in_maintenance=True)
        _patch_find_host(monkeypatch, host_mo)
        result = maintenance(si, "h", "exit")
        assert result.dry_run is True
        assert result.changed is False
        host_mo.ExitMaintenanceMode_Task.assert_not_called()

    def test_enter_dryrun_shows_evacuate_flag(self, monkeypatch: Any, capsys: Any) -> None:
        si, content, host_mo = _make_si(in_maintenance=False)
        _patch_find_host(monkeypatch, host_mo)
        maintenance(si, "h", "enter", evacuate_powered_off=True)
        assert "evacuatePoweredOffVms" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Submit path
# ---------------------------------------------------------------------------


class TestSubmit:
    def test_enter_passes_correct_kwargs(self, monkeypatch: Any) -> None:
        si, content, host_mo = _make_si(in_maintenance=False)
        _patch_find_host(monkeypatch, host_mo)
        _patch_run_task(monkeypatch)
        result = maintenance(
            si,
            "h",
            "enter",
            submit=True,
            evacuate_powered_off=True,
            task_timeout=30.0,
        )
        host_mo.EnterMaintenanceMode_Task.assert_called_once_with(
            timeout=30,
            evacuatePoweredOffVms=True,
            maintenanceModeSpec=None,
        )
        assert result.changed is True
        assert result.dry_run is False

    def test_exit_passes_correct_kwargs(self, monkeypatch: Any) -> None:
        si, content, host_mo = _make_si(in_maintenance=True)
        _patch_find_host(monkeypatch, host_mo)
        _patch_run_task(monkeypatch)
        result = maintenance(si, "h", "exit", submit=True, task_timeout=60.0)
        host_mo.ExitMaintenanceMode_Task.assert_called_once_with(timeout=60)
        assert result.changed is True

    def test_task_timeout_zero_uses_600s_for_run_task(self, monkeypatch: Any) -> None:
        """When task_timeout=0, run_task should be called with 600.0."""
        si, content, host_mo = _make_si(in_maintenance=False)
        _patch_find_host(monkeypatch, host_mo)
        captured: list[float] = []

        def fake_run_task(task: Any, *, timeout: float) -> None:
            captured.append(timeout)

        monkeypatch.setattr("vcenter.maintenance.run_task", fake_run_task)
        maintenance(si, "h", "enter", submit=True, task_timeout=0.0)
        assert captured[0] == 600.0

    def test_task_timeout_nonzero_forwarded(self, monkeypatch: Any) -> None:
        si, content, host_mo = _make_si(in_maintenance=False)
        _patch_find_host(monkeypatch, host_mo)
        captured: list[float] = []

        def fake_run_task(task: Any, *, timeout: float) -> None:
            captured.append(timeout)

        monkeypatch.setattr("vcenter.maintenance.run_task", fake_run_task)
        maintenance(si, "h", "enter", submit=True, task_timeout=120.0)
        assert captured[0] == 120.0

    def test_task_fault_raises_value_error(self, monkeypatch: Any) -> None:
        si, content, host_mo = _make_si(in_maintenance=False)
        _patch_find_host(monkeypatch, host_mo)
        _patch_run_task(monkeypatch, side_effect=Exception("EnterMaintenanceFault"))
        with pytest.raises(ValueError, match="EnterMaintenanceFault"):
            maintenance(si, "h", "enter", submit=True)


# ---------------------------------------------------------------------------
# CLI (_main)
# ---------------------------------------------------------------------------


def _fake_session(monkeypatch: Any, host_mo: Any) -> MagicMock:
    """Wire vcenter_session to yield a fake SI that uses host_mo."""
    si_mock = MagicMock()
    content = MagicMock()
    content.about.instanceUuid = "VCSA-UUID"
    si_mock.RetrieveContent.return_value = content

    @contextmanager
    def fake_ctx(**kwargs: Any):
        yield si_mock

    monkeypatch.setattr("vcenter.maintenance.vcenter_session", fake_ctx)
    monkeypatch.setattr("vcenter.maintenance.find_host", lambda c, n: host_mo)
    return si_mock


class TestMain:
    def test_status_exit_code_zero(self, monkeypatch: Any, capsys: Any) -> None:
        _, _, host_mo = _make_si(in_maintenance=False)
        _fake_session(monkeypatch, host_mo)
        rc = _main(["--host", "h", "--action", "status"])
        assert rc == 0
        assert "not in maintenance" in capsys.readouterr().out

    def test_dryrun_enter(self, monkeypatch: Any, capsys: Any) -> None:
        _, _, host_mo = _make_si(in_maintenance=False)
        _fake_session(monkeypatch, host_mo)
        rc = _main(["--host", "h", "--action", "enter"])
        assert rc == 0
        assert "DRY RUN" in capsys.readouterr().out

    def test_dryrun_exit(self, monkeypatch: Any, capsys: Any) -> None:
        _, _, host_mo = _make_si(in_maintenance=True)
        _fake_session(monkeypatch, host_mo)
        rc = _main(["--host", "h", "--action", "exit"])
        assert rc == 0
        assert "DRY RUN" in capsys.readouterr().out

    def test_json_output(self, monkeypatch: Any, capsys: Any) -> None:
        _, _, host_mo = _make_si(in_maintenance=False)
        _fake_session(monkeypatch, host_mo)
        rc = _main(["--host", "h", "--action", "status", "--json"])
        assert rc == 0
        # --json suppresses maintenance()'s own [STATUS] print (guarded by
        # as_json) so stdout is emit()'s single JSON line, and nothing else.
        out = capsys.readouterr().out
        lines = out.strip("\n").splitlines()
        assert len(lines) == 1
        data = json.loads(lines[0])
        assert data["action"] == "status"
        assert data["host"] == "h"
        assert data["changed"] is False

    def test_noop_output(self, monkeypatch: Any, capsys: Any) -> None:
        _, _, host_mo = _make_si(in_maintenance=True)  # already in maintenance
        _fake_session(monkeypatch, host_mo)
        monkeypatch.setattr("vcenter.maintenance.run_safety_check", MagicMock())
        rc = _main(["--host", "h", "--action", "enter", "--submit"])
        assert rc == 0
        assert "NO-OP" in capsys.readouterr().out

    def test_submit_enter_calls_task(self, monkeypatch: Any) -> None:
        _, _, host_mo = _make_si(in_maintenance=False)
        _fake_session(monkeypatch, host_mo)
        monkeypatch.setattr("vcenter.maintenance.run_safety_check", MagicMock())
        monkeypatch.setattr("vcenter.maintenance.run_task", MagicMock())
        rc = _main(["--host", "h", "--action", "enter", "--submit"])
        assert rc == 0
        host_mo.EnterMaintenanceMode_Task.assert_called_once()

    def test_submit_enter_denied_by_safety_guard(self, monkeypatch: Any, tmp_path: Any) -> None:
        """An unclassified host with --submit must return exit 4, no task run."""
        _, _, host_mo = _make_si(in_maintenance=False)
        _fake_session(monkeypatch, host_mo)
        run_task_mock = MagicMock()
        monkeypatch.setattr("vcenter.maintenance.run_task", run_task_mock)
        cfg = tmp_path / "safety.yaml"
        cfg.write_text("version: 1\nvalidation_test_patterns: []\nowned: {}\n")

        rc = _main(["--host", "h", "--action", "enter", "--submit", "--safety-config", str(cfg)])

        assert rc == 4
        host_mo.EnterMaintenanceMode_Task.assert_not_called()
        run_task_mock.assert_not_called()

    @pytest.mark.parametrize(
        ("config", "approve", "expected_rc"),
        [
            ("owned_hosts: {lab: [h]}", True, 0),
            ("owned_hosts: {lab: [h]}", False, 3),
            # VM entries never authorise a host: neither a glob nor an owned VM name.
            ("validation_test_patterns: ['h*']", True, 4),
            ("owned: {lab: [h]}", True, 4),
        ],
    )
    def test_submit_enter_classifies_the_target_as_a_host(
        self, monkeypatch: Any, tmp_path: Any, config: str, approve: bool, expected_rc: int
    ) -> None:
        _, _, host_mo = _make_si(in_maintenance=False)
        _fake_session(monkeypatch, host_mo)
        monkeypatch.setattr("vcenter.maintenance.run_task", MagicMock())
        cfg = tmp_path / "safety.yaml"
        cfg.write_text(f"version: 1\n{config}\n")
        argv = ["--host", "h", "--action", "enter", "--submit", "--safety-config", str(cfg)]

        rc = _main([*argv, "--approve"] if approve else argv)

        assert rc == expected_rc
        assert host_mo.EnterMaintenanceMode_Task.called is (expected_rc == 0)


# ---------------------------------------------------------------------------
# --json contract: stdout must be a single line of valid JSON, and nothing
# else — no [PREFLIGHT]/[DRY RUN]/[STATUS] banner leaking from maintenance().
# ---------------------------------------------------------------------------


class TestJsonContract:
    def test_ro_preflight_json_stdout_is_single_json_line(
        self, monkeypatch: Any, capsys: Any
    ) -> None:
        _, _, host_mo = _make_si(in_maintenance=False)
        _fake_session(monkeypatch, host_mo)

        rc = _main(["--host", "h", "--action", "enter", "--json", "--ro"])

        assert rc == 0
        out = capsys.readouterr().out
        lines = out.strip("\n").splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["dry_run"] is True

    def test_plain_dry_run_json_stdout_is_single_json_line(
        self, monkeypatch: Any, capsys: Any
    ) -> None:
        _, _, host_mo = _make_si(in_maintenance=False)
        _fake_session(monkeypatch, host_mo)

        rc = _main(["--host", "h", "--action", "enter", "--json"])

        assert rc == 0
        out = capsys.readouterr().out
        lines = out.strip("\n").splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["dry_run"] is True

    def test_value_error_returns_1_plain(self, monkeypatch: Any, capsys: Any) -> None:
        _, _, host_mo = _make_si(in_maintenance=False)
        _fake_session(monkeypatch, host_mo)
        monkeypatch.setattr(
            "vcenter.maintenance.maintenance",
            MagicMock(side_effect=ValueError("Host 'h' not found")),
        )

        rc = _main(["--host", "h", "--action", "enter"])

        assert rc == 1
        assert "error: Host 'h' not found" in capsys.readouterr().out

    def test_value_error_returns_1_json(self, monkeypatch: Any, capsys: Any) -> None:
        _, _, host_mo = _make_si(in_maintenance=False)
        _fake_session(monkeypatch, host_mo)
        monkeypatch.setattr(
            "vcenter.maintenance.maintenance",
            MagicMock(side_effect=ValueError("Host 'h' not found")),
        )

        rc = _main(["--host", "h", "--action", "enter", "--json"])

        assert rc == 1
        out = capsys.readouterr().out
        lines = out.strip("\n").splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["error"] == "Host 'h' not found"


# ---------------------------------------------------------------------------
# CLI defaults
# ---------------------------------------------------------------------------


class TestDefaultRole:
    def test_default_role_is_ops(self, monkeypatch: Any) -> None:
        import argparse

        from vcenter import maintenance

        captured: dict[str, object] = {}
        original = maintenance.add_role_flags

        def spy(parser: argparse.ArgumentParser, **kwargs: Any) -> None:
            captured.update(kwargs)
            original(parser, **kwargs)

        monkeypatch.setattr(maintenance, "add_role_flags", spy)

        with pytest.raises(SystemExit):
            maintenance._main(["--help"])

        assert captured["default_role"] == "ops"
