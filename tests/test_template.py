"""Hermetic tests for vcenter.template — no live vCenter required.

The ServiceInstance and the VirtualMachine managed object are MagicMocks (managed-object
*method calls* only). ``vm.runtime`` and ``vm.config`` are real ``vim.vm.RuntimeInfo`` and
``vim.vm.ConfigInfo`` DataObjects. A value a real DataObject refuses to hold (a ``None`` power
state, a non-bool template flag: the "unparseable response" cases) is carried by a plain
``SimpleNamespace`` fake instead. Patch targets:
  vcenter.template.find_vm, vcenter.template.vcenter_session (for _main).
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

from vcenter.template import StateUnknownError, TemplateResult, _main, mark_template

_ON = vim.VirtualMachinePowerState.poweredOn  # type: ignore[attr-defined]
_OFF = vim.VirtualMachinePowerState.poweredOff  # type: ignore[attr-defined]
_SUSPENDED = vim.VirtualMachinePowerState.suspended  # type: ignore[attr-defined]


def _runtime(power_state: Any) -> Any:
    """Real RuntimeInfo; a plain fake only for a value the DataObject refuses to hold."""
    try:
        return vim.vm.RuntimeInfo(powerState=power_state)  # type: ignore[call-arg]
    except TypeError:
        return SimpleNamespace(powerState=power_state)


def _config(template: Any) -> Any:
    """Real ConfigInfo; a plain fake only for a value the DataObject refuses to hold."""
    try:
        return vim.vm.ConfigInfo(template=template)  # type: ignore[call-arg]
    except TypeError:
        return SimpleNamespace(template=template)


def _make_vm(
    power_state: Any = _OFF, *, template: Any = False, effective: bool = True
) -> MagicMock:
    """Fake VM; MarkAsTemplate flips config.template (like vSphere) when *effective*."""
    vm = MagicMock()
    vm.runtime = _runtime(power_state)
    vm.config = _config(template)

    def _mark() -> None:
        if effective:
            vm.config.template = True

    vm.MarkAsTemplate.side_effect = _mark
    return vm


def _patch_find_vm(monkeypatch: Any, vm: Any) -> None:
    monkeypatch.setattr("vcenter.template.find_vm", lambda c, n: vm)


def _fake_session(monkeypatch: Any, si: Any | None = None) -> MagicMock:
    si = si or MagicMock()
    spy = MagicMock()

    @contextmanager
    def _fake(**kwargs: Any):
        spy(**kwargs)
        yield si

    monkeypatch.setattr("vcenter.template.vcenter_session", _fake)
    return spy


def _safety_cfg(tmp_path: Path, body: str) -> str:
    cfg = tmp_path / "safety.yaml"
    cfg.write_text(body)
    return str(cfg)


_ALLOW = "version: 1\nvalidation_test_patterns: ['ubuntu-*']\nowned: {}\n"
_OWNED = "version: 1\nvalidation_test_patterns: []\nowned: {proj: [ubuntu-base]}\n"
_DENY = "version: 1\nvalidation_test_patterns: []\nowned: {}\n"


# ---------------------------------------------------------------------------
# mark_template — library
# ---------------------------------------------------------------------------


class TestMarkTemplate:
    def test_already_template_is_noop(self, monkeypatch: Any) -> None:
        vm = _make_vm(_OFF, template=True)
        _patch_find_vm(monkeypatch, vm)
        r = mark_template(MagicMock(), "ubuntu-base", submit=True)
        assert r == TemplateResult(
            dry_run=False,
            name="ubuntu-base",
            power_state=str(_OFF),
            is_template=True,
            action="none",
            changed=False,
        )
        vm.MarkAsTemplate.assert_not_called()

    def test_already_template_powered_on_state_still_noop(self, monkeypatch: Any) -> None:
        vm = _make_vm(_ON, template=True)
        _patch_find_vm(monkeypatch, vm)
        assert mark_template(MagicMock(), "x", submit=True).changed is False
        vm.MarkAsTemplate.assert_not_called()

    def test_not_found_raises(self, monkeypatch: Any) -> None:
        _patch_find_vm(monkeypatch, None)
        with pytest.raises(ValueError, match="not found"):
            mark_template(MagicMock(), "ghost", submit=True)

    @pytest.mark.parametrize("state", [_ON, _SUSPENDED])
    def test_not_powered_off_refused_in_both_modes(self, monkeypatch: Any, state: Any) -> None:
        vm = _make_vm(state)
        _patch_find_vm(monkeypatch, vm)
        for submit in (False, True):
            with pytest.raises(ValueError, match=r"vcenter\.power --name vm --action shutdown"):
                mark_template(MagicMock(), "vm", submit=submit)
        vm.MarkAsTemplate.assert_not_called()

    def test_dry_run_makes_no_call(self, monkeypatch: Any) -> None:
        vm = _make_vm(_OFF)
        _patch_find_vm(monkeypatch, vm)
        r = mark_template(MagicMock(), "vm")
        assert r.dry_run is True
        assert r.changed is False
        assert r.action == "mark-as-template"
        assert r.power_state == str(_OFF)
        assert r.is_template is False
        vm.MarkAsTemplate.assert_not_called()

    def test_submit_calls_once_and_postchecks(self, monkeypatch: Any) -> None:
        vm = _make_vm(_OFF)
        _patch_find_vm(monkeypatch, vm)
        r = mark_template(MagicMock(), "vm", submit=True)
        vm.MarkAsTemplate.assert_called_once_with()
        assert r.changed is True
        assert r.dry_run is False
        assert r.is_template is True
        assert vm.config.template is True

    def test_postcheck_false_raises(self, monkeypatch: Any) -> None:
        vm = _make_vm(_OFF, effective=False)
        _patch_find_vm(monkeypatch, vm)
        with pytest.raises(ValueError, match="postcheck"):
            mark_template(MagicMock(), "vm", submit=True)
        vm.MarkAsTemplate.assert_called_once_with()

    def test_postcheck_vm_vanished_raises(self, monkeypatch: Any) -> None:
        vm = _make_vm(_OFF)
        calls = iter([vm, None])
        monkeypatch.setattr("vcenter.template.find_vm", lambda c, n: next(calls))
        with pytest.raises(ValueError, match="postcheck"):
            mark_template(MagicMock(), "vm", submit=True)

    def test_mark_fault_becomes_value_error(self, monkeypatch: Any) -> None:
        vm = _make_vm(_OFF)
        vm.MarkAsTemplate.side_effect = RuntimeError("boom")
        _patch_find_vm(monkeypatch, vm)
        with pytest.raises(ValueError, match="boom"):
            mark_template(MagicMock(), "vm", submit=True)

    @pytest.mark.parametrize("template", [None, "yes", 1])
    def test_unparseable_template_flag_is_unknown(self, monkeypatch: Any, template: Any) -> None:
        vm = _make_vm(_OFF, template=template)
        _patch_find_vm(monkeypatch, vm)
        with pytest.raises(StateUnknownError):
            mark_template(MagicMock(), "vm", submit=True)
        vm.MarkAsTemplate.assert_not_called()

    def test_missing_config_is_unknown(self, monkeypatch: Any) -> None:
        vm = _make_vm(_OFF)
        vm.config = None
        _patch_find_vm(monkeypatch, vm)
        with pytest.raises(StateUnknownError):
            mark_template(MagicMock(), "vm", submit=True)

    @pytest.mark.parametrize("state", [None, "poweredOff-ish", 7])
    def test_unknown_power_state_is_unknown(self, monkeypatch: Any, state: Any) -> None:
        vm = _make_vm(state)
        _patch_find_vm(monkeypatch, vm)
        with pytest.raises(StateUnknownError):
            mark_template(MagicMock(), "vm", submit=True)
        vm.MarkAsTemplate.assert_not_called()

    def test_postcheck_unparseable_is_unknown(self, monkeypatch: Any) -> None:
        vm = _make_vm(_OFF, effective=False)

        def _mark() -> None:
            vm.config = SimpleNamespace(template=None)

        vm.MarkAsTemplate.side_effect = _mark
        _patch_find_vm(monkeypatch, vm)
        with pytest.raises(StateUnknownError):
            mark_template(MagicMock(), "vm", submit=True)

    def test_library_never_prints(self, monkeypatch: Any, capsys: Any) -> None:
        _patch_find_vm(monkeypatch, _make_vm(_OFF))
        mark_template(MagicMock(), "vm")
        mark_template(MagicMock(), "vm", submit=True)
        assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# _main — CLI and safety wiring
# ---------------------------------------------------------------------------


class TestMain:
    def test_name_required(self) -> None:
        with pytest.raises(SystemExit) as exc:
            _main([])
        assert exc.value.code == 2

    def test_help_exits_zero(self) -> None:
        with pytest.raises(SystemExit) as exc:
            _main(["--help"])
        assert exc.value.code == 0

    def test_dry_run_json_plan_no_call(self, monkeypatch: Any, tmp_path: Path, capsys: Any) -> None:
        vm = _make_vm(_OFF)
        _patch_find_vm(monkeypatch, vm)
        spy = _fake_session(monkeypatch)
        cfg = _safety_cfg(tmp_path, _ALLOW)
        rc = _main(["--name", "ubuntu-base", "--json", "--safety-config", cfg])
        assert rc == 0
        vm.MarkAsTemplate.assert_not_called()
        assert spy.call_args.kwargs == {"role": "rw"}
        lines = capsys.readouterr().out.strip().splitlines()
        assert len(lines) == 1
        payload = json.loads(lines[0])
        assert payload["name"] == "ubuntu-base"
        assert payload["power_state"] == str(_OFF)
        assert payload["action"] == "mark-as-template"
        assert payload["dry_run"] is True

    def test_human_output(self, monkeypatch: Any, tmp_path: Path, capsys: Any) -> None:
        _patch_find_vm(monkeypatch, _make_vm(_OFF))
        _fake_session(monkeypatch)
        cfg = _safety_cfg(tmp_path, _ALLOW)
        assert _main(["--name", "ubuntu-base", "--safety-config", cfg]) == 0
        assert "[DRY RUN]" in capsys.readouterr().out

    def test_submit_allow_calls_once(self, monkeypatch: Any, tmp_path: Path, capsys: Any) -> None:
        vm = _make_vm(_OFF)
        _patch_find_vm(monkeypatch, vm)
        _fake_session(monkeypatch)
        cfg = _safety_cfg(tmp_path, _ALLOW)
        rc = _main(["--name", "ubuntu-base", "--submit", "--json", "--safety-config", cfg])
        assert rc == 0
        vm.MarkAsTemplate.assert_called_once_with()
        payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert payload["changed"] is True
        assert payload["is_template"] is True

    def test_submit_already_template_exit0_no_call(
        self, monkeypatch: Any, tmp_path: Path, capsys: Any
    ) -> None:
        vm = _make_vm(_OFF, template=True)
        _patch_find_vm(monkeypatch, vm)
        _fake_session(monkeypatch)
        cfg = _safety_cfg(tmp_path, _ALLOW)
        assert _main(["--name", "ubuntu-base", "--submit", "--safety-config", cfg]) == 0
        vm.MarkAsTemplate.assert_not_called()
        assert "[NO-OP]" in capsys.readouterr().out

    def test_not_found_exit1(self, monkeypatch: Any, tmp_path: Path, capsys: Any) -> None:
        _patch_find_vm(monkeypatch, None)
        _fake_session(monkeypatch)
        cfg = _safety_cfg(tmp_path, _ALLOW)
        rc = _main(["--name", "ubuntu-base", "--submit", "--json", "--safety-config", cfg])
        assert rc == 1
        assert "not found" in json.loads(capsys.readouterr().out)["error"]

    def test_powered_on_exit1_human(self, monkeypatch: Any, tmp_path: Path, capsys: Any) -> None:
        vm = _make_vm(_ON)
        _patch_find_vm(monkeypatch, vm)
        _fake_session(monkeypatch)
        cfg = _safety_cfg(tmp_path, _ALLOW)
        rc = _main(["--name", "ubuntu-base", "--submit", "--safety-config", cfg])
        assert rc == 1
        assert "shutdown" in capsys.readouterr().out
        vm.MarkAsTemplate.assert_not_called()

    def test_postcheck_false_exit1(self, monkeypatch: Any, tmp_path: Path) -> None:
        vm = _make_vm(_OFF, effective=False)
        _patch_find_vm(monkeypatch, vm)
        _fake_session(monkeypatch)
        cfg = _safety_cfg(tmp_path, _ALLOW)
        assert _main(["--name", "ubuntu-base", "--submit", "--safety-config", cfg]) == 1

    def test_unknown_state_exit2(self, monkeypatch: Any, tmp_path: Path, capsys: Any) -> None:
        vm = _make_vm(_OFF, template=None)
        _patch_find_vm(monkeypatch, vm)
        _fake_session(monkeypatch)
        cfg = _safety_cfg(tmp_path, _ALLOW)
        rc = _main(["--name", "ubuntu-base", "--submit", "--json", "--safety-config", cfg])
        assert rc == 2
        assert "error" in json.loads(capsys.readouterr().out)
        vm.MarkAsTemplate.assert_not_called()

    def test_unknown_state_exit2_human(self, monkeypatch: Any, tmp_path: Path, capsys: Any) -> None:
        _patch_find_vm(monkeypatch, _make_vm(_OFF, template=None))
        _fake_session(monkeypatch)
        cfg = _safety_cfg(tmp_path, _ALLOW)
        assert _main(["--name", "ubuntu-base", "--safety-config", cfg]) == 2
        assert "error:" in capsys.readouterr().out

    # ---- safety -------------------------------------------------------------

    def test_deny_submit_exit4_no_session(
        self, monkeypatch: Any, tmp_path: Path, capsys: Any
    ) -> None:
        vm = _make_vm(_OFF)
        _patch_find_vm(monkeypatch, vm)
        spy = _fake_session(monkeypatch)
        cfg = _safety_cfg(tmp_path, _DENY)
        rc = _main(["--name", "ubuntu-base", "--submit", "--safety-config", cfg])
        assert rc == 4
        spy.assert_not_called()
        vm.MarkAsTemplate.assert_not_called()
        assert "SAFETY DENIED" in capsys.readouterr().err

    def test_no_safety_config_fails_closed(self, monkeypatch: Any) -> None:
        monkeypatch.delenv("VCENTER_SAFETY_CONFIG", raising=False)
        vm = _make_vm(_OFF)
        _patch_find_vm(monkeypatch, vm)
        spy = _fake_session(monkeypatch)
        assert _main(["--name", "ubuntu-base", "--submit"]) == 4
        spy.assert_not_called()
        vm.MarkAsTemplate.assert_not_called()

    def test_require_approval_without_approve_exit3(self, monkeypatch: Any, tmp_path: Path) -> None:
        vm = _make_vm(_OFF)
        _patch_find_vm(monkeypatch, vm)
        spy = _fake_session(monkeypatch)
        cfg = _safety_cfg(tmp_path, _OWNED)
        rc = _main(["--name", "ubuntu-base", "--submit", "--safety-config", cfg])
        assert rc == 3
        spy.assert_not_called()
        vm.MarkAsTemplate.assert_not_called()

    def test_require_approval_with_approve_proceeds(self, monkeypatch: Any, tmp_path: Path) -> None:
        vm = _make_vm(_OFF)
        _patch_find_vm(monkeypatch, vm)
        _fake_session(monkeypatch)
        cfg = _safety_cfg(tmp_path, _OWNED)
        rc = _main(["--name", "ubuntu-base", "--submit", "--approve", "--safety-config", cfg])
        assert rc == 0
        vm.MarkAsTemplate.assert_called_once_with()

    # ---- --ro preflight -----------------------------------------------------

    def test_ro_never_calls_and_forces_role(
        self, monkeypatch: Any, tmp_path: Path, capsys: Any
    ) -> None:
        vm = _make_vm(_OFF)
        _patch_find_vm(monkeypatch, vm)
        spy = _fake_session(monkeypatch)
        cfg = _safety_cfg(tmp_path, _ALLOW)
        rc = _main(["--name", "ubuntu-base", "--ro", "--submit", "--safety-config", cfg])
        assert rc == 0
        vm.MarkAsTemplate.assert_not_called()
        assert spy.call_args.kwargs == {"role": "ro"}
        assert "[PREFLIGHT]" in capsys.readouterr().out

    def test_ro_json_stdout_single_line(
        self, monkeypatch: Any, tmp_path: Path, capsys: Any
    ) -> None:
        _patch_find_vm(monkeypatch, _make_vm(_OFF))
        _fake_session(monkeypatch)
        cfg = _safety_cfg(tmp_path, _ALLOW)
        assert _main(["--name", "ubuntu-base", "--ro", "--json", "--safety-config", cfg]) == 0
        lines = capsys.readouterr().out.strip().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["dry_run"] is True
