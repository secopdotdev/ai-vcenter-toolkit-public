# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
"""Hermetic tests for vcenter.unregister — no live vCenter required.

Patch target (module-level): vcenter.unregister.find_vm / vcenter_session.
Only ManagedObject method calls (UnregisterVM) are mocked.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from vcenter.inventory import DuplicateNameError
from vcenter.unregister import UnregisterResult, _main, unregister_vm

# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _si():
    si = MagicMock()
    content = MagicMock()
    si.RetrieveContent.return_value = content
    return si, content


def _vm(
    name="stale-vm",
    moid="vm-101",
    conn="orphaned",
    power="poweredOff",
    vmx="[datastore1] stale-vm/stale-vm.vmx",
):
    vm = MagicMock()
    vm.name = name
    vm._moId = moid
    vm.runtime.connectionState = conn
    vm.runtime.powerState = power
    vm.config.files.vmPathName = vmx
    vm.UnregisterVM = MagicMock(return_value=None)
    return vm


def _patch(monkeypatch, vm):
    monkeypatch.setattr("vcenter.unregister.find_vm", lambda c, n: vm)


# ---------------------------------------------------------------------------
# unregister_vm
# ---------------------------------------------------------------------------


class TestUnregisterVm:
    def test_dryrun_orphaned_passes_guards(self, monkeypatch: Any) -> None:
        _patch(monkeypatch, _vm())
        si, _ = _si()
        r = unregister_vm(si, "stale-vm", expect_moref="vm-101", submit=False)
        assert r.dry_run and not r.refused and not r.applied
        assert r.connection_state == "orphaned"

    def test_refuse_connected_vm(self, monkeypatch: Any) -> None:
        _patch(monkeypatch, _vm(conn="connected"))
        si, _ = _si()
        r = unregister_vm(si, "stale-vm", submit=False)
        assert r.refused and any("connectionState" in x for x in r.refusals)

    def test_refuse_powered_on(self, monkeypatch: Any) -> None:
        # orphaned but somehow poweredOn -> belt-and-suspenders guard fires
        _patch(monkeypatch, _vm(power="poweredOn"))
        si, _ = _si()
        r = unregister_vm(si, "stale-vm", submit=False)
        assert r.refused and any("powerState" in x for x in r.refusals)

    def test_refuse_moref_mismatch(self, monkeypatch: Any) -> None:
        _patch(monkeypatch, _vm(moid="vm-101"))
        si, _ = _si()
        r = unregister_vm(si, "stale-vm", expect_moref="vm-DIFFERENT", submit=False)
        assert r.refused and any("MoRef" in x for x in r.refusals)

    def test_submit_refused_raises(self, monkeypatch: Any) -> None:
        _patch(monkeypatch, _vm(conn="connected"))
        si, _ = _si()
        with pytest.raises(ValueError, match="REFUSED"):
            unregister_vm(si, "stale-vm", submit=True)

    def test_submit_unregisters_clean_orphan(self, monkeypatch: Any) -> None:
        vm = _vm()
        _patch(monkeypatch, vm)
        si, _ = _si()
        r = unregister_vm(si, "stale-vm", submit=True)
        assert r.applied is True and not r.refused
        vm.UnregisterVM.assert_called_once_with()

    def test_inaccessible_state_allowed(self, monkeypatch: Any) -> None:
        vm = _vm(conn="inaccessible")
        _patch(monkeypatch, vm)
        si, _ = _si()
        r = unregister_vm(si, "stale-vm", submit=True)
        assert r.applied is True
        vm.UnregisterVM.assert_called_once_with()

    def test_vm_not_found_raises(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.unregister.find_vm", lambda c, n: None)
        si, _ = _si()
        with pytest.raises(ValueError, match="not found"):
            unregister_vm(si, "ghost", submit=False)

    def test_expect_moref_picks_the_stale_record_among_same_named_vms(self) -> None:
        live = _vm(moid="vm-7", conn="connected", power="poweredOn")
        stale = _vm(moid="vm-101")
        si, content = _si()
        content.viewManager.CreateContainerView.return_value.view = [live, stale]
        r = unregister_vm(si, "stale-vm", expect_moref="vm-101", submit=True)
        assert r.applied and r.moref == "vm-101"
        stale.UnregisterVM.assert_called_once_with()
        live.UnregisterVM.assert_not_called()

    @pytest.mark.parametrize("moref", [None, "vm-999"])
    def test_same_named_vms_need_a_matching_moref(self, moref: str | None) -> None:
        vms = [_vm(moid="vm-7"), _vm(moid="vm-101")]
        si, content = _si()
        content.viewManager.CreateContainerView.return_value.view = vms
        with pytest.raises(DuplicateNameError):
            unregister_vm(si, "stale-vm", expect_moref=moref, submit=True)
        for vm in vms:
            vm.UnregisterVM.assert_not_called()

    def test_config_fault_tolerated(self, monkeypatch: Any) -> None:
        vm = _vm()
        type(vm.config.files).vmPathName = property(
            lambda self: (_ for _ in ()).throw(RuntimeError("orphan config fault"))
        )
        _patch(monkeypatch, vm)
        si, _ = _si()
        r = unregister_vm(si, "stale-vm", submit=False)
        assert r.vmx_path == "?" and r.dry_run


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestUnregisterCLI:
    def _session(self, monkeypatch, si):
        from contextlib import contextmanager

        @contextmanager
        def fake(**kw: Any):
            yield si

        monkeypatch.setattr("vcenter.unregister.vcenter_session", fake)

    def test_cli_dryrun(self, monkeypatch: Any, capsys: Any) -> None:
        si, _ = _si()
        self._session(monkeypatch, si)
        monkeypatch.setattr("vcenter.unregister.find_vm", lambda c, n: _vm())
        rc = _main(["--vm", "stale-vm", "--expect-moref", "vm-101"])
        assert rc == 0
        assert "DRY RUN" in capsys.readouterr().out

    def test_cli_refused_shows_reason(self, monkeypatch: Any, capsys: Any) -> None:
        si, _ = _si()
        self._session(monkeypatch, si)
        monkeypatch.setattr("vcenter.unregister.find_vm", lambda c, n: _vm(conn="connected"))
        rc = _main(["--vm", "stale-vm"])
        assert rc == 0
        assert "REFUSED" in capsys.readouterr().out

    def test_cli_json(self, monkeypatch: Any, capsys: Any) -> None:
        import json

        si, _ = _si()
        self._session(monkeypatch, si)
        monkeypatch.setattr("vcenter.unregister.find_vm", lambda c, n: _vm())
        rc = _main(["--vm", "stale-vm", "--json"])
        assert rc == 0
        data = json.loads(capsys.readouterr().out)
        assert data["connection_state"] == "orphaned" and data["applied"] is False

    @pytest.mark.parametrize("as_json", [False, True])
    def test_cli_value_error_is_not_a_traceback(
        self, monkeypatch: Any, capsys: Any, as_json: bool
    ) -> None:
        import json

        si, _ = _si()
        self._session(monkeypatch, si)
        monkeypatch.setattr("vcenter.unregister.find_vm", lambda c, n: None)
        assert _main(["--vm", "stale-vm", *(["--json"] if as_json else [])]) == 1
        out = capsys.readouterr().out
        message = json.loads(out.splitlines()[-1])["error"] if as_json else out
        assert "not found" in message

    def test_cli_ro_json_stdout_is_json_only(self, monkeypatch: Any, capsys: Any) -> None:
        import json

        si, _ = _si()
        self._session(monkeypatch, si)
        monkeypatch.setattr("vcenter.unregister.find_vm", lambda c, n: _vm())
        assert _main(["--vm", "stale-vm", "--ro", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["applied"] is False

    def test_cli_preflight_prints_banner(self, monkeypatch: Any, capsys: Any) -> None:
        si, _ = _si()
        self._session(monkeypatch, si)
        monkeypatch.setattr("vcenter.unregister.find_vm", lambda c, n: _vm())
        rc = _main(["--vm", "stale-vm", "--ro"])
        assert rc == 0
        assert "PREFLIGHT" in capsys.readouterr().out

    def test_isinstance_result(self) -> None:
        assert issubclass(UnregisterResult, object)

    def test_submit_denied_by_safety_guard(self, monkeypatch: Any, tmp_path: Any) -> None:
        """An unclassified VM with --submit must return exit 4; vCenter never contacted."""
        session_spy = MagicMock()
        monkeypatch.setattr("vcenter.unregister.vcenter_session", session_spy)
        cfg = tmp_path / "safety.yaml"
        cfg.write_text("version: 1\nvalidation_test_patterns: []\nowned: {}\n")

        rc = _main(["--vm", "stale-vm", "--submit", "--safety-config", str(cfg)])

        assert rc == 4
        session_spy.assert_not_called()
