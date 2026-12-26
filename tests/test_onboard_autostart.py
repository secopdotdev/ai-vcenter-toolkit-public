"""``autostart = true`` in an onboard spec: ensure_autostart after the VM exists."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError
from pyVmomi import vim

from tests.test_onboard import _ready_provision_result, _Spies, _write, fake_session  # noqa: F401
from vcenter import onboard
from vcenter.guest.creds import RetrieveResult
from vcenter.guest.readiness import ReadinessResult, ReadinessState
from vcenter.host import AutostartResult
from vcenter.provision.spec import VmSpec, load_spec


def _spec(tmp_path: Path, *, autostart: bool = True) -> str:
    flag = "autostart = true\n" if autostart else ""
    return _write(
        tmp_path,
        f'name = "v"\ndatastore = "ds1"\n{flag}[source]\nkind = "clone"\ntemplate = "ubuntu"\n',
    )


def _result(status: str, *, submit: bool = True, reason: str | None = None) -> AutostartResult:
    return AutostartResult(
        status=status,
        dry_run=not submit,
        changed=status == "done",
        vm="v",
        host="192.0.2.11",
        plan=["powerOn 'v' at startOrder 3"],
        reason=reason,
    )


class _Chain(_Spies):
    ensure_autostart: MagicMock
    si: Any


@pytest.fixture
def chain(tmp_path, monkeypatch, fake_session):  # noqa: F811
    spies = _Chain(monkeypatch)
    spies.provision_clone.return_value = _ready_provision_result()
    spies.wait_ready.return_value = ReadinessResult(
        state=ReadinessState.READY, vm_ip="192.0.2.99", detail="ok"
    )
    spies.retrieve_to_file.return_value = RetrieveResult(
        vm="v", field="password", path=str(tmp_path / "v.pw")
    )
    spies.onboard_vm.return_value = tmp_path / "vcenter-vms"
    spies.ensure_autostart = MagicMock(name="ensure_autostart", return_value=_result("done"))
    monkeypatch.setattr(onboard, "ensure_autostart", spies.ensure_autostart, raising=False)
    spies.si = fake_session
    monkeypatch.setattr(onboard, "check_autostart_privilege", lambda si, spec: None)
    return spies


def test_spec_field_defaults_off_and_takes_true():
    base: dict[str, Any] = {"name": "v", "source": {"kind": "clone", "template": "t"}}
    assert VmSpec.model_validate(base).autostart is False
    assert VmSpec.model_validate({**base, "autostart": True}).autostart is True
    with pytest.raises(ValidationError):
        VmSpec.model_validate({**base, "autostart": "maybe"})


def test_dry_run_shows_the_autostart_plan_and_opens_no_session(
    tmp_path, chain, capsys, monkeypatch
):
    monkeypatch.setattr(
        onboard,
        "vcenter_session",
        lambda **k: (_ for _ in ()).throw(AssertionError("dry-run opened a session")),
    )
    assert onboard._main(["--spec", _spec(tmp_path)]) == 0
    out = capsys.readouterr().out.lower()
    assert "autostart" in out and "poweron" in out
    chain.ensure_autostart.assert_not_called()


def test_dry_run_without_the_flag_has_no_autostart_line(tmp_path, chain, capsys):
    assert onboard._main(["--spec", _spec(tmp_path, autostart=False)]) == 0
    assert "autostart" not in capsys.readouterr().out.lower()


def test_submit_applies_autostart_after_provision_and_before_readiness(tmp_path, chain):
    order: list[str] = []
    chain.provision_clone.side_effect = lambda *a, **k: (
        order.append("provision"),
        _ready_provision_result(),
    )[1]
    chain.ensure_autostart.side_effect = lambda *a, **k: (
        order.append("autostart"),
        _result("done"),
    )[1]
    chain.wait_ready.side_effect = lambda *a, **k: (
        order.append("readiness"),
        ReadinessResult(state=ReadinessState.READY, vm_ip="192.0.2.99", detail="ok"),
    )[1]

    assert onboard._main(["--spec", _spec(tmp_path), "--submit"]) == 0

    assert order == ["provision", "autostart", "readiness"]
    args, kwargs = chain.ensure_autostart.call_args
    assert args == (chain.si, "v") and kwargs["submit"] is True


def test_not_requested_means_ensure_autostart_is_never_called(tmp_path, chain):
    assert onboard._main(["--spec", _spec(tmp_path, autostart=False), "--submit"]) == 0
    chain.ensure_autostart.assert_not_called()


@pytest.mark.parametrize("status", ["done", "pass"])
def test_done_and_already_configured_both_succeed(tmp_path, chain, status, capsys):
    chain.ensure_autostart.return_value = _result(status)
    assert onboard._main(["--spec", _spec(tmp_path), "--submit"]) == 0
    assert f"autostart={status}" in capsys.readouterr().out


@pytest.mark.parametrize("status", ["failed", "blocked"])
def test_failed_or_blocked_fails_the_onboard_with_a_clear_message(tmp_path, chain, status, capsys):
    chain.ensure_autostart.return_value = _result(
        status, reason="ReconfigureAutostart failed: no privilege"
    )
    rc = onboard._main(["--spec", _spec(tmp_path), "--submit"])
    assert rc == 1
    out = capsys.readouterr().out
    assert "autostart" in out and status in out and "no privilege" in out
    chain.wait_ready.assert_not_called()
    chain.retrieve_to_file.assert_not_called()
    chain.onboard_vm.assert_not_called()


def test_ro_preflight_never_applies_autostart(tmp_path, chain):
    assert onboard._main(["--spec", _spec(tmp_path), "--ro"]) == 0
    chain.ensure_autostart.assert_not_called()


# --- privilege preflight before any VM exists --------------------------------

# Aliased through Any: pyright cannot see the dynamic pyVmomi DataObject constructors.
_UserPrivilegeResult: Any = vim.AuthorizationManager.UserPrivilegeResult
_RuntimeInfo: Any = vim.vm.RuntimeInfo


def _priv_si(privs: list[str], host: Any) -> MagicMock:
    si = MagicMock(name="si")
    content = si.RetrieveContent.return_value
    content.sessionManager.currentSession.userName = "svc-rw"
    content.authorizationManager.FetchUserPrivilegeOnEntities.return_value = [
        _UserPrivilegeResult(entity=host, privileges=privs)
    ]
    return si


def _vm_on(host: Any) -> MagicMock:
    vm = MagicMock(spec=vim.VirtualMachine)
    vm.runtime = _RuntimeInfo(host=host, connectionState="connected", powerState="poweredOff")
    return vm


def _spec_obj(tmp_path: Path) -> VmSpec:
    return load_spec(_spec(tmp_path))


def test_preflight_blocks_without_privilege_and_names_the_fix(tmp_path, monkeypatch):
    host = vim.HostSystem("host-9")
    si = _priv_si(["System.View"], host)
    monkeypatch.setattr(onboard, "find_vm", lambda c, n: _vm_on(host))
    reason = onboard.check_autostart_privilege(si, _spec_obj(tmp_path))
    assert reason is not None
    assert "python -m vcenter.rbac ensure-toolkit-roles --role admin --submit" in reason
    call = si.RetrieveContent().authorizationManager.FetchUserPrivilegeOnEntities.call_args
    assert call.args == ([host], "svc-rw")


def test_preflight_passes_with_privilege(tmp_path, monkeypatch):
    host = vim.HostSystem("host-9")
    si = _priv_si(["System.View", "Host.Config.AutoStart"], host)
    monkeypatch.setattr(onboard, "find_vm", lambda c, n: _vm_on(host))
    assert onboard.check_autostart_privilege(si, _spec_obj(tmp_path)) is None


def test_preflight_unreadable_is_blocked(tmp_path, monkeypatch):
    host = vim.HostSystem("host-9")
    si = _priv_si([], host)
    si.RetrieveContent().authorizationManager.FetchUserPrivilegeOnEntities.side_effect = (
        RuntimeError("boom")
    )
    monkeypatch.setattr(onboard, "find_vm", lambda c, n: _vm_on(host))
    assert onboard.check_autostart_privilege(si, _spec_obj(tmp_path)) is not None


def test_submit_creates_no_vm_when_preflight_blocks(tmp_path, chain, monkeypatch):
    monkeypatch.setattr(onboard, "check_autostart_privilege", lambda si, spec: "no priv; run X")
    res = onboard.run_onboard(_spec(tmp_path), submit=True, role="rw", ro_preflight=False)
    assert res.exit_code == 1
    assert res.autostart == "blocked"
    assert res.error_detail and "no priv" in res.error_detail
    chain.provision_clone.assert_not_called()
    chain.ensure_autostart.assert_not_called()


def test_preflight_checks_the_host_of_the_named_pool(tmp_path, monkeypatch):
    host = vim.HostSystem("host-9")
    si = _priv_si(["Host.Config.AutoStart"], host)
    pool = MagicMock(name="pool")
    pool.owner.host = [host]
    monkeypatch.setattr(onboard, "find_resource_pool", lambda c, n: pool if n == "rp1" else None)
    monkeypatch.setattr(onboard, "find_vm", lambda c, n: pytest.fail("looked up the template"))
    spec = _spec_obj(tmp_path).model_copy(update={"resource_pool": "rp1"})
    assert onboard.check_autostart_privilege(si, spec) is None
    call = si.RetrieveContent().authorizationManager.FetchUserPrivilegeOnEntities.call_args
    assert call.args == ([host], "svc-rw")


def test_preflight_without_a_knowable_host_warns_and_reads_no_privilege(tmp_path, caplog):
    si = _priv_si([], vim.HostSystem("host-9"))
    text = (
        'name = "v"\ndatastore = "ds1"\nautostart = true\n[source]\nkind = "ovf"\npath = "v.ovf"\n'
    )
    spec = load_spec(_write(tmp_path, text))
    assert onboard.check_autostart_privilege(si, spec) is None
    assert "not preflighted" in caplog.text
    content = si.RetrieveContent.return_value
    content.authorizationManager.FetchUserPrivilegeOnEntities.assert_not_called()


def test_preflight_ignores_a_privilege_reported_for_another_host(tmp_path, monkeypatch):
    host = vim.HostSystem("host-9")
    si = _priv_si(["Host.Config.AutoStart"], vim.HostSystem("host-10"))
    monkeypatch.setattr(onboard, "find_vm", lambda c, n: _vm_on(host))
    reason = onboard.check_autostart_privilege(si, _spec_obj(tmp_path))
    assert reason is not None and "lacks Host.Config.AutoStart" in reason
