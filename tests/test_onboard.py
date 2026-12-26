"""Hermetic tests for vcenter.onboard — the thin sequencing CLI wrapper.

Mirrors tests/test_provision_cli.py's mock boundary: monkeypatch each chained
function as a module attribute on `vcenter.onboard` (not at its definition site),
and stub `vcenter_session` as a @contextmanager yielding a MagicMock. No
httpx.MockTransport is needed here — `retrieve_to_file` is mocked as a whole.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from vcenter import onboard
from vcenter.guest.creds import RetrieveResult
from vcenter.guest.readiness import ReadinessResult, ReadinessState
from vcenter.guest.vault import GuestVaultError


@pytest.fixture
def fake_session(monkeypatch: pytest.MonkeyPatch):
    si = MagicMock(name="si")

    @contextmanager
    def _session(**kwargs):
        yield si

    monkeypatch.setattr(onboard, "vcenter_session", _session)
    return si


def _write(tmp_path: Path, body: str) -> str:
    p = tmp_path / "vm.toml"
    p.write_text(body, encoding="utf-8")
    return str(p)


def _clone_spec(tmp_path: Path, *, with_datastore: bool = True) -> str:
    ds_line = 'datastore = "ds1"\n' if with_datastore else ""
    return _write(
        tmp_path,
        f'name = "v"\n{ds_line}[source]\nkind = "clone"\ntemplate = "ubuntu"\n',
    )


def _ovf_spec(tmp_path: Path, *, kind: str = "ovf") -> str:
    return _write(
        tmp_path,
        f'name = "v"\ndatastore = "ds1"\nresource_pool = "rp1"\n'
        f'[source]\nkind = "{kind}"\npath = "/a.{kind}"\n',
    )


def _iso_spec(tmp_path: Path) -> str:
    return _write(
        tmp_path,
        'name = "v"\ndatastore = "ds1"\nresource_pool = "rp1"\n'
        '[source]\nkind = "iso"\niso_path = "[ds1] u.iso"\n',
    )


class _Spies:
    """Bundle of the 4 chained-step spies, wired onto vcenter.onboard."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch):
        self.provision_clone = MagicMock(name="provision_clone")
        self.wait_ready = MagicMock(name="wait_ready")
        self.retrieve_to_file = MagicMock(name="retrieve_to_file")
        self.onboard_vm = MagicMock(name="onboard_vm")
        monkeypatch.setattr(onboard, "provision_clone", self.provision_clone)
        monkeypatch.setattr(onboard, "wait_ready", self.wait_ready)
        monkeypatch.setattr(onboard, "retrieve_to_file", self.retrieve_to_file)
        monkeypatch.setattr(onboard, "onboard_vm", self.onboard_vm)

    def assert_none_called(self) -> None:
        self.provision_clone.assert_not_called()
        self.wait_ready.assert_not_called()
        self.retrieve_to_file.assert_not_called()
        self.onboard_vm.assert_not_called()


def _ready_provision_result(ip: str = "192.0.2.99") -> MagicMock:
    result = MagicMock(name="DeployResult")
    result.dry_run = False
    result.name = "v"
    result.ip = ip
    return result


# --- dry_run ----------------------------------------------------------------


def test_dry_run_invokes_no_substep_and_lists_all_4_steps(
    tmp_path, fake_session, monkeypatch, capsys
):
    spies = _Spies(monkeypatch)
    spec_path = _clone_spec(tmp_path)

    rc = onboard._main(["--spec", spec_path])

    assert rc == 0
    spies.assert_none_called()
    captured = capsys.readouterr()
    out = captured.out.lower()
    assert "provision" in out
    assert "readiness" in out or "ready" in out
    assert "cred" in out
    assert "ssh" in out


# --- short_circuit variants ---------------------------------------------------


def test_short_circuit_provision_raises(tmp_path, fake_session, monkeypatch):
    spies = _Spies(monkeypatch)
    spies.provision_clone.side_effect = ValueError("template missing")
    spec_path = _clone_spec(tmp_path)

    rc = onboard._main(["--spec", spec_path, "--submit"])

    assert rc != 0
    spies.wait_ready.assert_not_called()
    spies.retrieve_to_file.assert_not_called()
    spies.onboard_vm.assert_not_called()


def test_short_circuit_readiness_still_booting(tmp_path, fake_session, monkeypatch):
    spies = _Spies(monkeypatch)
    spies.provision_clone.return_value = _ready_provision_result()
    spies.wait_ready.return_value = ReadinessResult(
        state=ReadinessState.STILL_BOOTING, vm_ip="192.0.2.99", detail="still booting"
    )
    spec_path = _clone_spec(tmp_path)

    rc = onboard._main(["--spec", spec_path, "--submit"])

    assert rc == 3
    spies.retrieve_to_file.assert_not_called()
    spies.onboard_vm.assert_not_called()


def test_short_circuit_readiness_unreachable(tmp_path, fake_session, monkeypatch):
    spies = _Spies(monkeypatch)
    spies.provision_clone.return_value = _ready_provision_result()
    spies.wait_ready.return_value = ReadinessResult(
        state=ReadinessState.UNREACHABLE, vm_ip="192.0.2.99", detail="ssh refused"
    )
    spec_path = _clone_spec(tmp_path)

    rc = onboard._main(["--spec", spec_path, "--submit"])

    assert rc == 4
    spies.retrieve_to_file.assert_not_called()
    spies.onboard_vm.assert_not_called()


# --- exit_code (full success) ------------------------------------------------


def test_exit_code_full_success_calls_all_4_in_order(tmp_path, fake_session, monkeypatch):
    spies = _Spies(monkeypatch)
    spies.provision_clone.return_value = _ready_provision_result()
    spies.wait_ready.return_value = ReadinessResult(
        state=ReadinessState.READY, vm_ip="192.0.2.99", detail="cloud-init completed"
    )
    spies.retrieve_to_file.return_value = RetrieveResult(
        vm="v", field="password", path=str(tmp_path / "v.pw")
    )
    spies.onboard_vm.return_value = tmp_path / "vcenter-vms"
    spec_path = _clone_spec(tmp_path)

    call_order: list[str] = []
    spies.provision_clone.side_effect = lambda *a, **k: (
        call_order.append("provision"),
        _ready_provision_result(),
    )[1]
    spies.wait_ready.side_effect = lambda *a, **k: (
        call_order.append("readiness"),
        ReadinessResult(state=ReadinessState.READY, vm_ip="192.0.2.99", detail="ok"),
    )[1]
    spies.retrieve_to_file.side_effect = lambda *a, **k: (
        call_order.append("creds"),
        RetrieveResult(vm="v", field="password", path=str(tmp_path / "v.pw")),
    )[1]
    spies.onboard_vm.side_effect = lambda *a, **k: (
        call_order.append("sshconfig"),
        tmp_path / "vcenter-vms",
    )[1]

    rc = onboard._main(["--spec", spec_path, "--submit"])

    assert rc == 0
    assert call_order == ["provision", "readiness", "creds", "sshconfig"]
    spies.provision_clone.assert_called_once()
    spies.wait_ready.assert_called_once()
    spies.retrieve_to_file.assert_called_once()
    spies.onboard_vm.assert_called_once()


# --- inv1: no plaintext credential ever reaches stdout -----------------------


def test_inv1_no_secret_value_on_stdout(tmp_path, fake_session, monkeypatch, capsys):
    spies = _Spies(monkeypatch)
    secret_sentinel = "sUpEr-SeCrEt-VaLuE-NEVER-PRINT-ME"
    creds_path = tmp_path / "v.pw"

    spies.provision_clone.return_value = _ready_provision_result()
    spies.wait_ready.return_value = ReadinessResult(
        state=ReadinessState.READY, vm_ip="192.0.2.99", detail="cloud-init completed"
    )
    spies.retrieve_to_file.return_value = RetrieveResult(
        vm="v", field="password", path=str(creds_path)
    )
    spies.onboard_vm.return_value = tmp_path / "vcenter-vms"
    spec_path = _clone_spec(tmp_path)

    rc = onboard._main(["--spec", spec_path, "--submit"])

    assert rc == 0
    captured = capsys.readouterr()
    assert secret_sentinel not in captured.out
    assert secret_sentinel not in captured.err
    # The path IS allowed to surface (path yes, value never).
    assert str(creds_path) in captured.out


# --- excl: O_EXCL cred-file collision surfaces actionable error --------------


def test_excl_guest_vault_error_caught_not_raw_traceback(
    tmp_path, fake_session, monkeypatch, capsys
):
    spies = _Spies(monkeypatch)
    spies.provision_clone.return_value = _ready_provision_result()
    spies.wait_ready.return_value = ReadinessResult(
        state=ReadinessState.READY, vm_ip="192.0.2.99", detail="cloud-init completed"
    )
    spies.retrieve_to_file.side_effect = GuestVaultError(
        "Refusing to write to existing path 'v.pw'. Choose a fresh --to-file path."
    )
    spec_path = _clone_spec(tmp_path)

    rc = onboard._main(["--spec", spec_path, "--submit"])

    assert rc != 0
    spies.onboard_vm.assert_not_called()
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert "Traceback (most recent call last)" not in combined
    assert "fresh --to-file path" in combined or "existing path" in combined


# --- datastore fallback (mirrors provision/__main__.py's own datastore test) ------


def test_datastore_fallback_warns_and_resolves(tmp_path, fake_session, monkeypatch, caplog):
    spies = _Spies(monkeypatch)
    spies.provision_clone.return_value = _ready_provision_result()
    spies.wait_ready.return_value = ReadinessResult(
        state=ReadinessState.READY, vm_ip="192.0.2.99", detail="cloud-init completed"
    )
    spies.retrieve_to_file.return_value = RetrieveResult(
        vm="v", field="password", path=str(tmp_path / "v.pw")
    )
    spies.onboard_vm.return_value = tmp_path / "vcenter-vms"

    fake_settings = MagicMock(default_datastore="datastore-big")
    monkeypatch.setattr(onboard, "load_settings", lambda: fake_settings)

    spec_path = _clone_spec(tmp_path, with_datastore=False)
    with caplog.at_level("WARNING", logger="vcenter.onboard"):
        rc = onboard._main(["--spec", spec_path, "--submit"])

    assert rc == 0
    called_spec = spies.provision_clone.call_args.args[1]
    assert called_spec.datastore == "datastore-big"
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "datastore-big" in warnings[0].getMessage()


def test_datastore_fallback_fails_closed_before_session(tmp_path, monkeypatch):
    fake_settings = MagicMock(default_datastore=None)
    monkeypatch.setattr(onboard, "load_settings", lambda: fake_settings)

    def _fail_if_opened(**kwargs):
        raise AssertionError("vcenter_session must not open when datastore is unresolved")

    monkeypatch.setattr(onboard, "vcenter_session", _fail_if_opened)

    spec_path = _clone_spec(tmp_path, with_datastore=False)
    with pytest.raises(SystemExit) as exc_info:
        onboard._main(["--spec", spec_path, "--submit"])
    message = str(exc_info.value)
    assert "datastore" in message
    assert "VCENTER_DEFAULT_DATASTORE" in message


def test_dry_run_datastore_fallback_no_session(tmp_path, monkeypatch, capsys):
    fake_settings = MagicMock(default_datastore="datastore-big")
    monkeypatch.setattr(onboard, "load_settings", lambda: fake_settings)

    def _fail_if_opened(**kwargs):
        raise AssertionError("dry-run must never open a vcenter_session")

    monkeypatch.setattr(onboard, "vcenter_session", _fail_if_opened)

    spec_path = _clone_spec(tmp_path, with_datastore=False)
    rc = onboard._main(["--spec", spec_path])

    assert rc == 0
    out = capsys.readouterr().out
    assert "provision_clone" in out


# --- --ro preflight: scoped to step 1 only ------------------------------------


def test_ro_preflight_scoped_to_step1_only(tmp_path, fake_session, monkeypatch, capsys):
    spies = _Spies(monkeypatch)
    spec_path = _clone_spec(tmp_path)

    rc = onboard._main(["--spec", spec_path, "--ro"])

    assert rc == 0
    spies.assert_none_called()
    out = capsys.readouterr().out
    assert "[PREFLIGHT]" in out


def test_ro_preflight_wins_over_submit(tmp_path, fake_session, monkeypatch):
    """--ro forces role=ro and disables --submit even if --submit is also passed."""
    spies = _Spies(monkeypatch)
    spec_path = _clone_spec(tmp_path)

    rc = onboard._main(["--spec", spec_path, "--submit", "--ro"])

    assert rc == 0
    spies.assert_none_called()


# --- ovf/ova dispatch + iso rejection -----------------------------------------


@pytest.mark.parametrize("kind", ["ovf", "ova"])
def test_ovf_ova_dispatch_calls_provision_ovf(tmp_path, fake_session, monkeypatch, kind):
    provision_ovf_spy = MagicMock(name="provision_ovf")
    ovf_result = MagicMock(name="OvfResult")
    ovf_result.dry_run = False
    ovf_result.name = "v"
    ovf_result.ip = "192.0.2.99"
    provision_ovf_spy.return_value = ovf_result
    monkeypatch.setattr(onboard, "provision_ovf", provision_ovf_spy)
    wait_ready_spy = MagicMock(name="wait_ready")
    wait_ready_spy.return_value = ReadinessResult(
        state=ReadinessState.STILL_BOOTING, vm_ip="192.0.2.99", detail="booting"
    )
    monkeypatch.setattr(onboard, "wait_ready", wait_ready_spy)

    spec_path = _ovf_spec(tmp_path, kind=kind)
    rc = onboard._main(["--spec", spec_path, "--submit"])

    assert rc == 3
    provision_ovf_spy.assert_called_once()


def test_iso_kind_rejected_with_actionable_message(tmp_path, fake_session, monkeypatch, capsys):
    spies = _Spies(monkeypatch)
    spec_path = _iso_spec(tmp_path)

    rc = onboard._main(["--spec", spec_path, "--submit"])

    assert rc != 0
    spies.assert_none_called()
    out = capsys.readouterr().out
    assert "iso" in out.lower()


# --- provision returns no IP ---------------------------------------------------


def test_provision_returns_no_ip_short_circuits(tmp_path, fake_session, monkeypatch):
    spies = _Spies(monkeypatch)
    no_ip_result = MagicMock(name="DeployResult")
    no_ip_result.dry_run = False
    no_ip_result.name = "v"
    no_ip_result.ip = None
    spies.provision_clone.return_value = no_ip_result
    spec_path = _clone_spec(tmp_path)

    rc = onboard._main(["--spec", spec_path, "--submit"])

    assert rc != 0
    spies.wait_ready.assert_not_called()
    spies.retrieve_to_file.assert_not_called()
    spies.onboard_vm.assert_not_called()


# --- sshconfig ValueError (corrupted marker state) -----------------------------


def test_sshconfig_valueerror_caught_not_raw_traceback(tmp_path, fake_session, monkeypatch, capsys):
    spies = _Spies(monkeypatch)
    spies.provision_clone.return_value = _ready_provision_result()
    spies.wait_ready.return_value = ReadinessResult(
        state=ReadinessState.READY, vm_ip="192.0.2.99", detail="cloud-init completed"
    )
    spies.retrieve_to_file.return_value = RetrieveResult(
        vm="v", field="password", path=str(tmp_path / "v.pw")
    )
    spies.onboard_vm.side_effect = ValueError("orphaned begin-marker with no matching end-marker")
    spec_path = _clone_spec(tmp_path)

    rc = onboard._main(["--spec", spec_path, "--submit"])

    assert rc != 0
    captured = capsys.readouterr()
    combined = captured.out + captured.err
    assert "Traceback (most recent call last)" not in combined


def test_default_creds_path_passes_replace_stale(tmp_path, fake_session, monkeypatch):
    spies = _Spies(monkeypatch)
    spies.provision_clone.return_value = _ready_provision_result()
    spies.wait_ready.return_value = ReadinessResult(
        state=ReadinessState.READY, vm_ip="192.0.2.99", detail="ok"
    )
    spies.retrieve_to_file.return_value = RetrieveResult(
        vm="v", field="password", path=str(tmp_path / "v.pw")
    )
    spies.onboard_vm.return_value = tmp_path / "vcenter-vms"
    monkeypatch.setenv("HOME", str(tmp_path))
    onboard._main(["--spec", _clone_spec(tmp_path), "--submit"])
    assert spies.retrieve_to_file.call_args.kwargs["replace_stale"] is True

    spies.retrieve_to_file.reset_mock()
    onboard._main(
        ["--spec", _clone_spec(tmp_path), "--submit", "--creds-to-file", str(tmp_path / "x")]
    )
    assert spies.retrieve_to_file.call_args.kwargs["replace_stale"] is False


def test_inject_skip_stops_onboard_with_the_reason(tmp_path, fake_session, monkeypatch, capsys):
    """No login was set in the guest, so readiness/creds/sshconfig cannot work."""
    spies = _Spies(monkeypatch)
    ovf_result = _ready_provision_result()
    ovf_result.guest_inject_skipped = "no guestinfo.userdata"
    monkeypatch.setattr(onboard, "provision_ovf", MagicMock(return_value=ovf_result))

    rc = onboard._main(["--spec", _ovf_spec(tmp_path), "--submit"])

    assert rc == 1
    assert "no guestinfo.userdata" in capsys.readouterr().out
    spies.wait_ready.assert_not_called()
    spies.retrieve_to_file.assert_not_called()


def test_ro_opens_session_and_runs_no_substep(tmp_path, monkeypatch, capsys):
    """--ro proves a session opens; it must not return at the dry-run exit."""
    spies = _Spies(monkeypatch)
    entered: list[str] = []

    @contextmanager
    def _session(*, role):
        entered.append(role)
        si = MagicMock(name="si")
        si.RetrieveContent.return_value = MagicMock(name="content")
        yield si

    monkeypatch.setattr(onboard, "vcenter_session", _session)
    monkeypatch.setattr(onboard, "find_vm", MagicMock(return_value=None))

    assert onboard._main(["--spec", _clone_spec(tmp_path), "--ro"]) == 0

    assert entered == ["ro"]
    spies.assert_none_called()
    assert "session opens OK" in capsys.readouterr().out
