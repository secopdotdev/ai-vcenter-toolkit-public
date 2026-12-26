# pyright: reportCallIssue=false, reportAttributeAccessIssue=false
# (pyVmomi 9.1 ships partial stubs: vim.* DataObject constructors are untyped.)
"""Hermetic tests for vcenter.esxi_host — no live ESXi required.

Patch targets:
  vcenter.esxi_host._load_esxi_creds
  vcenter.esxi_host.run_task
  vcenter.esxi_host.esxi_session  (for _main tests)
"""

from __future__ import annotations

import datetime
import json
import logging
import socket
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, PropertyMock

import pytest
from pyVmomi import vim, vmodl

from vcenter.esxi_host import (
    CredentialMissing,
    EsxiSettings,
    _find_vm,
    _load_esxi_creds,
    _main,
    devices,
    list_vms,
    power,
    screenshot,
)

# ---------------------------------------------------------------------------
# Hermeticity: this module can reach neither the network nor a child process
# ---------------------------------------------------------------------------


class _HermeticityViolation(BaseException):  # noqa: N818 — BaseException so no `except Exception` hides it
    """A test reached a subprocess, a socket or a real ESXi connection."""


def _blocked(*_a: object, **_k: object) -> None:
    raise _HermeticityViolation("test reached a subprocess or the network")


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test starts with subprocesses, sockets and SmartConnect unreachable.

    Tests that need them patch their own double over these (monkeypatch undoes
    in reverse order, so the test's own patch wins).
    """
    monkeypatch.setenv("ESXI_HOST", "esxi.example.com")
    monkeypatch.setattr("subprocess.Popen", _blocked)
    monkeypatch.setattr("vcenter.esxi_host.SmartConnect", _blocked)
    monkeypatch.setattr(socket.socket, "connect", _blocked)
    # These tests are not about TLS: take the explicit unpinned opt-out, whatever the shell has.
    monkeypatch.delenv("ESXI_TLS_CA_FILE", raising=False)
    monkeypatch.setenv("ESXI_TLS_INSECURE", "true")


def test_hermetic_fixture_blocks_subprocess_and_network() -> None:
    import subprocess

    from vcenter import esxi_host as mod

    with pytest.raises(_HermeticityViolation):
        subprocess.run(["/bin/true"], check=False)  # noqa: S603 - blocked by the fixture
    with pytest.raises(_HermeticityViolation):
        mod.SmartConnect(host="127.0.0.1")
    with pytest.raises(_HermeticityViolation):
        socket.socket().connect(("127.0.0.1", 9))


def test_main_without_credentials_exits_2_without_connecting(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The fixture raises a BaseException on a subprocess or a connection, so neither happened.
    monkeypatch.delenv("ESXI_PASSWORD", raising=False)
    assert _main(["facts"]) == 2
    assert "ESXI_PASSWORD" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_POWERED_ON = vim.VirtualMachinePowerState.poweredOn
_POWERED_OFF = vim.VirtualMachinePowerState.poweredOff

_SETTINGS = EsxiSettings()


def _fake_si(*vms: MagicMock) -> MagicMock:
    """ServiceInstance whose ContainerView returns the given VMs."""
    cv = MagicMock()
    cv.view = list(vms)
    content = MagicMock()
    content.viewManager.CreateContainerView.return_value = cv
    si = MagicMock()
    si.RetrieveContent.return_value = content
    return si


def _make_vm(name: str, power_state: object) -> MagicMock:
    vm = MagicMock()
    vm.name = name
    vm.runtime.powerState = power_state
    vm._moId = f"vm-{name}"
    return vm


# ---------------------------------------------------------------------------
# list_vms
# ---------------------------------------------------------------------------


def test_list_vms_empty() -> None:
    si = _fake_si()
    result = list_vms(si)
    assert result == []


def test_list_vms_returns_power_state() -> None:
    vm_a = _make_vm("alpha", _POWERED_ON)
    vm_b = _make_vm("beta", _POWERED_OFF)
    si = _fake_si(vm_a, vm_b)
    result = list_vms(si)
    assert len(result) == 2
    names = {v.name for v in result}
    assert names == {"alpha", "beta"}
    states = {v.name: v.power_state for v in result}
    assert "poweredOn" in states["alpha"]
    assert "poweredOff" in states["beta"]


def test_list_vms_skips_vm_without_runtime() -> None:
    bad = MagicMock()
    bad.name = "broken"
    bad.runtime = None
    good = _make_vm("ok", _POWERED_ON)
    si = _fake_si(bad, good)
    result = list_vms(si)
    assert len(result) == 1
    assert result[0].name == "ok"


# ---------------------------------------------------------------------------
# _find_vm
# ---------------------------------------------------------------------------


def test_find_vm_returns_matching_vm() -> None:
    vm = _make_vm("target", _POWERED_ON)
    si = _fake_si(vm)
    content = si.RetrieveContent()
    found = _find_vm(content, "target")
    assert found is vm


def test_find_vm_raises_value_error_when_absent() -> None:
    si = _fake_si(_make_vm("other", _POWERED_ON))
    content = si.RetrieveContent()
    with pytest.raises(ValueError, match="target"):
        _find_vm(content, "target")


def test_find_vm_rejects_a_duplicate_name() -> None:
    si = _fake_si(_make_vm("target", _POWERED_ON), _make_vm("target", _POWERED_ON))
    content = si.RetrieveContent()
    with pytest.raises(ValueError, match="2 VMs are named 'target'"):
        _find_vm(content, "target")


# ---------------------------------------------------------------------------
# power
# ---------------------------------------------------------------------------


def test_power_dry_run_returns_dry_run_result() -> None:
    vm = _make_vm("vcenter", _POWERED_OFF)
    si = _fake_si(vm)
    result = power(si, "vcenter", "on", submit=False)
    assert result.dry_run is True
    assert result.changed is False
    assert result.action == "on"
    assert "poweredOff" in result.previous_state


def test_power_submit_on_calls_power_on_task(monkeypatch: pytest.MonkeyPatch) -> None:
    vm = _make_vm("vcenter", _POWERED_OFF)
    si = _fake_si(vm)
    mock_run_task = MagicMock()
    monkeypatch.setattr("vcenter.esxi_host.run_task", mock_run_task)
    result = power(si, "vcenter", "on", submit=True)
    vm.PowerOnVM_Task.assert_called_once()
    mock_run_task.assert_called_once()
    assert result.dry_run is False
    assert result.changed is True


def test_power_submit_off_calls_power_off_task(monkeypatch: pytest.MonkeyPatch) -> None:
    vm = _make_vm("vcenter", _POWERED_ON)
    si = _fake_si(vm)
    mock_run_task = MagicMock()
    monkeypatch.setattr("vcenter.esxi_host.run_task", mock_run_task)
    result = power(si, "vcenter", "off", submit=True)
    vm.PowerOffVM_Task.assert_called_once()
    assert result.changed is True


def test_power_submit_reset_calls_reset_task(monkeypatch: pytest.MonkeyPatch) -> None:
    vm = _make_vm("vcenter", _POWERED_ON)
    si = _fake_si(vm)
    monkeypatch.setattr("vcenter.esxi_host.run_task", MagicMock())
    power(si, "vcenter", "reset", submit=True)
    vm.ResetVM_Task.assert_called_once()


def test_power_idempotent_already_on() -> None:
    vm = _make_vm("vcenter", _POWERED_ON)
    si = _fake_si(vm)
    result = power(si, "vcenter", "on", submit=True)
    vm.PowerOnVM_Task.assert_not_called()
    assert result.changed is False
    assert result.dry_run is False


def test_power_idempotent_already_off() -> None:
    vm = _make_vm("vcenter", _POWERED_OFF)
    si = _fake_si(vm)
    result = power(si, "vcenter", "off", submit=True)
    vm.PowerOffVM_Task.assert_not_called()
    assert result.changed is False


def test_power_invalid_action_raises() -> None:
    si = _fake_si(_make_vm("vcenter", _POWERED_ON))
    with pytest.raises(ValueError, match="invalid action"):
        power(si, "vcenter", "suspend")


def test_power_vm_not_found_raises() -> None:
    si = _fake_si(_make_vm("other", _POWERED_ON))
    with pytest.raises(ValueError, match="missing"):
        power(si, "missing", "on")


def test_power_shutdown_tools_unavailable_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    vm = _make_vm("vcenter", _POWERED_ON)
    vm.ShutdownGuest.side_effect = vim.fault.ToolsUnavailable()
    si = _fake_si(vm)
    with pytest.raises(ValueError, match="VMware Tools"):
        power(si, "vcenter", "shutdown", submit=True)


# ---------------------------------------------------------------------------
# screenshot
# ---------------------------------------------------------------------------


def test_screenshot_captures_and_downloads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pytest.TempPathFactory
) -> None:
    out = str(tmp_path / "shot.png")  # type: ignore[operator]
    vm = _make_vm("vcenter", _POWERED_ON)
    si = _fake_si(vm)

    ds_path = "[datastore1] vcenter/vcenter-1.png"
    monkeypatch.setattr("vcenter.esxi_host.run_task", MagicMock(return_value=ds_path))
    monkeypatch.setattr(
        "vcenter.esxi_host._load_esxi_creds", MagicMock(return_value=("root", "pw"))
    )

    mock_resp = MagicMock()
    mock_resp.content = b"\x89PNG"
    mock_resp.raise_for_status = MagicMock()
    mock_client = MagicMock()
    mock_client.__enter__ = MagicMock(return_value=mock_client)
    mock_client.__exit__ = MagicMock(return_value=False)
    mock_client.get.return_value = mock_resp
    monkeypatch.setattr("vcenter.esxi_host.httpx.Client", MagicMock(return_value=mock_client))

    result = screenshot(si, _SETTINGS, "vcenter", out, submit=True)
    assert result.local_path == out
    assert result.datastore_path == ds_path
    assert result.name == "vcenter"


def _screenshot_doubles(
    monkeypatch: pytest.MonkeyPatch, *, get_error: Exception | None = None
) -> tuple[MagicMock, MagicMock, MagicMock]:
    """A VM, its session, and an HTTP client that serves (or fails to serve) the PNG."""
    vm = _make_vm("vcenter", _POWERED_ON)
    vm.CreateScreenshot_Task.return_value = "create-task"
    si = _fake_si(vm)
    file_manager = si.RetrieveContent.return_value.fileManager
    file_manager.DeleteDatastoreFile_Task.return_value = "delete-task"
    client = MagicMock()
    client.__enter__.return_value = client
    client.get.return_value.content = b"PNG"
    client.get.side_effect = get_error
    monkeypatch.setattr("vcenter.esxi_host.httpx.Client", MagicMock(return_value=client))
    monkeypatch.setattr(
        "vcenter.esxi_host._load_esxi_creds", MagicMock(return_value=("root", "pw"))
    )
    monkeypatch.setattr(
        "vcenter.esxi_host.run_task", MagicMock(return_value="[ds1] vcenter/v-1.png")
    )
    return vm, si, file_manager


def test_screenshot_dry_run_changes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    vm, si, file_manager = _screenshot_doubles(monkeypatch)
    out = tmp_path / "shot.png"
    result = screenshot(si, _SETTINGS, "vcenter", str(out))
    assert result.dry_run is True
    assert result.datastore_path is None
    vm.CreateScreenshot_Task.assert_not_called()
    file_manager.DeleteDatastoreFile_Task.assert_not_called()
    assert not out.exists()


def test_screenshot_removes_the_datastore_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, si, file_manager = _screenshot_doubles(monkeypatch)
    out = tmp_path / "shot.png"
    result = screenshot(si, _SETTINGS, "vcenter", str(out), submit=True)
    file_manager.DeleteDatastoreFile_Task.assert_called_once_with(name="[ds1] vcenter/v-1.png")
    assert result.datastore_file_deleted is True
    assert result.dry_run is False
    assert out.read_bytes() == b"PNG"


def test_screenshot_removes_the_datastore_file_when_the_download_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _, si, file_manager = _screenshot_doubles(monkeypatch, get_error=OSError("reset"))
    out = tmp_path / "shot.png"
    with pytest.raises(OSError, match="reset"):
        screenshot(si, _SETTINGS, "vcenter", str(out), submit=True)
    file_manager.DeleteDatastoreFile_Task.assert_called_once()
    assert not out.exists()


@pytest.mark.parametrize("submit", [False, True])
def test_screenshot_refuses_an_existing_out_file_before_touching_the_host(
    submit: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    vm, si, _ = _screenshot_doubles(monkeypatch)
    out = tmp_path / "shot.png"
    out.write_bytes(b"keep me")
    with pytest.raises(ValueError, match="already exists"):
        screenshot(si, _SETTINGS, "vcenter", str(out), submit=submit)
    vm.CreateScreenshot_Task.assert_not_called()
    assert out.read_bytes() == b"keep me"


def test_main_screenshot_without_submit_is_a_dry_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    vm, si, _ = _screenshot_doubles(monkeypatch)
    monkeypatch.setattr("vcenter.esxi_host.esxi_session", _mock_esxi_session(si))
    out = tmp_path / "shot.png"
    assert _main(["screenshot", "--vm", "vcenter", "--out", str(out)]) == 0
    assert "[DRY RUN]" in capsys.readouterr().out
    vm.CreateScreenshot_Task.assert_not_called()
    assert not out.exists()


def test_main_screenshot_exits_1_when_the_datastore_file_stays(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, si, file_manager = _screenshot_doubles(monkeypatch)
    file_manager.DeleteDatastoreFile_Task.side_effect = vim.fault.CannotDeleteFile()
    monkeypatch.setattr("vcenter.esxi_host.esxi_session", _mock_esxi_session(si))
    out = tmp_path / "shot.png"
    argv = ["screenshot", "--vm", "vcenter", "--out", str(out), "--submit", "--json"]
    assert _main(argv) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["datastore_file_deleted"] is False
    assert payload["datastore_path"] == "[ds1] vcenter/v-1.png"
    assert out.read_bytes() == b"PNG"


def test_screenshot_vm_not_found_raises(tmp_path: pytest.TempPathFactory) -> None:
    si = _fake_si(_make_vm("other", _POWERED_ON))
    with pytest.raises(ValueError, match="missing"):
        screenshot(si, _SETTINGS, "missing", str(tmp_path / "x.png"))  # type: ignore[operator]


# ---------------------------------------------------------------------------
# _main
# ---------------------------------------------------------------------------


def _mock_esxi_session(si: MagicMock):
    @contextmanager
    def _cm(settings=None):
        yield si

    return _cm


def test_main_list_vms_exits_0(monkeypatch: pytest.MonkeyPatch) -> None:
    vm = _make_vm("vcenter", _POWERED_ON)
    si = _fake_si(vm)
    monkeypatch.setattr("vcenter.esxi_host.esxi_session", _mock_esxi_session(si))
    assert _main(["list-vms"]) == 0


def test_main_list_vms_json(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    vm = _make_vm("vcenter", _POWERED_ON)
    si = _fake_si(vm)
    monkeypatch.setattr("vcenter.esxi_host.esxi_session", _mock_esxi_session(si))
    assert _main(["list-vms", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert isinstance(out, list)
    assert out[0]["name"] == "vcenter"


def test_main_power_dry_run_exits_0(monkeypatch: pytest.MonkeyPatch) -> None:
    vm = _make_vm("vcenter", _POWERED_OFF)
    si = _fake_si(vm)
    monkeypatch.setattr("vcenter.esxi_host.esxi_session", _mock_esxi_session(si))
    assert _main(["power", "--vm", "vcenter", "--action", "on"]) == 0
    vm.PowerOnVM_Task.assert_not_called()


def test_main_power_submit_exits_0(monkeypatch: pytest.MonkeyPatch) -> None:
    vm = _make_vm("vcenter", _POWERED_OFF)
    si = _fake_si(vm)
    monkeypatch.setattr("vcenter.esxi_host.esxi_session", _mock_esxi_session(si))
    monkeypatch.setattr("vcenter.esxi_host.run_task", MagicMock())
    assert _main(["power", "--vm", "vcenter", "--action", "on", "--submit"]) == 0


def test_main_vm_not_found_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    si = _fake_si(_make_vm("other", _POWERED_ON))
    monkeypatch.setattr("vcenter.esxi_host.esxi_session", _mock_esxi_session(si))
    assert _main(["power", "--vm", "missing", "--action", "on", "--submit"]) == 1


def test_main_screenshot_exits_0(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pytest.TempPathFactory
) -> None:
    out = str(tmp_path / "shot.png")  # type: ignore[operator]
    vm = _make_vm("vcenter", _POWERED_ON)
    si = _fake_si(vm)
    monkeypatch.setattr("vcenter.esxi_host.esxi_session", _mock_esxi_session(si))
    monkeypatch.setattr("vcenter.esxi_host.run_task", MagicMock(return_value="[ds1] vcenter/v.png"))
    monkeypatch.setattr(
        "vcenter.esxi_host._load_esxi_creds", MagicMock(return_value=("root", "pw"))
    )
    mock_resp = MagicMock()
    mock_resp.content = b"PNG"
    mock_resp.raise_for_status = MagicMock()
    mock_client = MagicMock()
    mock_client.__enter__ = MagicMock(return_value=mock_client)
    mock_client.__exit__ = MagicMock(return_value=False)
    mock_client.get.return_value = mock_resp
    monkeypatch.setattr("vcenter.esxi_host.httpx.Client", MagicMock(return_value=mock_client))
    assert _main(["screenshot", "--vm", "vcenter", "--out", out, "--submit"]) == 0


# ---------------------------------------------------------------------------
# Credentials: ESXI_PASSWORD from the environment only
# ---------------------------------------------------------------------------

# A made-up marker, deliberately not shaped like a real secret.
_SENTINEL = "sentinel-not-a-real-credential"


@pytest.fixture
def _no_esxi_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ESXI_PASSWORD", raising=False)
    monkeypatch.delenv("ESXI_USERNAME", raising=False)


def test_env_password_used_when_set(monkeypatch: pytest.MonkeyPatch, _no_esxi_env: None) -> None:
    monkeypatch.setenv("ESXI_PASSWORD", _SENTINEL)
    monkeypatch.setenv("ESXI_USERNAME", "svc-user")
    assert _load_esxi_creds() == ("svc-user", _SENTINEL)


def test_env_username_defaults_to_root(monkeypatch: pytest.MonkeyPatch, _no_esxi_env: None) -> None:
    monkeypatch.setenv("ESXI_PASSWORD", _SENTINEL)
    assert _load_esxi_creds() == ("root", _SENTINEL)


def test_username_without_password_is_a_missing_credential(
    monkeypatch: pytest.MonkeyPatch, _no_esxi_env: None
) -> None:
    monkeypatch.setenv("ESXI_USERNAME", "ignored-without-password")
    with pytest.raises(CredentialMissing, match="ESXI_PASSWORD"):
        _load_esxi_creds()


def test_invalid_login_exits_2_single_attempt(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    _no_esxi_env: None,
) -> None:
    monkeypatch.setenv("ESXI_PASSWORD", _SENTINEL)
    connect = MagicMock(side_effect=vim.fault.InvalidLogin())
    monkeypatch.setattr("vcenter.esxi_host.SmartConnect", connect)
    monkeypatch.setattr("vcenter.esxi_host.Disconnect", MagicMock())
    assert _main(["facts"]) == 2
    assert connect.call_count == 1
    captured = capsys.readouterr()
    assert "login rejected: stop, do not retry" in captured.err
    assert json.loads(captured.out)["error"] == "login rejected: stop, do not retry"


def test_invalid_login_exits_2_for_other_subcommands(
    monkeypatch: pytest.MonkeyPatch, _no_esxi_env: None
) -> None:
    monkeypatch.setenv("ESXI_PASSWORD", _SENTINEL)
    connect = MagicMock(side_effect=vim.fault.InvalidLogin())
    monkeypatch.setattr("vcenter.esxi_host.SmartConnect", connect)
    assert _main(["list-vms"]) == 2
    assert connect.call_count == 1


def test_no_credential_in_output_or_logs(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    _no_esxi_env: None,
) -> None:
    monkeypatch.setenv("ESXI_PASSWORD", _SENTINEL)
    caplog.set_level(logging.DEBUG)
    # Rejected login, then a successful facts read, then an unreachable host.
    outcomes: list[object] = [
        vim.fault.InvalidLogin(),
        _facts_si(),
        OSError("connection refused"),
    ]
    for outcome in outcomes:
        connect = MagicMock(
            side_effect=outcome if isinstance(outcome, BaseException) else None,
            return_value=outcome if not isinstance(outcome, BaseException) else None,
        )
        monkeypatch.setattr("vcenter.esxi_host.SmartConnect", connect)
        monkeypatch.setattr("vcenter.esxi_host.Disconnect", MagicMock())
        _main(["facts"])
        # SmartConnect receives the password; it must go nowhere else.
        assert connect.call_args.kwargs["pwd"] == _SENTINEL
    captured = capsys.readouterr()
    assert _SENTINEL not in captured.out
    assert _SENTINEL not in captured.err
    assert _SENTINEL not in caplog.text


# ---------------------------------------------------------------------------
# facts
# ---------------------------------------------------------------------------

_FUTURE = datetime.datetime(2099, 1, 1, tzinfo=datetime.UTC)
_PAST = datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC)
_EVAL_KEY = "00000-00000-00000-00000-00000"

_OPTIONS = {
    "Security.AccountLockFailures": 5,
    "Security.AccountUnlockTime": 900,
    "UserVars.ESXiShellTimeOut": 600,
    "UserVars.ESXiShellInteractiveTimeOut": 900,
    "UserVars.DcuiTimeOut": 600,
    "Config.HostAgent.plugins.solo.enableMob": False,
    "DCUI.Access": "root",
    "UserVars.ESXiVPsDisabledProtocols": "sslv3,tlsv1,tlsv1.1",
    "Security.PasswordQualityControl": "retry=3 min=disabled,disabled,disabled,7,7",
}


def _license(
    *,
    key: str = "AAAAA-BBBBB-CCCCC-DDDDD-EEEEE",
    edition: str = "esxi.enterprisePlus",
    name: str = "vSphere 8 Enterprise Plus",
    expires: datetime.datetime | None = _FUTURE,
) -> vim.LicenseManager.LicenseInfo:
    props = []
    if expires is not None:
        props.append(vim.KeyAnyValue(key="expirationDate", value=expires))
    return vim.LicenseManager.LicenseInfo(
        licenseKey=key, editionKey=edition, name=name, properties=props
    )


def _datastore(name: str, *, vmfs_major: int | None = 6, ds_type: str = "VMFS") -> MagicMock:
    ds = MagicMock()
    ds.name = name
    ds.summary = vim.Datastore.Summary(
        name=name, type=ds_type, capacity=1000, freeSpace=400, accessible=True
    )
    if vmfs_major is None:
        ds.info = vim.Datastore.Info(name=name)
    else:
        ds.info = vim.host.VmfsDatastoreInfo(
            name=name,
            vmfs=vim.host.VmfsVolume(
                majorVersion=vmfs_major,
                version=f"{vmfs_major}.82",
                uuid=f"uuid-{name}",
            ),
        )
    return ds


def _vm_on(name: str, state: object, *datastores: MagicMock) -> MagicMock:
    vm = _make_vm(name, state)
    vm.datastore = list(datastores)
    return vm


def _facts_si(
    *,
    licenses: list[object] | None = None,
    vms: list[MagicMock] | None = None,
    datastores: list[MagicMock] | None = None,
    options: dict[str, object] | None = None,
) -> MagicMock:
    """A ServiceInstance for ``facts``: real DataObjects, mocked ManagedObjects."""
    vals = _OPTIONS if options is None else options

    def query(name: str) -> list[object]:
        if name not in vals:
            raise vim.fault.InvalidName()
        return [vim.option.OptionValue(key=name, value=vals[name])]  # type: ignore[attr-defined]

    host = MagicMock()
    host.vm = vms or []
    host.datastore = datastores if datastores is not None else [_datastore("datastore-big")]
    host.config = vim.host.ConfigInfo(
        network=vim.host.NetworkInfo(
            pnic=[
                vim.host.PhysicalNic(
                    device="vmnic0",
                    mac="aa:bb:cc:dd:ee:ff",
                    driver="ntg3",
                    linkSpeed=vim.host.PhysicalNic.LinkSpeedDuplex(speedMb=1000, duplex=True),
                )
            ],
            portgroup=[
                vim.host.PortGroup(
                    spec=vim.host.PortGroup.Specification(
                        name="VM Network", vlanId=0, vswitchName="vSwitch0"
                    )
                )
            ],
            dnsConfig=vim.host.DnsConfig(address=["192.0.2.1", "192.0.2.2"]),
        ),
        service=vim.host.ServiceInfo(
            service=[
                vim.host.Service(key="TSM-SSH", label="SSH", running=False, policy="off"),
                vim.host.Service(key="ntpd", label="NTP Daemon", running=True, policy="on"),
            ]
        ),
        dateTimeInfo=vim.host.DateTimeInfo(ntpConfig=vim.host.NtpConfig(server=["192.0.2.1"])),
    )
    host.configManager.advancedOption.QueryOptions.side_effect = query
    host.configManager.hostAccessManager.lockdownMode = "lockdownNormal"
    host.configManager.hostAccessManager.QueryLockdownExceptions.return_value = ["svc-a"]

    content = MagicMock()
    content.about = vim.AboutInfo(build="12345678", version="8.0.3")
    content.licenseManager.licenses = licenses if licenses is not None else [_license()]
    cv = MagicMock()
    cv.view = [host]
    content.viewManager.CreateContainerView.return_value = cv
    si = MagicMock()
    si.RetrieveContent.return_value = content
    return si


def _run_facts(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    si: MagicMock,
    *args: str,
) -> tuple[int, dict]:
    monkeypatch.setattr("vcenter.esxi_host.esxi_session", _mock_esxi_session(si))
    rc = _main(["facts", *args])
    return rc, json.loads(capsys.readouterr().out)


def test_facts_reports_build_license_ntp_dns_lockdown_portgroups_options(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    vm = _vm_on("web", _POWERED_OFF, _datastore("datastore-big"))
    si = _facts_si(vms=[vm], datastores=[_datastore("datastore-big")])
    rc, out = _run_facts(monkeypatch, capsys, si)
    assert rc == 0
    assert out["build"] == "12345678"
    assert out["license"] == {
        "name": "vSphere 8 Enterprise Plus",
        "expiry": _FUTURE.isoformat(),
        "is_evaluation": False,
        "is_free": False,
    }
    assert out["datastores"] == [
        {
            "name": "datastore-big",
            "type": "VMFS-6",
            "capacity": 1000,
            "free": 400,
            "accessible": True,
            "uuid": "uuid-datastore-big",
        }
    ]
    assert out["vms"] == [
        {
            "name": "web",
            "vmid": "vm-web",
            "power_state": "poweredOff",
            "datastores": ["datastore-big"],
        }
    ]
    assert out["pnics"] == [
        {"device": "vmnic0", "mac": "aa:bb:cc:dd:ee:ff", "driver": "ntg3", "speed_mb": 1000}
    ]
    assert out["portgroups"] == [{"name": "VM Network", "vlan": 0}]
    assert {"key": "TSM-SSH", "label": "SSH", "running": False, "policy": "off"} in out["services"]
    assert out["ntp_servers"] == ["192.0.2.1"]
    assert out["dns_servers"] == ["192.0.2.1", "192.0.2.2"]
    assert out["lockdown_mode"] == "lockdownNormal"
    assert out["exception_users"] == ["svc-a"]
    assert out["options"] == _OPTIONS
    assert out["unmet"] == []


def test_facts_unreadable_option_is_null_not_absent(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    si = _facts_si(options={"DCUI.Access": "root"})
    rc, out = _run_facts(monkeypatch, capsys, si)
    assert rc == 0
    assert out["options"]["DCUI.Access"] == "root"
    assert out["options"]["Security.AccountLockFailures"] is None
    assert set(out["options"]) == set(_OPTIONS)


def test_facts_non_vmfs_datastore_reports_summary_type(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    si = _facts_si(datastores=[_datastore("nfs1", vmfs_major=None, ds_type="NFS")])
    rc, out = _run_facts(monkeypatch, capsys, si)
    assert rc == 0
    assert out["datastores"][0]["type"] == "NFS"
    assert out["datastores"][0]["uuid"] is None


def test_require_all_off_passes_when_all_vms_off(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _datastore("datastore-big")
    si = _facts_si(vms=[_vm_on("a", _POWERED_OFF, ds)], datastores=[ds])
    rc, out = _run_facts(monkeypatch, capsys, si, "--require-all-off-on", "datastore-big")
    assert rc == 0
    assert out["unmet"] == []


def test_require_all_off_fails_when_vm_on_datastore(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _datastore("datastore-big")
    other = _datastore("datastore-fast")
    vms = [
        _vm_on("busy", _POWERED_ON, ds),
        _vm_on("elsewhere", _POWERED_ON, other),
    ]
    si = _facts_si(vms=vms, datastores=[ds, other])
    rc, out = _run_facts(monkeypatch, capsys, si, "--require-all-off-on", "datastore-big")
    assert rc == 1
    assert len(out["unmet"]) == 1
    assert "busy" in out["unmet"][0]
    assert "elsewhere" not in out["unmet"][0]


def test_require_all_off_fails_on_suspended_and_unknown_datastore_vm(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _datastore("datastore-big")
    suspended = vim.VirtualMachinePowerState.suspended
    vms = [
        _vm_on("sleepy", suspended, ds),
        _vm_on("orphan", _POWERED_ON),  # datastores unknown: fail safe
        _vm_on("orphan-off", _POWERED_OFF),  # unknown datastores but off: fine
    ]
    si = _facts_si(vms=vms, datastores=[ds])
    rc, out = _run_facts(monkeypatch, capsys, si, "--require-all-off-on", "datastore-big")
    assert rc == 1
    joined = " ".join(out["unmet"])
    assert "sleepy" in joined and "orphan" in joined and "orphan-off" not in joined


def test_require_all_off_fails_when_datastore_missing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    si = _facts_si(datastores=[_datastore("other")])
    rc, out = _run_facts(monkeypatch, capsys, si, "--require-all-off-on", "datastore-big")
    assert rc == 1
    assert "datastore-big" in out["unmet"][0]


@pytest.mark.parametrize(
    ("lic", "needle"),
    [
        (_license(expires=_PAST), "expired"),
        (_license(key=_EVAL_KEY, edition="eval", name="Evaluation Mode", expires=_PAST), "expired"),
        (_license(key=_EVAL_KEY, edition="eval", name="Evaluation Mode", expires=None), "unknown"),
        (_license(edition="esxi.free", name="vSphere 8 Hypervisor", expires=None), "free"),
    ],
)
def test_expired_or_free_license_fails_require_license_valid(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    lic: object,
    needle: str,
) -> None:
    si = _facts_si(licenses=[lic])
    rc, out = _run_facts(monkeypatch, capsys, si, "--require-license-valid")
    assert rc == 1
    assert needle in " ".join(out["unmet"])


def test_license_guard_not_applied_without_flag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    si = _facts_si(licenses=[_license(expires=_PAST)])
    rc, out = _run_facts(monkeypatch, capsys, si)
    assert rc == 0
    assert out["unmet"] == []


def test_valid_license_passes_and_unexpired_evaluation_is_reported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, out = _run_facts(monkeypatch, capsys, _facts_si(), "--require-license-valid")
    assert rc == 0
    ev = _license(key=_EVAL_KEY, edition="eval", name="Evaluation Mode", expires=_FUTURE)
    rc, out = _run_facts(monkeypatch, capsys, _facts_si(licenses=[ev]), "--require-license-valid")
    assert rc == 0
    assert out["license"]["is_evaluation"] is True


def test_no_license_fails_require_license_valid(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, out = _run_facts(monkeypatch, capsys, _facts_si(licenses=[]), "--require-license-valid")
    assert rc == 1
    assert out["license"] is None
    assert "no license" in " ".join(out["unmet"])


def test_unreachable_host_exit_2(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    _no_esxi_env: None,
) -> None:
    monkeypatch.setenv("ESXI_PASSWORD", _SENTINEL)
    connect = MagicMock(side_effect=OSError("connection refused"))
    monkeypatch.setattr("vcenter.esxi_host.SmartConnect", connect)
    assert _main(["facts"]) == 2
    assert connect.call_count == 1
    assert "error" in json.loads(capsys.readouterr().out)


def test_facts_read_failure_exit_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    si = _facts_si()
    si.RetrieveContent.return_value.viewManager.CreateContainerView.return_value.view = []
    rc, out = _run_facts(monkeypatch, capsys, si)
    assert rc == 2
    assert "error" in out


# ---------------------------------------------------------------------------
# Unreadable VMs are never dropped; the licence guard judges
# every listed licence
# ---------------------------------------------------------------------------


def _monf() -> vmodl.fault.ManagedObjectNotFound:
    return vmodl.fault.ManagedObjectNotFound()


def _vm_unreadable(attr: str, ds: MagicMock) -> MagicMock:
    """A powered-on VM whose *attr* property raises ManagedObjectNotFound."""
    vm = _vm_on("flaky", _POWERED_ON, ds)
    if attr == "runtime":
        type(vm).runtime = PropertyMock(side_effect=_monf())
    elif attr == "name":
        type(vm).name = PropertyMock(side_effect=_monf())
    else:
        type(vm).datastore = PropertyMock(side_effect=_monf())
    return vm


@pytest.mark.parametrize("attr", ["runtime", "datastore"])
def test_unreadable_vm_exits_2_under_require_all_off(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], attr: str
) -> None:
    ds = _datastore("datastore-big")
    si = _facts_si(vms=[_vm_unreadable(attr, ds)], datastores=[ds])
    rc, out = _run_facts(monkeypatch, capsys, si, "--require-all-off-on", "datastore-big")
    assert rc == 2
    assert "cannot determine" in out["error"]


def test_unreadable_name_of_running_vm_still_blocks(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _datastore("datastore-big")
    si = _facts_si(vms=[_vm_unreadable("name", ds)], datastores=[ds])
    rc, out = _run_facts(monkeypatch, capsys, si, "--require-all-off-on", "datastore-big")
    assert rc == 1
    assert "poweredOn" in out["unmet"][0]


@pytest.mark.parametrize("attr", ["name", "runtime", "datastore"])
def test_unreadable_vm_is_listed_not_dropped(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], attr: str
) -> None:
    ds = _datastore("datastore-big")
    si = _facts_si(vms=[_vm_unreadable(attr, ds)], datastores=[ds])
    rc, out = _run_facts(monkeypatch, capsys, si)
    assert rc == 0
    assert len(out["vms"]) == 1
    row = out["vms"][0]
    if attr == "runtime":
        assert row["power_state"] == "unknown"
    elif attr == "datastore":
        assert row["datastores"] is None
    else:
        assert row["name"] == "unknown"


def test_unrecognised_power_state_exits_2_under_require_all_off(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _datastore("datastore-big")
    si = _facts_si(vms=[_vm_on("odd", "somethingNew", ds)], datastores=[ds])
    rc, out = _run_facts(monkeypatch, capsys, si, "--require-all-off-on", "datastore-big")
    assert rc == 2
    assert "odd" in out["error"]


def test_unreadable_vm_does_not_affect_license_only_guard(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _datastore("datastore-big")
    si = _facts_si(vms=[_vm_unreadable("runtime", ds)], datastores=[ds])
    rc, _ = _run_facts(monkeypatch, capsys, si, "--require-license-valid")
    assert rc == 0


@pytest.mark.parametrize("attr", ["vm", "datastore"])
def test_none_inventory_list_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], attr: str
) -> None:
    si = _facts_si()
    host = si.RetrieveContent.return_value.viewManager.CreateContainerView.return_value.view[0]
    setattr(host, attr, None)
    rc, out = _run_facts(monkeypatch, capsys, si, "--require-all-off-on", "datastore-big")
    assert rc == 2
    assert "error" in out


def test_second_key_cannot_mask_expired_evaluation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    expired_eval = _license(key=_EVAL_KEY, edition="eval", name="Evaluation Mode", expires=_PAST)
    for order in ([expired_eval, _license()], [_license(), expired_eval]):
        si = _facts_si(licenses=list(order))
        rc, out = _run_facts(monkeypatch, capsys, si, "--require-license-valid")
        assert rc == 1
        assert "evaluation expired" in " ".join(out["unmet"])


def test_second_key_cannot_mask_free_license(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    free = _license(
        key="FREE0-00000-00000-00000-00000", edition="esxi.free", name="Free", expires=None
    )
    rc, out = _run_facts(
        monkeypatch, capsys, _facts_si(licenses=[free, _license()]), "--require-license-valid"
    )
    assert rc == 1
    assert "free" in " ".join(out["unmet"])


def test_perpetual_license_without_expiry_is_valid(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rc, out = _run_facts(
        monkeypatch, capsys, _facts_si(licenses=[_license(expires=None)]), "--require-license-valid"
    )
    assert rc == 0
    assert out["license"]["expiry"] is None
    assert out["unmet"] == []


def test_license_facts_list_every_license(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ev = _license(key=_EVAL_KEY, edition="eval", name="Evaluation Mode", expires=_FUTURE)
    rc, out = _run_facts(monkeypatch, capsys, _facts_si(licenses=[ev, _license()]))
    assert rc == 0
    names = [lic["name"] for lic in out["licenses"]]
    assert names == ["Evaluation Mode", "vSphere 8 Enterprise Plus"]
    assert out["license"]["is_evaluation"] is False  # the non-evaluation one is shown


def test_duplicate_expiration_date_uses_earliest(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lic = _license(expires=_PAST)
    lic.properties.append(vim.KeyAnyValue(key="expirationDate", value=_FUTURE))
    rc, out = _run_facts(monkeypatch, capsys, _facts_si(licenses=[lic]), "--require-license-valid")
    assert rc == 1
    assert "expired" in " ".join(out["unmet"])


def test_license_expiry_boundary_is_expired_at_exactly_now() -> None:
    from vcenter.esxi_host import facts

    moment = datetime.datetime(2030, 6, 1, 12, 0, tzinfo=datetime.UTC)
    si = _facts_si(licenses=[_license(expires=moment)])
    at = facts(si, require_license_valid=True, now=moment)
    assert at["unmet"], "expiry == now must count as expired"
    before = facts(
        _facts_si(licenses=[_license(expires=moment)]),
        require_license_valid=True,
        now=moment - datetime.timedelta(seconds=1),
    )
    assert before["unmet"] == []


# ---------------------------------------------------------------------------
# devices (storage guards)
# ---------------------------------------------------------------------------

_TB = 2**40
_NAA_VD0 = "naa.6000000000000001"
_NAA_VD1 = "naa.vd1bbbbbbbbbbbbb"


def _disk(naa: str, size_bytes: int) -> vim.host.ScsiDisk:
    return vim.host.ScsiDisk(
        canonicalName=naa,
        vendor="ACME    ",
        model="Virtual Disk",
        capacity=vim.host.DiskDimensions.Lba(block=size_bytes // 512, blockSize=512),
    )


def _vmfs(name: str, *naas: str, vol_type: str = "VMFS") -> vim.host.VmfsVolume:
    return vim.host.VmfsVolume(
        name=name,
        type=vol_type,
        uuid=f"uuid-{name}",
        extent=[vim.host.ScsiDisk.Partition(diskName=n, partition=1) for n in naas],
    )


def _mount(vol: vim.host.VmfsVolume, mounted: bool = True) -> vim.host.FileSystemMountInfo:
    return vim.host.FileSystemMountInfo(volume=vol, mountInfo=vim.host.MountInfo(mounted=mounted))


def _blank_partition_info() -> vim.host.DiskPartitionInfo:
    return vim.host.DiskPartitionInfo(spec=vim.host.DiskPartitionInfo.Specification(partition=[]))


_VD1_SECTORS = 8 * _TB // 512


def _storage_si(
    disks: list[vim.host.ScsiDisk],
    volumes: list[vim.host.VmfsVolume],
    *,
    partitions: list | None = None,
    datastores: list[MagicMock] | None = None,
    unmounted: tuple[str, ...] = (),
) -> tuple[MagicMock, MagicMock, MagicMock]:
    """(si, storageSystem, datastoreSystem) around real DataObjects."""
    storage = MagicMock()
    storage.storageDeviceInfo = vim.host.StorageDeviceInfo(scsiLun=disks)
    storage.fileSystemVolumeInfo = vim.host.FileSystemVolumeInfo(
        mountInfo=[_mount(v, v.name not in unmounted) for v in volumes]
    )
    storage.RetrieveDiskPartitionInfo.return_value = (
        partitions if partitions is not None else [_blank_partition_info()]
    )
    dss = MagicMock()
    host = MagicMock()
    host.configManager.storageSystem = storage
    host.configManager.datastoreSystem = dss
    host.datastore = datastores or []
    cv = MagicMock()
    cv.view = [host]
    si = MagicMock()
    si.RetrieveContent.return_value.viewManager.CreateContainerView.return_value = cv
    return si, storage, dss


def _vd_si(**kw: object):
    disks = [(_NAA_VD0, 2 * _TB), (_NAA_VD1, 8 * _TB)]
    volumes = [_vmfs("datastore1", _NAA_VD0)]
    return _storage_si(
        [_disk(naa, size) for naa, size in disks],
        volumes,
        **kw,  # type: ignore[arg-type]
    )


def test_devices_rescan_calls_once() -> None:
    si, storage, _ = _vd_si()
    order: list[str] = []
    storage.RescanAllHba.side_effect = lambda: order.append("rescan")
    storage.RefreshStorageSystem.side_effect = lambda: order.append("refresh")
    devices(si, rescan=True)
    assert order == ["rescan", "refresh"]


def test_devices_no_rescan_by_default() -> None:
    si, storage, _ = _vd_si()
    out = devices(si)
    storage.RescanAllHba.assert_not_called()
    storage.RefreshStorageSystem.assert_not_called()
    assert out["extents"]["datastore1"] == [_NAA_VD0]
    by_name = {lun["canonical_name"]: lun for lun in out["luns"]}
    assert by_name[_NAA_VD0]["in_use_by_vmfs"] is True
    assert by_name[_NAA_VD1]["in_use_by_vmfs"] is False
    assert by_name[_NAA_VD1]["capacity_bytes"] == 8 * _TB
    assert by_name[_NAA_VD1]["vendor"] == "ACME"


_OSDATA = "OSDATA-00000000-0000"


def _boot_lun_si(*vols: vim.host.VmfsVolume) -> MagicMock:
    si, _, _ = _storage_si([_disk(_NAA_VD0, 2 * _TB)], list(vols))
    return si


def test_devices_datastore_names_excludes_osdata() -> None:
    si = _boot_lun_si(_vmfs(_OSDATA, _NAA_VD0, vol_type="OTHER"), _vmfs("datastore1", _NAA_VD0))
    out = devices(si)
    assert out["datastore_names"] == ["datastore1"]
    assert out["extents"][_OSDATA] == [_NAA_VD0]


def test_the_host_requires_one_host() -> None:
    si, _, _ = _vd_si()
    si.RetrieveContent.return_value.viewManager.CreateContainerView.return_value.view = []
    with pytest.raises(ValueError, match="exactly one HostSystem"):
        devices(si)


def test_devices_value_error_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """devices could not read the host (ValueError): exit 2, not the guard-refusal 1."""
    si, _, _ = _vd_si()
    si.RetrieveContent.return_value.viewManager.CreateContainerView.return_value.view = []
    monkeypatch.setattr("vcenter.esxi_host.esxi_session", _mock_esxi_session(si))
    assert _main(["devices"]) == 2
    cap = capsys.readouterr()
    assert "exactly one HostSystem" in cap.err + cap.out


# ---------------------------------------------------------------------------
# devices --rescan gated by --submit
# ---------------------------------------------------------------------------


def test_devices_rescan_dry_run_prints_the_plan_and_rescans_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    si, storage, _ = _vd_si()
    monkeypatch.setattr("vcenter.esxi_host.esxi_session", _mock_esxi_session(si))
    assert _main(["devices", "--rescan"]) == 0
    out = json.loads(capsys.readouterr().out)
    storage.RescanAllHba.assert_not_called()
    storage.RefreshStorageSystem.assert_not_called()
    assert out["dry_run"] is True
    assert out["rescan_planned"] == ["RescanAllHba", "RefreshStorageSystem"]
    assert "luns" in out


def test_devices_rescan_with_submit_rescans_once_in_order(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    si, storage, _ = _vd_si()
    order: list[str] = []
    storage.RescanAllHba.side_effect = lambda: order.append("rescan")
    storage.RefreshStorageSystem.side_effect = lambda: order.append("refresh")
    monkeypatch.setattr("vcenter.esxi_host.esxi_session", _mock_esxi_session(si))
    assert _main(["devices", "--rescan", "--submit"]) == 0
    assert order == ["rescan", "refresh"]
    out = json.loads(capsys.readouterr().out)
    assert "dry_run" not in out
    assert "rescan_planned" not in out


def test_devices_without_rescan_is_unchanged_and_submit_alone_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    si, storage, _ = _vd_si()
    monkeypatch.setattr("vcenter.esxi_host.esxi_session", _mock_esxi_session(si))
    assert _main(["devices"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "dry_run" not in out
    storage.RescanAllHba.assert_not_called()
    with pytest.raises(SystemExit) as exc:
        _main(["devices", "--submit"])
    assert exc.value.code == 2


@pytest.mark.parametrize("value", [None, ""])
def test_main_without_a_host_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv("ESXI_HOST", raising=False)
    else:
        monkeypatch.setenv("ESXI_HOST", value)
    with pytest.raises(SystemExit) as ei:
        _main(["list-vms"])
    assert ei.value.code == 2
    assert "--esxi-host" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["", "  "])
def test_main_with_an_empty_host_argument_is_refused(
    capsys: pytest.CaptureFixture[str], value: str
) -> None:
    with pytest.raises(SystemExit) as ei:
        _main(["--esxi-host", value, "list-vms"])
    assert ei.value.code == 2
    assert "--esxi-host" in capsys.readouterr().err


def test_main_shutdown_with_an_empty_host_argument_is_a_json_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as ei:
        _main(["--esxi-host", "", "shutdown"])
    assert ei.value.code == 2
    assert "--esxi-host" in json.loads(capsys.readouterr().out)["error"]


def test_main_shutdown_without_a_host_is_a_json_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("ESXI_HOST", raising=False)
    with pytest.raises(SystemExit) as ei:
        _main(["shutdown"])
    assert ei.value.code == 2
    assert "--esxi-host" in json.loads(capsys.readouterr().out)["error"]
