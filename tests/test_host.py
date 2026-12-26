"""Hermetic tests for vcenter.host — no live vCenter, no network.

Coverage target: >=90% branch of vcenter/host.py.

Patch targets (module-level):
  vcenter.host.find_host
  vcenter.host.fetch_live_thumbprint
  vcenter.host.run_task
  vcenter.host.vcenter_session  (for _main tests only)

No real socket/ssl call is ever made here -- fetch_live_thumbprint is always
patched at the vcenter.host module boundary.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

from vcenter.host import ReconnectResult, _main, _sha1_thumbprint, reconnect

_CONNECTED = vim.HostSystem.ConnectionState.connected
_DISCONNECTED = vim.HostSystem.ConnectionState.disconnected
_NOT_RESPONDING = vim.HostSystem.ConnectionState.notResponding

_FAKE_THUMBPRINT = "AA:BB:CC:DD:EE:FF:00:11:22:33:44:55:66:77:88:99:AA:BB:CC:DD"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_host_mo(*, connection_state: Any = _DISCONNECTED, name: str = "192.0.2.11") -> MagicMock:
    host_mo = MagicMock()
    host_mo.runtime.connectionState = connection_state
    host_mo.name = name
    return host_mo


def _make_si(host_mo: Any) -> MagicMock:
    si = MagicMock()
    si.RetrieveContent.return_value = MagicMock()
    return si


def _patch_find_host(monkeypatch: Any, host_mo: Any) -> None:
    monkeypatch.setattr("vcenter.host.find_host", lambda c, n: host_mo)


def _patch_find_host_none(monkeypatch: Any) -> None:
    monkeypatch.setattr("vcenter.host.find_host", lambda c, n: None)


def _patch_fetch_thumbprint(monkeypatch: Any, value: str = _FAKE_THUMBPRINT) -> MagicMock:
    mock = MagicMock(return_value=value)
    monkeypatch.setattr("vcenter.host.fetch_live_thumbprint", mock)
    return mock


def _patch_run_task(monkeypatch: Any, side_effect: Any = None) -> MagicMock:
    mock = MagicMock(side_effect=side_effect)
    monkeypatch.setattr("vcenter.host.run_task", mock)
    return mock


# ---------------------------------------------------------------------------
# _sha1_thumbprint — pure function
# ---------------------------------------------------------------------------


class TestSha1Thumbprint:
    def test_known_value(self) -> None:
        # sha1(b"hello") = aaf4c61ddcc5e8a2dabede0f3b482cd9aea9434d
        result = _sha1_thumbprint(b"hello")
        assert result == "AA:F4:C6:1D:DC:C5:E8:A2:DA:BE:DE:0F:3B:48:2C:D9:AE:A9:43:4D"

    def test_uppercase_colon_separated(self) -> None:
        result = _sha1_thumbprint(b"")
        assert result == result.upper()
        assert ":" in result
        # SHA-1 digest is 20 bytes -> 40 hex chars -> 20 colon-joined pairs
        assert len(result.split(":")) == 20


# ---------------------------------------------------------------------------
# ReconnectResult — dataclass invariants
# ---------------------------------------------------------------------------


class TestReconnectResult:
    def test_frozen(self) -> None:
        r = ReconnectResult(
            dry_run=True,
            host="h",
            previous_connection_state="disconnected",
            thumbprint=None,
            thumbprint_source="n/a",
            changed=False,
        )
        with pytest.raises((TypeError, AttributeError)):
            r.changed = True  # type: ignore[misc]

    def test_fields(self) -> None:
        r = ReconnectResult(
            dry_run=False,
            host="192.0.2.11",
            previous_connection_state="connected",
            thumbprint="AA:BB",
            thumbprint_source="fetched",
            changed=True,
        )
        assert r.dry_run is False
        assert r.host == "192.0.2.11"
        assert r.previous_connection_state == "connected"
        assert r.thumbprint == "AA:BB"
        assert r.thumbprint_source == "fetched"
        assert r.changed is True


# ---------------------------------------------------------------------------
# Host not found
# ---------------------------------------------------------------------------


class TestHostNotFound:
    def test_raises_value_error(self, monkeypatch: Any) -> None:
        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()
        _patch_find_host_none(monkeypatch)
        with pytest.raises(ValueError, match="not found"):
            reconnect(si, "missing-host")

    def test_names_the_host(self, monkeypatch: Any) -> None:
        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()
        _patch_find_host_none(monkeypatch)
        with pytest.raises(ValueError, match="missing-host"):
            reconnect(si, "missing-host")

    def test_no_thumbprint_or_task_calls(self, monkeypatch: Any) -> None:
        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()
        _patch_find_host_none(monkeypatch)
        fetch_mock = _patch_fetch_thumbprint(monkeypatch)
        run_mock = _patch_run_task(monkeypatch)
        with pytest.raises(ValueError):
            reconnect(si, "missing-host")
        fetch_mock.assert_not_called()
        run_mock.assert_not_called()


# ---------------------------------------------------------------------------
# Already-connected idempotency
# ---------------------------------------------------------------------------


class TestAlreadyConnectedIdempotency:
    def test_already_connected_dry_run_no_op(self, monkeypatch: Any) -> None:
        host_mo = _make_host_mo(connection_state=_CONNECTED)
        si = _make_si(host_mo)
        _patch_find_host(monkeypatch, host_mo)
        fetch_mock = _patch_fetch_thumbprint(monkeypatch)
        run_mock = _patch_run_task(monkeypatch)

        result = reconnect(si, "192.0.2.11", submit=False)

        assert result.changed is False
        assert result.dry_run is False
        assert result.thumbprint is None
        assert result.thumbprint_source == "n/a"
        fetch_mock.assert_not_called()
        run_mock.assert_not_called()
        host_mo.ReconnectHost_Task.assert_not_called()

    def test_already_connected_submit_no_op(self, monkeypatch: Any) -> None:
        host_mo = _make_host_mo(connection_state=_CONNECTED)
        si = _make_si(host_mo)
        _patch_find_host(monkeypatch, host_mo)
        fetch_mock = _patch_fetch_thumbprint(monkeypatch)
        run_mock = _patch_run_task(monkeypatch)

        result = reconnect(si, "192.0.2.11", submit=True)

        assert result.changed is False
        assert result.dry_run is False
        fetch_mock.assert_not_called()
        run_mock.assert_not_called()
        host_mo.ReconnectHost_Task.assert_not_called()


# ---------------------------------------------------------------------------
# Dry-run on a disconnected host
# ---------------------------------------------------------------------------


class TestDryRun:
    def test_fetches_thumbprint_but_no_task(self, monkeypatch: Any, capsys: Any) -> None:
        host_mo = _make_host_mo(connection_state=_DISCONNECTED)
        si = _make_si(host_mo)
        _patch_find_host(monkeypatch, host_mo)
        fetch_mock = _patch_fetch_thumbprint(monkeypatch)
        run_mock = _patch_run_task(monkeypatch)

        result = reconnect(si, "192.0.2.11", submit=False)

        assert result.dry_run is True
        assert result.changed is False
        assert result.thumbprint == _FAKE_THUMBPRINT
        assert result.thumbprint_source == "fetched"
        fetch_mock.assert_called_once_with(host_mo.name)
        run_mock.assert_not_called()
        host_mo.ReconnectHost_Task.assert_not_called()
        assert "DRY RUN" in capsys.readouterr().out

    def test_not_responding_treated_as_disconnected(self, monkeypatch: Any) -> None:
        host_mo = _make_host_mo(connection_state=_NOT_RESPONDING)
        si = _make_si(host_mo)
        _patch_find_host(monkeypatch, host_mo)
        _patch_fetch_thumbprint(monkeypatch)
        run_mock = _patch_run_task(monkeypatch)

        result = reconnect(si, "192.0.2.11", submit=False)

        assert result.dry_run is True
        run_mock.assert_not_called()


# ---------------------------------------------------------------------------
# Thumbprint override
# ---------------------------------------------------------------------------


class TestThumbprintOverride:
    def test_skips_fetch_uses_override(self, monkeypatch: Any) -> None:
        host_mo = _make_host_mo(connection_state=_DISCONNECTED)
        si = _make_si(host_mo)
        _patch_find_host(monkeypatch, host_mo)
        fetch_mock = _patch_fetch_thumbprint(monkeypatch)
        _patch_run_task(monkeypatch)

        override = "11:22:33:44:55:66:77:88:99:00:AA:BB:CC:DD:EE:FF:00:11:22:33"
        result = reconnect(si, "192.0.2.11", submit=True, thumbprint_override=override)

        fetch_mock.assert_not_called()
        assert result.thumbprint == override
        assert result.thumbprint_source == "override"
        assert result.changed is True

        _, kwargs = host_mo.ReconnectHost_Task.call_args
        spec = kwargs["cnxSpec"]
        assert spec.sslThumbprint == override
        assert spec.force is True

    def test_override_dry_run_source_is_override(self, monkeypatch: Any) -> None:
        host_mo = _make_host_mo(connection_state=_DISCONNECTED)
        si = _make_si(host_mo)
        _patch_find_host(monkeypatch, host_mo)
        fetch_mock = _patch_fetch_thumbprint(monkeypatch)

        result = reconnect(si, "192.0.2.11", submit=False, thumbprint_override="AA:BB:CC")

        fetch_mock.assert_not_called()
        assert result.thumbprint_source == "override"
        assert result.dry_run is True


# ---------------------------------------------------------------------------
# Submit — happy path (tracer)
# ---------------------------------------------------------------------------


class TestSubmitHappyPath:
    def test_submit_happy_path_calls_reconnect_task_with_correct_spec(
        self, monkeypatch: Any
    ) -> None:
        host_mo = _make_host_mo(connection_state=_DISCONNECTED)
        si = _make_si(host_mo)
        _patch_find_host(monkeypatch, host_mo)
        fetch_mock = _patch_fetch_thumbprint(monkeypatch)
        run_mock = _patch_run_task(monkeypatch)

        result = reconnect(si, "192.0.2.11", submit=True)

        fetch_mock.assert_called_once_with(host_mo.name)
        host_mo.ReconnectHost_Task.assert_called_once()
        _, kwargs = host_mo.ReconnectHost_Task.call_args
        spec = kwargs["cnxSpec"]
        assert isinstance(spec, vim.host.ConnectSpec)
        assert spec.sslThumbprint == _FAKE_THUMBPRINT
        assert spec.force is True
        run_mock.assert_called_once()

        assert result.dry_run is False
        assert result.changed is True
        assert result.thumbprint == _FAKE_THUMBPRINT
        assert result.thumbprint_source == "fetched"

    def test_submit_happy_path_uses_host_mo_name_not_raw_arg(self, monkeypatch: Any) -> None:
        """fetch_live_thumbprint is called with host_mo.name, not the raw CLI arg."""
        host_mo = _make_host_mo(connection_state=_DISCONNECTED, name="esxi02.example.com")
        si = _make_si(host_mo)
        _patch_find_host(monkeypatch, host_mo)
        fetch_mock = _patch_fetch_thumbprint(monkeypatch)
        _patch_run_task(monkeypatch)

        reconnect(si, "192.0.2.11", submit=True)

        fetch_mock.assert_called_once_with("esxi02.example.com")


# ---------------------------------------------------------------------------
# Fault mapping
# ---------------------------------------------------------------------------


class TestFaultMapping:
    def test_no_permission_maps_to_value_error_mentioning_admin(self, monkeypatch: Any) -> None:
        host_mo = _make_host_mo(connection_state=_DISCONNECTED)
        si = _make_si(host_mo)
        _patch_find_host(monkeypatch, host_mo)
        _patch_fetch_thumbprint(monkeypatch)
        _patch_run_task(monkeypatch, side_effect=vim.fault.NoPermission())

        with pytest.raises(ValueError, match="admin"):
            reconnect(si, "192.0.2.11", submit=True)

    def test_generic_exception_maps_to_value_error(self, monkeypatch: Any) -> None:
        host_mo = _make_host_mo(connection_state=_DISCONNECTED)
        si = _make_si(host_mo)
        _patch_find_host(monkeypatch, host_mo)
        _patch_fetch_thumbprint(monkeypatch)
        _patch_run_task(monkeypatch, side_effect=Exception("ReconnectFault"))

        with pytest.raises(ValueError, match="ReconnectFault"):
            reconnect(si, "192.0.2.11", submit=True)


# ---------------------------------------------------------------------------
# CLI (_main)
# ---------------------------------------------------------------------------


def _fake_session(monkeypatch: Any, host_mo: Any) -> MagicMock:
    """Wire vcenter_session to yield a fake SI that uses host_mo."""
    si_mock = MagicMock()
    si_mock.RetrieveContent.return_value = MagicMock()

    @contextmanager
    def fake_ctx(**kwargs: Any):
        yield si_mock

    monkeypatch.setattr("vcenter.host.vcenter_session", fake_ctx)
    monkeypatch.setattr("vcenter.host.find_host", lambda c, n: host_mo)
    return si_mock


class TestMainRoleGate:
    def test_role_denied_rw_before_session(self, monkeypatch: Any, capsys: Any) -> None:
        session_mock = MagicMock()
        monkeypatch.setattr("vcenter.host.vcenter_session", session_mock)

        rc = _main(["--host", "192.0.2.11", "--role", "rw"])

        assert rc == 2
        session_mock.assert_not_called()
        err = capsys.readouterr().err
        assert "ROLE DENIED" in err
        assert "admin" in err

    def test_role_denied_ro(self, monkeypatch: Any) -> None:
        session_mock = MagicMock()
        monkeypatch.setattr("vcenter.host.vcenter_session", session_mock)

        rc = _main(["--host", "192.0.2.11", "--role", "ro"])

        assert rc == 2
        session_mock.assert_not_called()

    def test_default_role_is_admin(self, monkeypatch: Any) -> None:
        host_mo = _make_host_mo(connection_state=_CONNECTED)
        _fake_session(monkeypatch, host_mo)

        rc = _main(["--host", "192.0.2.11"])

        assert rc == 0


class TestMainDryRun:
    def test_dryrun_disconnected(self, monkeypatch: Any, capsys: Any) -> None:
        host_mo = _make_host_mo(connection_state=_DISCONNECTED)
        _fake_session(monkeypatch, host_mo)
        _patch_fetch_thumbprint(monkeypatch)

        rc = _main(["--host", "192.0.2.11"])

        assert rc == 0
        assert "DRY RUN" in capsys.readouterr().out

    def test_json_output(self, monkeypatch: Any, capsys: Any) -> None:
        host_mo = _make_host_mo(connection_state=_CONNECTED)
        _fake_session(monkeypatch, host_mo)

        rc = _main(["--host", "192.0.2.11", "--json"])

        assert rc == 0
        out = capsys.readouterr().out
        json_line = next(line for line in out.splitlines() if line.startswith("{"))
        data = json.loads(json_line)
        assert data["dry_run"] is False
        assert data["host"] == "192.0.2.11"
        assert data["changed"] is False


class TestMainSubmit:
    def test_submit_calls_task(self, monkeypatch: Any) -> None:
        host_mo = _make_host_mo(connection_state=_DISCONNECTED)
        _fake_session(monkeypatch, host_mo)
        _patch_fetch_thumbprint(monkeypatch)
        _patch_run_task(monkeypatch)

        rc = _main(["--host", "192.0.2.11", "--submit"])

        assert rc == 0
        host_mo.ReconnectHost_Task.assert_called_once()

    def test_noop_human_output(self, monkeypatch: Any, capsys: Any) -> None:
        host_mo = _make_host_mo(connection_state=_CONNECTED)
        _fake_session(monkeypatch, host_mo)

        rc = _main(["--host", "192.0.2.11", "--submit"])

        assert rc == 0
        assert "NO-OP" in capsys.readouterr().out

    def test_thumbprint_override_flag(self, monkeypatch: Any) -> None:
        host_mo = _make_host_mo(connection_state=_DISCONNECTED)
        _fake_session(monkeypatch, host_mo)
        fetch_mock = _patch_fetch_thumbprint(monkeypatch)
        _patch_run_task(monkeypatch)

        rc = _main(["--host", "192.0.2.11", "--submit", "--thumbprint", "DE:AD:BE:EF"])

        assert rc == 0
        fetch_mock.assert_not_called()
        _, kwargs = host_mo.ReconnectHost_Task.call_args
        assert kwargs["cnxSpec"].sslThumbprint == "DE:AD:BE:EF"


# ---------------------------------------------------------------------------
# --json contract: stdout must be a single line of valid JSON, and nothing
# else — no [DRY RUN] banner leaking from reconnect() itself.
# ---------------------------------------------------------------------------


class TestJsonContract:
    def test_plain_dry_run_json_stdout_is_single_json_line(
        self, monkeypatch: Any, capsys: Any
    ) -> None:
        host_mo = _make_host_mo(connection_state=_DISCONNECTED)
        _fake_session(monkeypatch, host_mo)
        _patch_fetch_thumbprint(monkeypatch)

        rc = _main(["--host", "192.0.2.11", "--json"])

        assert rc == 0
        out = capsys.readouterr().out
        lines = out.strip("\n").splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["dry_run"] is True

    def test_value_error_returns_1_plain(self, monkeypatch: Any, capsys: Any) -> None:
        host_mo = _make_host_mo(connection_state=_DISCONNECTED)
        _fake_session(monkeypatch, host_mo)
        monkeypatch.setattr(
            "vcenter.host.reconnect",
            MagicMock(side_effect=ValueError("Host 'x' not found")),
        )

        rc = _main(["--host", "192.0.2.11"])

        assert rc == 1
        assert "error: Host 'x' not found" in capsys.readouterr().out

    def test_value_error_returns_1_json(self, monkeypatch: Any, capsys: Any) -> None:
        host_mo = _make_host_mo(connection_state=_DISCONNECTED)
        _fake_session(monkeypatch, host_mo)
        monkeypatch.setattr(
            "vcenter.host.reconnect",
            MagicMock(side_effect=ValueError("Host 'x' not found")),
        )

        rc = _main(["--host", "192.0.2.11", "--json"])

        assert rc == 1
        out = capsys.readouterr().out
        lines = out.strip("\n").splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["error"] == "Host 'x' not found"


# ---------------------------------------------------------------------------
# lockdown-audit: read-only; unknown is blocked
# ---------------------------------------------------------------------------

_MODE = vim.host.HostAccessManager.LockdownMode


def _service(key: str, policy: str, running: bool) -> Any:
    # pyVmomi's partial stubs misreport DataObject constructor arguments.
    return vim.host.Service(key=key, label=key, policy=policy, running=running)  # pyright: ignore[reportCallIssue]


def _ssh_service(policy: str = "off", running: bool = False) -> Any:
    return _service("TSM-SSH", policy, running)


def _set_services(host: MagicMock, *services: Any) -> None:
    info = vim.host.ServiceInfo(service=list(services))  # pyright: ignore[reportCallIssue]
    host.configManager.serviceSystem.serviceInfo = info


def _lockdown_host(mode: Any, exceptions: Any = ()) -> MagicMock:
    host = _make_host_mo(connection_state=_CONNECTED)
    _set_services(host, _ssh_service())
    access = host.configManager.hostAccessManager
    access.lockdownMode = mode
    if isinstance(exceptions, Exception):
        access.QueryLockdownExceptions.side_effect = exceptions
    else:
        access.QueryLockdownExceptions.return_value = list(exceptions)
    return host


@pytest.mark.parametrize(
    ("mode", "exceptions", "status", "code"),
    [
        (_MODE.lockdownNormal, ["root"], "pass", 0),
        (_MODE.lockdownStrict, [], "pass", 0),
        (_MODE.lockdownDisabled, [], "fail", 1),
        (_MODE.lockdownDisabled, RuntimeError("NoPermission"), "fail", 1),
        (_MODE.lockdownNormal, RuntimeError("NoPermission"), "blocked", 2),
        ("lockdownSomethingNew", [], "blocked", 2),
    ],
)
def test_lockdown_audit_status(
    mode: Any, exceptions: Any, status: str, code: int, monkeypatch: Any, capsys: Any
) -> None:
    host = _lockdown_host(mode, exceptions)
    _fake_session(monkeypatch, host)
    _patch_find_host(monkeypatch, host)
    assert _main(["lockdown-audit", "--host", "192.0.2.11", "--json"]) == code
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == status and out["lockdown_mode"] == str(mode)
    access = host.configManager.hostAccessManager
    access.ChangeLockdownMode.assert_not_called()
    access.UpdateLockdownExceptions.assert_not_called()


def _audit_json(host: MagicMock, monkeypatch: Any, capsys: Any) -> tuple[int, dict[str, Any]]:
    _fake_session(monkeypatch, host)
    _patch_find_host(monkeypatch, host)
    code = _main(["lockdown-audit", "--host", "192.0.2.69", "--json"])
    return code, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(("policy", "running"), [("off", False), ("on", True)])
def test_lockdown_audit_reports_ssh_policy_and_running(
    policy: str, running: bool, monkeypatch: Any, capsys: Any
) -> None:
    host = _lockdown_host(_MODE.lockdownNormal)
    _set_services(host, _service("TSM", "off", False), _ssh_service(policy, running))
    code, out = _audit_json(host, monkeypatch, capsys)
    assert (code, out["status"]) == (0, "pass")
    assert (out["ssh_policy"], out["ssh_running"]) == (policy, running)
    service_system = host.configManager.serviceSystem
    for write in ("UpdatePolicy", "Start", "Stop", "Restart"):
        getattr(service_system, write).assert_not_called()


@pytest.mark.parametrize(
    "services",
    [
        pytest.param([], id="no-ssh-service"),
        pytest.param([_ssh_service("somethingNew")], id="unknown-policy"),
        pytest.param([_ssh_service(), _ssh_service("on", True)], id="ambiguous"),
    ],
)
def test_lockdown_audit_with_unknown_ssh_state_is_blocked(
    services: list[Any], monkeypatch: Any, capsys: Any
) -> None:
    host = _lockdown_host(_MODE.lockdownNormal)
    _set_services(host, *services)
    code, out = _audit_json(host, monkeypatch, capsys)
    assert (code, out["status"]) == (2, "blocked")
    assert (out["ssh_policy"], out["ssh_running"]) == (None, None)
    assert any("SSH" in f for f in out["findings"])


def test_lockdown_audit_with_an_unreadable_running_state_is_blocked(
    monkeypatch: Any, capsys: Any
) -> None:
    host = _lockdown_host(_MODE.lockdownNormal)
    # Not a DataObject: the real one refuses a non-bool, the wire may not.
    service = SimpleNamespace(key="TSM-SSH", policy="off", running=None)
    host.configManager.serviceSystem.serviceInfo = SimpleNamespace(service=[service])
    code, out = _audit_json(host, monkeypatch, capsys)
    assert (code, out["status"]) == (2, "blocked")
    assert (out["ssh_policy"], out["ssh_running"]) == (None, None)


@pytest.mark.parametrize("state", ["disconnected", "notResponding"])
def test_lockdown_audit_of_an_unconnected_host_is_blocked(
    state: str, monkeypatch: Any, capsys: Any
) -> None:
    host = _lockdown_host(_MODE.lockdownNormal)
    host.runtime.connectionState = state
    code, out = _audit_json(host, monkeypatch, capsys)
    assert (code, out["status"]) == (2, "blocked")
    assert (out["lockdown_mode"], out["ssh_policy"]) == (None, None)


@pytest.mark.parametrize(
    ("mode", "status", "code"),
    [(_MODE.lockdownNormal, "blocked", 2), (_MODE.lockdownDisabled, "fail", 1)],
)
def test_lockdown_audit_with_unreadable_service_system(
    mode: Any, status: str, code: int, monkeypatch: Any, capsys: Any
) -> None:
    host = _lockdown_host(mode)
    host.configManager.serviceSystem = None
    rc, out = _audit_json(host, monkeypatch, capsys)
    assert (rc, out["status"]) == (code, status)
    assert (out["ssh_policy"], out["ssh_running"]) == (None, None)
    assert any("cannot read the SSH service" in f for f in out["findings"])


def test_lockdown_audit_of_an_unknown_host_is_blocked(monkeypatch: Any, capsys: Any) -> None:
    _fake_session(monkeypatch, None)
    _patch_find_host_none(monkeypatch)
    assert _main(["lockdown-audit", "--host", "nope", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == "blocked"


def test_lockdown_audit_connects_read_only_by_default(monkeypatch: Any) -> None:
    seen: list[str] = []

    def stop(**kwargs: Any) -> Any:
        seen.append(kwargs["role"])
        raise RuntimeError("stop before connecting")

    monkeypatch.setattr("vcenter.host.vcenter_session", stop)
    with pytest.raises(RuntimeError):
        _main(["lockdown-audit", "--host", "192.0.2.11"])
    assert seen == ["ro"]


@pytest.mark.parametrize("extra", [["--ro"], ["--ro", "--submit"]])
def test_reconnect_ro_preflight_connects_read_only_and_submits_nothing(
    extra: list[str], monkeypatch: Any
) -> None:
    """--ro on reconnect: the ro account, and never the reconnect task."""
    host = _make_host_mo()
    seen: list[str] = []

    @contextmanager
    def fake_ctx(**kwargs: Any):
        seen.append(kwargs["role"])
        yield _make_si(host)

    monkeypatch.setattr("vcenter.host.vcenter_session", fake_ctx)
    _patch_find_host(monkeypatch, host)
    _patch_fetch_thumbprint(monkeypatch)
    task = _patch_run_task(monkeypatch)

    assert _main(["--host", "192.0.2.11", *extra]) == 0

    assert seen == ["ro"]
    task.assert_not_called()
    host.ReconnectHost_Task.assert_not_called()
