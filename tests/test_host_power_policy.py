# pyright: reportAttributeAccessIssue=false, reportCallIssue=false, reportArgumentType=false
"""Hermetic tests for the ``power-policy`` action of ``vcenter.host``.

Real pyVmomi DataObjects carry the config and power policies; only the ManagedObject surface
(the host and ``HostPowerSystem.ConfigurePolicy``) is mocked. Call shapes come from the
installed pyVmomi 9.1 type metadata: ``config.powerSystemInfo.currentPolicy``,
``config.powerSystemCapability.availablePolicy``, ``ConfigurePolicy(key: int)``.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

import vcenter.host as host_mod
from vcenter.host import _main

HOST_NAME = "192.0.2.11"
# Keys deliberately not in the usual 1..4 order: the code must match by shortName.
KEYS = {"static": 41, "dynamic": 17, "low": 93, "custom": 5}


def _policy(short: str) -> Any:
    return vim.host.PowerSystem.PowerPolicy(
        key=KEYS[short], shortName=short, name=f"PowerPolicy.{short}.name", description=short
    )


class Estate:
    """One host whose power policy changes when ConfigurePolicy is called."""

    def __init__(
        self,
        current: str = "dynamic",
        available: tuple[str, ...] = ("static", "dynamic", "low", "custom"),
    ) -> None:
        self.available = [_policy(s) for s in available]
        self.apply_updates = True
        self.power = MagicMock(spec=vim.host.PowerSystem)
        self.power.ConfigurePolicy.side_effect = self._configure
        self.host = MagicMock(spec=vim.HostSystem)
        self.host.name = HOST_NAME
        self.host.configManager = MagicMock()
        self.host.configManager.powerSystem = self.power
        self.host.config = self._config(_policy(current))
        self.si = MagicMock(spec=vim.ServiceInstance)

    def _config(self, current: Any) -> Any:
        return vim.host.ConfigInfo(
            powerSystemInfo=vim.host.PowerSystem.Info(currentPolicy=current),
            powerSystemCapability=vim.host.PowerSystem.Capability(availablePolicy=self.available),
        )

    def _configure(self, key: int) -> None:
        if self.apply_updates:
            self.host.config = self._config(next(p for p in self.available if p.key == key))


@pytest.fixture
def estate(monkeypatch: Any) -> Estate:
    e = Estate()
    monkeypatch.setattr(
        "vcenter.host.find_host", lambda content, name: e.host if name == HOST_NAME else None
    )
    return e


def _ensure(e: Estate, policy: str, **kwargs: Any) -> Any:
    return host_mod.ensure_power_policy(e.si, HOST_NAME, policy, **kwargs)


def test_dry_run_plans_and_writes_nothing(estate: Estate) -> None:
    r = _ensure(estate, "static")
    assert (r.status, r.dry_run, r.changed) == ("planned", True, False)
    assert (r.previous, r.current, r.policy) == ("dynamic", "dynamic", "static")
    estate.power.ConfigurePolicy.assert_not_called()


def test_submit_applies_the_key_matched_by_short_name(estate: Estate) -> None:
    r = _ensure(estate, "static", submit=True)
    assert (r.status, r.changed, r.previous, r.current) == ("done", True, "dynamic", "static")
    estate.power.ConfigurePolicy.assert_called_once_with(key=KEYS["static"])


@pytest.mark.parametrize("submit", [False, True])
def test_already_set_is_unchanged(estate: Estate, submit: bool) -> None:
    r = _ensure(estate, "dynamic", submit=submit)
    assert (r.status, r.changed, r.previous) == ("pass", False, "dynamic")
    estate.power.ConfigurePolicy.assert_not_called()


def test_read_back_that_still_differs_fails(estate: Estate) -> None:
    estate.apply_updates = False
    r = _ensure(estate, "static", submit=True)
    assert (r.status, r.changed, r.previous) == ("failed", False, "dynamic")
    assert "read-back" in r.reason


def test_configure_fault_fails_and_keeps_previous(estate: Estate) -> None:
    estate.power.ConfigurePolicy.side_effect = vim.fault.HostConfigFault()
    r = _ensure(estate, "static", submit=True)
    assert (r.status, r.changed, r.previous) == ("failed", False, "dynamic")
    assert "HostConfigFault" in r.reason


def test_lost_reply_after_the_write_landed_reports_the_change(estate: Estate) -> None:
    def land_then_time_out(key: int) -> None:
        estate._configure(key)
        raise TimeoutError

    estate.power.ConfigurePolicy.side_effect = land_then_time_out
    r = _ensure(estate, "static", submit=True)
    assert (r.status, r.changed, r.previous, r.current) == ("done", True, "dynamic", "static")


def test_unreadable_read_back_says_the_host_may_have_changed(estate: Estate) -> None:
    def wipe(key: int) -> None:
        estate.host.config = None

    estate.power.ConfigurePolicy.side_effect = wipe
    r = _ensure(estate, "static", submit=True)
    assert (r.status, r.current, r.previous) == ("blocked", None, "dynamic")
    assert "may have changed" in r.reason


def test_policy_the_host_does_not_offer_fails(monkeypatch: Any) -> None:
    e = Estate(available=("dynamic", "low"))
    monkeypatch.setattr("vcenter.host.find_host", lambda c, n: e.host)
    r = _ensure(e, "static", submit=True)
    assert r.status == "failed"
    assert r.available == ["dynamic", "low"]
    e.power.ConfigurePolicy.assert_not_called()


@pytest.mark.parametrize(
    "config",
    [
        None,
        vim.host.ConfigInfo(),
        vim.host.ConfigInfo(powerSystemInfo=vim.host.PowerSystem.Info()),
        vim.host.ConfigInfo(
            powerSystemInfo=vim.host.PowerSystem.Info(currentPolicy=_policy("static"))
        ),
        vim.host.ConfigInfo(
            powerSystemInfo=vim.host.PowerSystem.Info(
                currentPolicy=vim.host.PowerSystem.PowerPolicy(key=1)
            ),
            powerSystemCapability=vim.host.PowerSystem.Capability(
                availablePolicy=[_policy("static")]
            ),
        ),
    ],
    ids=["no-config", "empty", "no-current", "no-capability", "no-shortname"],
)
def test_unreadable_state_is_blocked(estate: Estate, config: Any) -> None:
    estate.host.config = config
    r = _ensure(estate, "static", submit=True)
    assert (r.status, r.changed) == ("blocked", False)
    estate.power.ConfigurePolicy.assert_not_called()


def test_unknown_host_is_blocked(estate: Estate) -> None:
    r = host_mod.ensure_power_policy(estate.si, "other", "static")
    assert r.status == "blocked"
    assert "not found" in str(r.reason)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _session(monkeypatch: Any, estate: Estate) -> list[str]:
    roles: list[str] = []

    @contextmanager
    def fake(*a: Any, role: str = "ro", **k: Any):
        roles.append(role)
        yield estate.si

    monkeypatch.setattr("vcenter.host.vcenter_session", fake)
    return roles


def _argv(*extra: str) -> list[str]:
    return ["power-policy", "--host", HOST_NAME, "--policy", "static", *extra]


@pytest.mark.parametrize(
    ("extra", "role", "status"),
    [
        ((), "admin", "planned"),
        (("--ro",), "ro", "planned"),
        (("--ro", "--submit"), "ro", "planned"),
        (("--submit",), "admin", "done"),
    ],
)
def test_cli_modes(
    monkeypatch: Any, capsys: Any, estate: Estate, extra: tuple[str, ...], role: str, status: str
) -> None:
    roles = _session(monkeypatch, estate)
    assert _main(_argv("--json", *extra)) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["status"], out["previous"]) == (status, "dynamic")
    assert roles == [role]
    assert estate.power.ConfigurePolicy.called is (status == "done")


def test_cli_human_line_names_the_previous_policy(
    monkeypatch: Any, capsys: Any, estate: Estate
) -> None:
    _session(monkeypatch, estate)
    assert _main(_argv("--submit")) == 0
    out = capsys.readouterr().out
    assert "[DONE]" in out
    assert "previous=dynamic" in out


@pytest.mark.parametrize(("apply_updates", "code"), [(False, 1), (True, 0)])
def test_cli_exit_code_follows_the_read_back(
    monkeypatch: Any, estate: Estate, apply_updates: bool, code: int
) -> None:
    estate.apply_updates = apply_updates
    _session(monkeypatch, estate)
    assert _main(_argv("--submit")) == code


def test_cli_blocked_exits_2(monkeypatch: Any, estate: Estate) -> None:
    estate.host.config = None
    _session(monkeypatch, estate)
    assert _main(_argv("--ro")) == 2


@pytest.mark.parametrize("role", ["ro", "ops", "rw"])
def test_cli_non_admin_role_refused_before_session(
    monkeypatch: Any, capsys: Any, role: str
) -> None:
    monkeypatch.setattr(
        "vcenter.host.vcenter_session", lambda *a, **k: pytest.fail("session opened")
    )
    assert _main(_argv("--role", role)) == 2
    assert "ROLE DENIED" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("fault", "hint"),
    [(vim.fault.InvalidLogin(), "do not retry"), (OSError("boom"), "OSError")],
)
def test_cli_session_failure_exits_2(
    monkeypatch: Any, capsys: Any, fault: Exception, hint: str
) -> None:
    def fail(*a: Any, **k: Any) -> Any:
        raise fault

    monkeypatch.setattr("vcenter.host.vcenter_session", fail)
    assert _main(_argv("--ro")) == 2
    assert hint in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["power-policy", "--host", HOST_NAME],
        ["power-policy", "--policy", "static"],
        ["power-policy", "--host", HOST_NAME, "--policy", "turbo"],
    ],
)
def test_cli_rejects_bad_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        _main(argv)
    assert exc.value.code == 2
