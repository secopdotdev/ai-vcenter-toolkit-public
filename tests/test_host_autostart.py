# pyright: reportAttributeAccessIssue=false, reportCallIssue=false, reportArgumentType=false
# ruff: noqa: E501
"""Hermetic tests for vcenter.host.ensure_autostart and the ``autostart`` CLI action.

Real ``vim.host.AutoStartManager`` DataObjects carry the config; only the
ManagedObject surface (host, VM, autoStartManager.ReconfigureAutostart) is mocked.
Shapes grounded in pyVmomi 9.1 type metadata:
ReconfigureAutostart(spec: Config) is synchronous (no task), privId Host.Config.AutoStart.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim, vmodl

from vcenter.host import _evaluate, _main, ensure_autostart

AS = vim.host.AutoStartManager
HB = AS.AutoPowerInfo.WaitHeartbeatSetting


def _vm(name: str, moid: str) -> MagicMock:
    vm = MagicMock(spec=vim.VirtualMachine)
    vm.name = name
    vm._moId = moid
    return vm


def _entry(
    vm: MagicMock, order: int, *, delay: int = 120, action: str = "powerOn", hb: Any = HB.yes
):
    return AS.AutoPowerInfo(
        key=vm,
        startOrder=order,
        startDelay=delay,
        waitForHeartbeat=hb,
        startAction=action,
        stopAction="guestShutdown",
        stopDelay=300,
    )


def _defaults(enabled: bool = True) -> Any:
    return AS.SystemDefaults(
        enabled=enabled,
        startDelay=120,
        stopDelay=600,
        waitForHeartbeat=False,
        stopAction="guestShutdown",
    )


def _host(config: Any, vms: list[MagicMock]) -> MagicMock:
    """A host whose autoStartManager applies a delta spec like ESXi does."""
    host = MagicMock(spec=vim.HostSystem)
    host.name = "192.0.2.11"
    host.vm = vms
    mgr = MagicMock()
    mgr.config = config
    host.configManager.autoStartManager = mgr

    def _apply(spec: Any) -> None:
        if spec.defaults is not None:
            mgr.config.defaults = spec.defaults
        # ESXi upserts by VM: an entry for a VM already listed replaces it in place.
        merged = list(mgr.config.powerInfo or [])
        for new in spec.powerInfo or []:
            for i, old in enumerate(merged):
                if old.key._moId == new.key._moId:
                    merged[i] = new
                    break
            else:
                merged.append(new)
        mgr.config.powerInfo = merged

    mgr.ReconfigureAutostart.side_effect = _apply
    return host


@pytest.fixture
def vms() -> dict[str, MagicMock]:
    return {
        "vcenter": _vm("vcenter", "vm-1"),
        "router": _vm("router", "vm-2"),
        "prod": _vm("prod-web", "vm-3"),
    }


def _base_config(vms: dict[str, MagicMock], *, enabled: bool = True) -> Any:
    return AS.Config(
        defaults=_defaults(enabled),
        powerInfo=[_entry(vms["router"], 1, delay=120), _entry(vms["vcenter"], 2, delay=180)],
    )


def _mgr(host: MagicMock) -> MagicMock:
    return host.configManager.autoStartManager


class TestPlan:
    def test_entry_missing_appends_after_existing(self, vms: dict[str, MagicMock]) -> None:
        host = _host(_base_config(vms), list(vms.values()))
        r = ensure_autostart(host, "prod-web", start_delay=90)
        assert (r.status, r.dry_run, r.changed) == ("planned", True, False)
        assert r.start_order == 3
        assert r.enable_defaults is False
        _mgr(host).ReconfigureAutostart.assert_not_called()

    def test_defaults_off_plans_enable_and_keeps_defaults(self, vms: dict[str, MagicMock]) -> None:
        host = _host(_base_config(vms, enabled=False), list(vms.values()))
        r = ensure_autostart(host, "prod-web")
        assert r.status == "planned"
        assert r.enable_defaults is True
        _mgr(host).ReconfigureAutostart.assert_not_called()

    def test_no_order_one_entry_starts_at_one(self, vms: dict[str, MagicMock]) -> None:
        cfg = AS.Config(defaults=_defaults(), powerInfo=[])
        host = _host(cfg, list(vms.values()))
        assert ensure_autostart(host, "prod-web").start_order == 1

    def test_any_order_entries_are_ignored_for_order(self, vms: dict[str, MagicMock]) -> None:
        cfg = AS.Config(
            defaults=_defaults(),
            powerInfo=[_entry(vms["router"], -1, action="none")],
        )
        host = _host(cfg, list(vms.values()))
        assert ensure_autostart(host, "prod-web").start_order == 1

    def test_any_order_entries_plan_one_never_zero(self, vms: dict[str, MagicMock]) -> None:
        cfg = AS.Config(
            defaults=_defaults(),
            powerInfo=[_entry(vms["router"], -1), _entry(vms["vcenter"], -1)],
        )
        host = _host(cfg, list(vms.values()))
        assert ensure_autostart(host, "prod-web").start_order == 1

    def test_ordered_system_default_entry_still_takes_its_slot(
        self, vms: dict[str, MagicMock]
    ) -> None:
        cfg = AS.Config(
            defaults=_defaults(),
            powerInfo=[
                _entry(vms["router"], 1),
                _entry(vms["vcenter"], 2, action="systemDefault"),
            ],
        )
        host = _host(cfg, list(vms.values()))
        assert ensure_autostart(host, "prod-web").start_order == 3

    def test_mixed_any_order_and_ordered(self, vms: dict[str, MagicMock]) -> None:
        cfg = AS.Config(
            defaults=_defaults(),
            powerInfo=[_entry(vms["router"], 1), _entry(vms["vcenter"], -1)],
        )
        host = _host(cfg, list(vms.values()))
        assert ensure_autostart(host, "prod-web").start_order == 2

    def test_non_int_start_order_blocks_even_on_other_actions(
        self, vms: dict[str, MagicMock]
    ) -> None:
        from types import SimpleNamespace

        # SimpleNamespace is the only way to express an unparseable order: a real
        # AutoPowerInfo refuses startOrder=None (TypeError: Required field).
        odd = SimpleNamespace(key=vms["router"], startOrder=None, startAction="none")
        cfg = SimpleNamespace(defaults=_defaults(), powerInfo=[odd])
        host = _host(cfg, list(vms.values()))
        assert ensure_autostart(host, "prod-web").status == "blocked"

    def test_planned_returns_the_live_sequence(self, vms: dict[str, MagicMock]) -> None:
        host = _host(_base_config(vms), list(vms.values()))
        r = ensure_autostart(host, "prod-web")
        assert r.status == "planned"
        assert r.readback is not None
        assert [e["vm"] for e in r.readback["entries"]] == ["vm-2", "vm-1"]  # type: ignore[index]


def test_own_non_power_on_entry_takes_no_slot() -> None:
    a, b, mine = _vm("vcenter", "vm-1"), _vm("router", "vm-2"), _vm("new", "vm-3")
    config = AS.Config(
        defaults=_defaults(True),
        powerInfo=[_entry(a, 1), _entry(b, 2), _entry(mine, 3, action="none")],
    )
    _enable, order, _entries = _evaluate(_host(config, [a, b, mine]), "vm-3", True)
    assert order == 3


class TestSubmit:
    def test_submit_appends_only_new_entry_and_reads_back(self, vms: dict[str, MagicMock]) -> None:
        host = _host(_base_config(vms), list(vms.values()))
        r = ensure_autostart(host, "prod-web", start_delay=90, submit=True)
        assert (r.status, r.changed, r.dry_run) == ("done", True, False)
        _mgr(host).ReconfigureAutostart.assert_called_once()
        spec = _mgr(host).ReconfigureAutostart.call_args.args[0]
        assert isinstance(spec, AS.Config)
        assert spec.defaults is None
        assert len(spec.powerInfo) == 1
        new = spec.powerInfo[0]
        assert isinstance(new, AS.AutoPowerInfo)
        assert new.key is vms["prod"]
        assert (new.startOrder, new.startDelay, new.startAction) == (3, 90, "powerOn")
        assert new.waitForHeartbeat == HB.yes
        assert new.waitForHeartbeat in HB.values
        # existing entries untouched and in order
        cfg = _mgr(host).config
        got = [(e.key._moId, e.startOrder, e.startDelay) for e in cfg.powerInfo]
        assert got == [("vm-2", 1, 120), ("vm-1", 2, 180), ("vm-3", 3, 90)]
        assert r.readback is not None

    def test_submit_enables_defaults_keeping_other_values(self, vms: dict[str, MagicMock]) -> None:
        host = _host(_base_config(vms, enabled=False), list(vms.values()))
        r = ensure_autostart(host, "prod-web", submit=True)
        assert r.status == "done"
        spec = _mgr(host).ReconfigureAutostart.call_args.args[0]
        assert spec.defaults.enabled is True
        assert (spec.defaults.stopAction, spec.defaults.stopDelay, spec.defaults.startDelay) == (
            "guestShutdown",
            600,
            120,
        )
        assert _mgr(host).config.defaults.enabled is True

    def test_wait_for_heartbeat_false_is_no(self, vms: dict[str, MagicMock]) -> None:
        host = _host(_base_config(vms), list(vms.values()))
        ensure_autostart(host, "prod-web", wait_for_heartbeat=False, submit=True)
        spec = _mgr(host).ReconfigureAutostart.call_args.args[0]
        assert spec.powerInfo[0].waitForHeartbeat == HB.no

    def test_readback_mismatch_is_failed(self, vms: dict[str, MagicMock]) -> None:
        host = _host(_base_config(vms), list(vms.values()))
        _mgr(host).ReconfigureAutostart.side_effect = None  # accepted but not applied
        r = ensure_autostart(host, "prod-web", submit=True)
        assert r.status == "failed"
        assert r.changed is False
        assert r.reason and "read-back" in r.reason

    def test_readback_raises_is_failed(self, vms: dict[str, MagicMock]) -> None:
        host = _host(_base_config(vms), list(vms.values()))
        calls = {"n": 0}

        def _apply_then_break(spec: Any) -> None:
            calls["n"] += 1
            type(_mgr(host)).config = property(
                lambda self: (_ for _ in ()).throw(RuntimeError("gone"))
            )

        _mgr(host).ReconfigureAutostart.side_effect = _apply_then_break
        r = ensure_autostart(host, "prod-web", submit=True)
        assert (r.status, r.changed) == ("failed", False)
        assert r.reason and "read-back unreadable" in r.reason

    def test_reconfigure_fault_is_failed(self, vms: dict[str, MagicMock]) -> None:
        host = _host(_base_config(vms), list(vms.values()))
        _mgr(host).ReconfigureAutostart.side_effect = vmodl.fault.InvalidArgument(
            invalidProperty="startOrder"
        )
        r = ensure_autostart(host, "prod-web", submit=True)
        assert r.status == "failed"
        assert r.changed is False


class TestNoop:
    def test_already_correct_is_noop(self, vms: dict[str, MagicMock]) -> None:
        cfg = _base_config(vms)
        cfg.powerInfo.append(_entry(vms["prod"], 3, delay=90))
        host = _host(cfg, list(vms.values()))
        for submit in (False, True):
            r = ensure_autostart(host, "prod-web", submit=submit)
            assert (r.status, r.changed) == ("pass", False)
        _mgr(host).ReconfigureAutostart.assert_not_called()

    def test_existing_entry_wrong_heartbeat_is_updated_in_place(
        self, vms: dict[str, MagicMock]
    ) -> None:
        cfg = _base_config(vms)
        cfg.powerInfo.append(_entry(vms["prod"], 3, hb=HB.no))
        host = _host(cfg, list(vms.values()))
        r = ensure_autostart(host, "prod-web")
        assert (r.status, r.start_order) == ("planned", 3)


class TestBlocked:
    def test_unknown_vm(self, vms: dict[str, MagicMock]) -> None:
        host = _host(_base_config(vms), list(vms.values()))
        r = ensure_autostart(host, "nope", submit=True)
        assert r.status == "blocked"
        assert r.reason and "nope" in r.reason
        _mgr(host).ReconfigureAutostart.assert_not_called()

    def test_config_unreadable(self, vms: dict[str, MagicMock]) -> None:
        host = _host(None, list(vms.values()))
        assert ensure_autostart(host, "prod-web", submit=True).status == "blocked"

    def test_defaults_missing(self, vms: dict[str, MagicMock]) -> None:
        host = _host(AS.Config(defaults=None, powerInfo=[]), list(vms.values()))
        assert ensure_autostart(host, "prod-web").status == "blocked"

    def test_entry_without_moid(self, vms: dict[str, MagicMock]) -> None:
        odd = vim.VirtualMachine("")  # real managed-object ref with no usable moId
        cfg = AS.Config(defaults=_defaults(), powerInfo=[_entry(odd, 1)])
        host = _host(cfg, list(vms.values()))
        assert ensure_autostart(host, "prod-web").status == "blocked"

    def test_config_read_raises(self, vms: dict[str, MagicMock]) -> None:
        host = _host(_base_config(vms), list(vms.values()))
        type(_mgr(host)).config = property(lambda self: (_ for _ in ()).throw(RuntimeError("x")))
        assert ensure_autostart(host, "prod-web").status == "blocked"


class TestServiceInstancePath:
    def test_si_resolves_vm_host(self, vms: dict[str, MagicMock], monkeypatch: Any) -> None:
        host = _host(_base_config(vms), list(vms.values()))
        vms["prod"].runtime.host = host
        monkeypatch.setattr(
            "vcenter.host.find_vms",
            lambda c, n: [vms["prod"]] if n == "prod-web" else [],
        )
        si = MagicMock(spec=vim.ServiceInstance)
        r = ensure_autostart(si, "prod-web")
        assert (r.status, r.start_order, r.host) == ("planned", 3, "192.0.2.11")

    def test_si_name_shared_by_two_vms_is_blocked_and_nothing_is_written(
        self, vms: dict[str, MagicMock], monkeypatch: Any
    ) -> None:
        host = _host(_base_config(vms), list(vms.values()))
        vms["prod"].runtime.host = host
        other = _vm("prod-web", "vm-9")
        other.runtime.host = host
        monkeypatch.setattr("vcenter.host.find_vms", lambda c, n: [other, vms["prod"]])
        r = ensure_autostart(MagicMock(spec=vim.ServiceInstance), "prod-web", submit=True)
        assert r.status == "blocked" and "2 VMs are named" in (r.reason or "")
        _mgr(host).ReconfigureAutostart.assert_not_called()

    def test_si_given_vm_is_used_without_a_name_lookup(
        self, vms: dict[str, MagicMock], monkeypatch: Any
    ) -> None:
        host = _host(_base_config(vms), list(vms.values()))
        vms["prod"].runtime.host = host

        def _boom(c: Any, n: str) -> list[Any]:
            raise AssertionError("looked the VM up by name")

        monkeypatch.setattr("vcenter.host.find_vms", _boom)
        r = ensure_autostart(MagicMock(spec=vim.ServiceInstance), "prod-web", vm=vms["prod"])
        assert (r.status, r.start_order) == ("planned", 3)

    def test_host_path_name_shared_by_two_vms_is_blocked(self, vms: dict[str, MagicMock]) -> None:
        twin = _vm("prod-web", "vm-9")
        host = _host(_base_config(vms), [*vms.values(), twin])
        r = ensure_autostart(host, "prod-web", submit=True)
        assert r.status == "blocked"
        _mgr(host).ReconfigureAutostart.assert_not_called()

    def test_si_unknown_vm_blocked(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.host.find_vms", lambda c, n: [])
        r = ensure_autostart(MagicMock(spec=vim.ServiceInstance), "nope")
        assert r.status == "blocked"

    def test_si_vm_without_host_blocked(self, vms: dict[str, MagicMock], monkeypatch: Any) -> None:
        vms["prod"].runtime.host = None
        monkeypatch.setattr("vcenter.host.find_vms", lambda c, n: [vms["prod"]])
        assert ensure_autostart(MagicMock(spec=vim.ServiceInstance), "x").status == "blocked"


class TestCli:
    @staticmethod
    def _session(monkeypatch: Any, roles: list[str]) -> MagicMock:
        si = MagicMock(spec=vim.ServiceInstance)

        @contextmanager
        def fake(*a: Any, role: str = "ro", **k: Any):
            roles.append(role)
            yield si

        monkeypatch.setattr("vcenter.host.vcenter_session", fake)
        return si

    def _patch(self, monkeypatch: Any, status: str, changed: bool = False) -> list[Any]:
        from vcenter.host import AutostartResult

        calls: list[Any] = []

        def fake(si: Any, vm: str, **kw: Any) -> AutostartResult:
            calls.append((vm, kw))
            return AutostartResult(
                status=status,
                dry_run=not kw["submit"],
                changed=changed,
                vm=vm,
                host="h",
                plan=["x"],
            )

        monkeypatch.setattr("vcenter.host.ensure_autostart", fake)
        return calls

    @pytest.mark.parametrize(
        ("status", "rc"), [("pass", 0), ("planned", 0), ("done", 0), ("failed", 1), ("blocked", 2)]
    )
    def test_exit_codes(self, monkeypatch: Any, capsys: Any, status: str, rc: int) -> None:
        roles: list[str] = []
        self._session(monkeypatch, roles)
        self._patch(monkeypatch, status)
        assert _main(["autostart", "--vm", "v", "--json"]) == rc
        assert json.loads(capsys.readouterr().out)["status"] == status

    def test_default_role_rw_and_submit_forwarded(self, monkeypatch: Any) -> None:
        roles: list[str] = []
        self._session(monkeypatch, roles)
        calls = self._patch(monkeypatch, "done", True)
        assert (
            _main(["autostart", "--vm", "v", "--submit", "--start-delay", "30", "--no-heartbeat"])
            == 0
        )
        assert roles == ["rw"]
        assert calls[0][1] == {"start_delay": 30, "wait_for_heartbeat": False, "submit": True}

    def test_ro_preflight_forces_ro_and_no_submit(self, monkeypatch: Any) -> None:
        roles: list[str] = []
        self._session(monkeypatch, roles)
        calls = self._patch(monkeypatch, "planned")
        assert _main(["autostart", "--vm", "v", "--ro", "--submit"]) == 0
        assert roles == ["ro"]
        assert calls[0][1]["submit"] is False

    def test_ops_role_denied_before_session(self, monkeypatch: Any, capsys: Any) -> None:
        monkeypatch.setattr(
            "vcenter.host.vcenter_session", lambda *a, **k: pytest.fail("session opened")
        )
        assert _main(["autostart", "--vm", "v", "--role", "ops"]) == 2
        assert "ROLE DENIED" in capsys.readouterr().err

    def test_human_output(self, monkeypatch: Any, capsys: Any) -> None:
        self._session(monkeypatch, [])
        self._patch(monkeypatch, "planned")
        assert _main(["autostart", "--vm", "v"]) == 0
        assert "PLANNED" in capsys.readouterr().out
