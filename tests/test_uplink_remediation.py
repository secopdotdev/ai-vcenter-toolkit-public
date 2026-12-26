# pyright: reportCallIssue=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# ^ Tests construct REAL pyVmomi DataObjects via keyword args; pyVmomi 9.1 ships
#   only partial stubs that do not declare these constructor params, so pyright
#   reports reportCallIssue/reportAttributeAccessIssue despite correct runtime use.
"""Hermetic tests for vcenter.uplink_remediation — no live vCenter required.

Reuses the real-vim.* DataObject builders from test_uplinks (PhysicalNic,
VirtualSwitch, BondBridge/SimpleBridge, HostProxySwitch, PortGroup, VirtualNic).
Only the host ManagedObject and the UpdateVirtualSwitch *method* are mocked —
never a DataObject type. Asserts the read-modify-write produces the exact spec
issued to UpdateVirtualSwitch, the hard refusals fire force-independently, and
the STAGE->PAUSE->SUBMIT gate holds.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

from tests.test_uplinks import (  # reuse the established vim.* builders
    _make_host,
    _multi_nic_host,
    _netconfig,
    _portgroup,
    _vmk,
    _vswitch,
)
from vcenter import uplink_remediation as mod
from vcenter.uplink_remediation import (
    _apply_uplink,
    _main,
    assign_uplink,
)


def _pnic_pci(device: str, pci: str, *, driver: str = "i40en") -> vim.host.PhysicalNic:
    """A PhysicalNic with an explicit PCI address (for same-card tests)."""
    return vim.host.PhysicalNic(
        device=device,
        driver=driver,
        mac=f"02:00:00:00:00:9{device[-1]}",
        pci=pci,
        linkSpeed=vim.host.PhysicalNic.LinkSpeedDuplex(speedMb=1000, duplex=True),
    )


def _switch_by_name(host: MagicMock, name: str) -> Any:
    return next(s for s in host.config.network.vswitch if s.name == name)


def _si() -> MagicMock:
    si = MagicMock()
    si.RetrieveContent.return_value = MagicMock()
    return si


def _run(host: MagicMock, monkeypatch: Any, **kwargs: Any) -> Any:
    monkeypatch.setattr(mod, "find_by_name", lambda _c, _t, _n: host)
    return assign_uplink(
        _si(),
        "192.0.2.11",
        kwargs.pop("switch", "vSwitch0"),
        kwargs.pop("pnic", "vmnic5"),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# _apply_uplink — the read-modify-write core
# ---------------------------------------------------------------------------


class TestApplyUplink:
    def test_extends_existing_bondbridge(self) -> None:
        spec = _vswitch("vSwitch0", uplinks=["vmnic1"], active=["vmnic1"]).spec
        _apply_uplink(spec, "vmnic5", "standby")
        assert list(spec.bridge.nicDevice) == ["vmnic1", "vmnic5"]
        assert list(spec.policy.nicTeaming.nicOrder.activeNic) == ["vmnic1"]
        assert list(spec.policy.nicTeaming.nicOrder.standbyNic) == ["vmnic5"]

    def test_active_mode_appends_to_active(self) -> None:
        spec = _vswitch("vSwitch0", uplinks=["vmnic1"], active=["vmnic1"]).spec
        _apply_uplink(spec, "vmnic5", "active")
        assert list(spec.policy.nicTeaming.nicOrder.activeNic) == ["vmnic1", "vmnic5"]
        assert list(spec.policy.nicTeaming.nicOrder.standbyNic) == []

    def test_none_bridge_becomes_fresh_bondbridge(self) -> None:
        spec = _vswitch("vSwitch-spare", uplinks=None).spec  # zero-uplink switch (bridge None)
        assert spec.bridge is None
        _apply_uplink(spec, "vmnic5", "active")
        assert isinstance(spec.bridge, vim.host.VirtualSwitch.BondBridge)
        assert list(spec.bridge.nicDevice) == ["vmnic5"]

    def test_simple_bridge_scalar_is_merged_not_char_split(self) -> None:
        spec = vim.host.VirtualSwitch.Specification(
            bridge=vim.host.VirtualSwitch.SimpleBridge(nicDevice="vmnic7"),
            policy=vim.host.NetworkPolicy(),
        )
        _apply_uplink(spec, "vmnic5", "standby")
        assert isinstance(spec.bridge, vim.host.VirtualSwitch.BondBridge)
        assert list(spec.bridge.nicDevice) == ["vmnic7", "vmnic5"]

    def test_idempotent_slot_move_does_not_duplicate(self) -> None:
        # pnic already active; re-applying as standby moves it, never duplicates.
        spec = _vswitch("vSwitch0", uplinks=["vmnic1", "vmnic5"], active=["vmnic1", "vmnic5"]).spec
        _apply_uplink(spec, "vmnic5", "standby")
        assert list(spec.bridge.nicDevice) == ["vmnic1", "vmnic5"]
        assert list(spec.policy.nicTeaming.nicOrder.activeNic) == ["vmnic1"]
        assert list(spec.policy.nicTeaming.nicOrder.standbyNic) == ["vmnic5"]

    def test_bare_spec_builds_policy_teaming_order(self) -> None:
        # A switch spec with no policy at all → the helper builds the full chain.
        spec = vim.host.VirtualSwitch.Specification()  # bridge=None, policy=None
        _apply_uplink(spec, "vmnic5", "standby")
        assert list(spec.bridge.nicDevice) == ["vmnic5"]
        assert list(spec.policy.nicTeaming.nicOrder.standbyNic) == ["vmnic5"]


# ---------------------------------------------------------------------------
# assign_uplink — STAGE / dry-run
# ---------------------------------------------------------------------------


class TestDryRun:
    def test_dry_run_before_after_no_mutation(self, monkeypatch: Any, tmp_path: Any) -> None:
        host = _multi_nic_host()
        result = _run(host, monkeypatch, rollback_dir=str(tmp_path))
        assert result.dry_run is True
        assert result.applied is False
        assert result.before_uplinks == ("vmnic1",)
        assert result.after_uplinks == ("vmnic1", "vmnic5")
        assert result.after_active == ("vmnic1",)
        assert result.after_standby == ("vmnic5",)
        assert result.carries_mgmt_vmk is True
        # No live mutation issued in dry-run.
        host.configManager.networkSystem.UpdateVirtualSwitch.assert_not_called()
        # Spec untouched.
        assert list(_switch_by_name(host, "vSwitch0").spec.bridge.nicDevice) == ["vmnic1"]

    def test_dry_run_writes_rollback(self, monkeypatch: Any, tmp_path: Any) -> None:
        result = _run(_multi_nic_host(), monkeypatch, rollback_dir=str(tmp_path))
        assert result.rollback_path is not None
        payload = json.loads(open(result.rollback_path, encoding="utf-8").read())
        assert payload["added_pnic"] == "vmnic5"
        assert payload["original"]["bridge_nicDevice"] == ["vmnic1"]
        assert payload["original"]["activeNic"] == ["vmnic1"]

    def test_same_card_warning_for_dual_port_nic(self, monkeypatch: Any, tmp_path: Any) -> None:
        # vmnic0 and vmnic1 share PCI device 3b:00 (functions .0/.1) — one card.
        host = _make_host(
            pnics=[_pnic_pci("vmnic0", "0000:3b:00.0"), _pnic_pci("vmnic1", "0000:3b:00.1")],
            vswitches=[_vswitch("vSwitch0", uplinks=["vmnic0"], active=["vmnic0"])],
            portgroups=[_portgroup("Management Network", "vSwitch0")],
            vnics=[_vmk("vmk0", "Management Network")],
            netconfig=[_netconfig("management", ["key-vim.host.VirtualNic-vmk0"])],
        )
        result = _run(host, monkeypatch, pnic="vmnic1", rollback_dir=str(tmp_path))
        assert result.same_card_as == ("vmnic0",)
        assert any("card/PCI-failure redundancy" in w for w in result.warnings)

    def test_portgroup_override_warning(self, monkeypatch: Any, tmp_path: Any) -> None:
        result = _run(_override_host(), monkeypatch, rollback_dir=str(tmp_path))
        assert result.overriding_portgroups == ("Management Network",)
        assert result.reconciled_portgroups == ()  # reconcile not requested
        assert any("will NOT use the new uplink" in w for w in result.warnings)


def _override_host(vlan: int = 10, **kwargs: Any) -> MagicMock:
    """Host shape where 'Management Network' has an EXPLICIT teaming override
    (pinned to vmnic1) and 'VM Network' inherits. The override
    carries a non-zero vlanId to prove it is preserved."""
    mgmt = _portgroup("Management Network", "vSwitch0", vlan=vlan)
    mgmt.spec.policy = vim.host.NetworkPolicy(
        nicTeaming=vim.host.NetworkPolicy.NicTeamingPolicy(
            policy="loadbalance_srcid",
            nicOrder=vim.host.NetworkPolicy.NicOrderPolicy(activeNic=["vmnic1"], standbyNic=[]),
        )
    )
    return _make_host(
        pnics=_multi_nic_host().config.network.pnic,
        vswitches=[_vswitch("vSwitch0", uplinks=["vmnic1"], active=["vmnic1"])],
        portgroups=[mgmt, _portgroup("VM Network", "vSwitch0")],  # VM Network inherits
        vnics=[_vmk("vmk0", "Management Network")],
        netconfig=[_netconfig("management", ["key-vim.host.VirtualNic-vmk0"])],
        **kwargs,
    )


class TestPortgroupReconcile:
    def test_dry_run_reports_intended_reconcile(self, monkeypatch: Any, tmp_path: Any) -> None:
        result = _run(
            _override_host(), monkeypatch, reconcile_overrides=True, rollback_dir=str(tmp_path)
        )
        assert result.overriding_portgroups == ("Management Network",)
        assert result.reconciled_portgroups == ("Management Network",)
        assert any("WILL ALSO be updated" in w for w in result.warnings)

    def test_inherited_portgroup_is_not_flagged(self, monkeypatch: Any, tmp_path: Any) -> None:
        # 'VM Network' inherits (nicOrder None) → never an override, gets redundancy free.
        result = _run(_override_host(), monkeypatch, rollback_dir=str(tmp_path))
        assert "VM Network" not in result.overriding_portgroups

    def test_submit_reconcile_updates_portgroup_preserving_vlan(
        self, monkeypatch: Any, tmp_path: Any
    ) -> None:
        host = _override_host(vlan=10)
        result = _run(
            host,
            monkeypatch,
            submit=True,
            force=True,
            reconcile_overrides=True,
            rollback_dir=str(tmp_path),
        )
        ns = host.configManager.networkSystem
        ns.UpdateVirtualSwitch.assert_called_once()
        ns.UpdatePortGroup.assert_called_once()
        _, kwargs = ns.UpdatePortGroup.call_args
        assert kwargs["pgName"] == "Management Network"
        pg_spec = kwargs["portgrp"]
        assert pg_spec.vlanId == 10  # vlanId PRESERVED — the sharpest risk
        assert list(pg_spec.policy.nicTeaming.nicOrder.activeNic) == ["vmnic1"]
        assert list(pg_spec.policy.nicTeaming.nicOrder.standbyNic) == ["vmnic5"]
        assert result.reconciled_portgroups == ("Management Network",)

    def test_submit_without_reconcile_leaves_portgroup_untouched(
        self, monkeypatch: Any, tmp_path: Any
    ) -> None:
        host = _override_host()
        result = _run(host, monkeypatch, submit=True, force=True, rollback_dir=str(tmp_path))
        ns = host.configManager.networkSystem
        ns.UpdateVirtualSwitch.assert_called_once()
        ns.UpdatePortGroup.assert_not_called()
        assert result.reconciled_portgroups == ()
        assert any("will NOT use the new uplink" in w for w in result.warnings)

    def test_portgroup_timeout_says_outcome_unknown(self, monkeypatch: Any, tmp_path: Any) -> None:
        host = _override_host()
        host.configManager.networkSystem.UpdatePortGroup.side_effect = TimeoutError("slow")
        with pytest.raises(ValueError, match="outcome is unknown.*re-read.*rollback") as err:
            _run(
                host,
                monkeypatch,
                submit=True,
                force=True,
                reconcile_overrides=True,
                rollback_dir=str(tmp_path),
            )
        assert "NOT updated" not in str(err.value)

    def test_portgroup_failure_after_vswitch_success_reports_inert(
        self, monkeypatch: Any, tmp_path: Any
    ) -> None:
        host = _override_host()
        host.configManager.networkSystem.UpdatePortGroup.side_effect = RuntimeError("nope")
        with pytest.raises(ValueError, match="UpdatePortGroup failed.*inert unused standby"):
            _run(
                host,
                monkeypatch,
                submit=True,
                force=True,
                reconcile_overrides=True,
                rollback_dir=str(tmp_path),
            )
        # vSwitch step completed first (ordering guarantee).
        host.configManager.networkSystem.UpdateVirtualSwitch.assert_called_once()

    def test_reconcile_active_mode_adds_to_portgroup_active(
        self, monkeypatch: Any, tmp_path: Any
    ) -> None:
        host = _override_host()
        _run(
            host,
            monkeypatch,
            mode="active",
            submit=True,
            force=True,
            reconcile_overrides=True,
            rollback_dir=str(tmp_path),
        )
        pg_spec = host.configManager.networkSystem.UpdatePortGroup.call_args.kwargs["portgrp"]
        assert list(pg_spec.policy.nicTeaming.nicOrder.activeNic) == ["vmnic1", "vmnic5"]
        assert list(pg_spec.policy.nicTeaming.nicOrder.standbyNic) == []

    def test_rollback_captures_portgroup_vlan_and_order(
        self, monkeypatch: Any, tmp_path: Any
    ) -> None:
        result = _run(
            _override_host(vlan=7),
            monkeypatch,
            reconcile_overrides=True,
            rollback_dir=str(tmp_path),
        )
        payload = json.loads(open(result.rollback_path, encoding="utf-8").read())
        pgs = payload["portgroup_overrides"]
        assert pgs[0]["name"] == "Management Network"
        assert pgs[0]["vlanId"] == 7
        assert pgs[0]["activeNic"] == ["vmnic1"]


# ---------------------------------------------------------------------------
# assign_uplink — SUBMIT
# ---------------------------------------------------------------------------


class TestSubmit:
    def test_submit_issues_update_vswitch(self, monkeypatch: Any, tmp_path: Any) -> None:
        host = _multi_nic_host()
        result = _run(host, monkeypatch, submit=True, force=True, rollback_dir=str(tmp_path))
        assert result.applied is True
        assert result.dry_run is False
        ns = host.configManager.networkSystem
        ns.UpdateVirtualSwitch.assert_called_once()
        _, kwargs = ns.UpdateVirtualSwitch.call_args
        assert kwargs["vswitchName"] == "vSwitch0"
        spec = kwargs["spec"]
        assert list(spec.bridge.nicDevice) == ["vmnic1", "vmnic5"]
        assert list(spec.policy.nicTeaming.nicOrder.activeNic) == ["vmnic1"]
        assert list(spec.policy.nicTeaming.nicOrder.standbyNic) == ["vmnic5"]

    def test_submit_refused_when_no_network_system(self, monkeypatch: Any, tmp_path: Any) -> None:
        host = _multi_nic_host(no_network_system=True)
        with pytest.raises(ValueError, match="no networkSystem"):
            _run(host, monkeypatch, submit=True, force=True, rollback_dir=str(tmp_path))

    def test_submit_without_force_refuses(self, monkeypatch: Any, tmp_path: Any) -> None:
        with pytest.raises(ValueError, match="without --force"):
            _run(
                _multi_nic_host(), monkeypatch, submit=True, force=False, rollback_dir=str(tmp_path)
            )

    def test_submit_preserves_mtu_and_numports(self, monkeypatch: Any, tmp_path: Any) -> None:
        host = _multi_nic_host()
        _run(host, monkeypatch, submit=True, force=True, rollback_dir=str(tmp_path))
        spec = host.configManager.networkSystem.UpdateVirtualSwitch.call_args.kwargs["spec"]
        # The read-modify-write reused the live spec object → numPorts/mtu intact.
        assert _switch_by_name(host, "vSwitch0").numPorts == 128
        assert spec.policy.nicTeaming.policy == "loadbalance_srcid"

    def test_submit_fault_wraps_rollback(self, monkeypatch: Any, tmp_path: Any) -> None:
        host = _multi_nic_host()
        host.configManager.networkSystem.UpdateVirtualSwitch.side_effect = RuntimeError("boom")
        with pytest.raises(ValueError, match="UpdateVirtualSwitch failed.*rollback"):
            _run(host, monkeypatch, submit=True, force=True, rollback_dir=str(tmp_path))

    def test_submit_timeout_says_outcome_unknown(self, monkeypatch: Any, tmp_path: Any) -> None:
        host = _multi_nic_host()
        host.configManager.networkSystem.UpdateVirtualSwitch.side_effect = TimeoutError("slow")
        with pytest.raises(ValueError, match="outcome is unknown.*re-read.*rollback") as err:
            _run(host, monkeypatch, submit=True, force=True, rollback_dir=str(tmp_path))
        assert "No partial state" not in str(err.value)


# ---------------------------------------------------------------------------
# Hard safety refusals (force-independent)
# ---------------------------------------------------------------------------


class TestHardRefusals:
    def test_switch_not_found(self, monkeypatch: Any, tmp_path: Any) -> None:
        with pytest.raises(ValueError, match="not found on host"):
            _run(_multi_nic_host(), monkeypatch, switch="vSwitchNope", rollback_dir=str(tmp_path))

    def test_pnic_not_on_host(self, monkeypatch: Any, tmp_path: Any) -> None:
        with pytest.raises(ValueError, match="not present on host"):
            _run(_multi_nic_host(), monkeypatch, pnic="vmnic9", rollback_dir=str(tmp_path))

    def test_pnic_bound_to_dvs_refused(self, monkeypatch: Any, tmp_path: Any) -> None:
        # vmnic2 is bound to DVS dvs-fabric; assigning to vSwitch0 would steal it.
        with pytest.raises(ValueError, match="already an uplink on dvs switch"):
            _run(_multi_nic_host(), monkeypatch, pnic="vmnic2", rollback_dir=str(tmp_path))

    def test_allow_move_permits_reassignment(self, monkeypatch: Any, tmp_path: Any) -> None:
        result = _run(
            _multi_nic_host(),
            monkeypatch,
            pnic="vmnic2",
            allow_move=True,
            rollback_dir=str(tmp_path),
        )
        assert result.dry_run is True
        assert result.after_uplinks == ("vmnic1", "vmnic2")

    def test_refusal_fires_even_with_force(self, monkeypatch: Any, tmp_path: Any) -> None:
        # --force never bypasses a hard refusal.
        with pytest.raises(ValueError, match="already an uplink on dvs switch"):
            _run(
                _multi_nic_host(),
                monkeypatch,
                pnic="vmnic2",
                submit=True,
                force=True,
                rollback_dir=str(tmp_path),
            )

    def test_disconnected_host_refused(self, monkeypatch: Any, tmp_path: Any) -> None:
        with pytest.raises(ValueError, match="not 'connected'"):
            _run(_multi_nic_host(connected=False), monkeypatch, rollback_dir=str(tmp_path))

    def test_host_not_found(self, monkeypatch: Any, tmp_path: Any) -> None:
        monkeypatch.setattr(mod, "find_by_name", lambda _c, _t, _n: None)
        with pytest.raises(ValueError, match="not found in inventory"):
            assign_uplink(_si(), "192.0.2.99", "vSwitch0", "vmnic5", rollback_dir=str(tmp_path))

    def test_invalid_mode(self, monkeypatch: Any, tmp_path: Any) -> None:
        with pytest.raises(ValueError, match="mode must be one of"):
            _run(_multi_nic_host(), monkeypatch, mode="bogus", rollback_dir=str(tmp_path))


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------


class TestIdempotent:
    def test_already_present_is_noop(self, monkeypatch: Any, tmp_path: Any) -> None:
        # vmnic1 is already an uplink on vSwitch0 → no mutation, no rollback file.
        host = _multi_nic_host()
        result = _run(host, monkeypatch, pnic="vmnic1", rollback_dir=str(tmp_path))
        assert result.already_present is True
        assert result.applied is False
        assert result.rollback_path is None
        host.configManager.networkSystem.UpdateVirtualSwitch.assert_not_called()

    def test_already_present_under_submit_still_noop(self, monkeypatch: Any, tmp_path: Any) -> None:
        host = _multi_nic_host()
        result = _run(
            host, monkeypatch, pnic="vmnic1", submit=True, force=True, rollback_dir=str(tmp_path)
        )
        assert result.already_present is True
        assert result.applied is False
        host.configManager.networkSystem.UpdateVirtualSwitch.assert_not_called()


# ---------------------------------------------------------------------------
# Zero-uplink switch path
# ---------------------------------------------------------------------------


class TestZeroUplinkSwitch:
    def test_assign_to_zero_uplink_switch(self, monkeypatch: Any, tmp_path: Any) -> None:
        result = _run(
            _multi_nic_host(),
            monkeypatch,
            switch="vSwitch-spare",
            pnic="vmnic5",
            mode="active",
            rollback_dir=str(tmp_path),
        )
        assert result.before_uplinks == ()
        assert result.after_uplinks == ("vmnic5",)
        assert result.after_active == ("vmnic5",)
        assert result.carries_mgmt_vmk is False


# ---------------------------------------------------------------------------
# CLI _main
# ---------------------------------------------------------------------------


def _patch_session(monkeypatch: Any, host: MagicMock | None) -> None:
    si = MagicMock()
    si.RetrieveContent.return_value = MagicMock()
    cm = MagicMock()
    cm.__enter__.return_value = si
    cm.__exit__.return_value = False
    monkeypatch.setattr(mod, "vcenter_session", lambda **_kw: cm)
    monkeypatch.setattr(mod, "find_by_name", lambda _c, _t, _n: host)


class TestMain:
    def test_dry_run_human(self, monkeypatch: Any, capsys: Any, tmp_path: Any) -> None:
        _patch_session(monkeypatch, _multi_nic_host())
        rc = _main(
            [
                "--host",
                "192.0.2.11",
                "--switch",
                "vSwitch0",
                "--pnic",
                "vmnic5",
                "--rollback-dir",
                str(tmp_path),
            ]
        )
        out = capsys.readouterr().out
        assert rc == 0
        assert "[DRY RUN]" in out
        assert "['vmnic1'] " in out and "['vmnic1', 'vmnic5']" in out

    def test_json_output(self, monkeypatch: Any, capsys: Any, tmp_path: Any) -> None:
        _patch_session(monkeypatch, _multi_nic_host())
        rc = _main(
            [
                "--host",
                "192.0.2.11",
                "--switch",
                "vSwitch0",
                "--pnic",
                "vmnic5",
                "--json",
                "--rollback-dir",
                str(tmp_path),
            ]
        )
        out = capsys.readouterr().out
        assert rc == 0
        payload = json.loads(out)
        assert payload["after_standby"] == ["vmnic5"]
        assert payload["carries_mgmt_vmk"] is True

    def test_ro_preflight_banner(self, monkeypatch: Any, capsys: Any, tmp_path: Any) -> None:
        _patch_session(monkeypatch, _multi_nic_host())
        rc = _main(
            [
                "--host",
                "192.0.2.11",
                "--switch",
                "vSwitch0",
                "--pnic",
                "vmnic5",
                "--ro",
                "--submit",
                "--rollback-dir",
                str(tmp_path),
            ]
        )
        out = capsys.readouterr().out
        assert rc == 0
        assert "[PREFLIGHT]" in out
        assert "[DRY RUN]" in out  # --ro forces no mutation even with --submit

    def test_refusal_exits_1_stderr(self, monkeypatch: Any, capsys: Any, tmp_path: Any) -> None:
        _patch_session(monkeypatch, _multi_nic_host())
        rc = _main(
            [
                "--host",
                "192.0.2.11",
                "--switch",
                "vSwitch0",
                "--pnic",
                "vmnic2",
                "--rollback-dir",
                str(tmp_path),
            ]
        )
        captured = capsys.readouterr()
        assert rc == 1
        assert "already an uplink" in captured.err
        assert captured.out == ""  # --json/text stdout stays clean on refusal

    def test_submit_path_human(self, monkeypatch: Any, capsys: Any, tmp_path: Any) -> None:
        _patch_session(monkeypatch, _multi_nic_host())
        rc = _main(
            [
                "--host",
                "192.0.2.11",
                "--switch",
                "vSwitch0",
                "--pnic",
                "vmnic5",
                "--submit",
                "--force",
                "--role",
                "rw",
                "--rollback-dir",
                str(tmp_path),
            ]
        )
        out = capsys.readouterr().out
        assert rc == 0
        assert "[SUBMITTED]" in out


class TestRoleDefault:
    """The write role is named by the caller; nothing defaults to rw."""

    _ARGV = ["--host", "192.0.2.11", "--switch", "vSwitch0", "--pnic", "vmnic5"]

    def test_preview_connects_read_only(self, monkeypatch: Any, tmp_path: Any) -> None:
        seen: list[str] = []

        def stop(**kwargs: Any) -> Any:
            seen.append(kwargs["role"])
            raise RuntimeError("stop before connecting")

        monkeypatch.setattr(mod, "vcenter_session", stop)
        with pytest.raises(RuntimeError, match="stop before connecting"):
            _main([*self._ARGV, "--rollback-dir", str(tmp_path)])
        assert seen == ["ro"]

    def test_submit_without_a_role_refuses_before_connecting(
        self, monkeypatch: Any, capsys: Any
    ) -> None:
        session = MagicMock()
        monkeypatch.setattr(mod, "vcenter_session", session)
        assert _main([*self._ARGV, "--submit", "--force"]) == 2
        session.assert_not_called()
        assert "--role rw" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# A pnic already on the switch still gets its portgroup overrides reconciled
# ---------------------------------------------------------------------------


def _half_reconciled_host() -> MagicMock:
    """vmnic5 is already a vSwitch0 standby; 'Management Network' still pins vmnic1."""
    host = _override_host()
    host.config.network.vswitch = [
        _vswitch("vSwitch0", uplinks=["vmnic1", "vmnic5"], active=["vmnic1"], standby=["vmnic5"])
    ]
    return host


def test_already_present_override_is_reconciled_on_submit(monkeypatch: Any, tmp_path: Any) -> None:
    host = _half_reconciled_host()
    result = _run(
        host,
        monkeypatch,
        submit=True,
        force=True,
        reconcile_overrides=True,
        rollback_dir=str(tmp_path),
    )
    ns = host.configManager.networkSystem
    ns.UpdateVirtualSwitch.assert_not_called()
    ns.UpdatePortGroup.assert_called_once()
    pg_spec = ns.UpdatePortGroup.call_args.kwargs["portgrp"]
    assert list(pg_spec.policy.nicTeaming.nicOrder.standbyNic) == ["vmnic5"]
    assert pg_spec.vlanId == 10
    assert result.already_present is True and result.applied is True
    assert result.reconciled_portgroups == ("Management Network",)
    payload = json.loads(open(result.rollback_path, encoding="utf-8").read())
    assert payload["portgroup_overrides"][0]["standbyNic"] == []
    assert mod._render_human(result).startswith("[SUBMITTED]")


def test_already_present_override_preview_changes_nothing(monkeypatch: Any, tmp_path: Any) -> None:
    host = _half_reconciled_host()
    result = _run(host, monkeypatch, reconcile_overrides=True, rollback_dir=str(tmp_path))
    host.configManager.networkSystem.UpdatePortGroup.assert_not_called()
    assert result.applied is False and result.dry_run is True
    assert result.reconciled_portgroups == ("Management Network",)
    assert result.same_card_as == ()  # a pnic is not its own card mate
    assert mod._render_human(result).startswith("[DRY RUN]")


def test_already_present_override_without_the_flag_is_reported_not_changed(
    monkeypatch: Any, tmp_path: Any
) -> None:
    host = _half_reconciled_host()
    result = _run(host, monkeypatch, submit=True, force=True, rollback_dir=str(tmp_path))
    host.configManager.networkSystem.UpdatePortGroup.assert_not_called()
    assert result.applied is False and result.rollback_path is None
    assert result.overriding_portgroups == ("Management Network",)
    assert any("--reconcile-overrides" in w for w in result.warnings)


def test_already_present_override_submit_needs_force(monkeypatch: Any, tmp_path: Any) -> None:
    host = _half_reconciled_host()
    with pytest.raises(ValueError, match="--force"):
        _run(host, monkeypatch, submit=True, reconcile_overrides=True, rollback_dir=str(tmp_path))
    host.configManager.networkSystem.UpdatePortGroup.assert_not_called()


def test_already_present_override_failure_does_not_claim_an_uplink_add(
    monkeypatch: Any, tmp_path: Any
) -> None:
    host = _half_reconciled_host()
    host.configManager.networkSystem.UpdatePortGroup.side_effect = RuntimeError("nope")
    with pytest.raises(ValueError, match="UpdatePortGroup failed") as caught:
        _run(
            host,
            monkeypatch,
            submit=True,
            force=True,
            reconcile_overrides=True,
            rollback_dir=str(tmp_path),
        )
    assert "SUCCEEDED" not in str(caught.value)


# ---------------------------------------------------------------------------
# The rollback file can be applied by a command
# ---------------------------------------------------------------------------


def _assigned(host: MagicMock, monkeypatch: Any, tmp_path: Any, **kwargs: Any) -> str:
    """Run a real submit against *host* (mutates its specs) and return the rollback path."""
    result = _run(host, monkeypatch, submit=True, force=True, rollback_dir=str(tmp_path), **kwargs)
    host.configManager.networkSystem.reset_mock()
    assert result.rollback_path is not None
    return result.rollback_path


def _roll(path: str, **kwargs: Any) -> Any:
    return mod.rollback_uplink(_si(), path, **kwargs)


def _switch(host: MagicMock, name: str = "vSwitch0") -> Any:
    return next(sw for sw in host.config.network.vswitch if sw.name == name)


def test_rollback_round_trip_restores_portgroup_then_switch(
    monkeypatch: Any, tmp_path: Any
) -> None:
    host = _override_host()
    path = _assigned(host, monkeypatch, tmp_path, reconcile_overrides=True)
    ns = host.configManager.networkSystem

    preview = _roll(path)
    assert ns.mock_calls == [] and preview.dry_run is True and preview.applied is False
    assert preview.before_uplinks == ("vmnic1", "vmnic5")
    assert preview.after_uplinks == ("vmnic1",)
    assert preview.restored_portgroups == ("Management Network",)

    result = _roll(path, submit=True, force=True)
    assert result.applied is True
    assert [c[0] for c in ns.mock_calls] == ["UpdatePortGroup", "UpdateVirtualSwitch"]
    pg_spec = ns.UpdatePortGroup.call_args.kwargs["portgrp"]
    assert list(pg_spec.policy.nicTeaming.nicOrder.standbyNic) == []
    assert pg_spec.vlanId == 10
    spec = ns.UpdateVirtualSwitch.call_args.kwargs["spec"]
    assert list(spec.bridge.nicDevice) == ["vmnic1"]
    assert list(spec.policy.nicTeaming.nicOrder.activeNic) == ["vmnic1"]
    assert list(spec.policy.nicTeaming.nicOrder.standbyNic) == []


def test_rollback_of_a_rolled_back_host_is_a_no_op(monkeypatch: Any, tmp_path: Any) -> None:
    host = _override_host()
    path = _assigned(host, monkeypatch, tmp_path, reconcile_overrides=True)
    _roll(path, submit=True, force=True)
    host.configManager.networkSystem.reset_mock()
    again = _roll(path, submit=True, force=True)
    assert again.applied is False
    assert host.configManager.networkSystem.mock_calls == []


def test_rollback_of_a_zero_uplink_switch_removes_the_bridge(
    monkeypatch: Any, tmp_path: Any
) -> None:
    host = _multi_nic_host()
    path = _assigned(host, monkeypatch, tmp_path, switch="vSwitch-spare", mode="active")
    _roll(path, submit=True, force=True)
    spec = host.configManager.networkSystem.UpdateVirtualSwitch.call_args.kwargs["spec"]
    assert spec.bridge is None


def test_rollback_of_a_reconcile_only_run_leaves_the_switch_alone(
    monkeypatch: Any, tmp_path: Any
) -> None:
    host = _half_reconciled_host()
    path = _assigned(host, monkeypatch, tmp_path, reconcile_overrides=True)
    _roll(path, submit=True, force=True)
    ns = host.configManager.networkSystem
    assert [c[0] for c in ns.mock_calls] == ["UpdatePortGroup"]


def test_rollback_submit_needs_force(monkeypatch: Any, tmp_path: Any) -> None:
    host = _override_host()
    path = _assigned(host, monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="--force"):
        _roll(path, submit=True)
    assert host.configManager.networkSystem.mock_calls == []


def _add_a_nic(host: MagicMock) -> None:
    _switch(host).spec.bridge.nicDevice = ["vmnic1", "vmnic5", "vmnic3"]


def _repin_the_portgroup(host: MagicMock) -> None:
    pg = host.config.network.portgroup[0]
    pg.spec.policy.nicTeaming.nicOrder.activeNic = ["vmnic3"]


def _unpin_the_portgroup(host: MagicMock) -> None:
    host.config.network.portgroup[0].spec.policy.nicTeaming.nicOrder = None


def _drop_the_portgroup(host: MagicMock) -> None:
    host.config.network.portgroup = list(host.config.network.portgroup)[1:]


def _pin_another_portgroup(host: MagicMock) -> None:
    host.config.network.portgroup[1].spec.policy = vim.host.NetworkPolicy(
        nicTeaming=vim.host.NetworkPolicy.NicTeamingPolicy(
            nicOrder=vim.host.NetworkPolicy.NicOrderPolicy(activeNic=["vmnic5"], standbyNic=[])
        )
    )


def _lose_the_old_link(host: MagicMock) -> None:
    next(p for p in host.config.network.pnic if p.device == "vmnic1").linkSpeed = None


@pytest.mark.parametrize(
    ("drift", "message"),
    [
        (_add_a_nic, "changed since"),
        (_repin_the_portgroup, "changed since"),
        (_unpin_the_portgroup, "changed since"),
        (_drop_the_portgroup, "not on switch"),
        (_pin_another_portgroup, "VM Network"),
        (_lose_the_old_link, "no link"),
    ],
)
def test_rollback_refuses_a_host_that_drifted(
    drift: Any, message: str, monkeypatch: Any, tmp_path: Any
) -> None:
    host = _override_host()
    path = _assigned(host, monkeypatch, tmp_path, reconcile_overrides=True)
    drift(host)
    with pytest.raises(ValueError, match=message):
        _roll(path, submit=True, force=True)
    assert host.configManager.networkSystem.mock_calls == []


@pytest.mark.parametrize(
    "damage",
    [
        lambda text: "{not json",
        lambda text: "[]",
        lambda text: json.dumps({k: v for k, v in json.loads(text).items() if k != "added_pnic"}),
        lambda text: json.dumps({**json.loads(text), "original": {"bridge_nicDevice": "vmnic1"}}),
        lambda text: json.dumps({**json.loads(text), "portgroup_overrides": [{"name": "x"}]}),
    ],
)
def test_rollback_refuses_an_unreadable_file(damage: Any, monkeypatch: Any, tmp_path: Any) -> None:
    host = _override_host()
    path = _assigned(host, monkeypatch, tmp_path)
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(damage(text))
    with pytest.raises(ValueError, match="rollback file"):
        _roll(path, submit=True, force=True)
    assert host.configManager.networkSystem.mock_calls == []


def test_rollback_cli_previews_from_the_file(monkeypatch: Any, tmp_path: Any, capsys: Any) -> None:
    host = _override_host()
    path = _assigned(host, monkeypatch, tmp_path, reconcile_overrides=True)
    capsys.readouterr()
    _patch_session(monkeypatch, host)
    assert _main(["--rollback", path]) == 0
    out = capsys.readouterr().out
    assert "[DRY RUN]" in out and "Management Network" in out
    assert host.configManager.networkSystem.mock_calls == []


def test_rollback_cli_submit_needs_a_role(monkeypatch: Any) -> None:
    session = MagicMock()
    monkeypatch.setattr(mod, "vcenter_session", session)
    assert _main(["--rollback", "x.json", "--submit", "--force"]) == 2
    session.assert_not_called()


@pytest.mark.parametrize(
    "argv",
    [
        ["--rollback", "x.json", "--host", "192.0.2.11"],
        ["--rollback", "x.json", "--reconcile-overrides"],
        ["--switch", "vSwitch0", "--pnic", "vmnic5"],
    ],
)
def test_rollback_cli_rejects_mixed_or_missing_targets(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        _main(argv)
    assert caught.value.code == 2


# ---------------------------------------------------------------------------
# Rollback after --allow-move puts the NIC back on the switch it came from
# ---------------------------------------------------------------------------


def _two_switch_host() -> MagicMock:
    """vmnic5 is the standby of vSwitch1, whose 'Storage' portgroup pins it."""
    storage = _portgroup("Storage", "vSwitch1", vlan=20)
    storage.spec.policy = vim.host.NetworkPolicy(
        nicTeaming=vim.host.NetworkPolicy.NicTeamingPolicy(
            nicOrder=vim.host.NetworkPolicy.NicOrderPolicy(
                activeNic=["vmnic3"], standbyNic=["vmnic5"]
            )
        )
    )
    return _make_host(
        pnics=_multi_nic_host().config.network.pnic,
        vswitches=[
            _vswitch("vSwitch0", uplinks=["vmnic1"], active=["vmnic1"]),
            _vswitch(
                "vSwitch1", uplinks=["vmnic3", "vmnic5"], active=["vmnic3"], standby=["vmnic5"]
            ),
        ],
        portgroups=[_portgroup("Management Network", "vSwitch0"), storage],
        vnics=[_vmk("vmk0", "Management Network")],
        netconfig=[_netconfig("management", ["key-vim.host.VirtualNic-vmk0"])],
    )


def _moved(host: MagicMock, monkeypatch: Any, tmp_path: Any) -> str:
    """Submit an --allow-move, then drop vmnic5 from vSwitch1 as the host does."""
    path = _assigned(host, monkeypatch, tmp_path, allow_move=True)
    source = _switch(host, "vSwitch1").spec
    source.bridge.nicDevice = ["vmnic3"]
    source.policy.nicTeaming.nicOrder.standbyNic = []
    host.config.network.portgroup[1].spec.policy.nicTeaming.nicOrder.standbyNic = []
    return path


def test_rollback_puts_a_moved_nic_back_on_its_source_switch(
    monkeypatch: Any, tmp_path: Any
) -> None:
    host = _two_switch_host()
    path = _moved(host, monkeypatch, tmp_path)
    ns = host.configManager.networkSystem

    preview = _roll(path)
    assert ns.mock_calls == [] and preview.restored_source == "vSwitch1"
    assert preview.restored_portgroups == ("Storage",)

    assert _roll(path, submit=True, force=True).applied is True
    # Off the target before back on the source; a portgroup only names a NIC already there.
    assert [(c[0], c.kwargs.get("vswitchName", c.kwargs.get("pgName"))) for c in ns.mock_calls] == [
        ("UpdateVirtualSwitch", "vSwitch0"),
        ("UpdateVirtualSwitch", "vSwitch1"),
        ("UpdatePortGroup", "Storage"),
    ]
    target, source = (c.kwargs["spec"] for c in ns.UpdateVirtualSwitch.call_args_list)
    assert list(target.bridge.nicDevice) == ["vmnic1"]
    assert list(source.bridge.nicDevice) == ["vmnic3", "vmnic5"]
    assert list(source.policy.nicTeaming.nicOrder.standbyNic) == ["vmnic5"]
    pg_spec = ns.UpdatePortGroup.call_args.kwargs["portgrp"]
    assert list(pg_spec.policy.nicTeaming.nicOrder.standbyNic) == ["vmnic5"]
    assert pg_spec.vlanId == 20

    ns.reset_mock()
    assert _roll(path, submit=True, force=True).applied is False
    assert ns.mock_calls == []


def test_rollback_resumes_when_the_source_switch_write_failed(
    monkeypatch: Any, tmp_path: Any
) -> None:
    host = _two_switch_host()
    path = _moved(host, monkeypatch, tmp_path)
    ns = host.configManager.networkSystem
    ns.UpdateVirtualSwitch.side_effect = [None, RuntimeError("busy")]
    with pytest.raises(ValueError, match="vSwitch1.*busy.*re-run"):
        _roll(path, submit=True, force=True)

    # The failed write never reached the host.
    source = _switch(host, "vSwitch1").spec
    source.bridge.nicDevice = ["vmnic3"]
    source.policy.nicTeaming.nicOrder.standbyNic = []
    ns.reset_mock(side_effect=True)
    assert _roll(path, submit=True, force=True).applied is True
    assert [c[0] for c in ns.mock_calls] == ["UpdateVirtualSwitch", "UpdatePortGroup"]


def _grow_the_source(host: MagicMock) -> None:
    _switch(host, "vSwitch1").spec.bridge.nicDevice = ["vmnic3", "vmnic2"]


def _repin_the_source_portgroup(host: MagicMock) -> None:
    host.config.network.portgroup[1].spec.policy.nicTeaming.nicOrder.activeNic = ["vmnic2"]


def _take_the_nic_elsewhere(host: MagicMock) -> None:
    _switch(host).spec.bridge.nicDevice = ["vmnic1"]
    _switch(host).spec.policy.nicTeaming.nicOrder.standbyNic = []
    host.config.network.vswitch = [
        *host.config.network.vswitch,
        _vswitch("vSwitch2", uplinks=["vmnic5"], active=["vmnic5"]),
    ]


@pytest.mark.parametrize(
    ("drift", "message"),
    [
        (_grow_the_source, "vSwitch1.*changed since"),
        (_repin_the_source_portgroup, "Storage.*changed since"),
        (_take_the_nic_elsewhere, "vSwitch2"),
    ],
)
def test_rollback_of_a_move_refuses_a_drifted_source(
    drift: Any, message: str, monkeypatch: Any, tmp_path: Any
) -> None:
    host = _two_switch_host()
    path = _moved(host, monkeypatch, tmp_path)
    drift(host)
    with pytest.raises(ValueError, match=message):
        _roll(path, submit=True, force=True)
    assert host.configManager.networkSystem.mock_calls == []


def test_rollback_of_a_move_off_a_dvs_refuses_and_says_so(monkeypatch: Any, tmp_path: Any) -> None:
    host = _multi_nic_host()
    path = _assigned(host, monkeypatch, tmp_path, pnic="vmnic2", allow_move=True)
    host.config.network.proxySwitch[0].pnic = ["key-vim.host.PhysicalNic-vmnic3"]
    with pytest.raises(ValueError, match="dvs-fabric.*cannot restore"):
        _roll(path, submit=True, force=True)
    assert host.configManager.networkSystem.mock_calls == []


def test_move_preview_names_the_source_switch(monkeypatch: Any, tmp_path: Any) -> None:
    result = _run(_two_switch_host(), monkeypatch, allow_move=True, rollback_dir=str(tmp_path))
    assert any("moves off 'vSwitch1'" in w for w in result.warnings)
