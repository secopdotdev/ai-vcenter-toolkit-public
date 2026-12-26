# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
"""Hermetic tests for vcenter.cluster — no live vCenter required.

Patch targets (module-level): vcenter.cluster.find_host / find_cluster / all_of /
run_task / vcenter_session. Real vim.* DataObjects are used where pyVmomi type-checks
field assignment (ConfigSpecEx.vsanConfig); only ManagedObject method calls are mocked.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

from vcenter.cluster import (
    DisableVsanResult,
    EvictHostResult,
    _main,
    disable_vsan,
    evict_host,
)

# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def _si():
    si = MagicMock()
    content = MagicMock()
    si.RetrieveContent.return_value = content
    return si, content


def _guest_vm(name="prod-app", conn="connected"):
    vm = MagicMock()
    vm.name = name
    vm.runtime.connectionState = conn
    return vm


def _vcls_vm(name="vCLS-abc", conn="disconnected"):
    return _guest_vm(name=name, conn=conn)


def _host(name="192.0.2.14", moid="host-42", conn="notResponding", vms=0, vm_objs=None):
    h = MagicMock()
    h.name = name
    h._moId = moid
    h.runtime.connectionState = conn
    # vm_objs (explicit) wins; else `vms` bare guest mocks (connected, non-vCLS).
    h.vm = vm_objs if vm_objs is not None else [_guest_vm() for _ in range(vms)]
    h.Destroy_Task = MagicMock(return_value=MagicMock())
    return h


def _cluster(name="lab-cluster", vsan_enabled=True, datastores=None, hosts=None):
    cl = MagicMock()
    cl.name = name
    vsan = vim.vsan.cluster.ConfigInfo()  # real object (RMW + field-assign target)
    vsan.enabled = vsan_enabled
    cl.configurationEx.vsanConfigInfo = vsan
    cl.datastore = datastores or []
    cl.host = hosts or []
    cl.ReconfigureComputeResource_Task = MagicMock(return_value=MagicMock())
    return cl, vsan


def _ds(name, dstype, vms=None):
    ds = MagicMock()
    ds.summary.name = name
    ds.summary.type = dstype
    ds.vm = vms or []
    return ds


def _vcsa_vm(moid="host-7"):
    vm = MagicMock()
    vm.name = "vcenter-appliance"
    vm.runtime.host._moId = moid
    return vm


# ---------------------------------------------------------------------------
# evict_host
# ---------------------------------------------------------------------------


class TestEvictHost:
    def _patch(self, monkeypatch, host, vcsa_moid="host-7"):
        monkeypatch.setattr("vcenter.cluster.find_host", lambda c, n: host)
        # _vcsa_host_moid walks all_of(VMs); return a VM on vcsa_moid host if set
        vms = [_vcsa_vm(vcsa_moid)]
        monkeypatch.setattr("vcenter.cluster.all_of", lambda c, t: vms)
        monkeypatch.setattr("vcenter.cluster.run_task", MagicMock())

    def test_dryrun_dead_host_passes_guards(self, monkeypatch: Any) -> None:
        self._patch(monkeypatch, _host())
        si, _ = _si()
        r = evict_host(si, "192.0.2.14", expect_moref="host-42", submit=False)
        assert r.dry_run and not r.refused and not r.applied

    def test_refuse_connected_host(self, monkeypatch: Any) -> None:
        self._patch(monkeypatch, _host(conn="connected"))
        si, _ = _si()
        r = evict_host(si, "192.0.2.14", submit=False)
        assert r.refused and any("connectionState" in x for x in r.refusals)

    def test_refuse_host_with_vms(self, monkeypatch: Any) -> None:
        self._patch(monkeypatch, _host(vms=3))
        si, _ = _si()
        r = evict_host(si, "192.0.2.14", submit=False)
        assert r.refused and any("VM(s)" in x for x in r.refusals)

    def test_refuse_stuck_vcls_without_flag(self, monkeypatch: Any) -> None:
        host = _host(vm_objs=[_vcls_vm()])
        self._patch(monkeypatch, host)
        si, _ = _si()
        r = evict_host(si, "192.0.2.14", submit=False)
        assert r.refused and any("stuck vCLS" in x for x in r.refusals)
        assert r.stuck_vcls == ("vCLS-abc",) and r.blocking_vms == ()

    def test_allow_stuck_vcls_passes_guards(self, monkeypatch: Any) -> None:
        host = _host(vm_objs=[_vcls_vm()])
        self._patch(monkeypatch, host)
        si, _ = _si()
        r = evict_host(si, "192.0.2.14", allow_stuck_vcls=True, submit=False)
        assert not r.refused and not r.applied and r.stuck_vcls == ("vCLS-abc",)

    def test_allow_stuck_vcls_submit_destroys(self, monkeypatch: Any) -> None:
        host = _host(vm_objs=[_vcls_vm()])
        self._patch(monkeypatch, host)
        si, _ = _si()
        r = evict_host(si, "192.0.2.14", allow_stuck_vcls=True, submit=True)
        assert r.applied is True
        host.Destroy_Task.assert_called_once()

    def test_connected_vcls_is_blocking_even_with_flag(self, monkeypatch: Any) -> None:
        # a still-connected vCLS is NOT debris -> blocking, refused even with the flag
        host = _host(vm_objs=[_vcls_vm(conn="connected")])
        self._patch(monkeypatch, host)
        si, _ = _si()
        r = evict_host(si, "192.0.2.14", allow_stuck_vcls=True, submit=False)
        assert r.refused and any("blocking" in x for x in r.refusals)

    def test_nonvcls_vm_blocks_even_with_flag(self, monkeypatch: Any) -> None:
        host = _host(vm_objs=[_vcls_vm(), _guest_vm("real-vm", conn="disconnected")])
        self._patch(monkeypatch, host)
        si, _ = _si()
        r = evict_host(si, "192.0.2.14", allow_stuck_vcls=True, submit=False)
        assert r.refused and any("blocking" in x for x in r.refusals)
        assert "real-vm" in r.blocking_vms

    def test_refuse_vcsa_host(self, monkeypatch: Any) -> None:
        self._patch(monkeypatch, _host(moid="host-1003"), vcsa_moid="host-1003")
        si, _ = _si()
        r = evict_host(si, "192.0.2.11", submit=False)
        assert r.refused and any("VCSA" in x for x in r.refusals)

    @pytest.mark.parametrize("target", ["host-7", "host-1003"])
    def test_refuse_every_host_of_a_vcenter_named_vm(self, monkeypatch: Any, target: str) -> None:
        self._patch(monkeypatch, _host(moid=target))
        vms = [_vcsa_vm("host-7"), _vcsa_vm("host-1003")]
        monkeypatch.setattr("vcenter.cluster.all_of", lambda c, t: vms)
        si, _ = _si()
        r = evict_host(si, "192.0.2.14", submit=False)
        assert r.is_vcsa_host and r.refusals == ("host runs the VCSA",)

    def test_refusal_without_a_vcenter_vm_says_how_to_name_it(self, monkeypatch: Any) -> None:
        self._patch(monkeypatch, _host())
        monkeypatch.setattr("vcenter.cluster.all_of", lambda c, t: [_guest_vm("vc01")])
        si, _ = _si()
        r = evict_host(si, "192.0.2.14", submit=False)
        assert r.refused and "name the vCenter Server VM" in r.refusals[0]

    def test_refuse_moref_mismatch(self, monkeypatch: Any) -> None:
        self._patch(monkeypatch, _host(moid="host-42"))
        si, _ = _si()
        r = evict_host(si, "192.0.2.14", expect_moref="host-DIFFERENT", submit=False)
        assert r.refused and any("MoRef" in x for x in r.refusals)

    def test_submit_refused_raises(self, monkeypatch: Any) -> None:
        self._patch(monkeypatch, _host(conn="connected"))
        si, _ = _si()
        with pytest.raises(ValueError, match="REFUSED"):
            evict_host(si, "192.0.2.14", submit=True)

    def test_submit_destroys_clean_host(self, monkeypatch: Any) -> None:
        host = _host()
        self._patch(monkeypatch, host)
        si, _ = _si()
        r = evict_host(si, "192.0.2.14", submit=True)
        assert r.applied is True
        host.Destroy_Task.assert_called_once()

    def test_host_not_found_raises(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.cluster.find_host", lambda c, n: None)
        monkeypatch.setattr("vcenter.cluster.all_of", lambda c, t: [_vcsa_vm()])
        si, _ = _si()
        with pytest.raises(ValueError, match="not found"):
            evict_host(si, "ghost", submit=False)


# ---------------------------------------------------------------------------
# disable_vsan
# ---------------------------------------------------------------------------


class TestDisableVsan:
    def test_dryrun_enabled_no_vsan_vms(self, monkeypatch: Any) -> None:
        cl, _ = _cluster(datastores=[_ds("vsanDatastore", "vsan", vms=[])])
        monkeypatch.setattr("vcenter.cluster.find_cluster", lambda c, n: cl)
        si, _ = _si()
        r = disable_vsan(si, "lab-cluster", submit=False)
        assert r.dry_run and r.currently_enabled and not r.applied and not r.refused

    def test_already_disabled_is_noop(self, monkeypatch: Any) -> None:
        cl, _ = _cluster(vsan_enabled=False)
        monkeypatch.setattr("vcenter.cluster.find_cluster", lambda c, n: cl)
        si, _ = _si()
        r = disable_vsan(si, "lab-cluster", submit=True)
        assert r.already_disabled and not r.applied
        cl.ReconfigureComputeResource_Task.assert_not_called()

    def test_refuse_when_vm_on_vsan_datastore(self, monkeypatch: Any) -> None:
        vm = MagicMock()
        vm.name = "onvsan"
        cl, _ = _cluster(datastores=[_ds("vsanDatastore", "vsan", vms=[vm])])
        monkeypatch.setattr("vcenter.cluster.find_cluster", lambda c, n: cl)
        si, _ = _si()
        r = disable_vsan(si, "lab-cluster", submit=False)
        assert r.refused and "onvsan" in r.refusals[0]

    def test_submit_refused_raises(self, monkeypatch: Any) -> None:
        vm = MagicMock()
        vm.name = "onvsan"
        cl, _ = _cluster(datastores=[_ds("vsanDatastore", "vsan", vms=[vm])])
        monkeypatch.setattr("vcenter.cluster.find_cluster", lambda c, n: cl)
        si, _ = _si()
        with pytest.raises(ValueError, match="REFUSED"):
            disable_vsan(si, "lab-cluster", submit=True)

    def test_submit_rmw_disables_and_preserves(self, monkeypatch: Any) -> None:
        cl, vsan = _cluster(datastores=[_ds("vsanDatastore", "vsan", vms=[])])
        vsan.vsanEsaEnabled = False  # a sibling field that must survive the RMW
        monkeypatch.setattr("vcenter.cluster.find_cluster", lambda c, n: cl)
        monkeypatch.setattr("vcenter.cluster.run_task", MagicMock())
        si, _ = _si()

        r = disable_vsan(si, "lab-cluster", submit=True)

        assert r.applied is True
        cl.ReconfigureComputeResource_Task.assert_called_once()
        spec = cl.ReconfigureComputeResource_Task.call_args.args[0]
        assert isinstance(spec, vim.cluster.ConfigSpecEx)
        assert spec.vsanConfig.enabled is False  # RMW flipped enabled
        assert hasattr(spec.vsanConfig, "vsanEsaEnabled")  # sibling field preserved
        assert spec.dasConfig is None and spec.drsConfig is None  # HA/DRS untouched
        assert cl.ReconfigureComputeResource_Task.call_args.kwargs["modify"] is True

    def test_cluster_not_found_raises(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.cluster.find_cluster", lambda c, n: None)
        si, _ = _si()
        with pytest.raises(ValueError, match="not found"):
            disable_vsan(si, "ghost", submit=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class TestClusterCLI:
    def _session(self, monkeypatch, si):
        from contextlib import contextmanager

        @contextmanager
        def fake(**kw: Any):
            yield si

        monkeypatch.setattr("vcenter.cluster.vcenter_session", fake)

    def test_cli_evict_dryrun(self, monkeypatch: Any, capsys: Any) -> None:
        si, _ = _si()
        self._session(monkeypatch, si)
        monkeypatch.setattr("vcenter.cluster.find_host", lambda c, n: _host())
        monkeypatch.setattr("vcenter.cluster.all_of", lambda c, t: [_vcsa_vm()])
        rc = _main(["evict-host", "--host", "192.0.2.14", "--expect-moref", "host-42"])
        assert rc == 0
        assert "DRY RUN" in capsys.readouterr().out

    def test_cli_ro_json_stdout_is_json_only(self, monkeypatch: Any, capsys: Any) -> None:
        import json

        si, _ = _si()
        self._session(monkeypatch, si)
        monkeypatch.setattr("vcenter.cluster.find_host", lambda c, n: _host())
        monkeypatch.setattr("vcenter.cluster.all_of", lambda c, t: [_vcsa_vm()])
        assert _main(["evict-host", "--host", "192.0.2.14", "--ro", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["applied"] is False

    def test_cli_evict_allow_stuck_vcls(self, monkeypatch: Any, capsys: Any) -> None:
        si, _ = _si()
        self._session(monkeypatch, si)
        monkeypatch.setattr("vcenter.cluster.find_host", lambda c, n: _host(vm_objs=[_vcls_vm()]))
        monkeypatch.setattr("vcenter.cluster.all_of", lambda c, t: [_vcsa_vm()])
        rc = _main(["evict-host", "--host", "192.0.2.14", "--allow-stuck-vcls"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "DRY RUN" in out and "stuck vCLS" in out

    def test_cli_evict_refused_shows_reason(self, monkeypatch: Any, capsys: Any) -> None:
        si, _ = _si()
        self._session(monkeypatch, si)
        monkeypatch.setattr("vcenter.cluster.find_host", lambda c, n: _host(conn="connected"))
        monkeypatch.setattr("vcenter.cluster.all_of", lambda c, t: [_vcsa_vm()])
        rc = _main(["evict-host", "--host", "192.0.2.14"])
        assert rc == 0
        assert "REFUSED" in capsys.readouterr().out

    @pytest.mark.parametrize("as_json", [False, True])
    def test_cli_evict_submit_refused_is_an_error_not_a_traceback(
        self, monkeypatch: Any, capsys: Any, as_json: bool
    ) -> None:
        import json

        si, _ = _si()
        self._session(monkeypatch, si)
        monkeypatch.setattr("vcenter.cluster.find_host", lambda c, n: _host(conn="connected"))
        monkeypatch.setattr("vcenter.cluster.all_of", lambda c, t: [_vcsa_vm()])
        argv = ["evict-host", "--host", "192.0.2.14", "--submit"]
        assert _main(argv + (["--json"] if as_json else [])) == 1
        out = capsys.readouterr().out
        message = json.loads(out)["error"] if as_json else out
        assert "REFUSED" in message and "connectionState" in message

    def test_cli_disable_vsan_dryrun(self, monkeypatch: Any, capsys: Any) -> None:
        si, _ = _si()
        self._session(monkeypatch, si)
        cl, _ = _cluster(datastores=[_ds("vsanDatastore", "vsan", vms=[])])
        monkeypatch.setattr("vcenter.cluster.find_cluster", lambda c, n: cl)
        rc = _main(["disable-vsan", "--cluster", "lab-cluster"])
        assert rc == 0
        assert "DRY RUN" in capsys.readouterr().out

    def test_cli_disable_vsan_json(self, monkeypatch: Any, capsys: Any) -> None:
        import json

        si, _ = _si()
        self._session(monkeypatch, si)
        cl, _ = _cluster(vsan_enabled=False)
        monkeypatch.setattr("vcenter.cluster.find_cluster", lambda c, n: cl)
        rc = _main(["disable-vsan", "--cluster", "lab-cluster", "--json"])
        assert rc == 0
        data = json.loads(capsys.readouterr().out)
        assert data["already_disabled"] is True

    def test_isinstance_results(self) -> None:
        assert issubclass(EvictHostResult, object) and issubclass(DisableVsanResult, object)


_CLUSTER_WRITES: tuple[list[str], ...] = (
    ["evict-host", "--host", "192.0.2.14"],
    ["disable-vsan", "--cluster", "lab-cluster"],
)


@pytest.mark.parametrize("argv", _CLUSTER_WRITES, ids=lambda argv: argv[0])
def test_cluster_write_defaults_to_admin(argv: list[str], monkeypatch: Any) -> None:
    seen: list[str] = []

    def stop(**kwargs: Any) -> Any:
        seen.append(kwargs["role"])
        raise RuntimeError("stop before connecting")

    monkeypatch.setattr("vcenter.cluster.vcenter_session", stop)
    with pytest.raises(RuntimeError, match="stop before connecting"):
        _main(argv)
    assert seen == ["admin"]


@pytest.mark.parametrize("argv", _CLUSTER_WRITES, ids=lambda argv: argv[0])
def test_cluster_submit_refuses_rw_before_connecting(
    argv: list[str], monkeypatch: Any, capsys: Any
) -> None:
    def fail(**_kwargs: Any) -> Any:
        raise AssertionError("connected")

    monkeypatch.setattr("vcenter.cluster.vcenter_session", fail)
    assert _main([*argv, "--role", "rw", "--submit"]) == 2
    assert "ROLE DENIED" in capsys.readouterr().err


class _UnreadableVm:
    """A VM MoRef whose property reads fail, as one deleted since the listing does."""

    @property
    def name(self) -> str:
        raise vim.fault.NotFound()


def test_evict_refuses_a_host_with_an_unreadable_vm(monkeypatch: Any) -> None:
    host = _host(vm_objs=[_UnreadableVm()])
    monkeypatch.setattr("vcenter.cluster.find_host", lambda c, n: host)
    monkeypatch.setattr("vcenter.cluster.all_of", lambda c, t: [_vcsa_vm()])
    si, _ = _si()

    r = evict_host(si, "192.0.2.14", allow_stuck_vcls=True, submit=False)

    assert r.refused is True
    assert r.blocking_vms == ("<unreadable VM>",)
    with pytest.raises(ValueError, match="REFUSED"):
        evict_host(si, "192.0.2.14", allow_stuck_vcls=True, submit=True)
    host.Destroy_Task.assert_not_called()


def test_disable_vsan_reports_each_hosts_vsan_state(monkeypatch: Any) -> None:
    on, off, unreadable = MagicMock(), MagicMock(), MagicMock()
    on.name, off.name, unreadable.name = "on", "off", "unreadable"
    config = vim.vsan.host.ConfigInfo()
    config.enabled = True
    on.configManager.vsanSystem.config = config
    off.configManager.vsanSystem = None
    type(unreadable).configManager = property(lambda _: (_ for _ in ()).throw(vim.fault.NotFound()))
    cl, _ = _cluster(hosts=[on, off, unreadable])
    monkeypatch.setattr("vcenter.cluster.find_cluster", lambda c, n: cl)
    si, _ = _si()

    r = disable_vsan(si, "lab-cluster", submit=False)

    assert r.host_vsan == {"on": True, "off": False, "unreadable": False}


@pytest.mark.parametrize(
    ("op", "target", "task", "message"),
    [
        (evict_host, "192.0.2.14", "Destroy_Task", "Destroy_Task for host"),
        (
            disable_vsan,
            "lab-cluster",
            "ReconfigureComputeResource_Task",
            "ReconfigureComputeResource",
        ),
    ],
    ids=["evict-host", "disable-vsan"],
)
def test_a_failed_task_raises_and_names_the_target(
    op: Any, target: str, task: str, message: str, monkeypatch: Any
) -> None:
    cl, _ = _cluster()
    monkeypatch.setattr("vcenter.cluster.find_host", lambda c, n: _host())
    monkeypatch.setattr("vcenter.cluster.find_cluster", lambda c, n: cl)
    monkeypatch.setattr("vcenter.cluster.all_of", lambda c, t: [_vcsa_vm()])
    monkeypatch.setattr(
        "vcenter.cluster.run_task", MagicMock(side_effect=RuntimeError("host is busy"))
    )
    si, _ = _si()

    with pytest.raises(ValueError, match=f"{message}.*'{target}' failed: host is busy") as err:
        op(si, target, submit=True)
    assert isinstance(err.value.__cause__, RuntimeError)
    assert task in str(err.value)


@pytest.mark.parametrize(
    ("argv", "vsan_enabled", "vsan_vms", "expected"),
    [
        (["evict-host", "--host", "192.0.2.14", "--submit"], True, [], "[DONE] evict-host"),
        (["disable-vsan", "--cluster", "lab-cluster", "--submit"], True, [], "[DONE] disable-vsan"),
        (["disable-vsan", "--cluster", "lab-cluster"], False, [], "[NO-OP] disable-vsan"),
        (
            ["disable-vsan", "--cluster", "lab-cluster"],
            True,
            ["prod-app"],
            "[REFUSED] disable-vsan",
        ),
        (["disable-vsan", "--cluster", "lab-cluster", "--ro"], True, [], "[PREFLIGHT]"),
    ],
    ids=["evicted", "disabled", "already-off", "vm-on-vsan", "read-only-preflight"],
)
def test_cluster_cli_reports_what_happened(
    argv: list[str],
    vsan_enabled: bool,
    vsan_vms: list[str],
    expected: str,
    monkeypatch: Any,
    capsys: Any,
) -> None:
    from contextlib import nullcontext

    vms = [_guest_vm(name) for name in vsan_vms]
    cl, _ = _cluster(vsan_enabled=vsan_enabled, datastores=[_ds("vsanDatastore", "vsan", vms)])
    si, _ = _si()
    monkeypatch.setattr("vcenter.cluster.vcenter_session", lambda **_: nullcontext(si))
    monkeypatch.setattr("vcenter.cluster.find_host", lambda c, n: _host())
    monkeypatch.setattr("vcenter.cluster.find_cluster", lambda c, n: cl)
    monkeypatch.setattr("vcenter.cluster.all_of", lambda c, t: [_vcsa_vm()])
    monkeypatch.setattr("vcenter.cluster.run_task", MagicMock())

    assert _main(argv) == 0
    out = capsys.readouterr().out
    assert expected in out
    if "[REFUSED]" in expected:
        assert "REFUSALS: VM(s) have storage on a vSAN datastore: ['prod-app']" in out


@pytest.mark.parametrize(
    "others",
    [
        pytest.param([], id="no-vms"),
        pytest.param([("mgmt01", "host-7")], id="no-recognisable-name"),
        pytest.param([("vcsa-unplaced", None)], id="named-vm-on-no-host"),
    ],
)
def test_evict_refused_when_no_vcsa_vm_is_found(
    monkeypatch: Any, others: list[tuple[str, str | None]]
) -> None:
    host = _host()
    vms = []
    for name, moid in others:
        vm = MagicMock()
        vm.name = name
        if moid is None:
            vm.runtime.host = None
        else:
            vm.runtime.host._moId = moid
        vms.append(vm)
    monkeypatch.setattr("vcenter.cluster.find_host", lambda c, n: host)
    monkeypatch.setattr("vcenter.cluster.all_of", lambda c, t: vms)
    monkeypatch.setattr("vcenter.cluster.run_task", MagicMock())
    si, _ = _si()

    r = evict_host(si, "192.0.2.14", submit=False)
    assert r.refused and not r.is_vcsa_host
    assert any("no vCenter VM found" in x for x in r.refusals)
    with pytest.raises(ValueError, match="no vCenter VM found"):
        evict_host(si, "192.0.2.14", submit=True)
    host.Destroy_Task.assert_not_called()
