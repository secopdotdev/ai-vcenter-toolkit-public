# pyright: reportCallIssue=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
"""``disk_gb``: grow Hard disk 1 after the clone, before first power-on, in the one reconfigure.

Real vim device objects; only ManagedObject calls are mocked.
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest
from pydantic import ValidationError
from pyVmomi import vim

from tests.test_multinic_onboard import _MAC_A, _MAC_B, _PROD_NICS, _MultiWorld
from tests.test_provision_clone import _clone_spec, _std_net, _template_card
from vcenter import deploy as deploy_module
from vcenter import reconfigure as reconfigure_module
from vcenter.deploy import DeploymentSpec, deploy
from vcenter.guest.cloudinit import build_guest_userdata
from vcenter.provision import clone
from vcenter.reconfigure import build_disk_grow_change

_KB_PER_GB = 1024 * 1024
Op = vim.vm.device.VirtualDeviceSpec.Operation


def _disk(size_gb: int, label: str = "Hard disk 1") -> Any:
    disk = vim.vm.device.VirtualDisk()
    disk.key = 2000
    disk.capacityInKB = size_gb * _KB_PER_GB
    disk.deviceInfo = vim.Description(label=label)
    return disk


def _world(monkeypatch: Any, template_gb: int = 20, **kw: Any) -> _MultiWorld:
    return _MultiWorld(
        monkeypatch,
        [_std_net("pg-web"), _std_net("VM Network")],
        macs=[_MAC_A, _MAC_B],
        template_devices=[_disk(template_gb), _template_card()],
        **kw,
    )


# ---- the reused disk-grow code (reconfigure.py) ---------------------------------------


class _Vm:
    def __init__(self, *disks: Any) -> None:
        self.config = type("C", (), {})()
        self.config.hardware = type("H", (), {})()
        self.config.hardware.device = list(disks)


class TestBuildDiskGrowChange:
    def test_grow_returns_an_edit_with_the_new_capacity(self):
        change = build_disk_grow_change(_Vm(_disk(20)), "v", "Hard disk 1", 240)
        assert change.operation == Op.edit
        assert change.device.capacityInKB == 240 * _KB_PER_GB

    def test_both_capacity_fields_are_written_and_agree(self):
        disk = _disk(20)
        disk.capacityInBytes = 20 * _KB_PER_GB * 1024  # the server-filled value
        change = build_disk_grow_change(_Vm(disk), "v", "Hard disk 1", 240, mutate=False)
        assert change.device.capacityInKB == 240 * _KB_PER_GB
        assert change.device.capacityInBytes == 240 * _KB_PER_GB * 1024

    def test_the_source_device_is_not_mutated_when_asked(self):
        vm = _Vm(_disk(20))
        build_disk_grow_change(vm, "v", "Hard disk 1", 240, mutate=False)
        assert vm.config.hardware.device[0].capacityInKB == 20 * _KB_PER_GB

    def test_equal_size_is_a_noop_when_allowed(self):
        assert (
            build_disk_grow_change(_Vm(_disk(20)), "v", "Hard disk 1", 20, allow_noop=True) is None
        )

    def test_equal_size_is_refused_by_default(self):
        with pytest.raises(ValueError, match="shrink"):
            build_disk_grow_change(_Vm(_disk(20)), "v", "Hard disk 1", 20)

    def test_smaller_is_refused_even_when_noop_allowed(self):
        with pytest.raises(ValueError, match="shrink"):
            build_disk_grow_change(_Vm(_disk(20)), "v", "Hard disk 1", 10, allow_noop=True)

    def test_missing_disk_is_refused(self):
        with pytest.raises(ValueError, match="Hard disk 1"):
            build_disk_grow_change(_Vm(), "v", "Hard disk 1", 30)

    def test_reconfigure_module_and_deploy_share_the_one_implementation(self):
        assert "capacityInKB" not in inspect.getsource(deploy_module)
        assert "build_disk_grow_change" in inspect.getsource(reconfigure_module.reconfigure)


# ---- the spec field -------------------------------------------------------------------


class TestSpecField:
    def test_default_is_unset(self):
        assert _clone_spec().disk_gb is None

    def test_positive_value_accepted(self):
        assert _clone_spec(disk_gb=240).disk_gb == 240

    @pytest.mark.parametrize("bad", [0, -5])
    def test_non_positive_rejected(self, bad):
        with pytest.raises(ValidationError):
            _clone_spec(disk_gb=bad)

    def test_disk_gb_and_disks_are_mutually_exclusive(self):
        with pytest.raises(ValidationError, match="disk_gb"):
            _clone_spec(disk_gb=100, disks=[{"size_gb": 10}])

    def test_only_clone_sources_take_disk_gb(self):
        with pytest.raises(ValidationError, match="disk_gb"):
            _clone_spec(disk_gb=100, source={"kind": "iso", "iso_path": "[d] x.iso"})


# ---- the flow -------------------------------------------------------------------------


class TestFlow:
    def test_grows_before_power_on_with_one_reconfigure_for_a_single_nic(self, monkeypatch):
        w = _world(monkeypatch)
        clone.provision_clone(w.si, _clone_spec(disk_gb=240), submit=True)

        assert w.calls == ["task:clone", "task:reconfigure", "task:poweron"]
        assert w.clone_spec.powerOn is False
        (spec,) = w.reconfigure_specs
        (change,) = spec.deviceChange
        assert change.operation == Op.edit
        assert change.device.capacityInKB == 240 * _KB_PER_GB
        assert not spec.extraConfig  # no netplan change on a legacy single NIC

    def test_multi_nic_and_disk_share_one_reconfigure(self, monkeypatch):
        w = _world(monkeypatch)
        clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS, disk_gb=240), submit=True)

        assert w.calls == ["task:clone", "task:reconfigure", "task:poweron"]
        (spec,) = w.reconfigure_specs
        assert spec.deviceChange[0].device.capacityInKB == 240 * _KB_PER_GB
        assert len(w.final_network()["ethernets"]) == 2

    def test_equal_size_is_a_noop_but_the_vm_still_powers_on(self, monkeypatch):
        w = _world(monkeypatch, template_gb=240)
        clone.provision_clone(w.si, _clone_spec(disk_gb=240), submit=True)
        assert w.calls == ["task:clone", "task:poweron"]
        assert w.reconfigure_specs == []

    def test_equal_size_with_nics_still_does_the_netplan_reconfigure_without_a_disk_edit(
        self, monkeypatch
    ):
        w = _world(monkeypatch, template_gb=240)
        clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS, disk_gb=240), submit=True)
        (spec,) = w.reconfigure_specs
        assert not spec.deviceChange

    @pytest.mark.parametrize("submit", [False, True])
    def test_smaller_than_the_template_is_rejected_before_the_clone(self, monkeypatch, submit):
        w = _world(monkeypatch, template_gb=300)
        with pytest.raises(ValueError, match="shrink"):
            clone.provision_clone(w.si, _clone_spec(disk_gb=240), submit=submit)
        w.tmpl.Clone.assert_not_called()

    def test_dry_run_changes_nothing_and_says_the_size(self, monkeypatch, capsys):
        w = _world(monkeypatch)
        clone.provision_clone(w.si, _clone_spec(disk_gb=240), submit=False)
        assert w.calls == []
        assert "240" in capsys.readouterr().out

    def test_reconfigure_failure_never_powers_on(self, monkeypatch):
        w = _world(monkeypatch)
        w.fail_reconfigure = True
        with pytest.raises(ValueError, match="web01"):
            clone.provision_clone(w.si, _clone_spec(disk_gb=240), submit=True)
        assert "task:poweron" not in w.calls

    def test_a_silent_noop_grow_is_caught_and_the_vm_stays_off(self, monkeypatch):
        w = _world(monkeypatch)
        w.drop_disk_edit = True
        with pytest.raises(ValueError, match=r"Hard disk 1.*powered off"):
            clone.provision_clone(w.si, _clone_spec(disk_gb=240), submit=True)
        assert "task:poweron" not in w.calls

    def test_a_mac_changed_by_the_reconfigure_is_caught_and_the_vm_stays_off(self, monkeypatch):
        w = _world(monkeypatch)
        w.rewrite_macs = True
        with pytest.raises(ValueError, match=r"MAC.*powered off"):
            clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS, disk_gb=240), submit=True)
        assert "task:poweron" not in w.calls

    def test_the_readback_passes_when_everything_landed(self, monkeypatch):
        w = _world(monkeypatch)
        clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS, disk_gb=240), submit=True)
        assert w.calls[-1] == "task:poweron"

    def test_no_disk_gb_means_the_legacy_single_nic_flow_is_unchanged(self, monkeypatch):
        w = _world(monkeypatch)
        clone.provision_clone(w.si, _clone_spec(), submit=True)
        assert w.calls == ["task:clone"]
        assert w.clone_spec.powerOn is True

    def test_deploy_takes_disk_gb_directly(self, monkeypatch):
        w = _world(monkeypatch)
        deploy(w.si, DeploymentSpec(template="t", name="x", disk_gb=240), submit=True)
        assert w.calls == ["task:clone", "task:reconfigure", "task:poweron"]


# ---- the guest side: cloud-init growpart is not disabled -------------------------------


@pytest.mark.parametrize("root_ssh_key", [False, True])
def test_the_injected_userdata_leaves_growpart_and_resize_rootfs_alone(root_ssh_key):
    out = build_guest_userdata(
        deploy_module._DEFAULT_USERDATA,
        username="devops",
        pubkey="ssh-ed25519 AAAA k",
        password_hash=None,
        root_ssh_key=root_ssh_key,
    )
    assert "growpart" not in out and "resize_rootfs" not in out
    assert "bootcmd" not in out
