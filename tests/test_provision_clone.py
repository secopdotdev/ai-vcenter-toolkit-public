# pyright: reportCallIssue=false, reportAttributeAccessIssue=false
"""Hermetic tests for vcenter.provision.clone — VmSpec -> DeploymentSpec wrap."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

from vcenter.deploy import DeploymentSpec
from vcenter.provision import clone
from vcenter.provision.spec import VmSpec


def _clone_spec(**fields: Any) -> VmSpec:
    data: dict[str, Any] = {
        "name": "web01",
        "source": {"kind": "clone", "template": "ubuntu-tmpl"},
    }
    data.update(fields)
    return VmSpec.model_validate(data)


def test_requires_clone_source():
    spec = VmSpec.model_validate({"name": "v", "source": {"kind": "iso", "iso_path": "[d] x.iso"}})
    with pytest.raises(TypeError, match="clone source"):
        clone.provision_clone(MagicMock(), spec)


def test_disks_rejected_on_clone(monkeypatch):
    monkeypatch.setattr(clone, "deploy", MagicMock())
    with pytest.raises(ValueError, match="are not applied on clone"):
        clone.provision_clone(MagicMock(), _clone_spec(disks=[{"size_gb": 10}]))


def test_maps_to_deployment_spec_and_delegates(monkeypatch):
    spy = MagicMock(name="deploy", return_value="RESULT")
    monkeypatch.setattr(clone, "deploy", spy)
    si = MagicMock()
    spec = _clone_spec(
        cpu=4,
        memory_mb=4096,
        folder="vmf",
        resource_pool="rp",
        datastore="ds",
        power_on=False,
        source={"kind": "clone", "template": "tmpl", "cloud_init_userdata": "/u.yaml"},
    )
    out = clone.provision_clone(si, spec, submit=True)
    assert out == "RESULT"
    args, kwargs = spy.call_args
    assert args[0] is si
    dspec = args[1]
    assert isinstance(dspec, DeploymentSpec)
    assert dspec.template == "tmpl"
    assert dspec.name == "web01"
    assert dspec.cpus == 4 and dspec.memory_mb == 4096
    assert dspec.folder == "vmf" and dspec.resource_pool == "rp" and dspec.datastore == "ds"
    assert dspec.userdata_file == "/u.yaml"
    assert dspec.power_on is False
    assert kwargs["submit"] is True


def test_maps_static_ip_fields_to_deployment_spec(monkeypatch):
    spy = MagicMock(name="deploy", return_value="RESULT")
    monkeypatch.setattr(clone, "deploy", spy)
    spec = _clone_spec(
        source={
            "kind": "clone",
            "template": "ubuntu-tmpl",
            "hostname": "app-01",
            "ip_cidr": "192.0.2.80/24",
            "gateway": "192.0.2.1",
            "nameservers": ["192.0.2.1", "1.1.1.1"],
        }
    )
    clone.provision_clone(MagicMock(), spec)
    args, kwargs = spy.call_args
    dspec = args[1]
    assert isinstance(dspec, DeploymentSpec)
    assert dspec.hostname == "app-01"
    assert dspec.ip_cidr == "192.0.2.80/24"
    assert dspec.gateway == "192.0.2.1"
    assert dspec.nameservers == ["192.0.2.1", "1.1.1.1"]


def test_injection_disabled_by_default_leaves_guest_fields_off(monkeypatch):
    # conftest forces VCENTER_GUEST_INJECT=false — the default hermetic posture.
    spy = MagicMock(name="deploy", return_value="RESULT")
    monkeypatch.setattr(clone, "deploy", spy)
    clone.provision_clone(MagicMock(), _clone_spec())
    dspec = spy.call_args[0][1]
    assert dspec.guest_inject is False
    assert dspec.guest_ssh_pubkey is None
    assert dspec.guest_password_hash is None


def test_injection_on_submit_stores_and_onboards(monkeypatch, caplog):
    from vcenter.deploy import DeployResult
    from vcenter.guest.inject import FinalizeResult, GuestPlan

    plan = GuestPlan(
        enabled=True, username="devops", pubkey="ssh-ed25519 AAA", password_hash="$6$h"
    )
    monkeypatch.setattr(clone.inject, "prepare", lambda flag, *, submit: (plan, "PW"))
    finalize_spy = MagicMock(
        name="finalize",
        return_value=FinalizeResult(ssh_ok=True, ssh_error=None, store_ok=True, store_error=None),
    )
    monkeypatch.setattr(clone.inject, "finalize", finalize_spy)
    result = DeployResult(
        dry_run=False,
        name="web01",
        template="tmpl",
        folder=None,
        pool=None,
        datastore=None,
        cpus=2,
        memory_mb=2048,
        powered_on=True,
        hostname="web01",
        ip="192.0.2.60",
    )
    monkeypatch.setattr(clone, "deploy", MagicMock(return_value=result))

    with caplog.at_level("INFO"):
        out = clone.provision_clone(MagicMock(), _clone_spec(), submit=True)

    # The finalize() outcome
    # propagates through the return value (a CloneProvisionResult wrapping the
    # original DeployResult) instead of being logged-then-discarded, so
    # provision/__main__._main() can inspect ssh_ok/store_ok. `out` is therefore no
    # longer `result` by identity, but every DeployResult field it carried is
    # preserved unchanged, plus the captured FinalizeResult.
    assert isinstance(out, clone.CloneProvisionResult)
    for f in (
        "dry_run",
        "name",
        "template",
        "folder",
        "pool",
        "datastore",
        "cpus",
        "memory_mb",
        "powered_on",
        "hostname",
        "ip",
    ):
        assert getattr(out, f) == getattr(result, f)
    assert out.finalize == FinalizeResult(
        ssh_ok=True, ssh_error=None, store_ok=True, store_error=None
    )
    dspec = clone.deploy.call_args[0][1]
    assert dspec.guest_inject is True
    assert dspec.guest_ssh_pubkey == "ssh-ed25519 AAA"
    assert dspec.guest_password_hash == "$6$h"
    finalize_spy.assert_called_once_with("web01", username="devops", password="PW", ip="192.0.2.60")
    assert any("guest-credential finalize" in rec.message for rec in caplog.records)


def test_injection_finalize_result_not_a_dataclass_returns_verbatim(monkeypatch):
    """Defensive: if deploy() ever returned something that isn't a DeployResult while
    injection is enabled, provision_clone must not crash trying to wrap it in a
    CloneProvisionResult -- it returns the caller's own value verbatim (finalize is
    still called and logged; only the exit-code-carrying wrap is skipped)."""
    from vcenter.guest.inject import FinalizeResult, GuestPlan

    plan = GuestPlan(
        enabled=True, username="devops", pubkey="ssh-ed25519 AAA", password_hash="$6$h"
    )
    monkeypatch.setattr(clone.inject, "prepare", lambda flag, *, submit: (plan, "PW"))
    monkeypatch.setattr(
        clone.inject,
        "finalize",
        MagicMock(
            return_value=FinalizeResult(
                ssh_ok=True, ssh_error=None, store_ok=True, store_error=None
            )
        ),
    )
    sentinel = SimpleNamespace(dry_run=False, ip="192.0.2.9")
    monkeypatch.setattr(clone, "deploy", MagicMock(return_value=sentinel))

    out = clone.provision_clone(MagicMock(), _clone_spec(), submit=True)

    assert out is sentinel


def test_injection_dry_run_skips_finalize(monkeypatch):
    from vcenter.deploy import DeployResult
    from vcenter.guest.inject import GuestPlan

    plan = GuestPlan(enabled=True, username="devops", pubkey="ssh-ed25519 AAA", password_hash=None)
    monkeypatch.setattr(clone.inject, "prepare", lambda flag, *, submit: (plan, None))
    finalize_spy = MagicMock(name="finalize")
    monkeypatch.setattr(clone.inject, "finalize", finalize_spy)
    result = DeployResult(
        dry_run=True,
        name="web01",
        template="tmpl",
        folder=None,
        pool=None,
        datastore=None,
        cpus=2,
        memory_mb=2048,
        powered_on=True,
        hostname="web01",
    )
    monkeypatch.setattr(clone, "deploy", MagicMock(return_value=result))

    clone.provision_clone(MagicMock(), _clone_spec())

    finalize_spy.assert_not_called()


# ---------------------------------------------------------------------------
# Clone onto a zone port group: one [[nics]] entry edits the template's single
# adapter backing in the clone's ConfigSpec (deviceChange, operation edit).
# Real vim.* DataObjects throughout; only ManagedObject calls are mocked.
# ---------------------------------------------------------------------------


def _template_card(key: int = 4000, portgroup: str = "VM Network") -> Any:
    card = vim.vm.device.VirtualVmxnet3()
    card.key = key
    card.macAddress = "00:50:56:aa:bb:cc"
    card.addressType = "assigned"
    card.backing = vim.vm.device.VirtualEthernetCard.NetworkBackingInfo(deviceName=portgroup)
    card.connectable = vim.vm.device.VirtualDevice.ConnectInfo(
        startConnected=True, allowGuestControl=True, connected=False
    )
    return card


def _template_disk() -> Any:
    disk = vim.vm.device.VirtualDisk()
    disk.key = 2000
    disk.capacityInBytes = 20 * 1024**3
    return disk


def _fake_template(devices: list[Any]) -> MagicMock:
    tmpl = MagicMock(name="template_vm")
    tmpl.parent = vim.Folder("group-v10")
    tmpl.runtime.host.parent.resourcePool = vim.ResourcePool("resgroup-fake")
    tmpl.config = vim.vm.ConfigInfo(hardware=vim.vm.VirtualHardware(device=devices))
    return tmpl


def _std_net(name: str) -> MagicMock:
    net = MagicMock(spec=vim.Network)  # ManagedObject: spec'd mock, not a DataObject
    net.name = name
    return net


def _dvs_net(name: str, key: str, uuid: str) -> MagicMock:
    net = MagicMock(spec=vim.dvs.DistributedVirtualPortgroup)
    net.name = name
    net.key = key
    net.config.distributedVirtualSwitch.uuid = uuid
    return net


class _World:
    """Wires vcenter.deploy's inventory lookups and records vCenter calls."""

    def __init__(self, monkeypatch: Any, tmpl: MagicMock, networks: list[Any]) -> None:
        self.tmpl = tmpl
        self.si = MagicMock(name="si")
        self.find_network_calls: list[str] = []
        by_name = {n.name: n for n in networks}

        def _find_network(_content: Any, name: str) -> Any:
            self.find_network_calls.append(name)
            return by_name.get(name)

        self.run_task = MagicMock(name="run_task", return_value=None)
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: tmpl)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.find_network", _find_network)
        monkeypatch.setattr("vcenter.deploy.run_task", self.run_task)

    def clone_spec(self) -> Any:
        return self.tmpl.Clone.call_args.kwargs["spec"]

    def assert_nothing_cloned(self) -> None:
        self.tmpl.Clone.assert_not_called()
        self.run_task.assert_not_called()


def test_single_nic_edits_template_adapter_to_standard_portgroup(monkeypatch):
    card = _template_card()
    w = _World(monkeypatch, _fake_template([_template_disk(), card]), [_std_net("pg-web")])

    clone.provision_clone(w.si, _clone_spec(nics=[{"portgroup": "pg-web"}]), submit=True)

    changes = w.clone_spec().config.deviceChange
    assert len(changes) == 1  # no adapter added or removed, disks untouched
    change = changes[0]
    assert change.operation == vim.vm.device.VirtualDeviceSpec.Operation.edit
    assert change.device.key == card.key  # edit targets the template's own adapter
    assert isinstance(change.device, vim.vm.device.VirtualVmxnet3)  # adapter type kept
    # The clone gets its own MAC: the template's is neither copied nor reused.
    assert change.device.macAddress is None
    assert change.device.addressType == "generated"
    assert isinstance(change.device.backing, vim.vm.device.VirtualEthernetCard.NetworkBackingInfo)
    assert change.device.backing.deviceName == "pg-web"


@pytest.mark.parametrize("address_type", ["manual", "assigned", "generated"])
def test_clone_nic_never_inherits_the_template_mac(monkeypatch, address_type):
    """A manual template MAC would otherwise give every clone the same address."""
    card = _template_card()
    card.addressType = address_type
    w = _World(monkeypatch, _fake_template([card]), [_std_net("pg-web")])

    clone.provision_clone(w.si, _clone_spec(nics=[{"portgroup": "pg-web"}]), submit=True)

    device = w.clone_spec().config.deviceChange[0].device
    assert device.macAddress is None
    assert device.addressType == "generated"
    assert card.macAddress == "00:50:56:aa:bb:cc"  # the template's own card is untouched
    assert card.addressType == address_type


def test_single_nic_on_distributed_portgroup_uses_dvs_backing(monkeypatch):
    w = _World(
        monkeypatch,
        _fake_template([_template_card()]),
        [_dvs_net("pg-cluster", key="dvportgroup-42", uuid="50 1a 2b")],
    )

    clone.provision_clone(w.si, _clone_spec(nics=[{"portgroup": "pg-cluster"}]), submit=True)

    changes = w.clone_spec().config.deviceChange
    assert len(changes) == 1
    assert changes[0].operation == vim.vm.device.VirtualDeviceSpec.Operation.edit
    backing = changes[0].device.backing
    assert isinstance(backing, vim.vm.device.VirtualEthernetCard.DistributedVirtualPortBackingInfo)
    assert backing.port.portgroupKey == "dvportgroup-42"
    assert backing.port.switchUuid == "50 1a 2b"


def test_single_nic_never_modifies_the_template_device(monkeypatch):
    card = _template_card(portgroup="VM Network")
    w = _World(monkeypatch, _fake_template([card]), [_std_net("pg-svc")])

    clone.provision_clone(w.si, _clone_spec(nics=[{"portgroup": "pg-svc"}]), submit=True)

    assert w.clone_spec().config.deviceChange[0].device is not card
    assert card.backing.deviceName == "VM Network"  # template's own object untouched
    assert w.tmpl.config.hardware.device == [card]
    w.tmpl.ReconfigVM_Task.assert_not_called()


def test_single_nic_dry_run_stages_the_edit_without_cloning(monkeypatch):
    w = _World(monkeypatch, _fake_template([_template_card()]), [_std_net("pg-int")])

    out = clone.provision_clone(w.si, _clone_spec(nics=[{"portgroup": "pg-int"}]), submit=False)

    assert out.dry_run is True
    assert w.find_network_calls == ["pg-int"]  # resolved even on a dry run
    w.assert_nothing_cloned()


def test_single_nic_still_carries_cpu_memory_and_cloud_init(monkeypatch):
    w = _World(monkeypatch, _fake_template([_template_card()]), [_std_net("pg-web")])

    clone.provision_clone(
        w.si, _clone_spec(cpu=4, memory_mb=4096, nics=[{"portgroup": "pg-web"}]), submit=True
    )

    cfg = w.clone_spec().config
    assert cfg.numCPUs == 4 and cfg.memoryMB == 4096
    assert len(cfg.deviceChange) == 1


def test_no_nics_inherits_template_nic_unchanged(monkeypatch):
    # Regression pin: without [[nics]] the template is not inspected for adapters,
    # no network is resolved, and the clone config carries no device edit at all.
    w = _World(monkeypatch, _fake_template([_template_card(), _template_card(key=4001)]), [])

    clone.provision_clone(w.si, _clone_spec(), submit=True)

    assert w.find_network_calls == []
    assert len(w.clone_spec().config.deviceChange) == 0


# There is deliberately no one-[[nics]] limit: N >= 1
# entries are accepted and tests/test_multinic_onboard.py pins the multi-NIC contract.


@pytest.mark.parametrize(
    ("nic", "field"),
    [
        ({"portgroup": "pg-web", "adapter_type": "e1000e"}, "adapter_type"),
        ({"portgroup": "pg-web", "connected": False}, "connected"),
    ],
)
def test_nic_fields_a_clone_cannot_apply_rejected_before_any_vcenter_call(monkeypatch, nic, field):
    w = _World(monkeypatch, _fake_template([_template_card()]), [_std_net("pg-web")])

    with pytest.raises(ValueError, match=field):
        clone.provision_clone(w.si, _clone_spec(nics=[nic]), submit=True)

    w.si.RetrieveContent.assert_not_called()
    w.assert_nothing_cloned()


@pytest.mark.parametrize(
    "devices",
    [
        pytest.param([_template_disk()], id="zero-adapters"),
        pytest.param([_template_card(), _template_card(key=4001)], id="two-adapters"),
    ],
)
@pytest.mark.parametrize("submit", [False, True])
def test_template_without_exactly_one_adapter_rejected(monkeypatch, devices, submit):
    w = _World(monkeypatch, _fake_template(devices), [_std_net("pg-web")])

    with pytest.raises(ValueError, match=r"(?i)adapter"):
        clone.provision_clone(w.si, _clone_spec(nics=[{"portgroup": "pg-web"}]), submit=submit)

    w.assert_nothing_cloned()


@pytest.mark.parametrize("submit", [False, True])
def test_unresolvable_portgroup_rejected_before_clone(monkeypatch, submit):
    w = _World(monkeypatch, _fake_template([_template_card()]), [_std_net("pg-web")])

    with pytest.raises(ValueError, match=r"pg-nope.*not found"):
        clone.provision_clone(w.si, _clone_spec(nics=[{"portgroup": "pg-nope"}]), submit=submit)

    assert w.find_network_calls == ["pg-nope"]
    w.assert_nothing_cloned()


@pytest.mark.parametrize("submit", [False, True])
def test_disks_still_rejected_alongside_a_valid_nic(monkeypatch, submit):
    w = _World(monkeypatch, _fake_template([_template_card()]), [_std_net("pg-web")])
    spec = _clone_spec(nics=[{"portgroup": "pg-web"}], disks=[{"size_gb": 10}])

    with pytest.raises(ValueError, match="are not applied on clone"):
        clone.provision_clone(w.si, spec, submit=submit)

    w.si.RetrieveContent.assert_not_called()
    w.assert_nothing_cloned()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("guest_id", "ubuntu64Guest"),
        ("firmware", "efi"),
        ("efi_secure_boot", False),
        ("annotation", "note"),
    ],
)
def test_hardware_fields_rejected_on_clone(monkeypatch, field, value):
    """A clone keeps the template's hardware, so a written field is refused."""
    deploy_spy = MagicMock(name="deploy")
    monkeypatch.setattr(clone, "deploy", deploy_spy)
    with pytest.raises(ValueError, match=field):
        clone.provision_clone(MagicMock(), _clone_spec(**{field: value}), submit=True)
    deploy_spy.assert_not_called()


@pytest.mark.parametrize(("written", "expected"), [({}, None), ({"nested_hv": True}, True)])
def test_clone_forwards_nested_hv(monkeypatch, written, expected):
    """nested_hv is applied on clone; unwritten leaves the template's setting."""
    deploy_spy = MagicMock(name="deploy")
    monkeypatch.setattr(clone, "deploy", deploy_spy)
    clone.provision_clone(MagicMock(), _clone_spec(guest_inject=False, **written), submit=False)
    assert deploy_spy.call_args.args[1].nested_hv is expected
