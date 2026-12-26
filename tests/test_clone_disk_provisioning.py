# pyright: reportCallIssue=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
"""Thin disk provisioning on clone: an explicit relocate disk locator per template disk.

Real pyVmomi data objects; only ManagedObject calls are mocked.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError
from pyVmomi import vim

from tests.test_multinic_onboard import _MAC_A, _MAC_B, _MultiWorld
from tests.test_provision_clone import _clone_spec, _std_net, _template_card
from vcenter.deploy import DeploymentSpec, Placement, build_clone_spec
from vcenter.provision import clone

FlatBacking = vim.vm.device.VirtualDisk.FlatVer2BackingInfo


def _flat_disk(key: int = 2000, *, thin: bool = False) -> Any:
    disk = vim.vm.device.VirtualDisk()
    disk.key = key
    disk.capacityInBytes = 120 * 1024**3
    disk.backing = FlatBacking(
        fileName="[ds1] tmpl/tmpl.vmdk",
        diskMode="persistent",
        thinProvisioned=thin,
        datastore=vim.Datastore("datastore-7"),
    )
    return disk


def _build(disks: tuple[Any, ...], datastore: Any = None, **kw: Any) -> Any:
    placement = Placement(folder=None, pool=None, datastore=datastore, template_disks=disks)
    return build_clone_spec(DeploymentSpec(template="t", name="x", **kw), placement).location


def test_thin_adds_a_thin_disk_locator_per_template_disk() -> None:
    loc = _build((_flat_disk(2000), _flat_disk(2001)), disk_provisioning="thin")
    assert [d.diskId for d in loc.disk] == [2000, 2001]
    for d in loc.disk:
        assert isinstance(d.diskBackingInfo, FlatBacking)
        assert d.diskBackingInfo.thinProvisioned is True
        assert d.datastore == vim.Datastore("datastore-7")  # the disk stays where it is


def test_thin_uses_the_requested_datastore() -> None:
    ds = vim.Datastore("datastore-9")
    loc = _build((_flat_disk(),), datastore=ds, disk_provisioning="thin")
    assert loc.disk[0].datastore == ds


def test_thick_is_explicit_lazy_zeroed() -> None:
    loc = _build((_flat_disk(thin=True),), disk_provisioning="thick")
    assert loc.disk[0].diskBackingInfo.thinProvisioned is False
    assert not loc.disk[0].diskBackingInfo.eagerlyScrub


def test_locator_keeps_the_template_disk_mode_and_blank_file_name() -> None:
    disk = _flat_disk()
    disk.backing.diskMode = "independent_persistent"
    loc = _build((disk,), disk_provisioning="thin")
    assert loc.disk[0].diskBackingInfo.diskMode == "independent_persistent"
    assert loc.disk[0].diskBackingInfo.fileName == ""


def test_non_flat_backing_is_refused_with_a_clear_error() -> None:
    disk = vim.vm.device.VirtualDisk()
    disk.key = 2000
    disk.backing = vim.vm.device.VirtualDisk.RawDiskMappingVer1BackingInfo()
    with pytest.raises(ValueError, match="FlatVer2"):
        _build((disk,), disk_provisioning="thin")


def test_unset_leaves_the_relocate_without_disk_locators() -> None:
    assert not _build((_flat_disk(),)).disk


def test_the_spec_field_rejects_other_values() -> None:
    with pytest.raises(ValidationError):
        _clone_spec(source={"kind": "clone", "template": "t", "disk_provisioning": "eager"})


def test_provision_clone_maps_the_option(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Any] = []
    monkeypatch.setattr(clone, "deploy", lambda si, d, **kw: seen.append(d) or "R")
    spec = _clone_spec(source={"kind": "clone", "template": "t", "disk_provisioning": "thin"})
    clone.provision_clone(object(), spec)
    assert seen[0].disk_provisioning == "thin"


def test_deploy_reads_the_template_disks_into_the_clone(monkeypatch: pytest.MonkeyPatch) -> None:
    w = _MultiWorld(
        monkeypatch,
        [_std_net("p")],
        macs=[_MAC_A, _MAC_B],
        template_devices=[_flat_disk(), _template_card()],
    )
    spec = _clone_spec(source={"kind": "clone", "template": "t", "disk_provisioning": "thin"})
    clone.provision_clone(w.si, spec, submit=True)
    loc = w.tmpl.Clone.call_args.kwargs["spec"].location
    assert [d.diskId for d in loc.disk] == [2000]
    assert loc.disk[0].diskBackingInfo.thinProvisioned is True
