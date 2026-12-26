# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
"""Hermetic tests for vcenter.provision.iso — STAGE/PAUSE/SUBMIT, mocked calls."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

from vcenter.provision import iso
from vcenter.provision.spec import VmSpec
from vcenter.tasks import TaskTimeout


def _spec(**fields: Any) -> VmSpec:
    data: dict[str, Any] = {
        "name": "vm1",
        "source": {"kind": "iso", "iso_path": "[ds1] u.iso"},
        "datastore": "ds1",
        "resource_pool": "rp1",
    }
    data.update(fields)
    return VmSpec.model_validate(data)


@pytest.fixture
def happy(monkeypatch: pytest.MonkeyPatch):
    """Patch iso's inventory deps + WaitForTask to a working happy path."""
    folder = MagicMock(name="folder")
    task = MagicMock(name="createTask")
    vm = MagicMock(name="vm")
    task.info.result = vm
    folder.CreateVM_Task.return_value = task

    net = MagicMock(spec=vim.Network)
    net.name = "VM Network"

    dc = MagicMock(name="datacenter")
    dc.vmFolder = folder

    monkeypatch.setattr(iso, "all_of", lambda *a, **k: [dc])
    monkeypatch.setattr(iso, "find_vm", lambda *a, **k: None)
    monkeypatch.setattr(iso, "find_datastore", lambda *a, **k: MagicMock(name="ds"))
    monkeypatch.setattr(iso, "find_resource_pool", lambda *a, **k: MagicMock(name="pool"))
    monkeypatch.setattr(iso, "find_folder", lambda *a, **k: folder)
    monkeypatch.setattr(iso, "find_network", lambda *a, **k: net)
    monkeypatch.setattr(
        iso,
        "run_task",
        MagicMock(name="run_task", side_effect=lambda task, **_kw: task.info.result),
    )
    si = MagicMock(name="si")
    return {"si": si, "folder": folder, "task": task, "vm": vm}


class TestStage:
    def test_requires_iso_source(self, happy):
        spec = VmSpec.model_validate({"name": "v", "source": {"kind": "clone", "template": "t"}})
        with pytest.raises(TypeError, match="iso source"):
            iso.provision_iso(happy["si"], spec)

    def test_duplicate_name_rejected(self, happy, monkeypatch):
        monkeypatch.setattr(iso, "find_vm", lambda *a, **k: MagicMock())
        with pytest.raises(ValueError, match="already exists"):
            iso.provision_iso(happy["si"], _spec())

    def test_missing_datastore_field_rejected(self, happy):
        spec = _spec()
        object.__setattr__(spec, "datastore", None)
        with pytest.raises(ValueError, match="requires 'datastore'"):
            iso.provision_iso(happy["si"], spec)

    def test_unresolved_datastore_rejected(self, happy, monkeypatch):
        monkeypatch.setattr(iso, "find_datastore", lambda *a, **k: None)
        with pytest.raises(ValueError, match="Datastore 'ds1' not found"):
            iso.provision_iso(happy["si"], _spec())

    def test_missing_resource_pool_field_rejected(self, happy):
        spec = _spec()
        object.__setattr__(spec, "resource_pool", None)
        with pytest.raises(ValueError, match="requires 'resource_pool'"):
            iso.provision_iso(happy["si"], spec)

    def test_unresolved_resource_pool_rejected(self, happy, monkeypatch):
        monkeypatch.setattr(iso, "find_resource_pool", lambda *a, **k: None)
        with pytest.raises(ValueError, match="Resource pool 'rp1' not found"):
            iso.provision_iso(happy["si"], _spec())

    def test_unresolved_folder_rejected(self, happy, monkeypatch):
        monkeypatch.setattr(iso, "find_folder", lambda *a, **k: None)
        with pytest.raises(ValueError, match="Folder 'team' not found"):
            iso.provision_iso(happy["si"], _spec(folder="team"))

    def test_default_folder_used_when_unspecified(self, happy, monkeypatch):
        dc = MagicMock()
        dc.vmFolder = happy["folder"]
        monkeypatch.setattr(iso, "all_of", lambda *a, **k: [dc])
        res = iso.provision_iso(happy["si"], _spec(power_on=False), submit=True)
        assert res.dry_run is False
        happy["folder"].CreateVM_Task.assert_called_once()

    def test_no_datacenter_for_default_folder_raises(self, happy, monkeypatch):
        monkeypatch.setattr(iso, "all_of", lambda *a, **k: [])
        with pytest.raises(ValueError, match="No datacenter"):
            iso.provision_iso(happy["si"], _spec())

    def test_explicit_folder_resolved(self, happy):
        res = iso.provision_iso(happy["si"], _spec(folder="teamA"))
        assert res.dry_run is True and res.folder == "teamA"

    def test_unresolved_nic_network_rejected(self, happy, monkeypatch):
        monkeypatch.setattr(iso, "find_network", lambda *a, **k: None)
        with pytest.raises(ValueError, match="Network 'pg-missing' not found"):
            iso.provision_iso(happy["si"], _spec(nics=[{"portgroup": "pg-missing"}]))


class TestPause:
    def test_dry_run_does_not_create(self, happy):
        res = iso.provision_iso(happy["si"], _spec(cpu=4, memory_mb=8192, disks=[{"size_gb": 40}]))
        assert res.dry_run is True
        assert res.name == "vm1" and res.cpu == 4 and res.memory_mb == 8192
        assert res.disks_gb == [40]
        assert res.powered_on is False
        happy["folder"].CreateVM_Task.assert_not_called()

    @pytest.mark.parametrize("power_on", [True, False])
    def test_preview_reports_the_spec_power_on(self, happy, capsys, power_on):
        iso.provision_iso(happy["si"], _spec(power_on=power_on))
        assert f"power_on:  {power_on}  " in capsys.readouterr().out


class TestSubmit:
    def test_submit_creates_and_powers_on(self, happy):
        res = iso.provision_iso(happy["si"], _spec(nics=[{"portgroup": "VM Network"}]), submit=True)
        assert res.dry_run is False and res.powered_on is True
        happy["folder"].CreateVM_Task.assert_called_once()
        _, kwargs = happy["folder"].CreateVM_Task.call_args
        assert isinstance(kwargs["config"], vim.vm.ConfigSpec)
        happy["vm"].PowerOnVM_Task.assert_called_once()

    def test_submit_no_power_on(self, happy):
        res = iso.provision_iso(happy["si"], _spec(power_on=False), submit=True)
        assert res.powered_on is False
        happy["vm"].PowerOnVM_Task.assert_not_called()

    @pytest.mark.parametrize(
        ("fault", "match"),
        [
            (vim.fault.DuplicateName(), "already exists"),
            (vim.fault.InsufficientResourcesFault(), "Insufficient resources"),
            (vim.fault.InvalidDeviceSpec(), "Invalid device spec"),
            (RuntimeError("boom"), "Failed to create"),
        ],
    )
    def test_create_faults_mapped_to_valueerror(self, happy, fault, match):
        happy["folder"].CreateVM_Task.side_effect = fault
        with pytest.raises(ValueError, match=match):
            iso.provision_iso(happy["si"], _spec(), submit=True)

    def test_power_on_fault_mapped(self, happy):
        happy["vm"].PowerOnVM_Task.side_effect = RuntimeError("nope")
        with pytest.raises(ValueError, match="failed to power on"):
            iso.provision_iso(happy["si"], _spec(), submit=True)


class TestTimeout:
    """A stuck CreateVM_Task/PowerOnVM_Task raises within the caller's timeout budget."""

    def test_create_task_timeout_mapped_to_valueerror(self, happy, monkeypatch):
        timeout_exc = TaskTimeout("vCenter task did not finish within 1s.")
        monkeypatch.setattr(iso, "run_task", MagicMock(name="run_task", side_effect=timeout_exc))
        with pytest.raises(ValueError, match="Failed to create"):
            iso.provision_iso(happy["si"], _spec(), submit=True, timeout=1)

    def test_power_on_task_timeout_mapped_to_valueerror(self, happy, monkeypatch):
        # First run_task call (CreateVM_Task) succeeds and resolves the vm; the
        # second (PowerOnVM_Task) raises TaskTimeout.
        run_task_mock = MagicMock(
            name="run_task",
            side_effect=[
                happy["task"].info.result,
                TaskTimeout("vCenter task did not finish within 1s."),
            ],
        )
        monkeypatch.setattr(iso, "run_task", run_task_mock)
        with pytest.raises(ValueError, match="failed to power on"):
            iso.provision_iso(happy["si"], _spec(), submit=True, timeout=1)
