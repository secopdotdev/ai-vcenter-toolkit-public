"""Hermetic tests for vcenter.deploy — no live vCenter required."""

from __future__ import annotations

import base64
import time
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError
from pyVmomi import vim

from vcenter.deploy import (
    DeploymentSpec,
    DeployResult,
    Placement,
    _main,
    build_clone_spec,
    build_cloud_init_extra_config,
    deploy,
    wait_for_ip,
)
from vcenter.guest.readiness import ReadinessResult, ReadinessState

# ---------------------------------------------------------------------------
# DeploymentSpec
# ---------------------------------------------------------------------------


class TestDeploymentSpec:
    def test_required_fields_enforced_missing_both(self):
        with pytest.raises(ValidationError):
            DeploymentSpec()  # type: ignore[call-arg]

    def test_required_fields_enforced_missing_name(self):
        with pytest.raises(ValidationError):
            DeploymentSpec(template="ubuntu-22.04")  # type: ignore[call-arg]

    def test_required_fields_enforced_missing_template(self):
        with pytest.raises(ValidationError):
            DeploymentSpec(name="myvm")  # type: ignore[call-arg]

    def test_defaults_correct(self):
        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        assert spec.cpus == 2
        assert spec.memory_mb == 2048
        assert spec.folder is None
        assert spec.resource_pool is None
        assert spec.datastore is None
        assert spec.userdata_file is None
        assert spec.hostname is None
        assert spec.power_on is True

    def test_frozen_rejects_assignment(self):
        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        with pytest.raises((ValidationError, TypeError)):
            spec.cpus = 4

    def test_effective_hostname_equals_name_when_hostname_none(self):
        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        assert spec.effective_hostname == "myvm"

    def test_effective_hostname_uses_hostname_when_set(self):
        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", hostname="my-host")
        assert spec.effective_hostname == "my-host"

    def test_explicit_fields_accepted(self):
        spec = DeploymentSpec(
            template="ubuntu-22.04",
            name="myvm",
            cpus=4,
            memory_mb=4096,
            folder="vm-folder",
            resource_pool="rp-prod",
            datastore="ssd-01",
            userdata_file="/var/cloud.yaml",
            hostname="custom-host",
            power_on=False,
        )
        assert spec.cpus == 4
        assert spec.memory_mb == 4096
        assert spec.folder == "vm-folder"
        assert spec.resource_pool == "rp-prod"
        assert spec.datastore == "ssd-01"
        assert spec.userdata_file == "/var/cloud.yaml"
        assert spec.hostname == "custom-host"
        assert spec.power_on is False


# ---------------------------------------------------------------------------
# build_cloud_init_extra_config
# ---------------------------------------------------------------------------


class TestBuildCloudInitExtraConfig:
    def _make_spec(self, **kwargs: Any) -> DeploymentSpec:
        return DeploymentSpec(template="tmpl", name="test-vm", **kwargs)

    def test_returns_exactly_four_option_values(self):
        spec = self._make_spec()
        result = build_cloud_init_extra_config(spec)
        assert len(result) == 4
        assert all(isinstance(v, vim.option.OptionValue) for v in result)

    def test_encoding_keys_are_base64(self):
        spec = self._make_spec()
        result = build_cloud_init_extra_config(spec)
        by_key = {v.key: v.value for v in result}
        assert by_key["guestinfo.metadata.encoding"] == "base64"
        assert by_key["guestinfo.userdata.encoding"] == "base64"

    def test_keys_are_exact(self):
        spec = self._make_spec()
        result = build_cloud_init_extra_config(spec)
        keys = {v.key for v in result}
        assert keys == {
            "guestinfo.metadata",
            "guestinfo.metadata.encoding",
            "guestinfo.userdata",
            "guestinfo.userdata.encoding",
        }

    def test_metadata_contains_instance_id(self):
        spec = self._make_spec()
        result = build_cloud_init_extra_config(spec)
        by_key = {v.key: v.value for v in result}
        metadata_yaml = base64.b64decode(by_key["guestinfo.metadata"]).decode()
        assert "instance-id: test-vm" in metadata_yaml

    def test_metadata_contains_local_hostname_from_name(self):
        spec = self._make_spec()
        result = build_cloud_init_extra_config(spec)
        by_key = {v.key: v.value for v in result}
        metadata_yaml = base64.b64decode(by_key["guestinfo.metadata"]).decode()
        assert "local-hostname: test-vm" in metadata_yaml

    def test_metadata_contains_local_hostname_from_hostname_field(self):
        spec = self._make_spec(hostname="custom-host")
        result = build_cloud_init_extra_config(spec)
        by_key = {v.key: v.value for v in result}
        metadata_yaml = base64.b64decode(by_key["guestinfo.metadata"]).decode()
        assert "local-hostname: custom-host" in metadata_yaml

    def test_default_userdata_when_no_file(self):
        spec = self._make_spec()
        result = build_cloud_init_extra_config(spec)
        by_key = {v.key: v.value for v in result}
        userdata = base64.b64decode(by_key["guestinfo.userdata"]).decode()
        assert userdata.startswith("#cloud-config")

    def test_userdata_from_file(self, tmp_path: Any):
        userdata_path = tmp_path / "cloud.yaml"
        userdata_path.write_text("#cloud-config\npackages:\n  - curl\n", encoding="utf-8")
        spec = self._make_spec(userdata_file=str(userdata_path))
        result = build_cloud_init_extra_config(spec)
        by_key = {v.key: v.value for v in result}
        userdata = base64.b64decode(by_key["guestinfo.userdata"]).decode()
        assert "packages" in userdata
        assert "curl" in userdata


# ---------------------------------------------------------------------------
# build_clone_spec
# ---------------------------------------------------------------------------


class TestBuildCloneSpec:
    def _make_spec(self, **kwargs: Any) -> DeploymentSpec:
        return DeploymentSpec(template="tmpl", name="myvm", **kwargs)

    def test_returns_clone_spec_instance(self):
        spec = self._make_spec()
        placement = Placement(folder=None, pool=None, datastore=None)
        result = build_clone_spec(spec, placement)
        assert isinstance(result, vim.vm.CloneSpec)

    def test_cpus_and_memory_set(self):
        spec = self._make_spec(cpus=4, memory_mb=4096)
        placement = Placement(folder=None, pool=None, datastore=None)
        result = build_clone_spec(spec, placement)
        assert result.config.numCPUs == 4  # type: ignore[union-attr]
        assert result.config.memoryMB == 4096  # type: ignore[union-attr]

    @pytest.mark.parametrize("nested", [None, True, False])
    def test_nested_hv_written_only_when_set(self, nested):
        spec = self._make_spec(nested_hv=nested)
        placement = Placement(folder=None, pool=None, datastore=None)
        result = build_clone_spec(spec, placement)
        assert result.config.nestedHVEnabled is nested  # type: ignore[union-attr]

    def test_extra_config_has_four_entries(self):
        spec = self._make_spec()
        placement = Placement(folder=None, pool=None, datastore=None)
        result = build_clone_spec(spec, placement)
        assert len(result.config.extraConfig) == 4  # type: ignore[union-attr]

    def test_power_on_reflects_spec_true(self):
        spec = self._make_spec(power_on=True)
        placement = Placement(folder=None, pool=None, datastore=None)
        result = build_clone_spec(spec, placement)
        assert result.powerOn is True

    def test_power_on_reflects_spec_false(self):
        spec = self._make_spec(power_on=False)
        placement = Placement(folder=None, pool=None, datastore=None)
        result = build_clone_spec(spec, placement)
        assert result.powerOn is False

    def test_template_is_false(self):
        spec = self._make_spec()
        placement = Placement(folder=None, pool=None, datastore=None)
        result = build_clone_spec(spec, placement)
        assert result.template is False

    def test_customization_is_none(self):
        spec = self._make_spec()
        placement = Placement(folder=None, pool=None, datastore=None)
        result = build_clone_spec(spec, placement)
        assert result.customization is None

    def test_relocate_spec_omits_pool_when_none(self):
        spec = self._make_spec()
        placement = Placement(folder=None, pool=None, datastore=None)
        result = build_clone_spec(spec, placement)
        # When pool is None, it should not be set (default unset = None)
        assert result.location.pool is None

    def test_relocate_spec_omits_datastore_when_none(self):
        spec = self._make_spec()
        placement = Placement(folder=None, pool=None, datastore=None)
        result = build_clone_spec(spec, placement)
        assert result.location.datastore is None

    def test_relocate_spec_includes_pool_when_set(self):
        spec = self._make_spec()
        pool = vim.ResourcePool("resgroup-1")
        placement = Placement(folder=None, pool=pool, datastore=None)
        result = build_clone_spec(spec, placement)
        assert result.location.pool is pool

    def test_relocate_spec_includes_datastore_when_set(self):
        spec = self._make_spec()
        ds = vim.Datastore("datastore-1")
        placement = Placement(folder=None, pool=None, datastore=ds)
        result = build_clone_spec(spec, placement)
        assert result.location.datastore is ds


# ---------------------------------------------------------------------------
# deploy — dry-run (submit=False)
# ---------------------------------------------------------------------------


class TestDeployDryRun:
    def _make_fake_template(self) -> MagicMock:
        vm = MagicMock()
        vm.parent = vim.Folder("group-v10")
        # A real template has no resourcePool of its own; deploy() derives the clone
        # pool from runtime.host -> parent -> resourcePool, so give the fake a real MOR.
        vm.runtime.host.parent.resourcePool = vim.ResourcePool("resgroup-fake")
        return vm

    def test_dry_run_returns_deploy_result_with_dry_run_true(self, monkeypatch: Any):
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)

        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        result = deploy(si, spec, submit=False)

        assert result.dry_run is True

    def test_dry_run_clone_never_called(self, monkeypatch: Any):
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)

        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        deploy(si, spec, submit=False)

        fake_template.Clone.assert_not_called()

    def test_dry_run_result_fields(self, monkeypatch: Any):
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)

        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()

        spec = DeploymentSpec(
            template="ubuntu-22.04",
            name="myvm",
            cpus=4,
            memory_mb=4096,
            power_on=False,
        )
        result = deploy(si, spec, submit=False)

        assert result.name == "myvm"
        assert result.template == "ubuntu-22.04"
        assert result.cpus == 4
        assert result.memory_mb == 4096
        assert result.powered_on is False
        assert result.hostname == "myvm"


# ---------------------------------------------------------------------------
# deploy — submit=True
# ---------------------------------------------------------------------------


class TestDeploySubmit:
    def _make_fake_template(self) -> MagicMock:
        vm = MagicMock()
        vm.parent = vim.Folder("group-v10")
        # A real template has no resourcePool of its own; deploy() derives the clone
        # pool from runtime.host -> parent -> resourcePool, so give the fake a real MOR.
        vm.runtime.host.parent.resourcePool = vim.ResourcePool("resgroup-fake")
        return vm

    def test_submit_clone_called_once(self, monkeypatch: Any):
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.run_task", lambda task, *, timeout=3600.0: None)

        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        deploy(si, spec, submit=True)

        fake_template.Clone.assert_called_once()

    def test_submit_clone_called_with_correct_name(self, monkeypatch: Any):
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.run_task", lambda task, *, timeout=3600.0: None)

        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        deploy(si, spec, submit=True)

        call_kwargs = fake_template.Clone.call_args
        assert call_kwargs.kwargs["name"] == "myvm"

    def test_submit_clone_called_with_clone_spec(self, monkeypatch: Any):
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.run_task", lambda task, *, timeout=3600.0: None)

        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        deploy(si, spec, submit=True)

        call_kwargs = fake_template.Clone.call_args
        assert isinstance(call_kwargs.kwargs["spec"], vim.vm.CloneSpec)

    def test_submit_uses_template_parent_when_no_folder_spec(self, monkeypatch: Any):
        fake_template = self._make_fake_template()
        sentinel_folder = vim.Folder("group-v10")
        fake_template.parent = sentinel_folder

        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.run_task", lambda task, *, timeout=3600.0: None)

        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")  # no folder
        deploy(si, spec, submit=True)

        call_kwargs = fake_template.Clone.call_args
        assert call_kwargs.kwargs["folder"] is sentinel_folder

    def test_submit_returns_dry_run_false(self, monkeypatch: Any):
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.run_task", lambda task, *, timeout=3600.0: None)

        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        result = deploy(si, spec, submit=True)

        assert result.dry_run is False

    def test_submit_powered_on_reflects_spec(self, monkeypatch: Any):
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.run_task", lambda task, *, timeout=3600.0: None)

        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", power_on=True)
        result = deploy(si, spec, submit=True)

        assert result.powered_on is True


# ---------------------------------------------------------------------------
# deploy — error paths
# ---------------------------------------------------------------------------


class TestDeployErrorPaths:
    def test_missing_template_raises_value_error(self, monkeypatch: Any):
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)

        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()

        spec = DeploymentSpec(template="nonexistent-template", name="myvm")
        with pytest.raises(ValueError, match="nonexistent-template"):
            deploy(si, spec, submit=True)

    def test_missing_template_raises_in_dry_run_too(self, monkeypatch: Any):
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)

        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()

        spec = DeploymentSpec(template="nonexistent-template", name="myvm")
        with pytest.raises(ValueError, match="nonexistent-template"):
            deploy(si, spec, submit=False)

    def test_duplicate_vm_raises_value_error(self, monkeypatch: Any):
        fake_template = MagicMock()
        fake_template.parent = vim.Folder("group-v10")
        existing_vm = MagicMock()

        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: existing_vm)

        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        with pytest.raises(ValueError, match="already exists"):
            deploy(si, spec, submit=True)

    def test_duplicate_guard_clone_not_called(self, monkeypatch: Any):
        fake_template = MagicMock()
        fake_template.parent = vim.Folder("group-v10")
        existing_vm = MagicMock()

        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: existing_vm)

        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        with pytest.raises(ValueError):
            deploy(si, spec, submit=True)

        fake_template.Clone.assert_not_called()


# ---------------------------------------------------------------------------
# deploy — placement fail-fast guards
# ---------------------------------------------------------------------------


class TestDeployPlacementFailFast:
    """Named placement fields that cannot be resolved in inventory must raise ValueError."""

    def _make_fake_template(self) -> MagicMock:
        vm = MagicMock()
        vm.parent = vim.Folder("group-v10")
        # A real template has no resourcePool of its own; deploy() derives the clone
        # pool from runtime.host -> parent -> resourcePool, so give the fake a real MOR.
        vm.runtime.host.parent.resourcePool = vim.ResourcePool("resgroup-fake")
        return vm

    def _make_si(self) -> MagicMock:
        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()
        return si

    # ---- folder unresolvable -------------------------------------------------

    @pytest.mark.parametrize("submit", [False, True])
    def test_unresolvable_folder_raises_value_error(self, monkeypatch: Any, submit: bool):
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.find_folder", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", folder="prod")
        with pytest.raises(ValueError, match="prod"):
            deploy(self._make_si(), spec, submit=submit)

    @pytest.mark.parametrize("submit", [False, True])
    def test_unresolvable_folder_clone_never_called(self, monkeypatch: Any, submit: bool):
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.find_folder", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", folder="prod")
        with pytest.raises(ValueError):
            deploy(self._make_si(), spec, submit=submit)

        fake_template.Clone.assert_not_called()

    # ---- resource_pool unresolvable ------------------------------------------

    @pytest.mark.parametrize("submit", [False, True])
    def test_unresolvable_resource_pool_raises_value_error(self, monkeypatch: Any, submit: bool):
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.find_resource_pool", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", resource_pool="prod")
        with pytest.raises(ValueError, match="prod"):
            deploy(self._make_si(), spec, submit=submit)

    @pytest.mark.parametrize("submit", [False, True])
    def test_unresolvable_resource_pool_clone_never_called(self, monkeypatch: Any, submit: bool):
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.find_resource_pool", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", resource_pool="prod")
        with pytest.raises(ValueError):
            deploy(self._make_si(), spec, submit=submit)

        fake_template.Clone.assert_not_called()

    # ---- datastore unresolvable ----------------------------------------------

    @pytest.mark.parametrize("submit", [False, True])
    def test_unresolvable_datastore_raises_value_error(self, monkeypatch: Any, submit: bool):
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.find_datastore", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", datastore="prod")
        with pytest.raises(ValueError, match="prod"):
            deploy(self._make_si(), spec, submit=submit)

    @pytest.mark.parametrize("submit", [False, True])
    def test_unresolvable_datastore_clone_never_called(self, monkeypatch: Any, submit: bool):
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.find_datastore", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", datastore="prod")
        with pytest.raises(ValueError):
            deploy(self._make_si(), spec, submit=submit)

        fake_template.Clone.assert_not_called()

    # ---- network unresolvable (fail-fast) ------------------------------

    @pytest.mark.parametrize("submit", [False, True])
    def test_unresolvable_network_raises_value_error(self, monkeypatch: Any, submit: bool):
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.find_network", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", networks=["nonexistent-pg"])
        with pytest.raises(ValueError, match="nonexistent-pg"):
            deploy(self._make_si(), spec, submit=submit)

    @pytest.mark.parametrize("submit", [False, True])
    def test_unresolvable_network_clone_never_called(self, monkeypatch: Any, submit: bool):
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.find_network", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", networks=["nonexistent-pg"])
        with pytest.raises(ValueError):
            deploy(self._make_si(), spec, submit=submit)

        fake_template.Clone.assert_not_called()


# ---------------------------------------------------------------------------
# Static-IP netplan (build_cloud_init_extra_config)
# ---------------------------------------------------------------------------


class TestStaticNetplan:
    """Tests for static-IP metadata path in build_cloud_init_extra_config."""

    def _make_spec(self, **kwargs: Any) -> DeploymentSpec:
        return DeploymentSpec(template="tmpl", name="test-vm", **kwargs)

    def _get_metadata(self, spec: DeploymentSpec) -> str:
        result = build_cloud_init_extra_config(spec)
        by_key = {v.key: v.value for v in result}
        return base64.b64decode(by_key["guestinfo.metadata"]).decode()

    # -- static with nameservers --

    def test_static_metadata_has_match_block(self):
        # Ensures the brace-literal match line is preserved in the static path
        spec = self._make_spec(ip_cidr="192.0.2.50/24", gateway="192.0.2.1")
        metadata = self._get_metadata(spec)
        assert 'match: {name: "e*"}' in metadata

    def test_static_metadata_has_dhcp4_false(self):
        spec = self._make_spec(
            ip_cidr="192.0.2.50/24",
            gateway="192.0.2.1",
            nameservers=["1.1.1.1", "8.8.8.8"],
        )
        metadata = self._get_metadata(spec)
        assert "dhcp4: false" in metadata

    def test_static_metadata_has_no_dhcp4_true(self):
        spec = self._make_spec(
            ip_cidr="192.0.2.50/24",
            gateway="192.0.2.1",
            nameservers=["1.1.1.1", "8.8.8.8"],
        )
        metadata = self._get_metadata(spec)
        assert "dhcp4: true" not in metadata

    def test_static_metadata_has_cidr_address(self):
        spec = self._make_spec(
            ip_cidr="192.0.2.50/24",
            gateway="192.0.2.1",
            nameservers=["1.1.1.1", "8.8.8.8"],
        )
        metadata = self._get_metadata(spec)
        assert "addresses: [192.0.2.50/24]" in metadata

    def test_static_metadata_has_default_route(self):
        # Modern netplan default route (replaces deprecated gateway4).
        spec = self._make_spec(
            ip_cidr="192.0.2.50/24",
            gateway="192.0.2.1",
            nameservers=["1.1.1.1", "8.8.8.8"],
        )
        metadata = self._get_metadata(spec)
        assert "routes:" in metadata
        assert "- to: default" in metadata
        assert "via: 192.0.2.1" in metadata

    def test_static_metadata_has_no_deprecated_gateway4(self):
        spec = self._make_spec(ip_cidr="192.0.2.50/24", gateway="192.0.2.1")
        metadata = self._get_metadata(spec)
        assert "gateway4" not in metadata

    def test_static_metadata_has_nameservers(self):
        spec = self._make_spec(
            ip_cidr="192.0.2.50/24",
            gateway="192.0.2.1",
            nameservers=["1.1.1.1", "8.8.8.8"],
        )
        metadata = self._get_metadata(spec)
        assert "1.1.1.1" in metadata
        assert "8.8.8.8" in metadata

    # -- static without nameservers --

    def test_static_without_nameservers_has_no_nameservers_block(self):
        spec = self._make_spec(ip_cidr="198.51.100.10/24", gateway="198.51.100.1")
        metadata = self._get_metadata(spec)
        assert "nameservers:" not in metadata

    def test_static_without_nameservers_still_has_addresses(self):
        spec = self._make_spec(ip_cidr="198.51.100.10/24", gateway="198.51.100.1")
        metadata = self._get_metadata(spec)
        assert "addresses: [198.51.100.10/24]" in metadata

    def test_static_without_nameservers_still_has_default_route(self):
        spec = self._make_spec(ip_cidr="198.51.100.10/24", gateway="198.51.100.1")
        metadata = self._get_metadata(spec)
        assert "- to: default" in metadata
        assert "via: 198.51.100.1" in metadata

    # -- DHCP path unchanged --

    def test_dhcp_metadata_has_dhcp4_true(self):
        spec = self._make_spec()
        metadata = self._get_metadata(spec)
        assert "dhcp4: true" in metadata

    def test_dhcp_metadata_has_match_block(self):
        spec = self._make_spec()
        metadata = self._get_metadata(spec)
        assert 'match: {name: "e*"}' in metadata

    def test_dhcp_metadata_has_no_static_fields(self):
        spec = self._make_spec()
        metadata = self._get_metadata(spec)
        assert "dhcp4: false" not in metadata
        assert "gateway4" not in metadata
        assert "routes:" not in metadata
        assert "addresses:" not in metadata


# ---------------------------------------------------------------------------
# DeploymentSpec validation — static-IP / multi-NIC guards
# ---------------------------------------------------------------------------


class TestDeploymentSpecNetworkValidation:
    def test_ip_cidr_without_gateway_raises_validation_error(self):
        with pytest.raises(ValidationError, match="gateway"):
            DeploymentSpec(template="tmpl", name="vm", ip_cidr="192.0.2.5/24")

    def test_ip_cidr_with_gateway_is_valid(self):
        spec = DeploymentSpec(
            template="tmpl", name="vm", ip_cidr="192.0.2.5/24", gateway="192.0.2.1"
        )
        assert spec.ip_cidr == "192.0.2.5/24"
        assert spec.gateway == "192.0.2.1"

    def test_ip_cidr_with_networks_raises_validation_error(self):
        with pytest.raises(ValidationError, match="not supported"):
            DeploymentSpec(
                template="tmpl",
                name="vm",
                ip_cidr="192.0.2.5/24",
                gateway="192.0.2.1",
                networks=["pg-a"],
            )

    def test_gateway_without_ip_cidr_is_allowed(self):
        # gateway/nameservers without ip_cidr is inert but not an error
        spec = DeploymentSpec(
            template="tmpl", name="vm", gateway="192.0.2.1", nameservers=["1.1.1.1"]
        )
        assert spec.gateway == "192.0.2.1"
        assert spec.ip_cidr is None

    def test_networks_without_ip_cidr_is_valid(self):
        spec = DeploymentSpec(template="tmpl", name="vm", networks=["pg-a", "pg-b"])
        assert spec.networks == ["pg-a", "pg-b"]

    def test_new_fields_default_to_empty(self):
        spec = DeploymentSpec(template="tmpl", name="vm")
        assert spec.ip_cidr is None
        assert spec.gateway is None
        assert spec.nameservers == []
        assert spec.networks == []

    # --- ip_cidr / gateway format validators ---

    def test_invalid_ip_cidr_raises_validation_error(self):
        with pytest.raises(ValidationError):
            DeploymentSpec(template="tmpl", name="vm", ip_cidr="not-an-ip", gateway="192.0.2.1")

    def test_invalid_gateway_raises_validation_error(self):
        with pytest.raises(ValidationError):
            DeploymentSpec(
                template="tmpl", name="vm", ip_cidr="192.0.2.5/24", gateway="999.999.0.1"
            )

    def test_valid_ip_cidr_and_gateway_accepted(self):
        spec = DeploymentSpec(
            template="tmpl", name="vm", ip_cidr="198.51.100.50/24", gateway="198.51.100.1"
        )
        assert spec.ip_cidr == "198.51.100.50/24"
        assert spec.gateway == "198.51.100.1"

    def test_none_ip_cidr_accepted(self):
        spec = DeploymentSpec(template="tmpl", name="vm")
        assert spec.ip_cidr is None

    def test_none_gateway_accepted(self):
        spec = DeploymentSpec(template="tmpl", name="vm")
        assert spec.gateway is None


# ---------------------------------------------------------------------------
# Multi-NIC in build_clone_spec (standard vSwitch + DVS portgroup)
# ---------------------------------------------------------------------------


def _make_std_network(name: str) -> MagicMock:
    """Plain MagicMock representing a standard vSwitch portgroup (vim.Network).

    isinstance(obj, vim.dvs.DistributedVirtualPortgroup) → False for a plain
    MagicMock, so build_clone_spec takes the NetworkBackingInfo else-branch.
    """
    net = MagicMock()
    net.name = name
    return net


def _make_dvs_network(key: str, switch_uuid: str) -> MagicMock:
    """MagicMock with spec=vim.dvs.DistributedVirtualPortgroup.

    spec= makes isinstance(obj, vim.dvs.DistributedVirtualPortgroup) → True
    while allowing free attribute assignment (key, config.*).
    """
    net = MagicMock(spec=vim.dvs.DistributedVirtualPortgroup)
    net.key = key
    net.config.distributedVirtualSwitch.uuid = switch_uuid
    return net


class TestMultiNicCloneSpec:
    def _make_placement(self, *nets: Any) -> Placement:
        return Placement(folder=None, pool=None, datastore=None, networks=tuple(nets))

    def test_no_networks_devicechange_is_empty(self):
        spec = DeploymentSpec(template="tmpl", name="vm")
        placement = self._make_placement()  # empty networks
        result = build_clone_spec(spec, placement)
        # deviceChange should be unset (pyVmomi returns [] for unset array props)
        assert len(result.config.deviceChange) == 0  # type: ignore[union-attr]

    def test_two_std_networks_produces_two_device_change_entries(self):
        spec = DeploymentSpec(template="tmpl", name="vm", networks=["pg-a", "pg-b"])
        placement = self._make_placement(_make_std_network("pg-a"), _make_std_network("pg-b"))
        result = build_clone_spec(spec, placement)
        assert len(result.config.deviceChange) == 2  # type: ignore[union-attr]

    def test_device_change_entries_are_add_operation(self):
        spec = DeploymentSpec(template="tmpl", name="vm", networks=["pg-a", "pg-b"])
        placement = self._make_placement(_make_std_network("pg-a"), _make_std_network("pg-b"))
        result = build_clone_spec(spec, placement)
        for entry in result.config.deviceChange:  # type: ignore[union-attr]
            assert entry.operation == vim.vm.device.VirtualDeviceSpec.Operation.add

    def test_device_change_entries_are_vmxnet3(self):
        spec = DeploymentSpec(template="tmpl", name="vm", networks=["pg-a", "pg-b"])
        placement = self._make_placement(_make_std_network("pg-a"), _make_std_network("pg-b"))
        result = build_clone_spec(spec, placement)
        for entry in result.config.deviceChange:  # type: ignore[union-attr]
            assert isinstance(entry.device, vim.vm.device.VirtualVmxnet3)

    def test_std_device_change_backing_names_match_networks(self):
        spec = DeploymentSpec(template="tmpl", name="vm", networks=["pg-a", "pg-b"])
        placement = self._make_placement(_make_std_network("pg-a"), _make_std_network("pg-b"))
        result = build_clone_spec(spec, placement)
        names = [e.device.backing.deviceName for e in result.config.deviceChange]  # type: ignore[union-attr]
        assert names == ["pg-a", "pg-b"]

    def test_single_std_network_produces_one_entry(self):
        spec = DeploymentSpec(template="tmpl", name="vm", networks=["pg-web"])
        placement = self._make_placement(_make_std_network("pg-web"))
        result = build_clone_spec(spec, placement)
        assert len(result.config.deviceChange) == 1  # type: ignore[union-attr]
        assert result.config.deviceChange[0].device.backing.deviceName == "pg-web"  # type: ignore[union-attr]

    # --- DVS portgroup backing ---

    def test_dvs_network_produces_distributed_virtual_port_backing(self):
        """DVS portgroup → DistributedVirtualPortBackingInfo, not NetworkBackingInfo."""
        dvs_net = _make_dvs_network(key="dvpg-key-1", switch_uuid="uuid-abc")
        spec = DeploymentSpec(template="tmpl", name="vm", networks=["dvpg-1"])
        placement = self._make_placement(dvs_net)
        result = build_clone_spec(spec, placement)
        backing = result.config.deviceChange[0].device.backing  # type: ignore[union-attr]
        assert isinstance(
            backing,
            vim.vm.device.VirtualEthernetCard.DistributedVirtualPortBackingInfo,
        )

    def test_dvs_backing_portgroup_key_set(self):
        dvs_net = _make_dvs_network(key="dvpg-key-42", switch_uuid="uuid-xyz")
        spec = DeploymentSpec(template="tmpl", name="vm", networks=["dvpg-1"])
        placement = self._make_placement(dvs_net)
        result = build_clone_spec(spec, placement)
        backing = result.config.deviceChange[0].device.backing  # type: ignore[union-attr]
        assert backing.port.portgroupKey == "dvpg-key-42"  # type: ignore[attr-defined]

    def test_dvs_backing_switch_uuid_set(self):
        dvs_net = _make_dvs_network(key="dvpg-key-1", switch_uuid="switch-uuid-99")
        spec = DeploymentSpec(template="tmpl", name="vm", networks=["dvpg-1"])
        placement = self._make_placement(dvs_net)
        result = build_clone_spec(spec, placement)
        backing = result.config.deviceChange[0].device.backing  # type: ignore[union-attr]
        assert backing.port.switchUuid == "switch-uuid-99"  # type: ignore[attr-defined]

    def test_two_nics_dvs_and_std(self):
        """Mixed DVS + standard: two deviceChange entries with correct backing types."""
        dvs_net = _make_dvs_network(key="dvpg-key-1", switch_uuid="uuid-1")
        std_net = _make_std_network("pg-mgmt")
        spec = DeploymentSpec(template="tmpl", name="vm", networks=["dvpg-1", "pg-mgmt"])
        placement = self._make_placement(dvs_net, std_net)
        result = build_clone_spec(spec, placement)
        changes = result.config.deviceChange  # type: ignore[union-attr]
        assert len(changes) == 2
        assert isinstance(
            changes[0].device.backing,
            vim.vm.device.VirtualEthernetCard.DistributedVirtualPortBackingInfo,
        )
        assert isinstance(
            changes[1].device.backing,
            vim.vm.device.VirtualEthernetCard.NetworkBackingInfo,
        )


# ---------------------------------------------------------------------------
# deploy — end-to-end network wiring (integration)
# find_network → Placement.networks → build_clone_spec → CloneSpec NIC backings
# ---------------------------------------------------------------------------


class TestDeployIntegrationNetworkWiring:
    """Exercise the full deploy() submit path through network resolution.

    Unlike TestMultiNicCloneSpec (which calls build_clone_spec directly with a
    hand-built Placement), this drives deploy(submit=True) so that
    find_network → Placement.networks → build_clone_spec is wired end-to-end,
    asserting against the CloneSpec actually handed to template.Clone().
    """

    def _make_fake_template(self) -> MagicMock:
        vm = MagicMock()
        vm.parent = vim.Folder("group-v10")
        # A real template has no resourcePool of its own; deploy() derives the clone
        # pool from runtime.host -> parent -> resourcePool, so give the fake a real MOR.
        vm.runtime.host.parent.resourcePool = vim.ResourcePool("resgroup-fake")
        return vm

    def _make_si(self) -> MagicMock:
        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()
        return si

    def _captured_clone_spec(self, fake_template: MagicMock) -> Any:
        return fake_template.Clone.call_args.kwargs["spec"]

    def test_deploy_resolves_networks_into_clone_spec_backings(self, monkeypatch: Any):
        fake_template = self._make_fake_template()
        dvs_net = _make_dvs_network(key="dvpg-key-7", switch_uuid="switch-uuid-7")
        std_net = _make_std_network("pg-mgmt")
        net_by_name = {"dvpg-1": dvs_net, "pg-mgmt": std_net}

        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.find_network", lambda c, n: net_by_name[n])
        monkeypatch.setattr("vcenter.deploy.run_task", lambda task, *, timeout=3600.0: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", networks=["dvpg-1", "pg-mgmt"])
        deploy(self._make_si(), spec, submit=True)

        clone_spec = self._captured_clone_spec(fake_template)
        changes = clone_spec.config.deviceChange
        assert len(changes) == 2
        # NIC 0: DVS portgroup → DistributedVirtualPortBackingInfo with key + uuid
        assert isinstance(
            changes[0].device.backing,
            vim.vm.device.VirtualEthernetCard.DistributedVirtualPortBackingInfo,
        )
        assert changes[0].device.backing.port.portgroupKey == "dvpg-key-7"
        assert changes[0].device.backing.port.switchUuid == "switch-uuid-7"
        # NIC 1: standard portgroup → NetworkBackingInfo with the network name
        assert isinstance(
            changes[1].device.backing,
            vim.vm.device.VirtualEthernetCard.NetworkBackingInfo,
        )
        assert changes[1].device.backing.deviceName == "pg-mgmt"

    def test_deploy_preserves_network_order_in_clone_spec(self, monkeypatch: Any):
        fake_template = self._make_fake_template()
        net_by_name = {
            "pg-a": _make_std_network("pg-a"),
            "pg-b": _make_std_network("pg-b"),
            "pg-c": _make_std_network("pg-c"),
        }
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.find_network", lambda c, n: net_by_name[n])
        monkeypatch.setattr("vcenter.deploy.run_task", lambda task, *, timeout=3600.0: None)

        spec = DeploymentSpec(
            template="ubuntu-22.04", name="myvm", networks=["pg-a", "pg-b", "pg-c"]
        )
        deploy(self._make_si(), spec, submit=True)

        clone_spec = self._captured_clone_spec(fake_template)
        names = [c.device.backing.deviceName for c in clone_spec.config.deviceChange]
        assert names == ["pg-a", "pg-b", "pg-c"]


# ---------------------------------------------------------------------------
# DeployResult
# ---------------------------------------------------------------------------


class TestDeployResult:
    def test_is_frozen_dataclass(self):
        result = DeployResult(
            dry_run=True,
            name="myvm",
            template="ubuntu-22.04",
            folder=None,
            pool=None,
            datastore=None,
            cpus=2,
            memory_mb=2048,
            powered_on=True,
            hostname="myvm",
        )
        with pytest.raises((TypeError, AttributeError)):
            result.dry_run = False  # type: ignore[misc]

    def test_fields_accessible(self):
        result = DeployResult(
            dry_run=False,
            name="prod-vm",
            template="rhel-9",
            folder="prod-folder",
            pool="prod-pool",
            datastore="nvme-01",
            cpus=8,
            memory_mb=16384,
            powered_on=True,
            hostname="prod-vm",
        )
        assert result.dry_run is False
        assert result.name == "prod-vm"
        assert result.template == "rhel-9"
        assert result.folder == "prod-folder"
        assert result.pool == "prod-pool"
        assert result.datastore == "nvme-01"
        assert result.cpus == 8
        assert result.memory_mb == 16384
        assert result.powered_on is True
        assert result.hostname == "prod-vm"


# ---------------------------------------------------------------------------
# deploy — submit exception handlers (TOCTOU / resource / generic)
# ---------------------------------------------------------------------------


class TestDeploySubmitExceptions:
    """Drive deploy(submit=True) into the Clone exception handlers.

    Pattern: find_vm → None (pre-check passes), then Clone.side_effect raises
    a fault so WaitForTask is never reached (no need to patch it).  All fault
    objects are real vim.fault.* DataObjects, not MagicMocks.
    """

    def _make_fake_template(self) -> MagicMock:
        vm = MagicMock()
        vm.parent = vim.Folder("group-v10")
        # A real template has no resourcePool of its own; deploy() derives the clone
        # pool from runtime.host -> parent -> resourcePool, so give the fake a real MOR.
        vm.runtime.host.parent.resourcePool = vim.ResourcePool("resgroup-fake")
        return vm

    def _make_si(self) -> MagicMock:
        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()
        return si

    # ---- DuplicateName (TOCTOU race) ----------------------------------------

    def test_duplicate_name_fault_raises_value_error(self, monkeypatch: Any) -> None:
        fake_template = self._make_fake_template()
        fake_template.Clone.side_effect = vim.fault.DuplicateName()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        with pytest.raises(ValueError, match="duplicate"):
            deploy(self._make_si(), spec, submit=True)

    def test_duplicate_name_fault_message_names_vm(self, monkeypatch: Any) -> None:
        fake_template = self._make_fake_template()
        fake_template.Clone.side_effect = vim.fault.DuplicateName()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        with pytest.raises(ValueError, match="myvm"):
            deploy(self._make_si(), spec, submit=True)

    def test_duplicate_name_fault_chained_from_original(self, monkeypatch: Any) -> None:
        fault = vim.fault.DuplicateName()
        fake_template = self._make_fake_template()
        fake_template.Clone.side_effect = fault
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        with pytest.raises(ValueError) as exc_info:
            deploy(self._make_si(), spec, submit=True)
        assert exc_info.value.__cause__ is fault

    # ---- InsufficientResourcesFault -----------------------------------------

    def test_insufficient_resources_fault_raises_value_error(self, monkeypatch: Any) -> None:
        fake_template = self._make_fake_template()
        fake_template.Clone.side_effect = vim.fault.InsufficientResourcesFault()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        with pytest.raises(ValueError, match="[Ii]nsufficient"):
            deploy(self._make_si(), spec, submit=True)

    def test_insufficient_resources_fault_message_names_vm(self, monkeypatch: Any) -> None:
        fake_template = self._make_fake_template()
        fake_template.Clone.side_effect = vim.fault.InsufficientResourcesFault()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        with pytest.raises(ValueError, match="myvm"):
            deploy(self._make_si(), spec, submit=True)

    def test_insufficient_resources_fault_chained_from_original(self, monkeypatch: Any) -> None:
        fault = vim.fault.InsufficientResourcesFault()
        fake_template = self._make_fake_template()
        fake_template.Clone.side_effect = fault
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        with pytest.raises(ValueError) as exc_info:
            deploy(self._make_si(), spec, submit=True)
        assert exc_info.value.__cause__ is fault

    # ---- generic Exception ---------------------------------------------------

    def test_generic_exception_raises_value_error(self, monkeypatch: Any) -> None:
        """Any non-vim Exception falls into the bare except block → ValueError."""
        fake_template = self._make_fake_template()
        fake_template.Clone.side_effect = RuntimeError("disk I/O error")
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        with pytest.raises(ValueError, match="myvm"):
            deploy(self._make_si(), spec, submit=True)

    def test_generic_exception_message_includes_original(self, monkeypatch: Any) -> None:
        fake_template = self._make_fake_template()
        fake_template.Clone.side_effect = RuntimeError("disk I/O error")
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        with pytest.raises(ValueError, match="disk I/O error"):
            deploy(self._make_si(), spec, submit=True)

    def test_generic_exception_chained_from_original(self, monkeypatch: Any) -> None:
        original = RuntimeError("disk I/O error")
        fake_template = self._make_fake_template()
        fake_template.Clone.side_effect = original
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm")
        with pytest.raises(ValueError) as exc_info:
            deploy(self._make_si(), spec, submit=True)
        assert exc_info.value.__cause__ is original


# ---------------------------------------------------------------------------
# deploy — resolved folder branch (spec.folder resolves → Clone uses it)
# ---------------------------------------------------------------------------


class TestDeployResolvedFolder:
    """When spec.folder is set and find_folder resolves it, Clone must receive
    the resolved folder — not template.parent (the existing parent-fallback path).
    """

    def test_resolved_folder_passed_to_clone(self, monkeypatch: Any) -> None:
        fake_template = MagicMock()
        parent_folder = vim.Folder("group-v10")  # template's parent
        fake_template.parent = parent_folder
        fake_template.runtime.host.parent.resourcePool = vim.ResourcePool("resgroup-fake")

        resolved_folder = vim.Folder("group-v99")  # what find_folder returns
        assert resolved_folder is not parent_folder  # discriminating assertion

        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.find_folder", lambda c, n: resolved_folder)
        monkeypatch.setattr("vcenter.deploy.run_task", lambda task, *, timeout=3600.0: None)

        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", folder="prod")
        deploy(si, spec, submit=True)

        call_kwargs = fake_template.Clone.call_args.kwargs
        assert call_kwargs["folder"] is resolved_folder

    def test_resolved_folder_is_not_template_parent(self, monkeypatch: Any) -> None:
        fake_template = MagicMock()
        parent_folder = vim.Folder("group-v10")
        fake_template.parent = parent_folder
        fake_template.runtime.host.parent.resourcePool = vim.ResourcePool("resgroup-fake")

        resolved_folder = vim.Folder("group-v99")

        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.find_folder", lambda c, n: resolved_folder)
        monkeypatch.setattr("vcenter.deploy.run_task", lambda task, *, timeout=3600.0: None)

        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", folder="prod")
        deploy(si, spec, submit=True)

        call_kwargs = fake_template.Clone.call_args.kwargs
        assert call_kwargs["folder"] is not parent_folder

    def test_resolved_folder_dry_run_does_not_call_clone(self, monkeypatch: Any) -> None:
        """The folder resolution happens in STAGE — even a dry-run resolves it."""
        fake_template = MagicMock()
        fake_template.parent = vim.Folder("group-v10")
        fake_template.runtime.host.parent.resourcePool = vim.ResourcePool("resgroup-fake")
        resolved_folder = vim.Folder("group-v99")

        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.find_folder", lambda c, n: resolved_folder)

        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", folder="prod")
        result = deploy(si, spec, submit=False)

        fake_template.Clone.assert_not_called()
        assert result.dry_run is True


# ---------------------------------------------------------------------------
# _main CLI
# ---------------------------------------------------------------------------


def _make_cm(si: MagicMock) -> MagicMock:
    """Build a context-manager mock that yields *si* from __enter__."""
    cm = MagicMock()
    cm.__enter__ = MagicMock(return_value=si)
    cm.__exit__ = MagicMock(return_value=False)
    return cm


def _dry_result(**overrides: Any) -> DeployResult:
    defaults: dict[str, Any] = dict(
        dry_run=True,
        name="myvm",
        template="ubuntu-22.04",
        folder=None,
        pool=None,
        datastore=None,
        cpus=2,
        memory_mb=2048,
        powered_on=True,
        hostname="myvm",
    )
    defaults.update(overrides)
    return DeployResult(**defaults)


def _live_result(**overrides: Any) -> DeployResult:
    return _dry_result(dry_run=False, **overrides)


class TestMain:
    """Tests for the _main() CLI entry point."""

    # ---- dry-run default (no --submit) -------------------------------------

    def test_dry_run_default_calls_deploy_with_submit_false(self, monkeypatch: Any) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        spy = MagicMock(return_value=_dry_result())
        monkeypatch.setattr("vcenter.deploy.deploy", spy)

        _main(["--template", "ubuntu-22.04", "--name", "myvm"])

        spy.assert_called_once()
        assert spy.call_args.kwargs["submit"] is False

    def test_dry_run_default_prints_dry_run_prefix(self, monkeypatch: Any, capsys: Any) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        monkeypatch.setattr("vcenter.deploy.deploy", MagicMock(return_value=_dry_result()))

        _main(["--template", "ubuntu-22.04", "--name", "myvm"])

        out = capsys.readouterr().out
        assert "[DRY RUN]" in out

    def test_dry_run_default_returns_zero(self, monkeypatch: Any) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        monkeypatch.setattr("vcenter.deploy.deploy", MagicMock(return_value=_dry_result()))

        rc = _main(["--template", "ubuntu-22.04", "--name", "myvm"])

        assert rc == 0

    # ---- --submit flag ------------------------------------------------------

    def test_submit_flag_calls_deploy_with_submit_true(self, monkeypatch: Any) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        spy = MagicMock(return_value=_live_result())
        monkeypatch.setattr("vcenter.deploy.deploy", spy)

        _main(["--template", "ubuntu-22.04", "--name", "myvm", "--submit"])

        spy.assert_called_once()
        assert spy.call_args.kwargs["submit"] is True

    def test_submit_flag_prints_deployed_prefix(self, monkeypatch: Any, capsys: Any) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        monkeypatch.setattr("vcenter.deploy.deploy", MagicMock(return_value=_live_result()))

        _main(["--template", "ubuntu-22.04", "--name", "myvm", "--submit"])

        out = capsys.readouterr().out
        assert "[DEPLOYED]" in out

    # ---- static-IP flags thread into DeploymentSpec -------------------------

    def test_static_ip_flags_thread_into_spec(self, monkeypatch: Any) -> None:
        """--ip-cidr / --gateway / --nameserver / --no-power-on → spec fields."""
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        spy = MagicMock(return_value=_dry_result(powered_on=False))
        monkeypatch.setattr("vcenter.deploy.deploy", spy)

        _main(
            [
                "--template",
                "ubuntu-22.04",
                "--name",
                "myvm",
                "--ip-cidr",
                "192.0.2.50/24",
                "--gateway",
                "192.0.2.1",
                "--nameserver",
                "1.1.1.1",
                "--nameserver",
                "8.8.8.8",
                "--no-power-on",
            ]
        )

        spy.assert_called_once()
        passed_spec: DeploymentSpec = spy.call_args.args[1]
        assert passed_spec.ip_cidr == "192.0.2.50/24"
        assert passed_spec.gateway == "192.0.2.1"
        assert passed_spec.nameservers == ["1.1.1.1", "8.8.8.8"]
        assert passed_spec.power_on is False

    def test_nameserver_accumulates_into_list(self, monkeypatch: Any) -> None:
        """Multiple --nameserver flags accumulate into a list (action='append')."""
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        spy = MagicMock(return_value=_dry_result())
        monkeypatch.setattr("vcenter.deploy.deploy", spy)

        _main(
            [
                "--template",
                "ubuntu-22.04",
                "--name",
                "myvm",
                "--ip-cidr",
                "192.0.2.50/24",
                "--gateway",
                "192.0.2.1",
                "--nameserver",
                "1.1.1.1",
                "--nameserver",
                "8.8.8.8",
                "--nameserver",
                "9.9.9.9",
            ]
        )

        spy.assert_called_once()
        passed_spec: DeploymentSpec = spy.call_args.args[1]
        assert passed_spec.nameservers == ["1.1.1.1", "8.8.8.8", "9.9.9.9"]

    # ---- --network flag threads into DeploymentSpec -------------------------

    def test_network_flag_threads_into_spec(self, monkeypatch: Any) -> None:
        """--network (repeatable) accumulates into spec.networks list."""
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        spy = MagicMock(return_value=_dry_result())
        monkeypatch.setattr("vcenter.deploy.deploy", spy)

        _main(
            [
                "--template",
                "ubuntu-22.04",
                "--name",
                "myvm",
                "--network",
                "pg-a",
                "--network",
                "pg-b",
            ]
        )

        spy.assert_called_once()
        passed_spec: DeploymentSpec = spy.call_args.args[1]
        assert passed_spec.networks == ["pg-a", "pg-b"]

    # ---- missing --template → SystemExit ------------------------------------

    def test_missing_template_raises_system_exit(self) -> None:
        with pytest.raises(SystemExit):
            _main(["--name", "myvm"])

    # ---- CLI output includes IP when present --------------------------------

    def test_deployed_with_ip_prints_ip_in_output(self, monkeypatch: Any, capsys: Any) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        monkeypatch.setattr(
            "vcenter.deploy.deploy",
            MagicMock(return_value=_live_result(ip="192.0.2.55")),
        )

        _main(["--template", "ubuntu-22.04", "--name", "myvm", "--submit"])

        out = capsys.readouterr().out
        assert "ip=192.0.2.55" in out

    def test_dry_run_without_ip_omits_ip_in_output(self, monkeypatch: Any, capsys: Any) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        monkeypatch.setattr("vcenter.deploy.deploy", MagicMock(return_value=_dry_result()))

        _main(["--template", "ubuntu-22.04", "--name", "myvm"])

        out = capsys.readouterr().out
        assert "ip=" not in out


# ---------------------------------------------------------------------------
# --wait-ready CLI flag
# ---------------------------------------------------------------------------


class TestMainWaitReady:
    """Tests for the opt-in --wait-ready CLI dispatch in _main()."""

    def test_no_wait_ready_flag_never_calls_wait_ready(self, monkeypatch: Any) -> None:
        """Omitting --wait-ready is byte-identical to today: wait_ready() untouched."""
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        monkeypatch.setattr(
            "vcenter.deploy.deploy",
            MagicMock(return_value=_live_result(ip="192.0.2.55")),
        )
        spy = MagicMock()
        monkeypatch.setattr("vcenter.deploy.wait_ready", spy)

        rc = _main(["--template", "ubuntu-22.04", "--name", "myvm", "--submit"])

        spy.assert_not_called()
        assert rc == 0

    def test_wait_ready_with_submit_and_ip_calls_wait_ready_once(
        self, monkeypatch: Any, capsys: Any
    ) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        monkeypatch.setattr(
            "vcenter.deploy.deploy",
            MagicMock(return_value=_live_result(ip="192.0.2.55")),
        )
        spy = MagicMock(
            return_value=ReadinessResult(ReadinessState.READY, "192.0.2.55", "cloud-init completed")
        )
        monkeypatch.setattr("vcenter.deploy.wait_ready", spy)
        monkeypatch.setattr("vcenter.deploy.default_key_path", lambda: "/fake/key")

        rc = _main(
            [
                "--template",
                "ubuntu-22.04",
                "--name",
                "myvm",
                "--submit",
                "--wait-ready",
            ]
        )

        spy.assert_called_once_with("192.0.2.55", "/fake/key", timeout=300.0, poll_interval=5.0)
        out = capsys.readouterr().out
        assert "state=READY" in out
        assert rc == 0

    def test_wait_ready_without_submit_never_calls_wait_ready(self, monkeypatch: Any) -> None:
        """Dry-run preview has no IP yet — must not attempt a readiness poll."""
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        monkeypatch.setattr("vcenter.deploy.deploy", MagicMock(return_value=_dry_result()))
        spy = MagicMock()
        monkeypatch.setattr("vcenter.deploy.wait_ready", spy)

        rc = _main(["--template", "ubuntu-22.04", "--name", "myvm", "--wait-ready"])

        spy.assert_not_called()
        assert rc == 0

    def test_wait_ready_with_submit_but_no_ip_skips_without_raising(
        self, monkeypatch: Any, capsys: Any
    ) -> None:
        """IP poll degraded to None — there is nothing to check."""
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        monkeypatch.setattr(
            "vcenter.deploy.deploy",
            MagicMock(return_value=_live_result(ip=None)),
        )
        spy = MagicMock()
        monkeypatch.setattr("vcenter.deploy.wait_ready", spy)

        rc = _main(
            [
                "--template",
                "ubuntu-22.04",
                "--name",
                "myvm",
                "--submit",
                "--wait-ready",
            ]
        )

        spy.assert_not_called()
        out = capsys.readouterr().out
        assert "cannot check readiness" in out.lower() or "no ip" in out.lower()
        assert rc == 0

    def test_wait_ready_timeout_and_interval_default(self, monkeypatch: Any) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        monkeypatch.setattr(
            "vcenter.deploy.deploy",
            MagicMock(return_value=_live_result(ip="192.0.2.55")),
        )
        spy = MagicMock(
            return_value=ReadinessResult(ReadinessState.READY, "192.0.2.55", "cloud-init completed")
        )
        monkeypatch.setattr("vcenter.deploy.wait_ready", spy)
        monkeypatch.setattr("vcenter.deploy.default_key_path", lambda: "/fake/key")

        _main(
            [
                "--template",
                "ubuntu-22.04",
                "--name",
                "myvm",
                "--submit",
                "--wait-ready",
            ]
        )

        assert spy.call_args.kwargs["timeout"] == 300.0
        assert spy.call_args.kwargs["poll_interval"] == 5.0

    def test_wait_ready_timeout_and_interval_threaded_when_provided(self, monkeypatch: Any) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        monkeypatch.setattr(
            "vcenter.deploy.deploy",
            MagicMock(return_value=_live_result(ip="192.0.2.55")),
        )
        spy = MagicMock(
            return_value=ReadinessResult(ReadinessState.READY, "192.0.2.55", "cloud-init completed")
        )
        monkeypatch.setattr("vcenter.deploy.wait_ready", spy)
        monkeypatch.setattr("vcenter.deploy.default_key_path", lambda: "/fake/key")

        _main(
            [
                "--template",
                "ubuntu-22.04",
                "--name",
                "myvm",
                "--submit",
                "--wait-ready",
                "--wait-ready-timeout",
                "60",
                "--wait-ready-interval",
                "2",
            ]
        )

        assert spy.call_args.kwargs["timeout"] == 60.0
        assert spy.call_args.kwargs["poll_interval"] == 2.0

    def test_wait_ready_exit_code_ready_is_zero(self, monkeypatch: Any) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        monkeypatch.setattr(
            "vcenter.deploy.deploy",
            MagicMock(return_value=_live_result(ip="192.0.2.55")),
        )
        monkeypatch.setattr(
            "vcenter.deploy.wait_ready",
            MagicMock(
                return_value=ReadinessResult(
                    ReadinessState.READY, "192.0.2.55", "cloud-init completed"
                )
            ),
        )
        monkeypatch.setattr("vcenter.deploy.default_key_path", lambda: "/fake/key")

        rc = _main(
            [
                "--template",
                "ubuntu-22.04",
                "--name",
                "myvm",
                "--submit",
                "--wait-ready",
            ]
        )

        assert rc == 0

    def test_wait_ready_exit_code_still_booting_is_three(self, monkeypatch: Any) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        monkeypatch.setattr(
            "vcenter.deploy.deploy",
            MagicMock(return_value=_live_result(ip="192.0.2.55")),
        )
        monkeypatch.setattr(
            "vcenter.deploy.wait_ready",
            MagicMock(
                return_value=ReadinessResult(
                    ReadinessState.STILL_BOOTING, "192.0.2.55", "no successful check within 300s"
                )
            ),
        )
        monkeypatch.setattr("vcenter.deploy.default_key_path", lambda: "/fake/key")

        rc = _main(
            [
                "--template",
                "ubuntu-22.04",
                "--name",
                "myvm",
                "--submit",
                "--wait-ready",
            ]
        )

        assert rc == 3

    def test_wait_ready_exit_code_unreachable_is_four(self, monkeypatch: Any) -> None:
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        monkeypatch.setattr(
            "vcenter.deploy.deploy",
            MagicMock(return_value=_live_result(ip="192.0.2.55")),
        )
        monkeypatch.setattr(
            "vcenter.deploy.wait_ready",
            MagicMock(
                return_value=ReadinessResult(
                    ReadinessState.UNREACHABLE, "192.0.2.55", "cloud-init reported a failure"
                )
            ),
        )
        monkeypatch.setattr("vcenter.deploy.default_key_path", lambda: "/fake/key")

        rc = _main(
            [
                "--template",
                "ubuntu-22.04",
                "--name",
                "myvm",
                "--submit",
                "--wait-ready",
            ]
        )

        assert rc == 4

    def test_no_flag_dry_run_path_still_returns_zero(self, monkeypatch: Any) -> None:
        """The no-flag and dry-run paths return 0 exactly as today, regardless."""
        si = MagicMock()
        monkeypatch.setattr("vcenter.deploy.vcenter_session", lambda **kwargs: _make_cm(si))
        monkeypatch.setattr("vcenter.deploy.deploy", MagicMock(return_value=_dry_result()))

        rc = _main(["--template", "ubuntu-22.04", "--name", "myvm"])

        assert rc == 0


# ---------------------------------------------------------------------------
# DeployResult — ip field
# ---------------------------------------------------------------------------


class TestDeployResultIpField:
    def test_ip_defaults_to_none(self) -> None:
        result = DeployResult(
            dry_run=True,
            name="myvm",
            template="ubuntu-22.04",
            folder=None,
            pool=None,
            datastore=None,
            cpus=2,
            memory_mb=2048,
            powered_on=True,
            hostname="myvm",
        )
        assert result.ip is None

    def test_ip_field_stores_address(self) -> None:
        result = DeployResult(
            dry_run=False,
            name="myvm",
            template="ubuntu-22.04",
            folder=None,
            pool=None,
            datastore=None,
            cpus=2,
            memory_mb=2048,
            powered_on=True,
            hostname="myvm",
            ip="192.0.2.55",
        )
        assert result.ip == "192.0.2.55"

    def test_ip_field_is_frozen(self) -> None:
        result = DeployResult(
            dry_run=False,
            name="myvm",
            template="ubuntu-22.04",
            folder=None,
            pool=None,
            datastore=None,
            cpus=2,
            memory_mb=2048,
            powered_on=True,
            hostname="myvm",
            ip="192.0.2.55",
        )
        with pytest.raises((TypeError, AttributeError)):
            result.ip = "192.0.2.99"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# wait_for_ip
# ---------------------------------------------------------------------------


class _FakeGuest:
    """Fake guest object that returns IPs from a sequence on each .ipAddress access."""

    def __init__(self, ips: list[str | None]) -> None:
        self._iter = iter(ips)

    @property
    def ipAddress(self) -> str | None:
        return next(self._iter, None)


class TestWaitForIp:
    def test_returns_ip_immediately_when_available(self) -> None:
        vm = MagicMock()
        vm.guest.ipAddress = "192.0.2.50"
        assert wait_for_ip(vm, timeout=30) == "192.0.2.50"

    def test_returns_str_type(self) -> None:
        vm = MagicMock()
        vm.guest.ipAddress = "198.51.100.100"
        result = wait_for_ip(vm, timeout=30)
        assert isinstance(result, str)

    def test_returns_none_on_timeout(self, monkeypatch: Any) -> None:
        # deadline = 0.0 + 600; while check gets 601.0 — loop never executes
        values = iter([0.0, 601.0])
        monkeypatch.setattr(time, "monotonic", lambda: next(values))
        monkeypatch.setattr(time, "sleep", lambda _: None)

        vm = MagicMock()
        vm.guest.ipAddress = None
        assert wait_for_ip(vm, timeout=600) is None

    def test_polls_until_ip_available(self, monkeypatch: Any) -> None:
        # deadline = 0.0+30=30; while checks: 1→True, 6→True, 11→True (IP returned)
        calls = iter([0.0, 1.0, 6.0, 11.0])
        monkeypatch.setattr(time, "monotonic", lambda: next(calls))
        monkeypatch.setattr(time, "sleep", lambda _: None)

        vm = MagicMock()
        vm.guest = _FakeGuest([None, None, "192.0.2.60"])
        assert wait_for_ip(vm, timeout=30) == "192.0.2.60"

    def test_sleeps_five_seconds_between_polls(self, monkeypatch: Any) -> None:
        sleep_calls: list[float] = []
        calls = iter([0.0, 1.0, 6.0])
        monkeypatch.setattr(time, "monotonic", lambda: next(calls))
        monkeypatch.setattr(time, "sleep", lambda s: sleep_calls.append(s))

        vm = MagicMock()
        vm.guest = _FakeGuest([None, "192.0.2.12"])
        wait_for_ip(vm, timeout=30)
        assert sleep_calls == [5]


# ---------------------------------------------------------------------------
# deploy — IP discovery integration
# ---------------------------------------------------------------------------


class TestDeployIpDiscovery:
    def _make_fake_template(self) -> MagicMock:
        vm = MagicMock()
        vm.parent = vim.Folder("group-v10")
        # A real template has no resourcePool of its own; deploy() derives the clone
        # pool from runtime.host -> parent -> resourcePool, so give the fake a real MOR.
        vm.runtime.host.parent.resourcePool = vim.ResourcePool("resgroup-fake")
        return vm

    def _make_si(self) -> MagicMock:
        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()
        return si

    def test_submit_power_on_calls_wait_for_ip_with_cloned_vm(self, monkeypatch: Any) -> None:
        fake_template = self._make_fake_template()
        fake_cloned_vm = MagicMock()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr(
            "vcenter.deploy.run_task", lambda task, *, timeout=3600.0: fake_cloned_vm
        )
        wait_spy = MagicMock(return_value="192.0.2.55")
        monkeypatch.setattr("vcenter.deploy.wait_for_ip", wait_spy)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", power_on=True)
        deploy(self._make_si(), spec, submit=True)

        wait_spy.assert_called_once_with(fake_cloned_vm, timeout=600)

    def test_submit_power_off_does_not_call_wait_for_ip(self, monkeypatch: Any) -> None:
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.run_task", lambda task, *, timeout=3600.0: MagicMock())
        wait_spy = MagicMock(return_value=None)
        monkeypatch.setattr("vcenter.deploy.wait_for_ip", wait_spy)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", power_on=False)
        deploy(self._make_si(), spec, submit=True)

        wait_spy.assert_not_called()

    def test_submit_result_ip_set_from_wait_for_ip(self, monkeypatch: Any) -> None:
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.run_task", lambda task, *, timeout=3600.0: MagicMock())
        monkeypatch.setattr("vcenter.deploy.wait_for_ip", lambda vm, timeout: "192.0.2.80")

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", power_on=True)
        result = deploy(self._make_si(), spec, submit=True)

        assert result.ip == "192.0.2.80"

    def test_submit_result_ip_none_when_power_off(self, monkeypatch: Any) -> None:
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.run_task", lambda task, *, timeout=3600.0: MagicMock())

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", power_on=False)
        result = deploy(self._make_si(), spec, submit=True)

        assert result.ip is None

    def test_submit_timeout_forwarded_to_wait_for_ip(self, monkeypatch: Any) -> None:
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.run_task", lambda task, *, timeout=3600.0: MagicMock())
        wait_spy = MagicMock(return_value=None)
        monkeypatch.setattr("vcenter.deploy.wait_for_ip", wait_spy)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", power_on=True)
        deploy(self._make_si(), spec, submit=True, timeout=120)

        wait_spy.assert_called_once()
        assert wait_spy.call_args.kwargs["timeout"] == 120

    def test_submit_ip_poll_failure_warning_names_the_exception(
        self, monkeypatch: Any, caplog: Any
    ) -> None:
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.run_task", lambda task, *, timeout=3600.0: MagicMock())
        wait_spy = MagicMock(side_effect=ValueError("VM has 0 ethernet cards"))
        monkeypatch.setattr("vcenter.deploy.wait_for_ip", wait_spy)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", power_on=True)
        result = deploy(self._make_si(), spec, submit=True)

        assert result.ip is None
        assert "ValueError: VM has 0 ethernet cards" in caplog.text

    def test_dry_run_ip_is_none(self, monkeypatch: Any) -> None:
        fake_template = self._make_fake_template()
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: fake_template)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-22.04", name="myvm", power_on=True)
        result = deploy(self._make_si(), spec, submit=False)

        assert result.ip is None


# ---------------------------------------------------------------------------
# deploy uses run_task (not WaitForTask) for Clone task
# ---------------------------------------------------------------------------


def test_deploy_submit_uses_run_task_not_wait_for_task(monkeypatch: Any) -> None:
    """deploy uses run_task (not WaitForTask) for the Clone task."""
    spec = DeploymentSpec(template="tmpl", name="cc-test")
    si = MagicMock()
    si.RetrieveContent.return_value = MagicMock()

    called_with_timeout: list[float] = []

    def fake_run_task(task: object, *, timeout: float) -> MagicMock:
        called_with_timeout.append(timeout)
        return MagicMock()

    tmpl = MagicMock()
    tmpl.runtime.host.parent.resourcePool = vim.ResourcePool("resgroup-fake")
    monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: tmpl)
    monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
    monkeypatch.setattr("vcenter.deploy.find_folder", lambda c, n: MagicMock())
    monkeypatch.setattr("vcenter.deploy.find_resource_pool", lambda c, n: MagicMock())
    monkeypatch.setattr("vcenter.deploy.find_datastore", lambda c, n: MagicMock())
    monkeypatch.setattr("vcenter.deploy.find_network", lambda c, n: MagicMock())
    monkeypatch.setattr("vcenter.deploy.run_task", fake_run_task)
    # Patch wait_for_ip to not block
    monkeypatch.setattr("vcenter.deploy.wait_for_ip", lambda vm, timeout: None)

    deploy(si, spec, submit=True, clone_timeout=1234.0)
    assert 1234.0 in called_with_timeout


# ---------------------------------------------------------------------------
# deploy — resource-pool auto-derivation
# ---------------------------------------------------------------------------


class TestDeployPoolDerivation:
    """When --resource-pool is omitted, deploy() derives the clone pool from the
    template's own host/cluster (templates carry no resourcePool of their own).
    """

    def _make_si(self) -> MagicMock:
        si = MagicMock()
        si.RetrieveContent.return_value = MagicMock()
        return si

    def test_pool_derived_from_template_when_omitted(self, monkeypatch: Any) -> None:
        tmpl = MagicMock()
        tmpl.parent = vim.Folder("group-v10")
        tmpl.runtime.host.parent.resourcePool = vim.ResourcePool("resgroup-derived")
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: tmpl)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-base", name="myvm")
        result = deploy(self._make_si(), spec, submit=False)

        # _pool_label falls back to the MOR id for an unbound (test) ResourcePool.
        assert result.pool == "resgroup-derived"

    def test_explicit_pool_skips_derivation(self, monkeypatch: Any) -> None:
        tmpl = MagicMock()
        tmpl.parent = vim.Folder("group-v10")
        # No host at all — if derivation were attempted it would raise; an explicit
        # --resource-pool must short-circuit it.
        tmpl.runtime.host = None
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: tmpl)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr(
            "vcenter.deploy.find_resource_pool",
            lambda c, n: vim.ResourcePool("resgroup-explicit"),
        )

        spec = DeploymentSpec(template="ubuntu-base", name="myvm", resource_pool="prod")
        result = deploy(self._make_si(), spec, submit=False)

        assert result.pool == "resgroup-explicit"

    def test_derivation_raises_when_template_has_no_host(self, monkeypatch: Any) -> None:
        tmpl = MagicMock()
        tmpl.parent = vim.Folder("group-v10")
        tmpl.runtime.host = None
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: tmpl)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-base", name="myvm")
        with pytest.raises(ValueError, match="no runtime host"):
            deploy(self._make_si(), spec, submit=False)

    def test_derivation_raises_when_host_has_no_pool(self, monkeypatch: Any) -> None:
        tmpl = MagicMock()
        tmpl.parent = vim.Folder("group-v10")
        tmpl.runtime.host.parent.resourcePool = None
        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: tmpl)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)

        spec = DeploymentSpec(template="ubuntu-base", name="myvm")
        with pytest.raises(ValueError, match="no parent resource pool"):
            deploy(self._make_si(), spec, submit=False)


class TestAddedNicKeys:
    """Each added NIC needs its own negative temporary key (vSphere convention)."""

    def test_added_nics_get_distinct_negative_keys(self):
        spec = DeploymentSpec(template="tmpl", name="myvm")
        nets = tuple(MagicMock(spec=vim.Network) for _ in range(3))
        for i, n in enumerate(nets):
            n.name = f"pg-{i}"
        placement = Placement(folder=None, pool=None, datastore=None, networks=nets)
        changes = build_clone_spec(spec, placement).config.deviceChange  # type: ignore[union-attr]
        keys = [c.device.key for c in changes]
        assert keys == [-1, -2, -3]
