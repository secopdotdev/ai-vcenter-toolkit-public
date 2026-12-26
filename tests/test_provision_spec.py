"""Hermetic tests for vcenter.provision.spec — TOML load + validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from vcenter.provision.spec import (
    CloneSource,
    DiskSpec,
    IsoSource,
    NicSpec,
    OvaSource,
    OvfSource,
    VmSpec,
    load_spec,
)

ISO_SRC: dict[str, Any] = {"kind": "iso", "iso_path": "[ds1] x.iso"}


def vm(**fields: Any) -> VmSpec:
    """Build a VmSpec from a dict (the TOML-coercion path) with sane defaults."""
    data: dict[str, Any] = {"name": "vm", "source": ISO_SRC}
    data.update(fields)
    return VmSpec.model_validate(data)


# ---------------------------------------------------------------------------
# Source discriminated union
# ---------------------------------------------------------------------------


class TestSourceUnion:
    def test_clone_kind_dispatches_to_clone_source(self):
        spec = vm(source={"kind": "clone", "template": "ubuntu-tmpl"})
        assert isinstance(spec.source, CloneSource)
        assert spec.source.template == "ubuntu-tmpl"

    def test_iso_kind_dispatches_to_iso_source(self):
        spec = vm(source={"kind": "iso", "iso_path": "[ds1] x.iso"})
        assert isinstance(spec.source, IsoSource)
        assert spec.source.iso_path == "[ds1] x.iso"

    def test_ovf_and_ova_kinds_dispatch(self):
        ovf = vm(source={"kind": "ovf", "path": "/a.ovf"})
        ova = vm(source={"kind": "ova", "path": "/a.ova"})
        assert isinstance(ovf.source, OvfSource) and not isinstance(ovf.source, OvaSource)
        assert isinstance(ova.source, OvaSource)

    def test_unknown_kind_rejected(self):
        with pytest.raises(ValidationError):
            vm(source={"kind": "magic"})

    def test_missing_source_rejected(self):
        with pytest.raises(ValidationError):
            VmSpec.model_validate({"name": "vm"})

    def test_clone_missing_template_rejected(self):
        with pytest.raises(ValidationError):
            vm(source={"kind": "clone"})


# ---------------------------------------------------------------------------
# VmSpec hardware block + invariants
# ---------------------------------------------------------------------------


class TestVmSpec:
    def test_defaults(self):
        spec = vm()
        assert spec.guest_id == "otherGuest64"
        assert spec.cpu == 2
        assert spec.cores_per_socket == 1
        assert spec.memory_mb == 2048
        assert spec.firmware == "efi"
        assert spec.efi_secure_boot is False
        assert spec.nested_hv is False
        assert spec.disks == [] and spec.nics == []
        assert spec.power_on is True
        assert spec.folder is None

    def test_frozen_rejects_assignment(self):
        spec = vm()
        with pytest.raises((ValidationError, TypeError)):
            spec.cpu = 4

    def test_extra_keys_forbidden(self):
        with pytest.raises(ValidationError):
            vm(bogus=1)

    def test_secure_boot_requires_efi(self):
        with pytest.raises(ValidationError, match="efi_secure_boot"):
            vm(firmware="bios", efi_secure_boot=True)

    def test_secure_boot_with_efi_ok(self):
        assert vm(firmware="efi", efi_secure_boot=True).efi_secure_boot is True

    def test_cores_per_socket_must_divide_cpu(self):
        with pytest.raises(ValidationError, match="multiple of cores_per_socket"):
            vm(cpu=3, cores_per_socket=2)

    def test_cores_per_socket_divides_cpu_ok(self):
        assert vm(cpu=4, cores_per_socket=2).cpu == 4

    def test_zero_cpu_rejected(self):
        with pytest.raises(ValidationError):
            vm(cpu=0)

    def test_disks_and_nics_parsed(self):
        spec = vm(
            disks=[
                {"size_gb": 40},
                {
                    "size_gb": 10,
                    "provisioning": "thick_eager",
                    "datastore": "ds2",
                    "unit_number": 1,
                },
            ],
            nics=[{"portgroup": "VM Network"}, {"portgroup": "pg-web", "adapter_type": "e1000e"}],
        )
        assert [d.size_gb for d in spec.disks] == [40, 10]
        assert spec.disks[1].provisioning == "thick_eager"
        assert spec.disks[1].datastore == "ds2"
        assert spec.nics[0].adapter_type == "vmxnet3"
        assert spec.nics[1].adapter_type == "e1000e"

    def test_all_four_controller_types_ok(self):
        spec = vm(
            disks=[
                {"size_gb": 10, "controller": "paravirtual"},
                {"size_gb": 10, "controller": "lsilogicsas"},
                {"size_gb": 10, "controller": "nvme"},
                {"size_gb": 10, "controller": "sata"},
            ]
        )
        assert len(spec.disks) == 4

    def test_guest_inject_true_with_ovf_properties_warns(self, caplog: pytest.LogCaptureFixture):
        with caplog.at_level("WARNING", logger="vcenter.provision.spec"):
            spec = vm(
                guest_inject=True,
                source={
                    "kind": "ovf",
                    "path": "/a.ovf",
                    "ovf_properties": {"guestinfo.hostname": "vm"},
                },
            )
        assert spec.guest_inject is True
        assert any("guest_inject=true" in rec.message for rec in caplog.records)

    def test_guest_inject_false_with_ovf_properties_does_not_warn(
        self, caplog: pytest.LogCaptureFixture
    ):
        """guest_inject=false + populated ovf_properties is the documented-working
        manual-injection pattern and must NOT warn."""
        with caplog.at_level("WARNING", logger="vcenter.provision.spec"):
            spec = vm(
                guest_inject=False,
                source={
                    "kind": "ovf",
                    "path": "/a.ovf",
                    "ovf_properties": {"guestinfo.hostname": "vm"},
                },
            )
        assert spec.guest_inject is False
        assert not any("guest_inject=true" in rec.message for rec in caplog.records)
        assert len(caplog.records) == 0


class TestDiskNicSubSpecs:
    def test_disk_size_must_be_positive(self):
        with pytest.raises(ValidationError):
            DiskSpec.model_validate({"size_gb": 0})

    def test_disk_unknown_controller_rejected(self):
        with pytest.raises(ValidationError):
            DiskSpec.model_validate({"size_gb": 10, "controller": "floppy"})

    def test_nic_requires_portgroup(self):
        with pytest.raises(ValidationError):
            NicSpec.model_validate({})


# ---------------------------------------------------------------------------
# load_spec (TOML)
# ---------------------------------------------------------------------------


class TestLoadSpec:
    def test_loads_valid_toml(self, tmp_path: Path):
        p = tmp_path / "vm.toml"
        p.write_text(
            """
name = "my-ubuntu"
guest_id = "ubuntu64Guest"
cpu = 4
cores_per_socket = 2
memory_mb = 8192
firmware = "efi"

[source]
kind = "iso"
iso_path = "[ds1] iso/ubuntu.iso"

[[disks]]
size_gb = 80
provisioning = "thin"

[[nics]]
portgroup = "VM Network"
adapter_type = "vmxnet3"
""",
            encoding="utf-8",
        )
        spec = load_spec(p)
        assert spec.name == "my-ubuntu"
        assert spec.cpu == 4 and spec.cores_per_socket == 2
        assert isinstance(spec.source, IsoSource)
        assert spec.disks[0].size_gb == 80
        assert spec.nics[0].portgroup == "VM Network"

    def test_accepts_str_path(self, tmp_path: Path):
        p = tmp_path / "vm.toml"
        p.write_text('name = "v"\n[source]\nkind = "clone"\ntemplate = "t"\n', encoding="utf-8")
        spec = load_spec(str(p))
        assert isinstance(spec.source, CloneSource)

    def test_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load_spec(tmp_path / "nope.toml")

    def test_invalid_toml_raises_valueerror(self, tmp_path: Path):
        p = tmp_path / "bad.toml"
        p.write_text("name = = =\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid TOML"):
            load_spec(p)

    def test_schema_violation_raises_validationerror(self, tmp_path: Path):
        p = tmp_path / "bad.toml"
        p.write_text(
            'name = "v"\nfirmware = "bios"\nefi_secure_boot = true\n'
            '[source]\nkind = "iso"\niso_path = "[ds] x.iso"\n',
            encoding="utf-8",
        )
        with pytest.raises(ValidationError):
            load_spec(p)


# ---------------------------------------------------------------------------
# CloneSource static-IP fields
# ---------------------------------------------------------------------------


class TestCloneSourceStaticIP:
    def test_accepts_all_static_ip_fields(self):
        src = CloneSource.model_validate(
            {
                "kind": "clone",
                "template": "ubuntu-tmpl",
                "hostname": "app-01",
                "ip_cidr": "192.0.2.80/24",
                "gateway": "192.0.2.1",
                "nameservers": ["192.0.2.1", "1.1.1.1"],
            }
        )
        assert src.hostname == "app-01"
        assert src.ip_cidr == "192.0.2.80/24"
        assert src.gateway == "192.0.2.1"
        assert src.nameservers == ["192.0.2.1", "1.1.1.1"]

    def test_static_ip_fields_default_to_none_and_empty_list(self):
        src = CloneSource.model_validate({"kind": "clone", "template": "t"})
        assert src.hostname is None
        assert src.ip_cidr is None
        assert src.gateway is None
        assert src.nameservers == []

    def test_unknown_key_still_rejected(self):
        with pytest.raises(ValidationError):
            CloneSource.model_validate({"kind": "clone", "template": "t", "bogus_field": True})


# ---------------------------------------------------------------------------
# VmSpec.guest_inject
# ---------------------------------------------------------------------------


class TestGuestInject:
    def test_defaults_true(self):
        spec = vm(source={"kind": "iso", "iso_path": "[ds1] x.iso"})
        assert spec.guest_inject is True

    @pytest.mark.parametrize(
        "source",
        [
            {"kind": "clone", "template": "t"},
            {"kind": "iso", "iso_path": "[ds1] x.iso"},
            {"kind": "ovf", "path": "/a.ovf"},
            {"kind": "ova", "path": "/a.ova"},
        ],
    )
    def test_overridable_false_across_all_source_kinds(self, source):
        spec = vm(source=source, guest_inject=False)
        assert spec.guest_inject is False


# ---------------------------------------------------------------------------
# Disk slot collisions
# ---------------------------------------------------------------------------


class TestDiskUnitNumber:
    def test_unit_number_collision_on_one_controller_rejected(self):
        with pytest.raises(ValidationError, match="unit_number"):
            vm(disks=[{"size_gb": 40}, {"size_gb": 10}])

    def test_unit_number_reused_on_another_controller_accepted(self):
        spec = vm(disks=[{"size_gb": 40}, {"size_gb": 10, "controller": "nvme"}])
        assert [d.unit_number for d in spec.disks] == [0, 0]

    def test_unit_number_shipped_specs_still_load(self):
        root = Path(__file__).resolve().parent.parent
        shipped = [
            *root.glob("vm-*.example.toml"),
            *root.glob("vcenter/examples/**/*.toml"),
        ]
        assert shipped
        for path in shipped:
            load_spec(path)
