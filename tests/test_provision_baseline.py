"""Hermetic tests for vcenter.provision_baseline (staged-image discovery + spec build)."""

from __future__ import annotations

import io
import tarfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from vcenter import provision_baseline as pb

_OVF_WITH_PROPS = """<?xml version="1.0" encoding="UTF-8"?>
<Envelope xmlns="http://schemas.dmtf.org/ovf/envelope/1">
  <NetworkSection>
    <Network ovf:name="VM Network" xmlns:ovf="http://schemas.dmtf.org/ovf/envelope/1"/>
  </NetworkSection>
  <VirtualSystem>
    <ProductSection>
      <Property ovf:key="hostname" ovf:type="string"
                xmlns:ovf="http://schemas.dmtf.org/ovf/envelope/1"/>
      <Property ovf:key="public-keys" ovf:type="string"
                xmlns:ovf="http://schemas.dmtf.org/ovf/envelope/1"/>
    </ProductSection>
  </VirtualSystem>
</Envelope>
"""

_MALICIOUS_XXE_OVF = """<?xml version="1.0"?>
<!DOCTYPE Envelope [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>
<Envelope xmlns="http://schemas.dmtf.org/ovf/envelope/1">&xxe;</Envelope>
"""


def _write_ovf(tmp_path: Path, text: str = _OVF_WITH_PROPS) -> Path:
    p = tmp_path / "img.ovf"
    p.write_text(text, encoding="utf-8")
    (tmp_path / "img-disk1.vmdk").write_bytes(b"VMDKDATA")
    return p


def _write_ova(tmp_path: Path, text: str = _OVF_WITH_PROPS) -> Path:
    ova = tmp_path / "img.ova"
    with tarfile.open(ova, "w") as tf:
        for name, data in (("img.ovf", text.encode()), ("img-disk1.vmdk", b"VMDKDATA")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return ova


class TestFindStagedImage:
    def test_no_image_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="No .ova/.ovf staged"):
            pb.find_staged_image(tmp_path)

    def test_single_ova_found(self, tmp_path):
        ova = _write_ova(tmp_path)
        assert pb.find_staged_image(tmp_path) == ova

    def test_single_ovf_found(self, tmp_path):
        ovf = _write_ovf(tmp_path)
        assert pb.find_staged_image(tmp_path) == ovf

    def test_multiple_images_rejected(self, tmp_path):
        _write_ova(tmp_path)
        (tmp_path / "other.ova").write_bytes(b"x")
        with pytest.raises(ValueError, match="Multiple staged images"):
            pb.find_staged_image(tmp_path)


class TestDiscoverPropertyKeys:
    def test_ovf_properties_discovered(self, tmp_path):
        ovf = _write_ovf(tmp_path)
        assert pb.discover_property_keys(ovf) == ["hostname", "public-keys"]

    def test_ova_properties_discovered(self, tmp_path):
        ova = _write_ova(tmp_path)
        assert pb.discover_property_keys(ova) == ["hostname", "public-keys"]

    def test_malformed_descriptor_returns_empty(self, tmp_path):
        ovf = _write_ovf(tmp_path, text="<not-xml")
        assert pb.discover_property_keys(ovf) == []

    def test_xxe_entity_not_expanded(self, tmp_path):
        """defusedxml must reject the DOCTYPE/entity rather than resolve it."""
        ovf = _write_ovf(tmp_path, text=_MALICIOUS_XXE_OVF)
        # defusedxml raises on a DOCTYPE declaration; discover_property_keys treats
        # any parse failure as "no properties" rather than propagating.
        assert pb.discover_property_keys(ovf) == []


class TestParseOvfProperty:
    def test_valid_pair(self):
        assert pb._parse_ovf_property("hostname=ubuntu-base") == ("hostname", "ubuntu-base")

    def test_value_with_equals_sign(self):
        assert pb._parse_ovf_property("user-data=a=b=c") == ("user-data", "a=b=c")

    def test_missing_equals_rejected(self):
        import argparse

        with pytest.raises(argparse.ArgumentTypeError):
            pb._parse_ovf_property("no-equals-here")


class TestMainCliFlags:
    """Regression: --submit was referenced via getattr(args, "submit", False) without
    ever being registered as an argparse argument, so it silently always resolved to
    dry-run -- argparse rejects unknown flags loudly, but only if something actually
    tries to parse them. Parametrizing over the required flags this module must accept
    catches a dropped flag the same way a missing accepted-arg would, by actually
    parsing each one (not inspecting argparse's private internals).
    """

    @pytest.mark.parametrize(
        ("argv", "attr", "expected"),
        [
            (["--submit"], "submit", True),
            (["--json"], "as_json", True),
            (["--name", "custom"], "name", "custom"),
            (["--datastore", "ds1"], "datastore", "ds1"),
            (["--resource-pool", "rp1"], "resource_pool", "rp1"),
            (["--portgroup", "pg1"], "portgroup", "pg1"),
            (["--ovf-property", "k=v"], "ovf_property", [("k", "v")]),
            (["--role", "ro"], "role", "ro"),
            (["--ro"], "ro_preflight", True),
        ],
    )
    def test_flag_registered(self, argv, attr, expected):
        args = pb._build_arg_parser().parse_args(argv)
        assert getattr(args, attr) == expected


class TestBuildSpec:
    def test_ova_spec_has_network_mapping(self, tmp_path):
        ova = _write_ova(tmp_path)
        spec = pb._build_spec(
            image=ova,
            name="ubuntu-base",
            datastore="ds1",
            resource_pool="rp1",
            network_portgroup="pg-infra-example",
            ovf_properties={"hostname": "ubuntu-base"},
        )
        assert spec.name == "ubuntu-base"
        assert spec.source.kind == "ova"
        assert spec.source.network_mapping == {"VM Network": "pg-infra-example"}
        assert spec.source.ovf_properties == {"hostname": "ubuntu-base"}

    def test_ovf_spec_kind(self, tmp_path):
        ovf = _write_ovf(tmp_path)
        spec = pb._build_spec(
            image=ovf,
            name="ubuntu-base",
            datastore="ds1",
            resource_pool="rp1",
            network_portgroup=None,
            ovf_properties={},
        )
        assert spec.source.kind == "ovf"
        assert spec.source.network_mapping == {}

    @pytest.mark.parametrize(
        "text",
        [
            "<not-xml",
            '<Envelope xmlns="http://schemas.dmtf.org/ovf/envelope/1"><Network/></Envelope>',
        ],
        ids=["unparseable", "unnamed-network"],
    )
    def test_no_named_network_maps_nothing(self, tmp_path, text):
        spec = pb._build_spec(
            image=_write_ovf(tmp_path, text=text),
            name="ubuntu-base",
            datastore="ds1",
            resource_pool="rp1",
            network_portgroup="pg-infra-example",
            ovf_properties={},
        )
        assert spec.source.kind == "ovf"
        assert spec.source.network_mapping == {}


def test_ova_whose_descriptor_is_not_a_file_is_refused(tmp_path):
    ova = tmp_path / "img.ova"
    with tarfile.open(ova, "w") as tf:
        member = tarfile.TarInfo("img.ovf")
        member.type = tarfile.DIRTYPE
        tf.addfile(member)

    with pytest.raises(ValueError, match="no readable .ovf descriptor"):
        pb.discover_property_keys(ova)


class TestMain:
    """`_main` end to end, with the session and the import replaced."""

    @pytest.fixture
    def run(self, tmp_path, monkeypatch):
        image = _write_ovf(tmp_path)
        calls: list[tuple[str, Any]] = []

        def session(**kwargs):
            calls.append(("role", kwargs["role"]))
            return nullcontext("si")

        def provision(si, spec, *, submit):
            calls.append(("provision", (si, spec, submit)))

        monkeypatch.setattr(pb, "find_staged_image", lambda: image)
        monkeypatch.setattr(pb, "vcenter_session", session)
        monkeypatch.setattr(pb, "provision_ovf", provision)

        def _run(argv, *, datastore="ds-env", resource_pool="rp-env", portgroup="pg-env"):
            settings = SimpleNamespace(
                default_datastore=datastore,
                default_resource_pool=resource_pool,
                default_portgroup=portgroup,
            )
            monkeypatch.setattr(pb, "load_settings", lambda: settings)
            assert pb._main(argv) == 0
            (_, role), (_, (si, spec, submit)) = calls
            assert si == "si"
            return role, spec, submit

        _run.calls = calls
        return _run

    def test_dry_run_takes_placement_from_the_settings(self, run, capsys):
        role, spec, submit = run(["--ovf-property", "hostname=base"])

        assert (role, submit) == ("rw", False)
        assert (spec.name, spec.datastore, spec.resource_pool) == (
            "ubuntu-base",
            "ds-env",
            "rp-env",
        )
        assert spec.source.network_mapping == {"VM Network": "pg-env"}
        assert spec.source.ovf_properties == {"hostname": "base"}
        assert "declares OVF properties: hostname, public-keys" in capsys.readouterr().out

    def test_submit_and_flags_override_the_settings(self, run):
        _, spec, submit = run(
            ["--submit", "--datastore", "ds1", "--resource-pool", "rp1", "--portgroup", "pg1"]
        )

        assert submit is True
        assert (spec.datastore, spec.resource_pool) == ("ds1", "rp1")
        assert spec.source.network_mapping == {"VM Network": "pg1"}

    def test_read_only_preflight_never_submits(self, run, capsys):
        role, _, submit = run(["--submit", "--ro"])

        assert (role, submit) == ("ro", False)
        assert "[PREFLIGHT]" in capsys.readouterr().out

    def test_read_only_preflight_banner_is_left_out_of_json_output(self, run, capsys):
        role, _, submit = run(["--ro", "--json"])

        assert (role, submit) == ("ro", False)
        assert "[PREFLIGHT]" not in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("missing", "message"),
        [("datastore", "No datastore"), ("resource_pool", "No resource pool")],
    )
    def test_missing_placement_stops_before_connecting(self, run, missing, message):
        with pytest.raises(SystemExit, match=message):
            run([], **{missing: None})
        assert run.calls == []
