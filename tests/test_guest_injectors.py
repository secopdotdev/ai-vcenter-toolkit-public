"""Tests for `vcenter.guest.injectors` — pure dispatch/probe layer, no vCenter I/O."""

from __future__ import annotations

import base64

from vcenter.guest import injectors as inj
from vcenter.guest.inject import GuestPlan

# ---------------------------------------------------------------------------
# Fixtures (mirror tests/test_provision_baseline.py's shape verbatim)
# ---------------------------------------------------------------------------

_OVF_WITH_GUESTINFO_USERDATA = """<?xml version="1.0" encoding="UTF-8"?>
<Envelope xmlns="http://schemas.dmtf.org/ovf/envelope/1">
  <VirtualSystem>
    <VirtualHardwareSection ovf:transport="com.vmware.guestInfo"
                             xmlns:ovf="http://schemas.dmtf.org/ovf/envelope/1">
      <Info>Virtual Hardware Requirements</Info>
    </VirtualHardwareSection>
    <ProductSection>
      <Property ovf:key="guestinfo.userdata" ovf:type="string"
                xmlns:ovf="http://schemas.dmtf.org/ovf/envelope/1"/>
      <Property ovf:key="guestinfo.userdata.encoding" ovf:type="string" ovf:value="base64"
                xmlns:ovf="http://schemas.dmtf.org/ovf/envelope/1"/>
    </ProductSection>
  </VirtualSystem>
</Envelope>
"""

_OVF_WITHOUT_GUESTINFO = """<?xml version="1.0" encoding="UTF-8"?>
<Envelope xmlns="http://schemas.dmtf.org/ovf/envelope/1">
  <VirtualSystem>
    <ProductSection>
      <Property ovf:key="hostname" ovf:type="string"
                xmlns:ovf="http://schemas.dmtf.org/ovf/envelope/1"/>
    </ProductSection>
  </VirtualSystem>
</Envelope>
"""

_MALICIOUS_XXE_OVF = """<?xml version="1.0"?>
<!DOCTYPE Envelope [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>
<Envelope xmlns="http://schemas.dmtf.org/ovf/envelope/1">&xxe;</Envelope>
"""


# ---------------------------------------------------------------------------
# detect_guestinfo_support() + build_guestinfo_extra_config()
# ---------------------------------------------------------------------------


class TestDetectGuestinfoSupport:
    def test_detects_declared_guestinfo_userdata(self):
        assert inj.detect_guestinfo_support(_OVF_WITH_GUESTINFO_USERDATA) is True

    def test_absent_when_not_declared(self):
        assert inj.detect_guestinfo_support(_OVF_WITHOUT_GUESTINFO) is False

    def test_metadata_key_not_required(self):
        """guestinfo.userdata alone is sufficient; metadata is NOT required."""
        descriptor = """<?xml version="1.0" encoding="UTF-8"?>
<Envelope xmlns="http://schemas.dmtf.org/ovf/envelope/1">
  <VirtualSystem>
    <ProductSection>
      <Property ovf:key="guestinfo.userdata" ovf:type="string"
                xmlns:ovf="http://schemas.dmtf.org/ovf/envelope/1"/>
    </ProductSection>
  </VirtualSystem>
</Envelope>
"""
        assert inj.detect_guestinfo_support(descriptor) is True

    def test_malformed_descriptor_fails_closed(self):
        assert inj.detect_guestinfo_support("<not-xml") is False

    def test_xxe_entity_not_expanded(self):
        """defusedxml must reject the DOCTYPE/entity rather than resolve it (fails closed)."""
        assert inj.detect_guestinfo_support(_MALICIOUS_XXE_OVF) is False


class TestBuildGuestinfoExtraConfig:
    def test_build_guestinfo_extra_config_four_keys(self):
        userdata_text = "#cloud-config\nhostname: test-vm\n"
        result = inj.build_guestinfo_extra_config("test-vm", userdata_text)

        assert len(result) == 4
        keys = {ov.key for ov in result}
        assert keys == {
            "guestinfo.metadata",
            "guestinfo.metadata.encoding",
            "guestinfo.userdata",
            "guestinfo.userdata.encoding",
        }

        by_key = {ov.key: ov.value for ov in result}
        assert by_key["guestinfo.metadata.encoding"] == "base64"
        assert by_key["guestinfo.userdata.encoding"] == "base64"

        userdata_value = by_key["guestinfo.userdata"]
        assert isinstance(userdata_value, str)
        decoded_userdata = base64.b64decode(userdata_value).decode()
        assert decoded_userdata == userdata_text


# ---------------------------------------------------------------------------
# InjectionArtifact union + Protocol + CloudInitInjector/NullInjector +
# select_injector()
# ---------------------------------------------------------------------------


class TestInjectionArtifactUnion:
    def test_injection_artifact_discriminates_by_kind(self):
        from pydantic import TypeAdapter

        adapter = TypeAdapter(inj.InjectionArtifact)

        cloud_init = adapter.validate_python(
            {"kind": "cloud_init", "username": "devops", "password_hash": "$6$..."}
        )
        assert isinstance(cloud_init, inj.CloudInitArtifact)

        skipped = adapter.validate_python({"kind": "skipped", "reason": "x"})
        assert isinstance(skipped, inj.SkippedArtifact)

        seed_iso = adapter.validate_python({"kind": "seed_iso", "iso_path": "[ds1] x.iso"})
        assert isinstance(seed_iso, inj.SeedIsoArtifact)

    def test_cloud_init_artifact_carries_no_plaintext(self):
        """Value-safety guard: the field set must be exactly {kind, username, password_hash}."""
        assert set(inj.CloudInitArtifact.model_fields) == {
            "kind",
            "username",
            "password_hash",
        }


class TestCloudInitInjector:
    def test_returns_artifact_when_enabled_and_supported(self):
        plan = GuestPlan(
            enabled=True,
            username="devops",
            pubkey="ssh-ed25519 AAAA... test",
            password_hash="$6$h",
        )
        artifact = inj.CloudInitInjector().inject(plan, guestinfo_supported=True)

        assert isinstance(artifact, inj.CloudInitArtifact)
        assert artifact.username == "devops"
        assert artifact.password_hash == "$6$h"

    def test_skips_when_probe_false(self):
        plan = GuestPlan(
            enabled=True,
            username="devops",
            pubkey="ssh-ed25519 AAAA... test",
            password_hash="$6$h",
        )
        artifact = inj.CloudInitInjector().inject(plan, guestinfo_supported=False)

        assert isinstance(artifact, inj.SkippedArtifact)
        assert "guestinfo.userdata" in artifact.reason
        assert "unconfirmed" in artifact.reason

    def test_skips_when_plan_disabled(self):
        plan = GuestPlan(enabled=False, username="devops", pubkey=None, password_hash=None)
        artifact = inj.CloudInitInjector().inject(plan, guestinfo_supported=True)

        assert isinstance(artifact, inj.SkippedArtifact)
        assert "guest_inject" in artifact.reason or "VCENTER_GUEST_INJECT" in artifact.reason


class TestNullInjector:
    def test_always_skips(self):
        plan = GuestPlan(
            enabled=True,
            username="devops",
            pubkey="ssh-ed25519 AAAA... test",
            password_hash="$6$h",
        )
        artifact = inj.NullInjector().inject(plan, guestinfo_supported=True)

        assert isinstance(artifact, inj.SkippedArtifact)
        assert "iso" in artifact.reason


class TestSelectInjector:
    def test_ovf_and_ova_get_cloudinit(self):
        assert isinstance(inj.select_injector("ovf"), inj.CloudInitInjector)
        assert isinstance(inj.select_injector("ova"), inj.CloudInitInjector)

    def test_iso_gets_null(self):
        """iso must route to NullInjector — never a silent gap or raise."""
        assert isinstance(inj.select_injector("iso"), inj.NullInjector)


class TestInjectorsNeverPrint:
    def test_injectors_never_print(self, capsys):
        plan = GuestPlan(
            enabled=True,
            username="devops",
            pubkey="ssh-ed25519 AAAA... test",
            password_hash="$6$h",
        )
        inj.CloudInitInjector().inject(plan, guestinfo_supported=True)
        inj.CloudInitInjector().inject(plan, guestinfo_supported=False)
        inj.NullInjector().inject(plan, guestinfo_supported=True)

        captured = capsys.readouterr()
        assert captured.out == ""
