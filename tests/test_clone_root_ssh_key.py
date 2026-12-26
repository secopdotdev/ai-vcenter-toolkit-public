# pyright: reportCallIssue=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
"""``root_ssh_key = true``: the spec field reaches build_guest_userdata via the clone flow."""

from __future__ import annotations

import base64
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from tests.test_multinic_onboard import _guestinfo
from tests.test_provision_clone import _clone_spec, _std_net, _template_card, _template_disk, _World
from vcenter.deploy import DeploymentSpec, build_cloud_init_extra_config
from vcenter.guest.inject import GuestPlan
from vcenter.provision import clone

_PUB = "ssh-ed25519 AAAAC3 example-key"


def _userdata(extra: Any) -> dict[str, Any]:
    raw = _guestinfo(extra, "guestinfo.userdata")
    assert raw is not None
    return yaml.safe_load(base64.b64decode(raw).decode())


def _dspec(**kw: Any) -> DeploymentSpec:
    return DeploymentSpec(template="t", name="x", guest_ssh_pubkey=_PUB, **kw)


class TestDeploymentSpec:
    def test_default_off_and_root_is_not_touched(self):
        ud = _userdata(build_cloud_init_extra_config(_dspec()))
        assert not any(isinstance(u, dict) and u.get("name") == "root" for u in ud["users"])
        assert "disable_root" not in ud

    def test_on_gives_root_the_guest_key_and_the_sshd_dropin(self):
        ud = _userdata(build_cloud_init_extra_config(_dspec(root_ssh_key=True)))
        root = next(u for u in ud["users"] if isinstance(u, dict) and u["name"] == "root")
        assert root["ssh_authorized_keys"] == [_PUB]
        assert ud["disable_root"] is False
        assert ud["ssh_pwauth"] is False
        assert "PermitRootLogin prohibit-password" in ud["write_files"][0]["content"]

    def test_root_key_without_an_injected_pubkey_is_rejected(self):
        with pytest.raises(ValueError, match="root_ssh_key"):
            DeploymentSpec(template="t", name="x", root_ssh_key=True)


class TestVmSpec:
    def test_default_false(self):
        assert _clone_spec().root_ssh_key is False

    def test_needs_guest_inject(self):
        with pytest.raises(ValidationError, match="guest_inject"):
            _clone_spec(root_ssh_key=True, guest_inject=False)

    def test_clone_only(self):
        with pytest.raises(ValidationError, match="root_ssh_key"):
            _clone_spec(root_ssh_key=True, source={"kind": "iso", "iso_path": "[d] x.iso"})


def test_provision_clone_passes_the_flag_into_the_userdata(monkeypatch):
    from tests.test_provision_clone import _fake_template

    template = _fake_template([_template_disk(), _template_card()])
    world = _World(monkeypatch, template, [_std_net("VM Network")])
    monkeypatch.setattr(
        clone.inject,
        "prepare",
        lambda enabled, *, submit: (
            GuestPlan(True, "devops", _PUB, None),
            None,
        ),
    )
    clone.provision_clone(world.si, _clone_spec(root_ssh_key=True), submit=True)

    ud = _userdata(world.clone_spec().config.extraConfig)
    assert any(isinstance(u, dict) and u["name"] == "root" for u in ud["users"])
