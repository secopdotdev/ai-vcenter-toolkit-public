# pyright: reportCallIssue=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
"""Clone-spec ``extra_config`` / ``extra_config_files``: user keys ride into the CloneSpec's
extraConfig next to the four cloud-init keys; file contents are read at build time and never
printed."""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError
from pyVmomi import vim

from tests.test_multinic_onboard import _MAC_A, _MAC_B, _MultiWorld
from tests.test_provision_clone import _clone_spec, _std_net
from vcenter.deploy import (
    DeploymentSpec,
    Placement,
    build_clone_spec,
    build_user_extra_config,
)
from vcenter.provision import clone
from vcenter.provision.spec import load_spec

_CLOUD_INIT_KEYS = {
    "guestinfo.metadata",
    "guestinfo.metadata.encoding",
    "guestinfo.userdata",
    "guestinfo.userdata.encoding",
}
_SECRET = b"machine:\n  token: s3cr3t-token-value\n"


def _build(**kw: Any) -> Any:
    return build_clone_spec(
        DeploymentSpec(template="t", name="x", **kw),
        Placement(folder=None, pool=None, datastore=None),
    ).config


def _source(**extra: Any) -> dict[str, Any]:
    return {"kind": "clone", "template": "talos-tmpl", **extra}


def test_literal_and_file_keys_land_in_clone_extraconfig(tmp_path: Path) -> None:
    """cloud_init false (a Talos node): only the caller's keys are written."""
    node = tmp_path / "node.yaml"
    node.write_bytes(_SECRET)
    cfg = _build(
        cloud_init=False,
        extra_config={"disk.enableUUID": "1"},
        extra_config_files={"guestinfo.talos.config": str(node)},
    )
    assert all(isinstance(o, vim.option.OptionValue) for o in cfg.extraConfig)
    by_key = {o.key: o.value for o in cfg.extraConfig}
    assert by_key["disk.enableUUID"] == "1"
    assert base64.b64decode(str(by_key["guestinfo.talos.config"])) == _SECRET
    assert not _CLOUD_INIT_KEYS & set(by_key)
    assert len(cfg.extraConfig) == 2


def test_cloud_init_default_keeps_the_four_keys_next_to_user_keys() -> None:
    """Default cloud_init=True: extra_config alone (no hostname/ip/userdata) still gets the keys."""
    cfg = _build(extra_config={"disk.enableUUID": "1"})
    assert _CLOUD_INIT_KEYS <= {o.key for o in cfg.extraConfig}
    assert len(cfg.extraConfig) == 5


def test_cloud_init_false_skips_keys_even_with_hostname() -> None:
    cfg = _build(cloud_init=False, hostname="node1", extra_config={"disk.enableUUID": "1"})
    assert [o.key for o in cfg.extraConfig] == ["disk.enableUUID"]


def test_clone_source_cloud_init_flows_through_provision_clone() -> None:
    from vcenter.provision.spec import CloneSource

    assert CloneSource(kind="clone", template="t").cloud_init is True
    assert CloneSource(kind="clone", template="t", cloud_init=False).cloud_init is False
    spec = load_spec(
        Path(__file__).resolve().parent.parent / "vcenter/examples/talos/talos-node.example.toml"
    )
    assert isinstance(spec.source, CloneSource)
    assert spec.source.cloud_init is False


def test_no_fields_keeps_exactly_the_four_cloud_init_keys() -> None:
    cfg = _build()
    assert {o.key for o in cfg.extraConfig} == _CLOUD_INIT_KEYS
    assert len(cfg.extraConfig) == 4


def test_builder_returns_empty_list_without_fields() -> None:
    assert build_user_extra_config(DeploymentSpec(template="t", name="x")) == []


@pytest.mark.parametrize(
    "key", ["guestinfo.userdata", "guestinfo.userdata.encoding", "guestinfo.metadata"]
)
def test_reserved_cloud_init_keys_rejected(key: str) -> None:
    with pytest.raises(ValidationError, match="cloud-init"):
        _clone_spec(source=_source(extra_config={key: "x"}))
    with pytest.raises(ValidationError, match="cloud-init"):
        _clone_spec(source=_source(extra_config_files={key: "/f"}))


def test_key_in_both_maps_rejected() -> None:
    with pytest.raises(ValidationError, match="both"):
        _clone_spec(source=_source(extra_config={"k": "1"}, extra_config_files={"k": "/f"}))


@pytest.mark.parametrize("field", ["extra_config", "extra_config_files"])
def test_empty_key_rejected(field: str) -> None:
    with pytest.raises(ValidationError, match="non-empty"):
        _clone_spec(source=_source(**{field: {"": "x"}}))


@pytest.mark.parametrize("submit", [False, True])
def test_missing_file_raises_before_any_clone(
    monkeypatch: pytest.MonkeyPatch, submit: bool
) -> None:
    w = _MultiWorld(monkeypatch, [_std_net("p")], macs=[_MAC_A, _MAC_B])
    spec = _clone_spec(source=_source(extra_config_files={"guestinfo.talos.config": "/no/such"}))
    with pytest.raises(ValueError, match=r"extra_config_files\[guestinfo.talos.config\]"):
        clone.provision_clone(w.si, spec, submit=submit)
    w.tmpl.Clone.assert_not_called()


def test_oversized_file_rejected(tmp_path: Path) -> None:
    big = tmp_path / "big.bin"
    big.write_bytes(b"x" * (256 * 1024 + 1))
    with pytest.raises(ValueError, match=r"guestinfo.talos.config.*bytes"):
        _build(extra_config_files={"guestinfo.talos.config": str(big)})


@pytest.mark.parametrize(
    "key", ["GuestInfo.UserData", "guestinfo.USERDATA", " guestinfo.userdata", "GUESTINFO.metadata"]
)
def test_reserved_keys_match_case_insensitively_and_ignore_whitespace(key: str) -> None:
    with pytest.raises(ValidationError):
        _clone_spec(source=_source(extra_config={key: "x"}))


def test_keys_with_whitespace_rejected() -> None:
    with pytest.raises(ValidationError, match="whitespace"):
        _clone_spec(source=_source(extra_config={"disk .enableUUID": "1"}))


def test_keys_differing_only_in_case_rejected() -> None:
    with pytest.raises(ValidationError, match="case"):
        _clone_spec(source=_source(extra_config={"disk.enableUUID": "1", "DISK.enableuuid": "1"}))
    with pytest.raises(ValidationError, match="case|both"):
        _clone_spec(
            source=_source(
                extra_config={"disk.enableUUID": "1"}, extra_config_files={"Disk.EnableUUID": "/f"}
            )
        )


def test_dry_run_lists_extra_config_key_names_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    node = tmp_path / "node.yaml"
    node.write_bytes(_SECRET)
    w = _MultiWorld(monkeypatch, [_std_net("p")], macs=[_MAC_A, _MAC_B])
    spec = _clone_spec(
        source=_source(
            extra_config={"disk.enableUUID": "1"},
            extra_config_files={"guestinfo.talos.config": str(node)},
        )
    )
    clone.provision_clone(w.si, spec, submit=False)
    out = capsys.readouterr().out
    assert "extra_config: disk.enableUUID, guestinfo.talos.config" in out
    assert base64.b64encode(_SECRET).decode() not in out


def test_provision_clone_maps_fields_to_deployment_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    spy = MagicMock(name="deploy", return_value="RESULT")
    monkeypatch.setattr(clone, "deploy", spy)
    spec = _clone_spec(
        source=_source(
            extra_config={"disk.enableUUID": "1"},
            extra_config_files={"guestinfo.talos.config": "/n.yaml"},
            cloud_init=False,
        )
    )
    clone.provision_clone(MagicMock(), spec)
    dspec = spy.call_args[0][1]
    assert isinstance(dspec, DeploymentSpec)
    assert dspec.cloud_init is False
    assert dspec.extra_config == {"disk.enableUUID": "1"}
    assert dspec.extra_config_files == {"guestinfo.talos.config": "/n.yaml"}


def test_dry_run_never_prints_file_content(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    node = tmp_path / "node.yaml"
    node.write_bytes(_SECRET)
    w = _MultiWorld(monkeypatch, [_std_net("p")], macs=[_MAC_A, _MAC_B])
    spec = _clone_spec(source=_source(extra_config_files={"guestinfo.talos.config": str(node)}))
    with caplog.at_level(logging.DEBUG):
        out = clone.provision_clone(w.si, spec, submit=False)
    assert out.dry_run is True
    seen = capsys.readouterr().out + caplog.text
    assert "s3cr3t-token-value" not in seen
    assert base64.b64encode(_SECRET).decode() not in seen
    w.tmpl.Clone.assert_not_called()


def test_toml_round_trip(tmp_path: Path) -> None:
    toml = tmp_path / "node.toml"
    toml.write_text(
        'name = "node-control-1"\n'
        "[source]\n"
        'kind = "clone"\n'
        'template = "talos-tmpl"\n'
        "[source.extra_config]\n"
        '"disk.enableUUID" = "1"\n'
        "[source.extra_config_files]\n"
        '"guestinfo.talos.config" = "/x/node-node-control-1.yaml"\n',
        encoding="utf-8",
    )
    spec = load_spec(toml)
    assert spec.source.kind == "clone"
    assert spec.source.extra_config == {"disk.enableUUID": "1"}
    assert spec.source.extra_config_files == {
        "guestinfo.talos.config": "/x/node-node-control-1.yaml"
    }
