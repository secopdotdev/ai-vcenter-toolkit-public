"""The Talos example specs load, and the cluster VM names classify REQUIRE_APPROVAL."""

from __future__ import annotations

from pathlib import Path

from vcenter.provision.spec import CloneSource, OvaSource, load_spec
from vcenter.safety import Disposition, classify, load_safety_config

_REPO = Path(__file__).resolve().parent.parent
_EXAMPLES = _REPO / "vcenter" / "examples" / "talos"
_NODES = ["node-control-1", "node-worker-1"]


def test_node_example_is_a_powered_off_clone_without_guest_injection() -> None:
    spec = load_spec(_EXAMPLES / "talos-node.example.toml")
    assert spec.guest_inject is False
    assert spec.power_on is False
    assert spec.disk_gb == 40
    assert [n.portgroup for n in spec.nics] == ["pg-cluster"]
    assert isinstance(spec.source, CloneSource)
    assert spec.source.extra_config == {"disk.enableUUID": "1"}
    assert spec.source.disk_provisioning == "thin"
    assert list(spec.source.extra_config_files) == ["guestinfo.talos.config"]


def test_node_example_config_path_is_outside_the_repo() -> None:
    spec = load_spec(_EXAMPLES / "talos-node.example.toml")
    assert isinstance(spec.source, CloneSource)
    path = Path(spec.source.extra_config_files["guestinfo.talos.config"])
    assert not path.is_relative_to(_REPO)


def test_template_example_is_an_ova_with_one_pg_cluster_mapping() -> None:
    spec = load_spec(_EXAMPLES / "talos-template.example.toml")
    assert isinstance(spec.source, OvaSource)
    assert spec.source.disk_provisioning == "thin"
    assert list(spec.source.network_mapping.values()) == ["pg-cluster"]
    assert spec.datastore == "datastore-bulk"
    assert spec.power_on is False


def test_owned_cluster_names_require_approval() -> None:
    cfg = load_safety_config(str(_REPO / "tests" / "data" / "vm-safety.example.yaml"))
    assert set(cfg.owned["cluster"]) == {*_NODES, "talos-template"}
    for name in [*_NODES, "talos-template"]:
        assert classify(name, cfg) == ("cluster", Disposition.REQUIRE_APPROVAL)
