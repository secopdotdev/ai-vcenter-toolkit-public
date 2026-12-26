# pyright: reportCallIssue=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
"""A clone honours ``cores_per_socket`` when the spec writes it (and leaves the template's
topology alone when it does not)."""

from __future__ import annotations

from tests.test_multinic_onboard import _MAC_A, _MAC_B, _MultiWorld
from tests.test_provision_clone import _clone_spec, _std_net
from vcenter.deploy import DeploymentSpec, Placement, build_clone_spec
from vcenter.provision import clone


def _build(**kw):
    return build_clone_spec(
        DeploymentSpec(template="t", name="x", **kw),
        Placement(folder=None, pool=None, datastore=None),
    ).config


def test_unset_leaves_numCoresPerSocket_unset():
    assert _build(cpus=12).numCoresPerSocket is None


def test_set_is_written_to_the_config():
    cfg = _build(cpus=12, cores_per_socket=6)
    assert cfg.numCPUs == 12 and cfg.numCoresPerSocket == 6


def test_provision_clone_passes_an_explicit_value_through(monkeypatch):
    w = _MultiWorld(monkeypatch, [_std_net("p")], macs=[_MAC_A, _MAC_B])
    clone.provision_clone(w.si, _clone_spec(cpu=12, cores_per_socket=6), submit=True)
    assert w.clone_spec.config.numCoresPerSocket == 6


def test_provision_clone_does_not_force_the_default_of_one(monkeypatch):
    w = _MultiWorld(monkeypatch, [_std_net("p")], macs=[_MAC_A, _MAC_B])
    clone.provision_clone(w.si, _clone_spec(cpu=4), submit=True)
    assert w.clone_spec.config.numCoresPerSocket is None
