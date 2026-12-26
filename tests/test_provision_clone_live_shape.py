"""Clone NIC edit against the shape a live template card has.

A live adapter's ``backing.network`` is a ``vim.Network`` ManagedObject bound to the session's
SoapStubAdapter, not just a ``deviceName``. The clone path deep-copies the card, which must
survive that shape (pyVmomi's ``SoapStubAdapter.__deepcopy__``). The helpers come from
test_provision_clone, which stays unchanged.
"""

from __future__ import annotations

from typing import Any

from pyVmomi import vim
from pyVmomi.SoapAdapter import SoapStubAdapter

from tests.test_provision_clone import (
    _clone_spec,
    _dvs_net,
    _fake_template,
    _std_net,
    _template_card,
    _World,
)
from vcenter.provision import clone


def _live_card() -> Any:
    card = _template_card()
    stub = SoapStubAdapter(host="127.0.0.1")  # no connection is made until a call is sent
    card.backing.network = vim.Network("network-1", stub)
    return card


def test_edit_survives_a_template_card_bound_to_a_live_style_network(monkeypatch):
    card = _live_card()
    w = _World(monkeypatch, _fake_template([card]), [_std_net("pg-web")])

    clone.provision_clone(w.si, _clone_spec(nics=[{"portgroup": "pg-web"}]), submit=True)

    change = w.clone_spec().config.deviceChange[0]
    assert change.operation == vim.vm.device.VirtualDeviceSpec.Operation.edit
    assert change.device is not card
    assert change.device.key == card.key
    assert change.device.backing.deviceName == "pg-web"
    # The zone backing replaces the template's wholesale: no leftover network reference.
    assert change.device.backing.network is None
    # The template's own card keeps its network reference.
    assert card.backing.network.__class__ is vim.Network
    assert card.backing.deviceName == "VM Network"


def test_dvs_edit_survives_a_template_card_bound_to_a_live_style_network(monkeypatch):
    card = _live_card()
    w = _World(
        monkeypatch,
        _fake_template([card]),
        [_dvs_net("pg-cluster", key="dvportgroup-42", uuid="50 1a 2b")],
    )

    clone.provision_clone(w.si, _clone_spec(nics=[{"portgroup": "pg-cluster"}]), submit=True)

    backing = w.clone_spec().config.deviceChange[0].device.backing
    assert isinstance(backing, vim.vm.device.VirtualEthernetCard.DistributedVirtualPortBackingInfo)
    assert backing.port.portgroupKey == "dvportgroup-42"
    assert card.backing.network.__class__ is vim.Network
