# pyright: reportCallIssue=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
"""NIC -> MAC mapping follows the device's backing port group, never the device-list order.

Real vim device objects are used; only ManagedObject calls are mocked (via _MultiWorld).
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError
from pyVmomi import vim

from tests.test_multinic_onboard import (
    _MAC_A,
    _MAC_B,
    _PROD_NICS,
    _WEB_GW,
    _by_mac,
    _MultiWorld,
    _prod_world,
)
from tests.test_provision_clone import _clone_spec, _dvs_net, _std_net
from vcenter.provision import clone


class _ReversedWorld(_MultiWorld):
    """vCenter lists the VM's devices in the opposite order to the spec's NICs."""

    def _materialise(self) -> None:
        super()._materialise()
        self.cloned.config.hardware.device = list(reversed(self.cloned.config.hardware.device))


def _reversed_world(monkeypatch: Any, nets: list[Any], macs: list[str | None]) -> _ReversedWorld:
    return _ReversedWorld(monkeypatch, nets, macs=macs)


def test_reversed_device_order_does_not_swap_the_addresses(monkeypatch):
    w = _reversed_world(monkeypatch, [_std_net("pg-web"), _std_net("VM Network")], [_MAC_A, _MAC_B])
    clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS), submit=True)

    # the fake really did reverse: the LAN card now comes first in the device list
    assert [c.backing.deviceName for c in w.cards] == ["VM Network", "pg-web"]
    by = _by_mac(w.final_network())
    # NIC 1 (pg-web) got MAC_A, NIC 2 (VM Network) got MAC_B
    assert by[_MAC_A]["addresses"] == ["198.51.100.20/24"]
    assert by[_MAC_A]["routes"] == [{"to": "default", "via": _WEB_GW}]
    assert by[_MAC_B]["addresses"] == ["192.0.2.150/24"]
    assert "routes" not in by[_MAC_B]


def test_dvs_portgroup_key_is_resolved_to_the_spec_nic(monkeypatch):
    nets = [_std_net("pg-lan"), _dvs_net("pg-web", "dvportgroup-7", "50 aa")]
    w = _reversed_world(monkeypatch, nets, [_MAC_A, _MAC_B])
    spec = _clone_spec(
        nics=[
            {"portgroup": "pg-web", "ip_cidr": "198.51.100.20/24", "gateway": _WEB_GW},
            {"portgroup": "pg-lan", "ip_cidr": "192.0.2.150/24"},
        ]
    )
    clone.provision_clone(w.si, spec, submit=True)

    by = _by_mac(w.final_network())
    assert by[_MAC_A]["addresses"] == ["198.51.100.20/24"]  # the dvs NIC, first in the spec
    assert by[_MAC_B]["addresses"] == ["192.0.2.150/24"]


def test_two_nics_on_one_port_group_are_rejected_at_load_time():
    with pytest.raises(ValidationError, match=r"(?i)port ?group"):
        _clone_spec(nics=[{"portgroup": "pg-a"}, {"portgroup": "pg-a"}])


def test_two_names_resolving_to_one_dvs_group_are_rejected_before_the_clone(monkeypatch):
    same = _dvs_net("pg-a", "dvportgroup-7", "50 aa")
    alias = _dvs_net("pg-alias", "dvportgroup-7", "50 aa")
    w = _MultiWorld(monkeypatch, [same, alias], macs=[_MAC_A, _MAC_B])
    spec = _clone_spec(nics=[{"portgroup": "pg-a"}, {"portgroup": "pg-alias"}])
    with pytest.raises(ValueError, match=r"(?i)port ?group"):
        clone.provision_clone(w.si, spec, submit=True)
    w.tmpl.Clone.assert_not_called()


def test_a_card_on_an_unexpected_port_group_raises_and_never_powers_on(monkeypatch):
    class _Odd(_MultiWorld):
        def _materialise(self) -> None:
            super()._materialise()
            self.cards[0].backing = vim.vm.device.VirtualEthernetCard.NetworkBackingInfo(
                deviceName="somewhere-else"
            )

    w = _Odd(monkeypatch, [_std_net("pg-web"), _std_net("VM Network")], macs=[_MAC_A, _MAC_B])
    with pytest.raises(ValueError, match=r"(?i)pg-web"):
        clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS), submit=True)
    assert "task:reconfigure" not in w.calls and "task:poweron" not in w.calls


def test_in_order_devices_still_work(monkeypatch):
    w = _prod_world(monkeypatch)
    clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS), submit=True)
    assert _by_mac(w.final_network())[_MAC_A]["addresses"] == ["198.51.100.20/24"]
