# pyright: reportCallIssue=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
"""``ssh_nic``: which NIC's address onboard uses for READY, the ssh config entry and the vault.

The address is DeployResult.ip, which every onboard step (and inject.finalize) consumes.
guest.net entries are real vim NicInfo objects; only ManagedObject calls are mocked.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError
from pyVmomi import vim

from tests.test_multinic_macmap import _ReversedWorld
from tests.test_multinic_onboard import _MAC_A, _MAC_B, _MultiWorld
from tests.test_provision_clone import _clone_spec, _std_net
from vcenter import deploy as deploy_module
from vcenter.provision import clone

_NICS: list[dict[str, Any]] = [
    {"portgroup": "pg-web", "ip_cidr": "198.51.100.20/24", "gateway": "198.51.100.1"},
    {"portgroup": "VM Network", "ip_cidr": "192.0.2.50/24"},
]


def _nicinfo(mac: str, *ips: str) -> Any:
    return vim.vm.GuestInfo.NicInfo(network="x", macAddress=mac, ipAddress=list(ips))


def _world(monkeypatch: Any, cls: type[_MultiWorld] = _MultiWorld) -> Any:
    monkeypatch.setattr(deploy_module.time, "sleep", lambda s: None)

    class _W(cls):
        guest_net: list[Any] = []

        def _materialise(self) -> None:
            super()._materialise()
            self.cloned.guest.net = self.guest_net  # what Tools reports once the guest is up

    w = _W(monkeypatch, [_std_net("pg-web"), _std_net("VM Network")], macs=[_MAC_A, _MAC_B])
    w.cloned.guest.ipAddress = "198.51.100.20"  # tools' "primary" address: the other NIC's
    w.guest_net = [
        _nicinfo(_MAC_A, "fe80::1", "198.51.100.20"),
        _nicinfo(_MAC_B, "fe80::2", "192.0.2.50"),
    ]
    return w


def _ip(w: Any, **spec: Any) -> str | None:
    return clone.provision_clone(w.si, _clone_spec(nics=_NICS, **spec), submit=True, timeout=1).ip


def test_default_is_the_first_nic(monkeypatch):
    assert _ip(_world(monkeypatch)) == "198.51.100.20"


def test_ssh_nic_picks_the_lan_address_by_mac_not_guest_ip_address(monkeypatch):
    assert _ip(_world(monkeypatch), ssh_nic=1) == "192.0.2.50"


def test_device_order_cannot_change_the_pick(monkeypatch):
    w = _world(monkeypatch, _ReversedWorld)
    assert _ip(w, ssh_nic=1) == "192.0.2.50"


def test_static_address_is_the_fallback_when_guest_net_has_no_entry(monkeypatch):
    w = _world(monkeypatch)
    w.guest_net = [_nicinfo(_MAC_A, "198.51.100.20")]  # tools not reporting NIC 2 yet
    assert _ip(w, ssh_nic=1) == "192.0.2.50"


def test_dhcp_nic_without_a_guest_net_entry_yields_no_ip(monkeypatch):
    w = _world(monkeypatch)
    w.guest_net = []
    spec = _clone_spec(nics=[{"portgroup": "pg-web"}, {"portgroup": "VM Network"}], ssh_nic=1)
    assert clone.provision_clone(w.si, spec, submit=True, timeout=1).ip is None


def test_dhcp_nic_takes_the_ipv4_from_guest_net_skipping_link_local(monkeypatch):
    w = _world(monkeypatch)
    w.guest_net = [_nicinfo(_MAC_B, "fe80::2", "169.254.1.1", "192.0.2.77")]
    spec = _clone_spec(nics=[{"portgroup": "pg-web"}, {"portgroup": "VM Network"}], ssh_nic=1)
    assert clone.provision_clone(w.si, spec, submit=True, timeout=1).ip == "192.0.2.77"


def test_single_legacy_nic_still_uses_guest_ip_address(monkeypatch):
    w = _world(monkeypatch)
    w.cloned.guest.ipAddress = "192.0.2.5"
    assert clone.provision_clone(w.si, _clone_spec(), submit=True, timeout=1).ip == "192.0.2.5"


class TestSpecField:
    def test_default_zero(self):
        assert _clone_spec(nics=_NICS).ssh_nic == 0

    def test_out_of_range_rejected(self):
        with pytest.raises(ValidationError, match="ssh_nic"):
            _clone_spec(nics=_NICS, ssh_nic=2)

    def test_nonzero_without_nics_rejected(self):
        with pytest.raises(ValidationError, match="ssh_nic"):
            _clone_spec(ssh_nic=1)

    def test_negative_rejected(self):
        with pytest.raises(ValidationError):
            _clone_spec(nics=_NICS, ssh_nic=-1)
