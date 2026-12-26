# pyright: reportCallIssue=false, reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
"""Multi-NIC clone onboarding contract.

Contract pinned (design choices are marked CHOICE):

* Spec: a clone VmSpec takes N >= 1 ``[[nics]]``. Each entry keeps the existing ``portgroup``
  field (CHOICE: the existing NicSpec/zone-example field name is kept, no ``network`` alias)
  and gains optional ``ip_cidr``, ``gateway`` and ``nameservers``. Validation lives on the
  models, so a bad spec fails at load time (a pydantic ValidationError is a ValueError):
  gateway without ip_cidr, bad CIDR/IP, more than one gateway. Zero gateways is allowed.
  CHOICE: the legacy single-NIC ``source.ip_cidr/gateway/nameservers`` form is the NIC-1
  shorthand; it is rejected when combined with per-NIC addressing or with two or more NICs.
* Builder: ``vcenter.deploy.build_network_config(nics, macs) -> dict`` is pure and returns the
  netplan v2 ``network`` section (``{"version": 2, "ethernets": {...}}``), one ethernet entry
  per NIC, in NIC order, each matched by that NIC's MAC address and never by ``e*``.
* DeploymentSpec: ``DeploymentSpec.nics: list[NicSpec]`` is the per-NIC form (entry 1 re-homes
  the template adapter, entries 2..N are added as VirtualVmxnet3 via the same
  ``build_clone_spec`` / ``build_nic_backing`` code the ``networks`` list uses).
  CHOICE (minimal contract): the legacy ``ip_cidr`` + ``networks`` combination stays rejected
  exactly as today; the per-NIC ``nics`` form is the only way to combine static addressing
  with more than one NIC, and it is mutually exclusive with the legacy ``ip_cidr``/``gateway``/
  ``networks`` fields. MAC matching removes the cause of mis-application (non-deterministic ``e*``
  names), so no DHCP-only restriction remains in the per-NIC form.
* Flow (MAC flow): when the spec has two or more NICs, or its first NIC carries ``ip_cidr``,
  ``deploy()`` clones powered OFF, reads the MACs of the VM's ethernet cards from
  ``cloned_vm.config.hardware.device`` (after the clone and the NIC adds), writes the netplan
  into ``guestinfo.metadata`` with one ``ReconfigVM_Task``, and only then powers on (if the
  spec asks for power-on) with ``PowerOnVM_Task``. Both tasks run through
  ``vcenter.deploy.run_task``. A reconfigure failure or a missing MAC raises ValueError and
  the VM is never powered on.
* Legacy flow: a single NIC without per-NIC addressing (no ``[[nics]]``, one portgroup-only
  ``[[nics]]``, or the single-NIC source fields) behaves byte-for-byte as before: one Clone
  call, ``e*`` match metadata in the CloneSpec, no Reconfigure, ``powerOn`` per the spec.

pyVmomi DataObjects are real ``vim.*`` objects; only ManagedObject calls are mocked.
"""

from __future__ import annotations

import base64
import copy
import inspect
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import yaml
from pydantic import ValidationError
from pyVmomi import vim

from tests.test_provision_clone import (
    _clone_spec,
    _dvs_net,
    _fake_template,
    _std_net,
    _template_card,
    _template_disk,
    _World,
)
from vcenter import deploy as deploy_module
from vcenter import onboard
from vcenter.deploy import (
    DeploymentSpec,
    Placement,
    _build_static_metadata,
    build_clone_spec,
    deploy,
)
from vcenter.provision import clone
from vcenter.provision.spec import NicSpec, VmSpec, load_spec

_WEB_GW = "198.51.100.1"
_MAC_A = "00:50:56:00:00:0a"
_MAC_B = "00:50:56:00:00:0b"
_MAC_C = "00:50:56:00:00:0c"

# Expected outputs for a single NIC (the regression pins).
_GOLDEN_STATIC = (
    "instance-id: web01\nlocal-hostname: web01\nnetwork:\n  version: 2\n  ethernets:\n"
    '    id0:\n      match: {name: "e*"}\n      dhcp4: false\n'
    "      addresses: [198.51.100.50/24]\n      routes:\n        - to: default\n"
    "          via: 198.51.100.1\n      nameservers:\n        addresses: [198.51.100.1]\n"
)
_GOLDEN_DHCP = (
    "instance-id: web01\nlocal-hostname: web01\nnetwork:\n  version: 2\n  ethernets:\n"
    '    id0:\n      match: {name: "e*"}\n      dhcp4: true\n'
)

_PROD_NICS: list[dict[str, Any]] = [
    {
        "portgroup": "pg-web",
        "ip_cidr": "198.51.100.20/24",
        "gateway": _WEB_GW,
        "nameservers": [_WEB_GW],
    },
    {"portgroup": "VM Network", "ip_cidr": "192.0.2.150/24"},
]


# The error must name the rule: at most one NIC may carry the default gateway.
_ONE_GATEWAY_RULE = (
    r"(?i)(at most one|only one|more than one|one nic).*gateway"
    r"|gateway.*(at most one|only one|more than one|one nic)"
)


def build_network_config(nics: Any, macs: Any) -> dict[str, Any]:
    """Resolve the builder at call time so a missing function is one clear assertion
    failure per test (not a collection error that hides every other test)."""
    fn = getattr(deploy_module, "build_network_config", None)
    assert fn is not None, "vcenter.deploy.build_network_config(nics, macs) does not exist yet"
    return fn(nics, macs)


def _nic(**fields: Any) -> NicSpec:
    fields.setdefault("portgroup", "pg")
    return NicSpec.model_validate(fields)


def _by_mac(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {e["match"]["macaddress"]: e for e in cfg["ethernets"].values()}


def _guestinfo(extra_config: Any, key: str) -> str | None:
    for opt in extra_config or []:
        if opt.key == key:
            return str(opt.value)
    return None


def _metadata_text(extra_config: Any) -> str:
    raw = _guestinfo(extra_config, "guestinfo.metadata")
    assert raw is not None, "no guestinfo.metadata in extraConfig"
    return base64.b64decode(raw).decode()


# ---------------------------------------------------------------------------
# 1+2. Spec: N NICs, per-NIC addressing, validation
# ---------------------------------------------------------------------------


class TestNicSpecAddressing:
    def test_per_nic_fields_default_to_unset(self):
        nic = _nic()
        assert nic.ip_cidr is None and nic.gateway is None and nic.nameservers == []

    def test_per_nic_fields_accepted(self):
        nic = _nic(ip_cidr="198.51.100.20/24", gateway=_WEB_GW, nameservers=[_WEB_GW, "1.1.1.1"])
        assert nic.ip_cidr == "198.51.100.20/24"
        assert nic.gateway == _WEB_GW
        assert nic.nameservers == [_WEB_GW, "1.1.1.1"]

    def test_gateway_without_ip_cidr_rejected(self):
        with pytest.raises(ValidationError, match=r"(?i)gateway.*ip_cidr"):
            _nic(gateway=_WEB_GW)

    @pytest.mark.parametrize("bad", ["not-an-ip", "192.0.2.300/24", "192.0.2.5/99", ""])
    def test_bad_cidr_rejected(self, bad):
        with pytest.raises(ValidationError, match="ip_cidr"):
            _nic(ip_cidr=bad)

    @pytest.mark.parametrize("bad", ["192.0.2.999", "gateway.example", "192.0.2.1/24"])
    def test_bad_gateway_rejected(self, bad):
        with pytest.raises(ValidationError, match="gateway"):
            _nic(ip_cidr="192.0.2.5/24", gateway=bad)

    @pytest.mark.parametrize("bad", [["dns.example"], ["192.0.2.1", "999.1.1.1"]])
    def test_bad_nameserver_rejected(self, bad):
        with pytest.raises(ValidationError, match="nameservers"):
            _nic(ip_cidr="192.0.2.5/24", nameservers=bad)

    def test_unknown_key_still_forbidden(self):
        with pytest.raises(ValidationError):
            _nic(ip_address="192.0.2.5")


class TestVmSpecNics:
    def test_two_nics_with_one_gateway_accepted(self):
        spec = _clone_spec(nics=_PROD_NICS)
        assert [n.portgroup for n in spec.nics] == ["pg-web", "VM Network"]
        assert spec.nics[0].gateway == _WEB_GW and spec.nics[1].gateway is None

    def test_three_nics_accepted(self):
        spec = _clone_spec(
            nics=[{"portgroup": "a"}, {"portgroup": "b"}, {"portgroup": "c"}],
        )
        assert len(spec.nics) == 3

    def test_zero_gateways_static_accepted(self):
        spec = _clone_spec(
            nics=[
                {"portgroup": "a", "ip_cidr": "192.0.2.5/24"},
                {"portgroup": "b", "ip_cidr": "203.0.113.5/24"},
            ]
        )
        assert all(n.gateway is None for n in spec.nics)

    def test_zero_gateways_all_dhcp_accepted(self):
        assert len(_clone_spec(nics=[{"portgroup": "a"}, {"portgroup": "b"}]).nics) == 2

    def test_more_than_one_gateway_rejected(self):
        with pytest.raises(ValueError, match=_ONE_GATEWAY_RULE):
            _clone_spec(
                nics=[
                    {"portgroup": "a", "ip_cidr": "192.0.2.5/24", "gateway": "192.0.2.1"},
                    {"portgroup": "b", "ip_cidr": "203.0.113.5/24", "gateway": "203.0.113.1"},
                ]
            )

    def test_gateway_without_ip_cidr_rejected_inside_a_nics_entry(self):
        with pytest.raises(ValueError, match=r"(?i)gateway.*ip_cidr"):
            _clone_spec(nics=[{"portgroup": "a"}, {"portgroup": "b", "gateway": "203.0.113.1"}])

    def test_bad_cidr_rejected_inside_a_nics_entry(self):
        with pytest.raises(ValueError, match="ip_cidr"):
            _clone_spec(nics=[{"portgroup": "a"}, {"portgroup": "b", "ip_cidr": "192.0.2/24"}])

    # --- legacy single-NIC source fields ---------------------------------------------

    def test_legacy_source_fields_with_one_portgroup_only_nic_still_valid(self):
        spec = _clone_spec(
            nics=[{"portgroup": "pg-web"}],
            source={
                "kind": "clone",
                "template": "t",
                "ip_cidr": "198.51.100.50/24",
                "gateway": _WEB_GW,
                "nameservers": [_WEB_GW],
            },
        )
        assert spec.source.ip_cidr == "198.51.100.50/24"

    def test_legacy_source_fields_combined_with_per_nic_addressing_rejected(self):
        with pytest.raises(ValueError, match=r"(?i)source.*(ip_cidr|per-nic)|per-nic"):
            _clone_spec(
                nics=[{"portgroup": "a", "ip_cidr": "192.0.2.5/24"}],
                source={
                    "kind": "clone",
                    "template": "t",
                    "ip_cidr": "198.51.100.50/24",
                    "gateway": _WEB_GW,
                },
            )

    def test_legacy_source_fields_with_two_nics_rejected(self):
        with pytest.raises(ValueError, match=r"(?i)per-nic|source.*(ip_cidr|nic)"):
            _clone_spec(
                nics=[{"portgroup": "a"}, {"portgroup": "b"}],
                source={
                    "kind": "clone",
                    "template": "t",
                    "ip_cidr": "198.51.100.50/24",
                    "gateway": _WEB_GW,
                },
            )

    # --- TOML -------------------------------------------------------------------------

    def test_toml_with_two_per_nic_entries_loads(self, tmp_path: Path):
        p = tmp_path / "vm.toml"
        p.write_text(
            'name = "prod-x"\ndatastore = "ds"\n\n'
            '[[nics]]\nportgroup = "pg-web"\nip_cidr = "198.51.100.20/24"\n'
            f'gateway = "{_WEB_GW}"\nnameservers = ["{_WEB_GW}"]\n\n'
            '[[nics]]\nportgroup = "VM Network"\nip_cidr = "192.0.2.150/24"\n\n'
            '[source]\nkind = "clone"\ntemplate = "ubuntu-base"\n',
            encoding="utf-8",
        )
        spec = load_spec(p)
        assert [n.ip_cidr for n in spec.nics] == ["198.51.100.20/24", "192.0.2.150/24"]
        assert spec.nics[0].nameservers == [_WEB_GW]

    def test_the_app_zone_example_still_loads_unchanged(self):
        example = Path(__file__).resolve().parents[1] / (
            "vcenter/examples/zones/vm-zone-app.example.toml"
        )
        spec = load_spec(example)
        assert len(spec.nics) == 1 and spec.nics[0].portgroup == "pg-app"
        assert spec.source.ip_cidr == "198.51.100.50/24"


# ---------------------------------------------------------------------------
# 3. The pure netplan builder: build_network_config(nics, macs)
# ---------------------------------------------------------------------------


class TestBuildNetworkConfig:
    def _prod(self) -> dict[str, Any]:
        nics = [
            _nic(
                portgroup="pg-web",
                ip_cidr="198.51.100.20/24",
                gateway=_WEB_GW,
                nameservers=[_WEB_GW],
            ),
            _nic(portgroup="VM Network", ip_cidr="192.0.2.150/24"),
        ]
        return build_network_config(nics, [_MAC_A, _MAC_B])

    def test_netplan_v2_with_one_entry_per_nic_in_nic_order(self):
        cfg = self._prod()
        assert cfg["version"] == 2
        macs = [e["match"]["macaddress"] for e in cfg["ethernets"].values()]
        assert macs == [_MAC_A, _MAC_B]
        assert len(cfg["ethernets"]) == 2  # entry names are unique per NIC

    def test_every_entry_matches_by_mac_never_by_name(self):
        cfg = self._prod()
        for entry in cfg["ethernets"].values():
            assert set(entry["match"]) == {"macaddress"}
        assert "e*" not in json.dumps(cfg)

    def test_gateway_nic_carries_address_default_route_and_nameservers(self):
        web = _by_mac(self._prod())[_MAC_A]
        assert web["dhcp4"] is False
        assert web["addresses"] == ["198.51.100.20/24"]
        assert web["routes"] == [{"to": "default", "via": _WEB_GW}]
        assert web["nameservers"] == {"addresses": [_WEB_GW]}
        assert "gateway4" not in web

    def test_non_gateway_static_nic_has_address_and_no_route_or_gateway(self):
        lan = _by_mac(self._prod())[_MAC_B]
        assert lan["dhcp4"] is False
        assert lan["addresses"] == ["192.0.2.150/24"]
        for key in ("routes", "gateway4", "gateway6", "nameservers"):
            assert key not in lan

    def test_dhcp_entry_carries_dhcp4_true_and_no_static_fields(self):
        cfg = build_network_config([_nic(portgroup="a"), _nic(portgroup="b")], [_MAC_A, _MAC_B])
        for entry in cfg["ethernets"].values():
            assert entry["dhcp4"] is True
            for key in ("addresses", "routes", "gateway4", "nameservers"):
                assert key not in entry

    def test_mixed_dhcp_and_static(self):
        nics = [
            _nic(portgroup="a", ip_cidr="192.0.2.5/24", gateway="192.0.2.1"),
            _nic(portgroup="b"),
            _nic(portgroup="c", ip_cidr="198.51.100.5/24", nameservers=["198.51.100.1"]),
        ]
        by = _by_mac(build_network_config(nics, [_MAC_A, _MAC_B, _MAC_C]))
        assert by[_MAC_A]["routes"] == [{"to": "default", "via": "192.0.2.1"}]
        assert by[_MAC_B]["dhcp4"] is True
        assert by[_MAC_C]["addresses"] == ["198.51.100.5/24"]
        assert by[_MAC_C]["nameservers"] == {"addresses": ["198.51.100.1"]}
        assert "routes" not in by[_MAC_C]

    def test_zero_gateways_means_no_default_route_anywhere(self):
        nics = [
            _nic(portgroup="a", ip_cidr="192.0.2.5/24"),
            _nic(portgroup="b", ip_cidr="203.0.113.5/24"),
        ]
        cfg = build_network_config(nics, [_MAC_A, _MAC_B])
        assert all("routes" not in e for e in cfg["ethernets"].values())

    def test_the_gateway_may_sit_on_any_nic_not_just_the_first(self):
        nics = [
            _nic(portgroup="lan", ip_cidr="192.0.2.150/24"),
            _nic(portgroup="web", ip_cidr="198.51.100.20/24", gateway=_WEB_GW),
        ]
        by = _by_mac(build_network_config(nics, [_MAC_A, _MAC_B]))
        assert "routes" not in by[_MAC_A]
        assert by[_MAC_B]["routes"] == [{"to": "default", "via": _WEB_GW}]

    def test_mac_is_taken_from_the_argument_in_nic_order(self):
        nics = [
            _nic(portgroup="a", ip_cidr="192.0.2.5/24"),
            _nic(portgroup="b", ip_cidr="203.0.113.5/24"),
        ]
        by = _by_mac(build_network_config(nics, [_MAC_C, _MAC_A]))
        assert by[_MAC_C]["addresses"] == ["192.0.2.5/24"]
        assert by[_MAC_A]["addresses"] == ["203.0.113.5/24"]

    def test_single_static_nic_matches_todays_static_block_apart_from_the_match(self):
        """Same addresses/routes/nameservers as the legacy single-NIC builder emits."""
        legacy = DeploymentSpec(
            template="t",
            name="web01",
            ip_cidr="198.51.100.50/24",
            gateway=_WEB_GW,
            nameservers=[_WEB_GW],
        )
        old = yaml.safe_load(_build_static_metadata(legacy))["network"]["ethernets"]["id0"]
        nic = _nic(
            portgroup="pg-web", ip_cidr="198.51.100.50/24", gateway=_WEB_GW, nameservers=[_WEB_GW]
        )
        new = next(iter(build_network_config([nic], [_MAC_A])["ethernets"].values()))
        assert new.pop("match") == {"macaddress": _MAC_A}
        old.pop("match")
        assert new == old

    @pytest.mark.parametrize(
        "macs",
        [[_MAC_A], [_MAC_A, _MAC_B, _MAC_C]],
        ids=["too-few", "too-many"],
    )
    def test_mac_count_must_equal_nic_count(self, macs):
        nics = [_nic(portgroup="a"), _nic(portgroup="b")]
        with pytest.raises(ValueError, match=r"(?i)mac"):
            build_network_config(nics, macs)

    @pytest.mark.parametrize("bad", [None, "", "   "])
    def test_blank_mac_is_rejected_never_falls_back_to_e_star(self, bad):
        with pytest.raises(ValueError, match=r"(?i)mac"):
            build_network_config([_nic(portgroup="a"), _nic(portgroup="b")], [_MAC_A, bad])

    def test_duplicate_mac_is_rejected(self):
        with pytest.raises(ValueError, match=r"(?i)mac"):
            build_network_config([_nic(portgroup="a"), _nic(portgroup="b")], [_MAC_A, _MAC_A])

    def test_zero_nics_is_rejected(self):
        with pytest.raises(ValueError):
            build_network_config([], [])

    def test_two_gateways_rejected_even_when_the_spec_validator_was_bypassed(self):
        nics = [
            NicSpec.model_construct(
                portgroup="a", ip_cidr="192.0.2.5/24", gateway="192.0.2.1", nameservers=[]
            ),
            NicSpec.model_construct(
                portgroup="b", ip_cidr="203.0.113.5/24", gateway="203.0.113.1", nameservers=[]
            ),
        ]
        with pytest.raises(ValueError, match=r"(?i)gateway"):
            build_network_config(nics, [_MAC_A, _MAC_B])

    def test_does_not_mutate_its_inputs(self):
        nics = [_nic(portgroup="a", ip_cidr="192.0.2.5/24", nameservers=["192.0.2.1"])]
        before = nics[0].model_dump()
        macs = [_MAC_A]
        build_network_config(nics, macs)
        assert nics[0].model_dump() == before and macs == [_MAC_A]


# ---------------------------------------------------------------------------
# 5. DeploymentSpec: the per-NIC form
# ---------------------------------------------------------------------------


class TestDeploymentSpecPerNicForm:
    def test_per_nic_static_multi_nic_is_accepted(self):
        """The per-NIC form is the one way to combine static addressing with several NICs."""
        spec = DeploymentSpec(
            template="t",
            name="vm",
            nics=[
                _nic(portgroup="pg-web", ip_cidr="198.51.100.20/24", gateway=_WEB_GW),
                _nic(portgroup="VM Network", ip_cidr="192.0.2.150/24"),
            ],
        )
        assert [n.portgroup for n in spec.nics] == ["pg-web", "VM Network"]

    def test_nics_defaults_to_empty(self):
        assert DeploymentSpec(template="t", name="vm").nics == []

    def test_legacy_ip_cidr_with_networks_stays_rejected(self):
        with pytest.raises(ValidationError, match="not supported"):
            DeploymentSpec(
                template="t",
                name="vm",
                ip_cidr="192.0.2.5/24",
                gateway="192.0.2.1",
                networks=["pg-a"],
            )

    @pytest.mark.parametrize(
        "legacy",
        [
            {"ip_cidr": "192.0.2.5/24", "gateway": "192.0.2.1"},
            {"networks": ["pg-extra"]},
        ],
        ids=["legacy-ip", "legacy-networks"],
    )
    def test_per_nic_form_is_exclusive_with_the_legacy_fields(self, legacy):
        with pytest.raises(ValidationError, match=r"(?i)nics"):
            DeploymentSpec(template="t", name="vm", nics=[_nic(portgroup="a")], **legacy)

    def test_more_than_one_gateway_rejected_on_the_deployment_spec_too(self):
        with pytest.raises(ValidationError, match=r"(?i)gateway"):
            DeploymentSpec(
                template="t",
                name="vm",
                nics=[
                    NicSpec.model_construct(
                        portgroup="a", ip_cidr="192.0.2.5/24", gateway="192.0.2.1", nameservers=[]
                    ),
                    NicSpec.model_construct(
                        portgroup="b",
                        ip_cidr="203.0.113.5/24",
                        gateway="203.0.113.1",
                        nameservers=[],
                    ),
                ],
            )


# ---------------------------------------------------------------------------
# Clone-spec building: entries 2..N are added through the existing NIC code
# ---------------------------------------------------------------------------


class _MultiWorld:
    """A fake vCenter for the MAC flow: records the order of every task and serves MACs.

    The cloned VM's devices are derived from the CloneSpec that ``deploy()`` really built
    (template devices, the edit applied, the adds appended with fresh keys), with a MAC
    assigned to each ethernet card, exactly as vCenter does on clone.
    """

    def __init__(
        self,
        monkeypatch: Any,
        networks: list[Any],
        *,
        macs: list[str | None],
        template_devices: list[Any] | None = None,
    ) -> None:
        self.template_devices = template_devices or [_template_disk(), _template_card()]
        self.tmpl = _fake_template(self.template_devices)
        self.si = MagicMock(name="si")
        self.macs = list(macs)
        self.calls: list[str] = []
        self.find_network_calls: list[str] = []
        self.reconfigure_specs: list[Any] = []
        self.fail_reconfigure = False
        self.drop_disk_edit = False  # a reconfigure that "succeeds" without growing the disk
        self.rewrite_macs = False  # a reconfigure that changes the cards' MACs
        self.extra_card_on_clone = False  # vCenter hands back a card the spec never asked for
        by_name = {n.name: n for n in networks}

        self.cloned = MagicMock(name="cloned_vm")
        self.cloned.guest.ipAddress = "192.0.2.5"
        self.cloned.config.hardware.device = []
        self.tmpl.Clone.side_effect = lambda **kw: "task:clone"
        self.cloned.ReconfigVM_Task.side_effect = self._reconfigure
        self.cloned.PowerOnVM_Task.side_effect = lambda *a, **kw: "task:poweron"

        def _find_network(_content: Any, name: str) -> Any:
            self.find_network_calls.append(name)
            return by_name.get(name)

        monkeypatch.setattr("vcenter.deploy.find_template", lambda c, n: self.tmpl)
        monkeypatch.setattr("vcenter.deploy.find_vm", lambda c, n: None)
        monkeypatch.setattr("vcenter.deploy.find_network", _find_network)
        monkeypatch.setattr("vcenter.deploy.run_task", self._run_task)

    def _reconfigure(self, *args: Any, **kwargs: Any) -> str:
        spec = kwargs["spec"] if "spec" in kwargs else args[0]
        self.reconfigure_specs.append(spec)
        # Apply the edits to the live device list, as vCenter does, so a read-back sees them.
        devices = self.cloned.config.hardware.device
        for change in spec.deviceChange or []:
            if change.operation != vim.vm.device.VirtualDeviceSpec.Operation.edit:
                continue
            if self.drop_disk_edit and isinstance(change.device, vim.vm.device.VirtualDisk):
                continue
            devices[:] = [
                copy.deepcopy(change.device) if d.key == change.device.key else d for d in devices
            ]
        if self.rewrite_macs:
            for d in devices:
                if isinstance(d, vim.vm.device.VirtualEthernetCard):
                    d.macAddress = "00:50:56:ff:ff:ff"
        return "task:reconfigure"

    def _run_task(self, task: Any, **_kwargs: Any) -> Any:
        self.calls.append(str(task))
        if task == "task:clone":
            self._materialise()
            return self.cloned
        if task == "task:reconfigure" and self.fail_reconfigure:
            raise RuntimeError("reconfigure failed (simulated)")
        return None

    def _materialise(self) -> None:
        devices = [copy.deepcopy(d) for d in self.template_devices]
        next_key = max(d.key for d in devices) + 1
        for change in self.clone_spec.config.deviceChange or []:
            dev = copy.deepcopy(change.device)
            if change.operation == vim.vm.device.VirtualDeviceSpec.Operation.edit:
                devices = [dev if d.key == dev.key else d for d in devices]
            else:
                dev.key = next_key
                next_key += 1
                devices.append(dev)
        if self.extra_card_on_clone:
            devices.append(_template_card(key=9999, portgroup="stray"))
        pool = iter(self.macs)
        for dev in devices:
            if isinstance(dev, vim.vm.device.VirtualEthernetCard):
                dev.macAddress = next(pool, None)
        self.cloned.config.hardware.device = devices
        # VMware Tools reports each NIC (by MAC) once the guest is up.
        self.cloned.guest.net = [
            vim.vm.GuestInfo.NicInfo(network="x", macAddress=d.macAddress, ipAddress=["192.0.2.5"])
            for d in devices
            if isinstance(d, vim.vm.device.VirtualEthernetCard) and d.macAddress
        ]

    @property
    def clone_spec(self) -> Any:
        return self.tmpl.Clone.call_args.kwargs["spec"]

    @property
    def cards(self) -> list[Any]:
        return [
            d
            for d in self.cloned.config.hardware.device
            if isinstance(d, vim.vm.device.VirtualEthernetCard)
        ]

    def final_network(self) -> dict[str, Any]:
        """The netplan the guest will read at first boot: the reconfigure's metadata."""
        assert len(self.reconfigure_specs) == 1
        return yaml.safe_load(_metadata_text(self.reconfigure_specs[0].extraConfig))["network"]


def _prod_world(monkeypatch: Any, **kw: Any) -> _MultiWorld:
    return _MultiWorld(
        monkeypatch,
        [_std_net("pg-web"), _std_net("VM Network")],
        macs=kw.pop("macs", [_MAC_A, _MAC_B]),
        **kw,
    )


class TestAddedNicsReuseTheExistingNicCode:
    def test_entry_one_rehomes_the_template_card_and_entry_two_is_added(self, monkeypatch):
        w = _prod_world(monkeypatch)
        clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS), submit=True)

        changes = w.clone_spec.config.deviceChange
        ops = [c.operation for c in changes]
        Op = vim.vm.device.VirtualDeviceSpec.Operation
        assert sorted(ops, key=str) == sorted([Op.edit, Op.add], key=str)
        edit = next(c for c in changes if c.operation == Op.edit)
        add = next(c for c in changes if c.operation == Op.add)
        assert edit.device.key == w.template_devices[1].key  # the template's own adapter
        assert edit.device.backing.deviceName == "pg-web"
        assert edit.device.macAddress is None and edit.device.addressType == "generated"
        assert isinstance(add.device, vim.vm.device.VirtualVmxnet3)
        assert add.device.backing.deviceName == "VM Network"
        assert add.device.connectable.startConnected is True

    def test_three_nics_are_one_edit_plus_two_adds_in_order_on_std_and_dvs(self, monkeypatch):
        nets = [_std_net("pg-a"), _std_net("pg-b"), _dvs_net("pg-c", "dvportgroup-7", "50 aa")]
        w = _MultiWorld(monkeypatch, nets, macs=[_MAC_A, _MAC_B, _MAC_C])
        spec = _clone_spec(
            nics=[{"portgroup": "pg-a"}, {"portgroup": "pg-b"}, {"portgroup": "pg-c"}]
        )
        clone.provision_clone(w.si, spec, submit=True)

        Op = vim.vm.device.VirtualDeviceSpec.Operation
        changes = w.clone_spec.config.deviceChange
        assert len(changes) == 3
        adds = [c for c in changes if c.operation == Op.add]
        assert len(adds) == 2
        assert adds[0].device.backing.deviceName == "pg-b"
        backing = adds[1].device.backing
        assert isinstance(
            backing, vim.vm.device.VirtualEthernetCard.DistributedVirtualPortBackingInfo
        )
        assert backing.port.portgroupKey == "dvportgroup-7"
        assert backing.port.switchUuid == "50 aa"

    def test_an_added_nic_is_identical_to_what_the_networks_list_builds(self):
        """No second copy of the NIC-add code: the per-NIC form yields the same device."""
        net = _std_net("pg-b")
        legacy = build_clone_spec(
            DeploymentSpec(template="t", name="vm", networks=["pg-b"]),
            Placement(folder=None, pool=None, datastore=None, networks=(net,)),
        ).config.deviceChange[0]
        per_nic = build_clone_spec(
            DeploymentSpec(
                template="t",
                name="vm",
                nics=[_nic(portgroup="pg-a"), _nic(portgroup="pg-b")],
            ),
            Placement(
                folder=None,
                pool=None,
                datastore=None,
                networks=(net,),
                nic_edit=(_template_card(), _std_net("pg-a")),
            ),
        ).config.deviceChange
        added = next(
            c for c in per_nic if c.operation == vim.vm.device.VirtualDeviceSpec.Operation.add
        )
        assert type(added.device) is type(legacy.device)
        assert added.device.backing.deviceName == legacy.device.backing.deviceName
        assert added.device.connectable.startConnected == legacy.device.connectable.startConnected
        assert (
            added.device.connectable.allowGuestControl
            == legacy.device.connectable.allowGuestControl
        )
        assert added.device.macAddress == legacy.device.macAddress

    def test_clone_module_does_not_carry_its_own_nic_builder(self):
        src = inspect.getsource(clone)
        assert "VirtualVmxnet3" not in src
        assert "NetworkBackingInfo" not in src

    def test_template_device_is_never_touched(self, monkeypatch):
        w = _prod_world(monkeypatch)
        card = w.template_devices[1]
        clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS), submit=True)
        assert card.backing.deviceName == "VM Network"
        assert card.macAddress == "00:50:56:aa:bb:cc"
        w.tmpl.ReconfigVM_Task.assert_not_called()


# ---------------------------------------------------------------------------
# Rejections: before any vCenter write, nothing cloned
# ---------------------------------------------------------------------------


class TestMultiNicRejections:
    @pytest.mark.parametrize("submit", [False, True])
    def test_unknown_second_network_rejected_at_plan_time_nothing_cloned(self, monkeypatch, submit):
        w = _MultiWorld(monkeypatch, [_std_net("pg-web")], macs=[_MAC_A, _MAC_B])
        spec = _clone_spec(nics=[{"portgroup": "pg-web"}, {"portgroup": "pg-nope"}])

        with pytest.raises(ValueError, match=r"pg-nope.*not found"):
            clone.provision_clone(w.si, spec, submit=submit)

        assert "pg-nope" in w.find_network_calls
        w.tmpl.Clone.assert_not_called()
        assert w.calls == []

    @pytest.mark.parametrize(
        ("nic", "field"),
        [
            ({"portgroup": "pg-lan", "adapter_type": "e1000e"}, "adapter_type"),
            ({"portgroup": "pg-lan", "connected": False}, "connected"),
        ],
    )
    def test_fields_a_clone_cannot_apply_rejected_on_every_entry_not_just_the_first(
        self, monkeypatch, nic, field
    ):
        w = _MultiWorld(
            monkeypatch, [_std_net("pg-web"), _std_net("pg-lan")], macs=[_MAC_A, _MAC_B]
        )
        spec = _clone_spec(nics=[{"portgroup": "pg-web"}, nic])

        with pytest.raises(ValueError, match=field):
            clone.provision_clone(w.si, spec, submit=True)

        w.si.RetrieveContent.assert_not_called()
        w.tmpl.Clone.assert_not_called()

    @pytest.mark.parametrize("submit", [False, True])
    @pytest.mark.parametrize(
        "devices",
        [
            pytest.param([_template_disk()], id="zero-adapters"),
            pytest.param([_template_card(), _template_card(key=4001)], id="two-adapters"),
        ],
    )
    def test_template_must_still_have_exactly_one_adapter_to_rehome(
        self, monkeypatch, devices, submit
    ):
        w = _MultiWorld(
            monkeypatch,
            [_std_net("pg-web"), _std_net("VM Network")],
            macs=[_MAC_A, _MAC_B],
            template_devices=devices,
        )
        with pytest.raises(ValueError, match=r"(?i)adapter"):
            clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS), submit=submit)
        w.tmpl.Clone.assert_not_called()

    def test_disks_still_rejected_alongside_multiple_nics(self, monkeypatch):
        w = _prod_world(monkeypatch)
        spec = _clone_spec(nics=_PROD_NICS, disks=[{"size_gb": 10}])
        with pytest.raises(ValueError, match="are not applied on clone"):
            clone.provision_clone(w.si, spec, submit=True)
        w.si.RetrieveContent.assert_not_called()


# ---------------------------------------------------------------------------
# The MAC flow: clone off -> read MACs -> reconfigure metadata -> power on
# ---------------------------------------------------------------------------


class TestMacFlow:
    def test_a_card_count_that_differs_from_the_spec_refuses_and_leaves_the_vm_off(
        self, monkeypatch
    ):
        w = _prod_world(monkeypatch, macs=[_MAC_A, _MAC_B, "00:50:56:00:00:03"])
        w.extra_card_on_clone = True
        with pytest.raises(ValueError, match="3 ethernet cards"):
            clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS), submit=True)
        assert "task:poweron" not in w.calls
        assert "task:reconfigure" not in w.calls

    def test_dry_run_shows_the_nic_plan_and_root_key_and_topology(self, monkeypatch, capsys):
        w = _prod_world(monkeypatch)
        spec = _clone_spec(nics=_PROD_NICS, cores_per_socket=1, ssh_nic=1)
        clone.provision_clone(w.si, spec, submit=False)
        out = capsys.readouterr().out
        assert "pg-web" in out and "198.51.100.20/24" in out and _WEB_GW in out
        assert "VM Network" in out and "192.0.2.150/24" in out
        assert "cores_per_socket" in out and "ssh_nic" in out and "root_ssh_key" in out

    def test_dry_run_resolves_every_network_and_calls_nothing(self, monkeypatch):
        w = _prod_world(monkeypatch)
        out = clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS), submit=False)
        assert out.dry_run is True
        assert sorted(w.find_network_calls) == ["VM Network", "pg-web"]
        w.tmpl.Clone.assert_not_called()
        assert w.calls == []

    def test_clone_then_reconfigure_then_power_on_in_that_order(self, monkeypatch):
        w = _prod_world(monkeypatch)
        clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS), submit=True)

        assert w.calls == ["task:clone", "task:reconfigure", "task:poweron"]
        assert w.clone_spec.powerOn is False  # the first boot must see the final netplan

    def test_the_metadata_is_matched_by_the_vms_own_macs(self, monkeypatch):
        w = _prod_world(monkeypatch)
        clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS), submit=True)

        net = w.final_network()
        macs = {c.macAddress for c in w.cards}
        assert macs == {_MAC_A, _MAC_B}
        assert {e["match"]["macaddress"] for e in net["ethernets"].values()} == macs
        assert "e*" not in json.dumps(net)

    def test_the_gateway_lands_on_the_gateway_nic_only(self, monkeypatch):
        w = _prod_world(monkeypatch)
        clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS), submit=True)

        by = _by_mac(w.final_network())
        web_mac, lan_mac = (c.macAddress for c in w.cards)  # NIC 1 (web), NIC 2 (LAN)
        assert by[web_mac]["addresses"] == ["198.51.100.20/24"]
        assert by[web_mac]["routes"] == [{"to": "default", "via": _WEB_GW}]
        assert by[web_mac]["nameservers"] == {"addresses": [_WEB_GW]}
        assert by[lan_mac]["addresses"] == ["192.0.2.150/24"]
        assert "routes" not in by[lan_mac] and "nameservers" not in by[lan_mac]

    def test_flow_output_equals_the_pure_builder_output(self, monkeypatch):
        w = _prod_world(monkeypatch)
        spec = _clone_spec(nics=_PROD_NICS)
        clone.provision_clone(w.si, spec, submit=True)

        expected = build_network_config(spec.nics, [c.macAddress for c in w.cards])
        assert w.final_network() == expected

    def test_nic_to_mac_mapping_follows_the_port_groups(self, monkeypatch):
        """NIC 1 is the re-homed template card (pg-web), NIC 2 the added one (VM Network)."""
        w = _prod_world(monkeypatch)
        clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS), submit=True)

        pg_by_mac = {c.macAddress: c.backing.deviceName for c in w.cards}
        by = _by_mac(w.final_network())
        for mac, entry in by.items():
            expected = "198.51.100.20/24" if pg_by_mac[mac] == "pg-web" else "192.0.2.150/24"
            assert entry["addresses"] == [expected]

    def test_hostname_and_instance_id_survive_in_the_reconfigured_metadata(self, monkeypatch):
        w = _prod_world(monkeypatch)
        spec = _clone_spec(
            nics=_PROD_NICS,
            source={"kind": "clone", "template": "ubuntu-tmpl", "hostname": "prod-x"},
        )
        clone.provision_clone(w.si, spec, submit=True)

        meta = yaml.safe_load(_metadata_text(w.reconfigure_specs[0].extraConfig))
        assert meta["instance-id"] == "web01"
        assert meta["local-hostname"] == "prod-x"
        enc = _guestinfo(w.reconfigure_specs[0].extraConfig, "guestinfo.metadata.encoding")
        assert enc == "base64"

    def test_reconfigure_writes_only_guestinfo_and_the_userdata_is_not_lost(self, monkeypatch):
        w = _prod_world(monkeypatch)
        clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS), submit=True)

        rspec = w.reconfigure_specs[0]
        assert not rspec.deviceChange  # no NIC is edited a second time
        keys = {o.key for o in rspec.extraConfig} | {o.key for o in w.clone_spec.config.extraConfig}
        assert {"guestinfo.userdata", "guestinfo.userdata.encoding"} <= keys

    def test_all_dhcp_two_nics_are_mac_matched_with_dhcp4_true(self, monkeypatch):
        w = _prod_world(monkeypatch)
        spec = _clone_spec(nics=[{"portgroup": "pg-web"}, {"portgroup": "VM Network"}])
        clone.provision_clone(w.si, spec, submit=True)

        net = w.final_network()
        assert len(net["ethernets"]) == 2
        for entry in net["ethernets"].values():
            assert entry["dhcp4"] is True
            assert set(entry["match"]) == {"macaddress"}

    def test_a_single_nic_with_per_nic_addressing_uses_the_mac_flow(self, monkeypatch):
        w = _MultiWorld(monkeypatch, [_std_net("pg-web")], macs=[_MAC_A])
        spec = _clone_spec(
            nics=[{"portgroup": "pg-web", "ip_cidr": "198.51.100.20/24", "gateway": _WEB_GW}]
        )
        clone.provision_clone(w.si, spec, submit=True)

        assert w.calls == ["task:clone", "task:reconfigure", "task:poweron"]
        (entry,) = w.final_network()["ethernets"].values()
        assert entry["match"] == {"macaddress": _MAC_A}
        assert entry["routes"] == [{"to": "default", "via": _WEB_GW}]

    def test_power_on_false_still_reconfigures_but_never_powers_on(self, monkeypatch):
        w = _prod_world(monkeypatch)
        clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS, power_on=False), submit=True)

        assert w.calls == ["task:clone", "task:reconfigure"]
        assert w.clone_spec.powerOn is False
        assert len(w.final_network()["ethernets"]) == 2

    def test_reconfigure_failure_raises_and_never_powers_on(self, monkeypatch):
        w = _prod_world(monkeypatch)
        w.fail_reconfigure = True

        with pytest.raises(ValueError, match="web01"):
            clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS), submit=True)

        assert "task:poweron" not in w.calls
        w.cloned.PowerOnVM_Task.assert_not_called()

    def test_a_blank_mac_after_the_clone_raises_and_never_powers_on(self, monkeypatch):
        w = _prod_world(monkeypatch, macs=[_MAC_A, None])

        with pytest.raises(ValueError, match=r"(?i)mac"):
            clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS), submit=True)

        assert "task:poweron" not in w.calls
        assert "task:reconfigure" not in w.calls  # never writes a netplan with a hole in it

    def test_a_failed_mac_reread_after_the_reconfigure_leaves_the_vm_off(self, monkeypatch):
        w = _prod_world(monkeypatch)

        def _lose_a_card(*args: Any, **kwargs: Any) -> str:
            task = w._reconfigure(*args, **kwargs)
            devices = w.cloned.config.hardware.device
            devices.remove(w.cards[-1])
            return task

        w.cloned.ReconfigVM_Task.side_effect = _lose_a_card

        with pytest.raises(ValueError, match=r"NIC MAC re-read failed.*left powered off"):
            clone.provision_clone(w.si, _clone_spec(nics=_PROD_NICS), submit=True)

        assert "task:poweron" not in w.calls

    @pytest.mark.parametrize("changed", [True, False])
    def test_a_mac_changed_at_power_on_is_logged_and_the_clone_still_returns(
        self, monkeypatch, caplog, changed
    ):
        w = _prod_world(monkeypatch)

        def _power_on(*args: Any, **kwargs: Any) -> str:
            if changed:
                for i, card in enumerate(w.cards):
                    card.macAddress = f"00:50:56:ee:ee:0{i}"
                    w.cloned.guest.net[i].macAddress = card.macAddress
            return "task:poweron"

        w.cloned.PowerOnVM_Task.side_effect = _power_on
        dspec = DeploymentSpec(
            template="ubuntu-tmpl",
            name="prod-x",
            nics=[
                _nic(portgroup="pg-web", ip_cidr="198.51.100.20/24", gateway=_WEB_GW),
                _nic(portgroup="VM Network", ip_cidr="192.0.2.150/24"),
            ],
        )

        result = deploy(w.si, dspec, submit=True)

        assert result.dry_run is False and result.ip == "192.0.2.5"
        errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
        assert any("NIC MAC changed at power-on" in m for m in errors) is changed

    def test_deploy_called_directly_with_the_per_nic_form_works_the_same(self, monkeypatch):
        """Multi-NIC static needs no DHCP-only restriction: MAC matching is
        deterministic, so an `e*` mis-application cannot happen."""
        w = _prod_world(monkeypatch)
        dspec = DeploymentSpec(
            template="ubuntu-tmpl",
            name="prod-x",
            nics=[
                _nic(portgroup="pg-web", ip_cidr="198.51.100.20/24", gateway=_WEB_GW),
                _nic(portgroup="VM Network", ip_cidr="192.0.2.150/24"),
            ],
        )
        result = deploy(w.si, dspec, submit=True)

        assert result.dry_run is False and result.ip == "192.0.2.5"
        assert w.calls == ["task:clone", "task:reconfigure", "task:poweron"]
        net = w.final_network()
        assert {e["match"]["macaddress"] for e in net["ethernets"].values()} == {_MAC_A, _MAC_B}
        assert "e*" not in json.dumps(net)


# ---------------------------------------------------------------------------
# 4. Backwards compatibility: a single NIC behaves exactly as today
# ---------------------------------------------------------------------------


class TestSingleNicUnchanged:
    _LEGACY_SOURCE = {
        "kind": "clone",
        "template": "ubuntu-tmpl",
        "hostname": "web01",
        "ip_cidr": "198.51.100.50/24",
        "gateway": _WEB_GW,
        "nameservers": [_WEB_GW],
    }

    def test_single_nic_with_source_static_fields_emits_todays_exact_metadata(self, monkeypatch):
        w = _World(monkeypatch, _fake_template([_template_card()]), [_std_net("pg-web")])
        clone.provision_clone(
            w.si,
            _clone_spec(nics=[{"portgroup": "pg-web"}], source=self._LEGACY_SOURCE),
            submit=True,
        )

        assert _metadata_text(w.clone_spec().config.extraConfig) == _GOLDEN_STATIC
        assert w.run_task.call_count == 1  # the clone only: no reconfigure, no power-on task
        w.tmpl.ReconfigVM_Task.assert_not_called()
        assert w.clone_spec().powerOn is True

    def test_no_nics_with_source_static_fields_emits_todays_exact_metadata(self, monkeypatch):
        w = _World(monkeypatch, _fake_template([_template_card()]), [])
        clone.provision_clone(w.si, _clone_spec(source=self._LEGACY_SOURCE), submit=True)

        assert _metadata_text(w.clone_spec().config.extraConfig) == _GOLDEN_STATIC
        assert w.run_task.call_count == 1

    def test_single_portgroup_only_nic_emits_todays_dhcp_e_star_metadata(self, monkeypatch):
        w = _World(monkeypatch, _fake_template([_template_card()]), [_std_net("pg-web")])
        clone.provision_clone(w.si, _clone_spec(nics=[{"portgroup": "pg-web"}]), submit=True)

        assert _metadata_text(w.clone_spec().config.extraConfig) == _GOLDEN_DHCP
        assert w.run_task.call_count == 1
        assert w.clone_spec().powerOn is True

    def test_single_nic_power_on_false_is_still_honoured_on_the_clone(self, monkeypatch):
        w = _World(monkeypatch, _fake_template([_template_card()]), [_std_net("pg-web")])
        clone.provision_clone(
            w.si, _clone_spec(nics=[{"portgroup": "pg-web"}], power_on=False), submit=True
        )
        assert w.clone_spec().powerOn is False
        assert w.run_task.call_count == 1

    def test_legacy_deployment_spec_builder_output_is_byte_identical(self):
        spec = DeploymentSpec(
            template="t",
            name="web01",
            hostname="web01",
            ip_cidr="198.51.100.50/24",
            gateway=_WEB_GW,
            nameservers=[_WEB_GW],
        )
        assert _build_static_metadata(spec) == _GOLDEN_STATIC


# ---------------------------------------------------------------------------
# onboard.py: a multi-NIC spec flows through the sequencer untouched
# ---------------------------------------------------------------------------


def test_onboard_passes_a_two_nic_spec_through_to_provision_clone(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from vcenter.guest.creds import RetrieveResult
    from vcenter.guest.readiness import ReadinessResult, ReadinessState

    @contextmanager
    def _session(**_kw):
        yield MagicMock(name="si")

    result = MagicMock(name="DeployResult")
    result.dry_run = False
    result.ip = "198.51.100.20"
    prov = MagicMock(name="provision_clone", return_value=result)
    monkeypatch.setattr(onboard, "vcenter_session", _session)
    monkeypatch.setattr(onboard, "provision_clone", prov)
    monkeypatch.setattr(
        onboard,
        "wait_ready",
        MagicMock(
            return_value=ReadinessResult(
                state=ReadinessState.READY, vm_ip="198.51.100.20", detail="ok"
            )
        ),
    )
    monkeypatch.setattr(
        onboard,
        "retrieve_to_file",
        MagicMock(return_value=RetrieveResult(vm="prod-x", field="password", path="/p")),
    )
    monkeypatch.setattr(onboard, "onboard_vm", MagicMock(return_value=tmp_path / "inc"))
    p = tmp_path / "vm.toml"
    p.write_text(
        'name = "prod-x"\ndatastore = "ds"\n\n'
        '[[nics]]\nportgroup = "pg-web"\nip_cidr = "198.51.100.20/24"\n'
        f'gateway = "{_WEB_GW}"\n\n'
        '[[nics]]\nportgroup = "VM Network"\nip_cidr = "192.0.2.150/24"\n\n'
        '[source]\nkind = "clone"\ntemplate = "ubuntu-base"\n',
        encoding="utf-8",
    )

    rc = onboard._main(["--spec", str(p), "--submit"])

    assert rc == 0
    spec = prov.call_args.args[1]
    assert [(n.portgroup, n.ip_cidr, n.gateway) for n in spec.nics] == [
        ("pg-web", "198.51.100.20/24", _WEB_GW),
        ("VM Network", "192.0.2.150/24", None),
    ]
    assert isinstance(spec, VmSpec)
