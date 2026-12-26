"""Re-running ``onboard --submit`` on a VM it already deployed is the resume.

The VM is a MagicMock (a ManagedObject); its ``config``/``runtime``/``guest`` are real
pyVmomi DataObjects. Nothing here mocks a DataObject.
"""

from __future__ import annotations

import datetime as dt
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

from tests.test_onboard import _Spies, _write, fake_session  # noqa: F401
from vcenter import onboard
from vcenter.guest import sshconfig
from vcenter.guest.creds import RetrieveResult
from vcenter.guest.readiness import ReadinessResult, ReadinessState
from vcenter.guest.vault import GuestVaultError
from vcenter.host import AutostartResult
from vcenter.provision import clone as clone_mod

# Aliased through Any: pyright cannot see the dynamic pyVmomi DataObject constructors.
_VirtualDisk: Any = vim.vm.device.VirtualDisk
_Vmxnet3: Any = vim.vm.device.VirtualVmxnet3
_ConfigInfo: Any = vim.vm.ConfigInfo
_VirtualHardware: Any = vim.vm.VirtualHardware
_RuntimeInfo: Any = vim.vm.RuntimeInfo
_GuestInfo: Any = vim.vm.GuestInfo
_NicInfo: Any = vim.vm.GuestInfo.NicInfo
_StdBacking: Any = vim.vm.device.VirtualEthernetCard.NetworkBackingInfo

_SPEC = (
    'name = "v"\ncpu = 4\ncores_per_socket = 2\nmemory_mb = 8192\ndisk_gb = 100\n'
    'datastore = "ds1"\nautostart = true\nssh_nic = 1\n'
    '[[nics]]\nportgroup = "pg-web"\nip_cidr = "198.51.100.20/24"\ngateway = "198.51.100.1"\n'
    '[[nics]]\nportgroup = "VM Network"\nip_cidr = "192.0.2.50/24"\n'
    '[source]\nkind = "clone"\ntemplate = "ubuntu"\n'
)


def _vm(
    *,
    cpu: int = 4,
    cores: int = 2,
    mem: int = 8192,
    disk_gb: int = 100,
    portgroups: tuple[str, ...] = ("pg-web", "VM Network"),
    power: str = "poweredOn",
    guest_ip: str | None = None,
    guest_net: dict[int, list[str]] | None = None,
    extra_cards: int = 0,
) -> MagicMock:
    """A VM whose i-th card (MAC 00:50:56:00:00:0<i+1>) sits on ``portgroups[i]``; ``guest_net``
    maps a card index to the addresses VMware Tools reports on it."""
    vm = MagicMock(name="vm")
    disk = _VirtualDisk(capacityInKB=disk_gb * 1024 * 1024)
    cards = [
        _Vmxnet3(
            key=4000 + i,
            macAddress=f"00:50:56:00:00:0{i + 1}",
            backing=_StdBacking(deviceName=pg),
        )
        for i, pg in enumerate(portgroups)
    ]
    cards += [_Vmxnet3(key=5000 + i, macAddress=f"00:50:56:00:00:f{i}") for i in range(extra_cards)]
    vm.config = _ConfigInfo(
        hardware=_VirtualHardware(
            numCPU=cpu, numCoresPerSocket=cores, memoryMB=mem, device=[*cards, disk]
        )
    )
    vm.config.createDate = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
    vm.runtime = _RuntimeInfo(powerState=power)
    vm.guest = _GuestInfo(
        ipAddress=guest_ip,
        net=[
            _NicInfo(macAddress=f"00:50:56:00:00:0{i + 1}", ipAddress=ips)
            for i, ips in (guest_net or {}).items()
        ],
    )
    nets = []
    for pg in portgroups:
        net = MagicMock(name=f"net-{pg}")
        net.name = pg
        nets.append(net)
    vm.network = nets
    return vm


class _Chain(_Spies):
    ensure_autostart: MagicMock
    vault_get: MagicMock


@pytest.fixture
def rerun(tmp_path, monkeypatch, fake_session):  # noqa: F811
    monkeypatch.setenv("HOME", str(tmp_path))
    spies = _Chain(monkeypatch)
    spies.wait_ready.return_value = ReadinessResult(
        state=ReadinessState.READY, vm_ip="192.0.2.50", detail="ok"
    )
    spies.retrieve_to_file.return_value = RetrieveResult(
        vm="v", field="password", path=str(tmp_path / "v.pw"), state="unchanged"
    )
    spies.onboard_vm.return_value = tmp_path / "vcenter-vms"
    spies.ensure_autostart = MagicMock(
        return_value=AutostartResult(
            status="pass",
            dry_run=False,
            changed=False,
            vm="v",
            host="h",
            plan=[],
            reason="already configured",
        )
    )
    monkeypatch.setattr(onboard, "ensure_autostart", spies.ensure_autostart)
    spies.vault_get = MagicMock(
        return_value={
            "username": "devops",
            "password": "x",
            "ip": "192.0.2.50",
            "created_utc": "2026-01-02T00:00:00+00:00",  # stored after the clone, as onboard does
        }
    )

    @contextmanager
    def _vault(role):
        yield MagicMock(get=spies.vault_get)

    monkeypatch.setattr(onboard, "guest_vault", _vault)
    monkeypatch.setattr(onboard, "entry_state", lambda *a, **k: "unchanged")
    key = tmp_path / "key"
    key.write_text("k")
    (tmp_path / ".vcenter-creds").mkdir()
    (tmp_path / ".vcenter-creds" / "v.password").write_text("x")
    spies.key = key  # type: ignore[attr-defined]
    spies.vm = _vm()  # type: ignore[attr-defined]
    monkeypatch.setattr(onboard, "find_vms", lambda content, name: [spies.vm])  # type: ignore[attr-defined]
    monkeypatch.setattr(onboard, "entry_host", lambda name: "192.0.2.50")  # as onboard wrote
    return spies


def _onboarded_at(rerun, monkeypatch, ip: str) -> None:
    """The ssh entry and vault item onboard wrote earlier both name *ip*."""
    monkeypatch.setattr(onboard, "entry_host", lambda name: ip)
    rerun.vault_get.return_value = {**rerun.vault_get.return_value, "ip": ip}


def _run(tmp_path: Path, spies: Any, spec: str = _SPEC) -> int:
    return onboard._main(["--spec", _write(tmp_path, spec), "--submit", "--key", str(spies.key)])


def test_resume_skips_clone_and_mint_and_reports_everything_unchanged(rerun, tmp_path, capsys):
    assert _run(tmp_path, rerun) == 0
    rerun.provision_clone.assert_not_called()
    assert rerun.vm.method_calls == []  # never touched: no power, reconfigure or destroy
    args, kwargs = rerun.ensure_autostart.call_args
    assert args[1] == "v" and kwargs == {"submit": True, "vm": rerun.vm}  # the vetted VM object
    assert rerun.wait_ready.call_args.args[0] == "192.0.2.50"  # ssh_nic's static address
    rerun.retrieve_to_file.assert_called_once()
    rerun.onboard_vm.assert_called_once()
    out = capsys.readouterr().out
    for step in ("provision", "autostart", "credentials", "ssh_config"):
        assert f"{step}: unchanged" in out
    assert "readiness: ready" in out  # a check, not a piece of state


def test_resume_uses_vmware_tools_ip_when_the_nic_is_dhcp(rerun, tmp_path, monkeypatch):
    _onboarded_at(rerun, monkeypatch, "192.0.2.77")
    spec = _SPEC.replace('ip_cidr = "192.0.2.50/24"\n', "")
    rerun.vm = _vm(guest_ip="192.0.2.77", guest_net={1: ["192.0.2.77"]})
    assert _run(tmp_path, rerun, spec) == 0
    assert rerun.wait_ready.call_args.args[0] == "192.0.2.77"


def test_resume_ovf_source_also_skips_provision(rerun, tmp_path, monkeypatch):
    _onboarded_at(rerun, monkeypatch, "192.0.2.60")
    ovf = MagicMock(name="provision_ovf")
    monkeypatch.setattr(onboard, "provision_ovf", ovf)
    spec = (
        'name = "v"\ndatastore = "ds1"\nresource_pool = "rp1"\n'
        '[source]\nkind = "ovf"\npath = "/a.ovf"\n'
    )
    rerun.vm = _vm(cpu=2, mem=2048, guest_ip="192.0.2.60", portgroups=())
    assert _run(tmp_path, rerun, spec) == 0
    ovf.assert_not_called()


def test_autostart_change_is_reported_as_changed(rerun, tmp_path, capsys):
    rerun.ensure_autostart.return_value = AutostartResult(
        status="done", dry_run=False, changed=True, vm="v", host="h", plan=["p"]
    )
    assert _run(tmp_path, rerun) == 0
    assert "autostart: changed" in capsys.readouterr().out


def test_missing_local_creds_file_and_ssh_entry_are_reported_as_created(
    rerun, tmp_path, capsys, monkeypatch
):
    rerun.retrieve_to_file.return_value = RetrieveResult(
        vm="v", field="password", path=str(tmp_path / "v.pw"), state="created"
    )
    monkeypatch.setattr(onboard, "entry_state", lambda *a, **k: "created")
    assert _run(tmp_path, rerun) == 0
    out = capsys.readouterr().out
    assert "credentials: created" in out and "ssh_config: created" in out
    assert "provision: unchanged" in out


@pytest.mark.parametrize(
    ("vm_kwargs", "needle"),
    [
        ({"cpu": 8}, "cpu: spec 4, VM 8"),
        ({"cores": 4}, "cores_per_socket: spec 2, VM 4"),
        ({"mem": 4096}, "memory_mb: spec 8192, VM 4096"),
        ({"disk_gb": 50}, "disk: spec >= 100 GiB, VM 50 GiB"),
        ({"portgroups": ("pg-web",)}, "port groups"),
        ({"portgroups": ("pg-web", "Other")}, "port groups"),
    ],
)
def test_mismatch_is_blocked_exit_2_and_touches_nothing(rerun, tmp_path, capsys, vm_kwargs, needle):
    rerun.vm = _vm(**vm_kwargs)
    assert _run(tmp_path, rerun) == 2
    out = capsys.readouterr().out
    assert "blocked" in out and needle in out
    rerun.provision_clone.assert_not_called()
    rerun.ensure_autostart.assert_not_called()
    rerun.wait_ready.assert_not_called()
    rerun.onboard_vm.assert_not_called()
    assert rerun.vm.method_calls == []


def test_every_difference_is_listed(rerun, tmp_path, capsys):
    rerun.vm = _vm(cpu=8, mem=1024)
    assert _run(tmp_path, rerun) == 2
    out = capsys.readouterr().out
    assert "cpu: spec 4, VM 8" in out and "memory_mb: spec 8192, VM 1024" in out


def test_a_larger_disk_is_accepted(rerun, tmp_path):
    rerun.vm = _vm(disk_gb=500)
    assert _run(tmp_path, rerun) == 0


def test_unreadable_vm_state_is_blocked_not_a_pass(rerun, tmp_path, capsys):
    rerun.vm.config = None
    assert _run(tmp_path, rerun) == 2
    assert "blocked" in capsys.readouterr().out
    rerun.ensure_autostart.assert_not_called()


def test_powered_off_vm_is_blocked_never_powered_on(rerun, tmp_path, capsys):
    rerun.vm = _vm(power="poweredOff")
    assert _run(tmp_path, rerun) == 2
    assert "not powered on" in capsys.readouterr().out
    assert rerun.vm.method_calls == []
    rerun.wait_ready.assert_not_called()


def test_vm_without_a_vault_item_is_blocked_as_made_outside_this_flow(rerun, tmp_path, capsys):
    rerun.vault_get.side_effect = GuestVaultError("No guest credential stored for VM 'v'.")
    assert _run(tmp_path, rerun) == 2
    out = capsys.readouterr().out
    assert "blocked" in out and "outside this flow" in out and "Bitwarden" in out
    rerun.provision_clone.assert_not_called()
    rerun.ensure_autostart.assert_not_called()
    rerun.onboard_vm.assert_not_called()
    rerun.retrieve_to_file.assert_not_called()


def test_vault_failure_is_blocked_with_its_reason(rerun, tmp_path, capsys):
    rerun.vault_get.side_effect = GuestVaultError("bw-find failed for VM 'v' (exit 3).")
    assert _run(tmp_path, rerun) == 2
    out = capsys.readouterr().out
    assert "blocked" in out and "exit 3" in out and "outside this flow" not in out
    rerun.ensure_autostart.assert_not_called()


def test_vm_without_the_ssh_key_is_blocked(rerun, tmp_path, capsys):
    rerun.key.unlink()
    assert _run(tmp_path, rerun) == 2
    out = capsys.readouterr().out
    assert "blocked" in out and "SSH key" in out
    rerun.ensure_autostart.assert_not_called()


def test_no_vm_still_provisions_and_reports_created(rerun, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(onboard, "find_vms", lambda content, name: [])
    monkeypatch.setattr(onboard, "check_autostart_privilege", lambda si, spec: None)
    result = MagicMock(ip="192.0.2.50")
    rerun.provision_clone.return_value = result
    assert _run(tmp_path, rerun) == 0
    rerun.provision_clone.assert_called_once()
    assert "provision: created" in capsys.readouterr().out


def test_failure_wording_names_bitwarden(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(
        clone_mod.inject,
        "prepare",
        lambda *a, **k: (
            MagicMock(enabled=True, username="u", pubkey="p", password_hash="h"),
            "pw",
        ),
    )
    monkeypatch.setattr(clone_mod, "deploy", MagicMock(side_effect=ValueError("clone task failed")))
    spec = onboard.load_spec(_write(tmp_path, _SPEC))
    with caplog.at_level(logging.ERROR), pytest.raises(ValueError):
        clone_mod.provision_clone(MagicMock(), spec, submit=True)
    text = caplog.text
    assert "NOT persisted to Bitwarden" in text


def test_entry_is_current_reflects_the_include_file(tmp_path, monkeypatch):
    monkeypatch.setattr(sshconfig, "_ssh_dir", lambda: tmp_path / ".ssh")
    key = tmp_path / "key"
    assert sshconfig.entry_is_current("v", "192.0.2.50", key) is False
    sshconfig.onboard_vm("v", "192.0.2.50", key)
    assert sshconfig.entry_is_current("v", "192.0.2.50", key) is True
    assert sshconfig.entry_is_current("v", "192.0.2.51", key) is False


def test_entry_state_and_host_follow_the_include_file(tmp_path, monkeypatch):
    monkeypatch.setattr(sshconfig, "_ssh_dir", lambda: tmp_path / ".ssh")
    key = tmp_path / "key"
    assert sshconfig.entry_state("v", "192.0.2.50", key) == "created"
    assert sshconfig.entry_host("v") is None
    sshconfig.onboard_vm("v", "192.0.2.50", key)
    assert sshconfig.entry_state("v", "192.0.2.50", key) == "unchanged"
    assert sshconfig.entry_state("v", "192.0.2.51", key) == "changed"
    assert sshconfig.entry_state("w", "192.0.2.51", key) == "created"
    assert sshconfig.entry_host("v") == "192.0.2.50" and sshconfig.entry_host("w") is None
    (tmp_path / ".ssh" / "config").write_text("")  # Include line gone
    assert sshconfig.entry_state("v", "192.0.2.50", key) == "changed"


def _real_ssh(rerun, tmp_path, monkeypatch):
    monkeypatch.setattr(sshconfig, "_ssh_dir", lambda: tmp_path / ".ssh")
    monkeypatch.setattr(onboard, "entry_state", sshconfig.entry_state)
    monkeypatch.setattr(onboard, "onboard_vm", sshconfig.onboard_vm)


def test_ssh_block_with_another_ip_is_reported_changed(rerun, tmp_path, monkeypatch, capsys):
    _real_ssh(rerun, tmp_path, monkeypatch)
    sshconfig.onboard_vm("v", "192.0.2.49", rerun.key)
    assert _run(tmp_path, rerun) == 0
    assert "ssh_config: changed" in capsys.readouterr().out
    assert "HostName 192.0.2.50" in (tmp_path / ".ssh/config.d/vcenter-vms").read_text()


def test_identical_ssh_block_is_reported_unchanged_and_missing_is_created(
    rerun, tmp_path, monkeypatch, capsys
):
    _real_ssh(rerun, tmp_path, monkeypatch)
    sshconfig.onboard_vm("v", "192.0.2.50", rerun.key)
    assert _run(tmp_path, rerun) == 0
    assert "ssh_config: unchanged" in capsys.readouterr().out
    (tmp_path / ".ssh/config.d/vcenter-vms").unlink()
    assert _run(tmp_path, rerun) == 0
    assert "ssh_config: created" in capsys.readouterr().out


def test_resume_autostart_failure_does_not_claim_a_vm_was_created(rerun, tmp_path, capsys):
    rerun.ensure_autostart.return_value = AutostartResult(
        status="failed",
        dry_run=False,
        changed=False,
        vm="v",
        host="h",
        plan=["p"],
        reason="ReconfigureAutostart failed: NoPermission",
    )
    assert _run(tmp_path, rerun) == 1
    out = capsys.readouterr().out
    assert "the VM was created" not in out and "existing VM was not changed" in out


def test_resume_does_not_run_the_new_vm_autostart_privilege_preflight(rerun, tmp_path, monkeypatch):
    pre = MagicMock(return_value="would block")
    monkeypatch.setattr(onboard, "check_autostart_privilege", pre)
    assert _run(tmp_path, rerun) == 0
    pre.assert_not_called()


# --- the address is chosen like the deploy path (guest.net by the ssh_nic MAC) --------


def test_dhcp_ssh_nic_uses_its_own_nic_address_not_the_tools_primary(rerun, tmp_path, monkeypatch):
    _onboarded_at(rerun, monkeypatch, "192.0.2.77")
    spec = _SPEC.replace('ip_cidr = "192.0.2.50/24"\n', "")  # ssh_nic = 1 is DHCP
    rerun.vm = _vm(guest_ip="198.51.100.20", guest_net={0: ["198.51.100.20"], 1: ["192.0.2.77"]})
    assert _run(tmp_path, rerun, spec) == 0
    assert rerun.wait_ready.call_args.args[0] == "192.0.2.77"


def test_static_ssh_nic_address_the_vm_does_not_report_is_blocked(rerun, tmp_path, capsys):
    rerun.vm = _vm(guest_net={1: ["192.0.2.99"]})
    assert _run(tmp_path, rerun) == 2
    out = capsys.readouterr().out
    assert "spec ip 192.0.2.50, VM reports 192.0.2.99" in out
    rerun.ensure_autostart.assert_not_called()
    rerun.wait_ready.assert_not_called()


def test_static_ssh_nic_address_is_accepted_when_tools_reports_it_or_nothing(rerun, tmp_path):
    rerun.vm = _vm(guest_net={1: ["fe80::1", "192.0.2.50"]})
    assert _run(tmp_path, rerun) == 0
    rerun.vm = _vm(guest_net={})
    assert _run(tmp_path, rerun) == 0
    assert rerun.wait_ready.call_args.args[0] == "192.0.2.50"


def test_dhcp_ssh_nic_with_no_tools_address_is_blocked(rerun, tmp_path, capsys):
    spec = _SPEC.replace('ip_cidr = "192.0.2.50/24"\n', "")
    rerun.vm = _vm(guest_ip="198.51.100.20", guest_net={0: ["198.51.100.20"]})
    assert _run(tmp_path, rerun, spec) == 2
    assert "reports no address for ssh_nic 1" in capsys.readouterr().out


def test_ssh_nic_port_group_that_is_not_on_exactly_one_card_is_blocked(rerun, tmp_path, capsys):
    rerun.vm = _vm(portgroups=("pg-web", "Other"))
    assert _run(tmp_path, rerun) == 2
    assert "cannot map ssh_nic 1" in capsys.readouterr().out


def test_extra_nic_on_a_listed_port_group_is_blocked(rerun, tmp_path, capsys):
    rerun.vm = _vm(extra_cards=1)
    assert _run(tmp_path, rerun) == 2
    assert "nics: spec 2, VM 3 network cards" in capsys.readouterr().out


# --- a same-named VM that onboard did not make is blocked before any write -------------


def _assert_nothing_written(rerun) -> None:
    rerun.provision_clone.assert_not_called()
    rerun.ensure_autostart.assert_not_called()  # the host autostart write
    rerun.wait_ready.assert_not_called()
    rerun.retrieve_to_file.assert_not_called()
    rerun.onboard_vm.assert_not_called()
    assert rerun.vm.method_calls == []


def test_vm_newer_than_its_vault_item_is_blocked_before_autostart(rerun, tmp_path, capsys):
    rerun.vm.config.createDate = dt.datetime(2026, 11, 1, tzinfo=dt.UTC)  # made by hand later
    assert _run(tmp_path, rerun) == 2
    assert "created after its Bitwarden item" in capsys.readouterr().out
    _assert_nothing_written(rerun)


def test_vm_without_an_ssh_entry_for_its_address_is_blocked(rerun, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(onboard, "entry_host", lambda name: None)
    assert _run(tmp_path, rerun) == 2
    assert "ssh entry names no host" in capsys.readouterr().out
    _assert_nothing_written(rerun)


def test_ssh_entry_for_another_address_is_blocked(rerun, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(onboard, "entry_host", lambda name: "192.0.2.49")
    assert _run(tmp_path, rerun) == 2
    assert "ssh entry names 192.0.2.49, the VM is at 192.0.2.50" in capsys.readouterr().out
    _assert_nothing_written(rerun)


def test_vault_item_recording_another_ip_is_blocked(rerun, tmp_path, capsys):
    rerun.vault_get.return_value = {**rerun.vault_get.return_value, "ip": "192.0.2.49"}
    assert _run(tmp_path, rerun) == 2
    assert "Bitwarden item records ip 192.0.2.49" in capsys.readouterr().out
    _assert_nothing_written(rerun)


@pytest.mark.parametrize("stamp", [None, "not-a-date"])
def test_unreadable_vault_timestamp_is_blocked(rerun, tmp_path, capsys, stamp):
    data = {k: v for k, v in rerun.vault_get.return_value.items() if k != "created_utc"}
    rerun.vault_get.return_value = {**data, **({"created_utc": stamp} if stamp else {})}
    assert _run(tmp_path, rerun) == 2
    assert "cannot compare the VM's creation time" in capsys.readouterr().out
    _assert_nothing_written(rerun)


def test_unreadable_vm_creation_time_is_blocked(rerun, tmp_path, capsys):
    rerun.vm.config.createDate = None
    assert _run(tmp_path, rerun) == 2
    assert "cannot compare" in capsys.readouterr().out
    _assert_nothing_written(rerun)


def test_vm_without_a_marker_resumes_via_vault_item_and_ssh_entry(rerun, tmp_path, capsys):
    # No marker on the VM at all: the vault item (ip, created_utc after the VM) plus the ssh
    # entry for the same address are the provenance, and a clean re-run resumes.
    assert _run(tmp_path, rerun) == 0
    assert "provision: unchanged" in capsys.readouterr().out


def test_two_vms_with_the_name_and_no_folder_is_ambiguous_and_blocked(
    rerun, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(onboard, "find_vms", lambda content, name: [rerun.vm, _vm()])
    assert _run(tmp_path, rerun) == 2
    assert "2 VMs are named 'v'" in capsys.readouterr().out
    _assert_nothing_written(rerun)


def _folders(monkeypatch, rerun, parents):
    prod = MagicMock(name="prod-folder")
    monkeypatch.setattr(onboard, "find_folder", lambda content, name: prod)
    vms = []
    for parent in parents:
        vm = _vm()
        vm.parent = prod if parent == "prod" else MagicMock(name="other-folder")
        vms.append(vm)
    monkeypatch.setattr(onboard, "find_vms", lambda content, name: vms)
    return vms


def test_vm_in_another_folder_is_not_the_spec_vm_and_a_new_one_is_cloned(
    rerun, tmp_path, monkeypatch, capsys
):
    _folders(monkeypatch, rerun, ["lab"])
    monkeypatch.setattr(onboard, "check_autostart_privilege", lambda si, spec: None)
    rerun.provision_clone.return_value = MagicMock(ip="192.0.2.50")
    assert _run(tmp_path, rerun, 'folder = "prod"\n' + _SPEC) == 0
    rerun.provision_clone.assert_called_once()
    assert "provision: created" in capsys.readouterr().out


def test_same_name_in_two_folders_resumes_only_the_spec_folder_vm(
    rerun, tmp_path, monkeypatch, capsys
):
    vms = _folders(monkeypatch, rerun, ["lab", "prod"])
    vms[0].config.createDate = dt.datetime(2026, 11, 1, tzinfo=dt.UTC)  # the stranger: not used
    assert _run(tmp_path, rerun, 'folder = "prod"\n' + _SPEC) == 0
    rerun.provision_clone.assert_not_called()
    assert "provision: unchanged" in capsys.readouterr().out


def test_find_vms_returns_every_match_and_destroys_the_view():
    from vcenter.inventory import find_vms

    a, b, c = (MagicMock(name=n) for n in "abc")
    a.name, b.name, c.name = "v", "x", "v"
    content = MagicMock()
    view = content.viewManager.CreateContainerView.return_value
    view.view = [a, b, c]
    assert find_vms(content, "v") == [a, c]
    view.Destroy.assert_called_once()


# --- --ro shows whether a re-run would resume or block ---------------------------------


def _ro(tmp_path, rerun) -> int:
    return onboard._main(["--spec", _write(tmp_path, _SPEC), "--ro", "--key", str(rerun.key)])


def test_ro_preflight_reports_resume_ok_and_changes_nothing(rerun, tmp_path, capsys):
    assert _ro(tmp_path, rerun) == 0
    assert "[PREFLIGHT] resume: ok" in capsys.readouterr().out
    _assert_nothing_written(rerun)


def test_ro_preflight_reports_blocked_with_the_reasons(rerun, tmp_path, capsys):
    rerun.vm = _vm(cpu=8)
    assert _ro(tmp_path, rerun) == 2
    out = capsys.readouterr().out
    assert "blocked" in out and "cpu: spec 4, VM 8" in out
    _assert_nothing_written(rerun)


def test_ro_preflight_for_a_new_vm_says_there_is_nothing_to_resume(
    rerun, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(onboard, "find_vms", lambda content, name: [])
    assert _ro(tmp_path, rerun) == 0
    assert "nothing to resume" in capsys.readouterr().out
    rerun.provision_clone.assert_not_called()


def test_autostart_is_written_for_the_vetted_vm_not_a_same_named_one_elsewhere(
    rerun,
    tmp_path,
    monkeypatch,
    fake_session,  # noqa: F811
):
    """Two VMs named v (lab first, then prod), spec folder prod. The real find_vms and the
    real host._locate: the VM autostart acts on must be the prod VM the precheck verified."""
    from vcenter import host as host_mod
    from vcenter import inventory

    prod_folder = MagicMock(name="prod-folder")
    lab_vm = _vm(guest_ip="192.0.2.50", guest_net={1: ["192.0.2.50"]})
    lab_vm.parent = MagicMock(name="lab-folder")
    prod_vm = _vm(guest_ip="192.0.2.50", guest_net={1: ["192.0.2.50"]})
    prod_vm.parent = prod_folder
    for vm in (lab_vm, prod_vm):
        vm.name = "v"
        vm.runtime.host = vim.HostSystem("host-1")
    content = fake_session.RetrieveContent.return_value
    content.viewManager.CreateContainerView.return_value.view = [lab_vm, prod_vm]
    monkeypatch.setattr(onboard, "find_vms", inventory.find_vms)
    monkeypatch.setattr(host_mod, "find_vms", inventory.find_vms)
    monkeypatch.setattr(onboard, "find_folder", lambda c, n: prod_folder)
    targeted: list[object] = []

    def _autostart(si, vm_name, *, submit, vm=None):
        targeted.append(host_mod._locate(si, vm_name, vm)[0])  # what ensure_autostart acts on
        return AutostartResult(
            status="done", dry_run=False, changed=True, vm=vm_name, host="h", plan=["p"]
        )

    monkeypatch.setattr(onboard, "ensure_autostart", _autostart)
    assert _run(tmp_path, rerun, 'folder = "prod"\n' + _SPEC) == 0
    assert targeted == [prod_vm] and targeted[0] is not lab_vm


# --- end-to-end resume steps: real retrieve_to_file (only the vault boundary stubbed) ---


def _real_creds(monkeypatch, value: str) -> None:
    from vcenter.guest import creds as creds_mod

    monkeypatch.setattr(onboard, "retrieve_to_file", creds_mod.retrieve_to_file)

    @contextmanager
    def _vault(role):
        yield MagicMock(get=lambda vm: {"username": "devops", "password": value})

    monkeypatch.setattr(creds_mod, "guest_vault", _vault)


def _creds_file(tmp_path: Path, text: str, mode: int = 0o600) -> Path:
    path = tmp_path / ".vcenter-creds" / "v.password"
    path.write_text(text)
    path.chmod(mode)
    return path


def test_default_creds_file_already_holding_the_vault_value_is_unchanged(
    rerun, tmp_path, monkeypatch, capsys
):
    _real_creds(monkeypatch, "same")
    local = _creds_file(tmp_path, "same")
    before = local.stat().st_ino
    assert _run(tmp_path, rerun) == 0
    assert "credentials: unchanged" in capsys.readouterr().out
    assert local.stat().st_ino == before  # not rewritten


def test_default_creds_file_rewritten_from_the_vault_is_reported_changed(
    rerun, tmp_path, monkeypatch, capsys
):
    _real_creds(monkeypatch, "NEW-from-vault")
    local = _creds_file(tmp_path, "OLD-local")
    assert _run(tmp_path, rerun) == 0
    assert local.read_text() == "NEW-from-vault"
    assert "credentials: changed" in capsys.readouterr().out


def test_default_creds_file_missing_is_created(rerun, tmp_path, monkeypatch, capsys):
    _real_creds(monkeypatch, "pw")
    (tmp_path / ".vcenter-creds" / "v.password").unlink()
    assert _run(tmp_path, rerun) == 0
    assert "credentials: created" in capsys.readouterr().out


def test_explicit_creds_path_from_the_first_run_resumes_unchanged(
    rerun, tmp_path, monkeypatch, capsys
):
    _real_creds(monkeypatch, "pw")
    explicit = tmp_path / "mycreds.pw"
    explicit.write_text("pw")
    explicit.chmod(0o600)
    argv = [
        "--spec",
        _write(tmp_path, _SPEC),
        "--submit",
        "--key",
        str(rerun.key),
        "--creds-to-file",
        str(explicit),
    ]
    assert onboard._main(argv) == 0
    out = capsys.readouterr().out
    assert "credentials: unchanged" in out and "ssh_config: unchanged" in out


def test_explicit_creds_path_with_other_content_is_still_refused(
    rerun, tmp_path, monkeypatch, capsys
):
    _real_creds(monkeypatch, "pw")
    explicit = tmp_path / "mycreds.pw"
    explicit.write_text("someone-elses")
    explicit.chmod(0o600)
    argv = [
        "--spec",
        _write(tmp_path, _SPEC),
        "--submit",
        "--key",
        str(rerun.key),
        "--creds-to-file",
        str(explicit),
    ]
    assert onboard._main(argv) == 1
    assert "differs from the vault" in capsys.readouterr().out
    assert explicit.read_text() == "someone-elses"


def test_explicit_creds_path_is_refused_on_a_new_vm_even_with_equal_content(
    rerun, tmp_path, monkeypatch
):
    _real_creds(monkeypatch, "pw")
    monkeypatch.setattr(onboard, "find_vms", lambda content, name: [])
    monkeypatch.setattr(onboard, "check_autostart_privilege", lambda si, spec: None)
    rerun.provision_clone.return_value = MagicMock(ip="192.0.2.50")
    explicit = tmp_path / "mycreds.pw"
    explicit.write_text("pw")
    explicit.chmod(0o600)
    argv = [
        "--spec",
        _write(tmp_path, _SPEC),
        "--submit",
        "--key",
        str(rerun.key),
        "--creds-to-file",
        str(explicit),
    ]
    assert onboard._main(argv) == 1  # strict O_EXCL contract kept off the resume path


@pytest.mark.parametrize(("nested", "code"), [(True, 0), (False, 2)])
def test_written_nested_hv_is_compared(rerun, tmp_path, capsys, nested, code):
    rerun.vm = _vm()
    rerun.vm.config.nestedHVEnabled = nested
    spec = _SPEC.replace("autostart = true\n", "autostart = true\nnested_hv = true\n")
    assert _run(tmp_path, rerun, spec=spec) == code
    if code:
        assert "nested_hv: spec True, VM False" in capsys.readouterr().out
