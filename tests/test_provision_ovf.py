# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportCallIssue=false
"""Hermetic tests for vcenter.provision.ovf — native import (mocked lease/HTTP)."""

from __future__ import annotations

import io
import tarfile
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

from vcenter.guest.inject import FinalizeResult, GuestPlan
from vcenter.provision import ovf
from vcenter.provision.spec import VmSpec
from vcenter.tasks import TaskTimeout

_GUESTINFO_OVF = """<?xml version="1.0" encoding="UTF-8"?>
<Envelope xmlns="http://schemas.dmtf.org/ovf/envelope/1">
  <VirtualSystem ovf:id="app" xmlns:ovf="http://schemas.dmtf.org/ovf/envelope/1">
    <ProductSection>
      <Property ovf:key="guestinfo.userdata" ovf:type="string" ovf:value=""/>
    </ProductSection>
  </VirtualSystem>
</Envelope>"""

_NO_GUESTINFO_OVF = "<Envelope/>"

_ENABLED_PLAN = GuestPlan(
    enabled=True, username="devops", pubkey="ssh-ed25519 AAAA...", password_hash="$6$h"
)
_DISABLED_PLAN = GuestPlan(enabled=False, username="devops", pubkey=None, password_hash=None)
_OK_FINALIZE_RESULT = FinalizeResult(ssh_ok=True, ssh_error=None, store_ok=True, store_error=None)


def _ovf_file(tmp_path: Path) -> str:
    (tmp_path / "app.ovf").write_text("<Envelope/>", encoding="utf-8")
    (tmp_path / "disk-0.vmdk").write_bytes(b"VMDKDATA")
    return str(tmp_path / "app.ovf")


def _ova_file(tmp_path: Path) -> str:
    ova = tmp_path / "app.ova"
    with tarfile.open(ova, "w") as tf:
        for name, data in (("app.ovf", b"<Envelope/>"), ("disk-0.vmdk", b"VMDKDATA")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return str(ova)


def _spec(path: str, *, kind: str = "ovf", **fields: Any) -> VmSpec:
    data: dict[str, Any] = {
        "name": "appliance1",
        "datastore": "ds1",
        "resource_pool": "rp1",
        "source": {"kind": kind, "path": path},
    }
    data.update(fields)
    return VmSpec.model_validate(data)


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch):
    """Patch inventory + a working CreateImportSpec/ImportVApp/lease happy path."""
    file_item = MagicMock(deviceId="file1", path="disk-0.vmdk")
    import_result = MagicMock()
    import_result.error = []
    import_result.fileItem = [file_item]
    import_result.importSpec = MagicMock(name="importSpec")

    ovf_manager = MagicMock(name="ovfManager")
    ovf_manager.CreateImportSpec.return_value = import_result
    content = MagicMock(name="content")
    content.ovfManager = ovf_manager

    lease = MagicMock(name="lease")
    lease.state = vim.HttpNfcLease.State.ready
    lease.info.deviceUrl = [MagicMock(importKey="file1", url="https://*/nfc/disk-0")]

    pool = MagicMock(name="pool")
    pool.ImportVApp.return_value = lease

    folder = MagicMock(name="folder")
    dc = MagicMock()
    dc.vmFolder = folder

    vm = MagicMock(name="vm")
    find_vm_calls: list[Any] = []

    def _find_vm(*a, **k):
        # First call = STAGE duplicate-name guard (must be absent); any call after the
        # live import completes = the post-import power-on lookup (must resolve).
        find_vm_calls.append((a, k))
        return None if len(find_vm_calls) == 1 else vm

    monkeypatch.setattr(ovf, "all_of", lambda *a, **k: [dc])
    run_task_mock = MagicMock(name="run_task", side_effect=lambda task, **_kw: task.info.result)
    monkeypatch.setattr(ovf, "find_vm", _find_vm)
    monkeypatch.setattr(ovf, "run_task", run_task_mock)
    monkeypatch.setattr(ovf, "find_datastore", lambda *a, **k: MagicMock())
    monkeypatch.setattr(ovf, "find_resource_pool", lambda *a, **k: pool)
    monkeypatch.setattr(ovf, "find_folder", lambda *a, **k: folder)
    monkeypatch.setattr(ovf, "find_network", lambda *a, **k: MagicMock())
    monkeypatch.setattr(ovf, "_sleep", lambda *_a: None)
    monkeypatch.setattr(ovf, "_monotonic", lambda: 0.0)
    # Guest-injection now runs unconditionally on every provision_ovf() call.
    # Default to a DISABLED plan so the pre-existing OVF tests (which predate injection
    # and never mock it) don't hit keys.read_public_key()/a real Bitwarden call.
    # Injection-specific tests below override this with an enabled plan.
    monkeypatch.setattr(ovf.inject, "prepare", lambda *a, **k: (_DISABLED_PLAN, None))

    si = MagicMock(name="si")
    si.RetrieveContent.return_value = content
    # Cookie-absence is now a hard fail-fast rather than a warn-and-
    # proceed fallback -- defaulting every test into "no cookie" would mean no
    # submit-path test could reach its own code under test. Default to a present
    # cookie; the one test that exercises the absence path
    # (test_upload_omits_cookie_header_when_absent) sets cookie="" explicitly.
    si._stub = MagicMock(cookie='vmware_soap_session="fixture"')

    # Injected HTTP client + keepalive spies
    client = MagicMock(name="client")
    client.__enter__.return_value = client
    client.__exit__.return_value = False
    client.put.return_value = MagicMock(name="resp")
    ka_seen: list[Any] = []

    @contextmanager
    def fake_ka(lease_arg):
        ka_seen.append(lease_arg)
        yield

    return {
        "si": si,
        "pool": pool,
        "lease": lease,
        "client": client,
        "client_factory": lambda: client,
        "keepalive": fake_ka,
        "ka_seen": ka_seen,
        "ovf_manager": ovf_manager,
        "import_result": import_result,
        "vm": vm,
        "run_task": run_task_mock,
    }


def _run(env, spec, **kw):
    return ovf.provision_ovf(
        env["si"],
        spec,
        vcenter_host="vc.example",
        client_factory=env["client_factory"],
        keepalive_factory=env["keepalive"],
        **kw,
    )


class TestStage:
    def test_requires_ovf_source(self, env):
        spec = VmSpec.model_validate({"name": "v", "source": {"kind": "iso", "iso_path": "[d] x"}})
        with pytest.raises(TypeError, match="ovf/ova source"):
            _run(env, spec)

    def test_duplicate_rejected(self, env, monkeypatch, tmp_path):
        monkeypatch.setattr(ovf, "find_vm", lambda *a, **k: MagicMock())
        with pytest.raises(ValueError, match="already exists"):
            _run(env, _spec(_ovf_file(tmp_path)))

    def test_missing_datastore_rejected(self, env, tmp_path):
        spec = _spec(_ovf_file(tmp_path))
        object.__setattr__(spec, "datastore", None)
        with pytest.raises(ValueError, match="requires 'datastore'"):
            _run(env, spec)

    def test_unresolved_pool_rejected(self, env, monkeypatch, tmp_path):
        monkeypatch.setattr(ovf, "find_resource_pool", lambda *a, **k: None)
        with pytest.raises(ValueError, match="Resource pool 'rp1' not found"):
            _run(env, _spec(_ovf_file(tmp_path)))

    def test_unresolved_network_mapping_rejected(self, env, monkeypatch, tmp_path):
        monkeypatch.setattr(ovf, "find_network", lambda *a, **k: None)
        spec = _spec(
            _ovf_file(tmp_path),
            source={
                "kind": "ovf",
                "path": _ovf_file(tmp_path),
                "network_mapping": {"VM Network": "pg-missing"},
            },
        )
        with pytest.raises(ValueError, match="Network 'pg-missing'"):
            _run(env, spec)

    def test_create_import_spec_error_rejected(self, env, tmp_path):
        env["import_result"].error = [MagicMock(msg="unknown network 'X'")]
        with pytest.raises(ValueError, match="import spec invalid"):
            _run(env, _spec(_ovf_file(tmp_path)))


class TestHardwareOverride:
    def test_cpu_memory_applied_to_import_spec(self, env, tmp_path):
        spec = _spec(_ovf_file(tmp_path), cpu=8, cores_per_socket=2, memory_mb=32768)
        _run(env, spec)
        config_spec = env["import_result"].importSpec.configSpec
        assert config_spec.numCPUs == 8
        assert config_spec.numCoresPerSocket == 2
        assert config_spec.memoryMB == 32768


def _hardware_devices_with_disk(capacity_kb: int) -> list:
    """A live VM's `config.hardware.device` list: one non-disk device (proves the
    isinstance filter doesn't match the wrong entry) + one VirtualDisk with
    *capacity_kb*. Real vim.* DataObjects per this repo's hermetic-testing
    convention -- a MagicMock auto-vivified device list would fail the resize's
    isinstance() check and isn't iterable in the first place.
    """
    return [
        vim.vm.device.VirtualE1000(),
        vim.vm.device.VirtualDisk(capacityInKB=capacity_kb),
    ]


class TestDiskOverride:
    _FIXTURE_KB = 4 * 1024 * 1024  # ~4 GiB, mimics a small cloud-image descriptor

    def test_dry_run_preview_shows_post_import_resize(self, env, tmp_path, capsys):
        """Dry-run never resolves a live VM -- no env['vm'] fixture setup needed."""
        spec = _spec(_ovf_file(tmp_path), disks=[{"size_gb": 150}])
        _run(env, spec)

        env["pool"].ImportVApp.assert_not_called()
        out = capsys.readouterr().out
        assert "150" in out and "GiB" in out
        assert "resiz" in out.lower()
        assert "after import" in out.lower()

    def test_submit_grow_issues_reconfig_before_power_on(self, env, tmp_path):
        env["vm"].config.hardware.device = _hardware_devices_with_disk(self._FIXTURE_KB)
        spec = _spec(_ovf_file(tmp_path), disks=[{"size_gb": 150}])
        _run(env, spec, submit=True)

        env["vm"].ReconfigVM_Task.assert_called_once()
        config_spec = env["vm"].ReconfigVM_Task.call_args.kwargs["spec"]
        assert len(config_spec.deviceChange) == 1
        dev_change = config_spec.deviceChange[0]
        assert dev_change.operation == vim.vm.device.VirtualDeviceSpec.Operation.edit
        assert dev_change.device.capacityInKB == 150 * 1024 * 1024
        assert dev_change.device.capacityInBytes == 150 * 1024 * 1024 * 1024

        # Resize must land before power-on -- both share the same vm handle.
        method_names = [c[0] for c in env["vm"].mock_calls if c[0]]
        assert method_names.index("ReconfigVM_Task") < method_names.index("PowerOnVM_Task")

    def test_no_disks_never_reconfigures(self, env, tmp_path):
        env["vm"].config.hardware.device = _hardware_devices_with_disk(self._FIXTURE_KB)
        spec = _spec(_ovf_file(tmp_path))
        _run(env, spec, submit=True)
        env["vm"].ReconfigVM_Task.assert_not_called()

    def test_multiple_disks_rejected(self, env, tmp_path):
        spec = _spec(
            _ovf_file(tmp_path), disks=[{"size_gb": 150}, {"size_gb": 80, "unit_number": 1}]
        )
        with pytest.raises(ValueError, match="multi-disk"):
            _run(env, spec)
        env["ovf_manager"].CreateImportSpec.assert_not_called()

    def test_shrink_rejected(self, env, tmp_path):
        env["vm"].config.hardware.device = _hardware_devices_with_disk(self._FIXTURE_KB)
        spec = _spec(_ovf_file(tmp_path), disks=[{"size_gb": 1}])
        with pytest.raises(ValueError, match="smaller"):
            _run(env, spec, submit=True)
        env["vm"].ReconfigVM_Task.assert_not_called()

    def test_exact_size_noop_skips_reconfigure(self, env, tmp_path):
        env["vm"].config.hardware.device = _hardware_devices_with_disk(self._FIXTURE_KB)
        spec = _spec(_ovf_file(tmp_path), disks=[{"size_gb": 4}])
        _run(env, spec, submit=True)
        env["vm"].ReconfigVM_Task.assert_not_called()

    def test_missing_virtualdisk_device_raises(self, env, tmp_path):
        env["vm"].config.hardware.device = [vim.vm.device.VirtualE1000()]
        spec = _spec(_ovf_file(tmp_path), disks=[{"size_gb": 150}])
        with pytest.raises(ValueError, match="VirtualDisk"):
            _run(env, spec, submit=True)


class TestPause:
    def test_dry_run_validates_but_does_not_import(self, env, tmp_path):
        res = _run(env, _spec(_ovf_file(tmp_path)))
        assert res.dry_run is True and res.file_count == 1 and res.is_ova is False
        env["ovf_manager"].CreateImportSpec.assert_called_once()
        env["pool"].ImportVApp.assert_not_called()

    def test_dry_run_detects_ova(self, env, tmp_path):
        res = _run(env, _spec(_ova_file(tmp_path), kind="ova"))
        assert res.is_ova is True


class TestSubmit:
    def test_submit_ovf_uploads_and_completes(self, env, tmp_path):
        res = _run(env, _spec(_ovf_file(tmp_path)), submit=True)
        assert res.dry_run is False and res.uploaded == 1
        env["pool"].ImportVApp.assert_called_once()
        env["client"].put.assert_called_once()
        # url '*' replaced with host
        assert env["client"].put.call_args.args[0] == "https://vc.example/nfc/disk-0"
        env["lease"].HttpNfcLeaseComplete.assert_called_once()
        assert env["ka_seen"] == [env["lease"]]  # keepalive wrapped the upload

    def test_submit_ova_streams_from_tar(self, env, tmp_path):
        res = _run(env, _spec(_ova_file(tmp_path), kind="ova"), submit=True)
        assert res.uploaded == 1 and res.is_ova is True
        env["client"].put.assert_called_once()

    def test_lease_error_state_raises(self, env, tmp_path):
        env["lease"].state = vim.HttpNfcLease.State.error
        with pytest.raises(ValueError, match="HttpNfcLease error"):
            _run(env, _spec(_ovf_file(tmp_path)), submit=True)

    def test_wait_lease_ready_failure_aborts_lease_and_wraps_error(self, env, tmp_path):
        env["lease"].state = vim.HttpNfcLease.State.error
        env["lease"].error = "some low-level fault"
        with pytest.raises(ValueError, match="failed to become ready") as exc_info:
            _run(env, _spec(_ovf_file(tmp_path)), submit=True)
        env["lease"].HttpNfcLeaseAbort.assert_called_once()
        assert exc_info.value.__cause__ is not None

    def test_lease_complete_failure_aborts_lease_and_wraps_error(self, env, tmp_path):
        env["lease"].HttpNfcLeaseComplete.side_effect = RuntimeError("complete boom")
        with pytest.raises(ValueError, match="Failed to complete NFC lease") as exc_info:
            _run(env, _spec(_ovf_file(tmp_path)), submit=True)
        env["lease"].HttpNfcLeaseAbort.assert_called_once()
        assert exc_info.value.__cause__ is not None

    def test_missing_device_url_raises(self, env, tmp_path):
        env["lease"].info.deviceUrl = [MagicMock(importKey="other", url="x")]
        with pytest.raises(ValueError, match="No lease deviceUrl"):
            _run(env, _spec(_ovf_file(tmp_path)), submit=True)

    def test_upload_failure_aborts_and_raises(self, env, tmp_path):
        env["client"].put.return_value.raise_for_status.side_effect = RuntimeError("502")
        with pytest.raises(ValueError, match="Failed to upload 'disk-0.vmdk'"):
            _run(env, _spec(_ovf_file(tmp_path)), submit=True)
        env["lease"].HttpNfcLeaseAbort.assert_called_once()

    def test_upload_forwards_soap_session_cookie(self, env, tmp_path):
        """NFC's ESXi-host upload endpoint 403s without the SOAP session cookie."""
        env["si"]._stub.cookie = 'vmware_soap_session="abc123"'
        _run(env, _spec(_ovf_file(tmp_path)), submit=True)
        headers = env["client"].put.call_args.kwargs["headers"]
        assert headers["Cookie"] == 'vmware_soap_session="abc123"'

    def test_upload_omits_cookie_header_when_absent(self, env, tmp_path):
        """Cookie-absence is a hard fail-fast: the upload must raise ValueError and
        abort the lease BEFORE any PUT is attempted -- never proceed to the doomed
        403. Set explicitly since the fixture now defaults to a present cookie."""
        env["si"]._stub.cookie = ""
        with pytest.raises(ValueError, match="(?i)no soap session cookie"):
            _run(env, _spec(_ovf_file(tmp_path)), submit=True)
        env["lease"].HttpNfcLeaseAbort.assert_called_once()
        env["client"].put.assert_not_called()

    def test_upload_pins_overwrite_header(self, env, tmp_path):
        """Pure regression pin on already-correct behavior (_put_disk) --
        not a new code path."""
        env["si"]._stub.cookie = 'vmware_soap_session="abc123"'
        _run(env, _spec(_ovf_file(tmp_path)), submit=True)
        headers = env["client"].put.call_args.kwargs["headers"]
        assert headers["Overwrite"] == "t"

    def test_power_on_true_powers_on_after_import(self, env, tmp_path):
        res = _run(env, _spec(_ovf_file(tmp_path), power_on=True), submit=True)
        assert res.powered_on is True

    def test_power_on_false_leaves_vm_off(self, env, tmp_path):
        res = _run(env, _spec(_ovf_file(tmp_path), power_on=False), submit=True)
        assert res.powered_on is False

    def test_power_on_true_but_vm_not_found_raises(self, env, tmp_path, monkeypatch):
        monkeypatch.setattr(ovf, "find_vm", lambda *a, **k: None)
        with pytest.raises(ValueError, match="could not be found to power on"):
            _run(env, _spec(_ovf_file(tmp_path), power_on=True), submit=True)

    def test_power_on_failure_raises(self, env, tmp_path):
        env["run_task"].side_effect = RuntimeError("boom")
        with pytest.raises(ValueError, match="failed to power on"):
            _run(env, _spec(_ovf_file(tmp_path), power_on=True), submit=True)


class TestNicsRejected:
    def test_nics_on_ovf_source_raises(self, env, tmp_path):
        spec = _spec(_ovf_file(tmp_path), nics=[{"portgroup": "VM Network"}])
        with pytest.raises(ValueError, match="network_mapping"):
            _run(env, spec)
        env["ovf_manager"].CreateImportSpec.assert_not_called()


class TestPreviewFolder:
    def test_dry_run_preview_shows_folder(self, env, tmp_path, capsys):
        _run(env, _spec(_ovf_file(tmp_path), folder="MyFolder"))
        assert "folder=MyFolder" in capsys.readouterr().out

    def test_dry_run_preview_shows_default_when_no_folder(self, env, tmp_path, capsys):
        _run(env, _spec(_ovf_file(tmp_path)))
        assert "folder=(default)" in capsys.readouterr().out


def _guestinfo_ovf_file(tmp_path: Path) -> str:
    (tmp_path / "app.ovf").write_text(_GUESTINFO_OVF, encoding="utf-8")
    (tmp_path / "disk-0.vmdk").write_bytes(b"VMDKDATA")
    return str(tmp_path / "app.ovf")


class TestGuestInjection:
    def test_ovf_import_folds_guestinfo_when_descriptor_declares_it(
        self, env, monkeypatch, tmp_path
    ):
        monkeypatch.setattr(ovf.inject, "prepare", lambda *a, **k: (_ENABLED_PLAN, None))
        _run(env, _spec(_guestinfo_ovf_file(tmp_path)))
        keys = {ov.key for ov in env["import_result"].importSpec.configSpec.extraConfig}
        assert keys == {
            "guestinfo.metadata",
            "guestinfo.metadata.encoding",
            "guestinfo.userdata",
            "guestinfo.userdata.encoding",
        }

    def test_ovf_import_skips_loudly_when_descriptor_lacks_guestinfo(
        self, env, monkeypatch, tmp_path, capsys
    ):
        monkeypatch.setattr(ovf.inject, "prepare", lambda *a, **k: (_ENABLED_PLAN, None))
        _run(env, _spec(_ovf_file(tmp_path)))
        out = capsys.readouterr().out
        assert "[GUEST-INJECT] SKIPPED:" in out
        assert "guestinfo.userdata" in out or "unconfirmed" in out
        assert not list(env["import_result"].importSpec.configSpec.extraConfig)

    def test_ovf_import_skips_loudly_when_guest_inject_false(
        self, env, monkeypatch, tmp_path, capsys
    ):
        monkeypatch.setattr(ovf.inject, "prepare", lambda *a, **k: (_DISABLED_PLAN, None))
        _run(env, _spec(_guestinfo_ovf_file(tmp_path)))
        out = capsys.readouterr().out
        assert "[GUEST-INJECT] SKIPPED:" in out
        assert "guest_inject=False" in out
        assert not list(env["import_result"].importSpec.configSpec.extraConfig)


class TestOvfResultIpAndFinalize:
    def test_ovf_result_has_ip_field(self):
        result = ovf.OvfResult(
            dry_run=True,
            name="v",
            source_path="p",
            is_ova=False,
            datastore="ds1",
            pool="rp1",
            folder=None,
            file_count=1,
            uploaded=0,
            powered_on=False,
        )
        assert result.ip is None
        result_with_ip = ovf.OvfResult(
            dry_run=False,
            name="v",
            source_path="p",
            is_ova=False,
            datastore="ds1",
            pool="rp1",
            folder=None,
            file_count=1,
            uploaded=1,
            powered_on=True,
            ip="192.0.2.5",
        )
        assert result_with_ip.ip == "192.0.2.5"

    def test_finalize_called_with_ip_after_submit(self, env, monkeypatch, tmp_path):
        monkeypatch.setattr(ovf.inject, "prepare", lambda *a, **k: (_ENABLED_PLAN, "<pw-3>"))
        monkeypatch.setattr(ovf, "wait_for_ip", lambda *a, **k: "192.0.2.123")
        finalize_calls: list[Any] = []
        monkeypatch.setattr(
            ovf.inject,
            "finalize",
            lambda vm, **kw: finalize_calls.append((vm, kw)) or _OK_FINALIZE_RESULT,
        )
        res = _run(env, _spec(_guestinfo_ovf_file(tmp_path), power_on=True), submit=True)
        assert res.ip == "192.0.2.123"
        assert len(finalize_calls) == 1
        vm_name, kwargs = finalize_calls[0]
        assert vm_name == "appliance1"
        assert kwargs["ip"] == "192.0.2.123"
        assert kwargs["username"] == "devops"
        assert kwargs["password"] == "<pw-3>"

    def test_finalize_ip_none_when_power_on_false(self, env, monkeypatch, tmp_path):
        monkeypatch.setattr(ovf.inject, "prepare", lambda *a, **k: (_ENABLED_PLAN, "<pw-3>"))
        wait_for_ip_calls: list[Any] = []
        monkeypatch.setattr(
            ovf, "wait_for_ip", lambda *a, **k: wait_for_ip_calls.append(a) or "unused"
        )
        finalize_calls: list[Any] = []
        monkeypatch.setattr(
            ovf.inject,
            "finalize",
            lambda vm, **kw: finalize_calls.append((vm, kw)) or _OK_FINALIZE_RESULT,
        )
        res = _run(env, _spec(_guestinfo_ovf_file(tmp_path), power_on=False), submit=True)
        assert res.ip is None
        assert wait_for_ip_calls == []  # short-circuited -- power_on False, no vm
        assert len(finalize_calls) == 1
        assert finalize_calls[0][1]["ip"] is None

    def test_plaintext_password_not_on_result(self, env, monkeypatch, tmp_path):
        monkeypatch.setattr(ovf.inject, "prepare", lambda *a, **k: (_ENABLED_PLAN, "<pw-3>"))
        monkeypatch.setattr(ovf, "wait_for_ip", lambda *a, **k: "192.0.2.123")
        monkeypatch.setattr(ovf.inject, "finalize", lambda vm, **kw: _OK_FINALIZE_RESULT)
        res = _run(env, _spec(_guestinfo_ovf_file(tmp_path), power_on=True), submit=True)
        result_fields = {f.name for f in fields(res)}
        assert "password" not in result_fields
        assert "<pw-3>" not in vars(res).values()

    def test_power_on_failure_salvages_credential_via_finalize(self, env, monkeypatch, tmp_path):
        monkeypatch.setattr(ovf.inject, "prepare", lambda *a, **k: (_ENABLED_PLAN, "<pw-3>"))
        env["run_task"].side_effect = RuntimeError("power-on boom")
        finalize_calls: list[Any] = []
        monkeypatch.setattr(
            ovf.inject,
            "finalize",
            lambda vm, **kw: finalize_calls.append((vm, kw)) or _OK_FINALIZE_RESULT,
        )
        with pytest.raises(ValueError, match="failed to power on"):
            _run(env, _spec(_guestinfo_ovf_file(tmp_path), power_on=True), submit=True)
        assert len(finalize_calls) == 1
        vm_name, kwargs = finalize_calls[0]
        assert vm_name == "appliance1"
        assert kwargs["ip"] is None
        assert kwargs["password"] == "<pw-3>"

    def test_wait_for_ip_failure_salvages_credential_via_finalize(self, env, monkeypatch, tmp_path):
        monkeypatch.setattr(ovf.inject, "prepare", lambda *a, **k: (_ENABLED_PLAN, "<pw-3>"))

        def _boom_wait_for_ip(*a, **k):
            raise RuntimeError("dhcp timeout")

        monkeypatch.setattr(ovf, "wait_for_ip", _boom_wait_for_ip)
        finalize_calls: list[Any] = []
        monkeypatch.setattr(
            ovf.inject,
            "finalize",
            lambda vm, **kw: finalize_calls.append((vm, kw)) or _OK_FINALIZE_RESULT,
        )
        with pytest.raises(RuntimeError, match="dhcp timeout"):
            _run(env, _spec(_guestinfo_ovf_file(tmp_path), power_on=True), submit=True)
        assert len(finalize_calls) == 1
        vm_name, kwargs = finalize_calls[0]
        assert vm_name == "appliance1"
        assert kwargs["ip"] is None
        assert kwargs["password"] == "<pw-3>"

    def test_normal_success_logs_finalize_result(self, env, monkeypatch, tmp_path, caplog):
        """Call site 3 (normal success path) captures and logs the finalize() result."""
        monkeypatch.setattr(ovf.inject, "prepare", lambda *a, **k: (_ENABLED_PLAN, "<pw-3>"))
        monkeypatch.setattr(ovf, "wait_for_ip", lambda *a, **k: "192.0.2.123")
        bad_result = FinalizeResult(
            ssh_ok=False, ssh_error="ssh boom", store_ok=True, store_error=None
        )
        monkeypatch.setattr(ovf.inject, "finalize", lambda vm, **kw: bad_result)

        with caplog.at_level("WARNING"):
            res = _run(env, _spec(_guestinfo_ovf_file(tmp_path), power_on=True), submit=True)

        assert res.ip == "192.0.2.123"
        assert any("ssh_ok=False" in rec.message for rec in caplog.records)

    def test_power_on_failure_salvage_logs_finalize_result_then_reraises(
        self, env, monkeypatch, tmp_path, caplog
    ):
        """Call site 1 (power-on-failure salvage) logs finalize() and still re-raises."""
        monkeypatch.setattr(ovf.inject, "prepare", lambda *a, **k: (_ENABLED_PLAN, "<pw-3>"))
        env["run_task"].side_effect = RuntimeError("power-on boom")
        bad_result = FinalizeResult(
            ssh_ok=False, ssh_error="ssh boom", store_ok=True, store_error=None
        )
        monkeypatch.setattr(ovf.inject, "finalize", lambda vm, **kw: bad_result)

        with caplog.at_level("WARNING"), pytest.raises(ValueError, match="failed to power on"):
            _run(env, _spec(_guestinfo_ovf_file(tmp_path), power_on=True), submit=True)

        assert any("ssh_ok=False" in rec.message for rec in caplog.records)

    def test_wait_for_ip_failure_salvage_logs_finalize_result_then_reraises(
        self, env, monkeypatch, tmp_path, caplog
    ):
        """Call site 2 (wait_for_ip-failure salvage) logs finalize() and still re-raises."""
        monkeypatch.setattr(ovf.inject, "prepare", lambda *a, **k: (_ENABLED_PLAN, "<pw-3>"))

        def _boom_wait_for_ip(*a, **k):
            raise RuntimeError("dhcp timeout")

        monkeypatch.setattr(ovf, "wait_for_ip", _boom_wait_for_ip)
        bad_result = FinalizeResult(
            ssh_ok=False, ssh_error="ssh boom", store_ok=True, store_error=None
        )
        monkeypatch.setattr(ovf.inject, "finalize", lambda vm, **kw: bad_result)

        with caplog.at_level("WARNING"), pytest.raises(RuntimeError, match="dhcp timeout"):
            _run(env, _spec(_guestinfo_ovf_file(tmp_path), power_on=True), submit=True)

        assert any("ssh_ok=False" in rec.message for rec in caplog.records)


class TestTimeout:
    """A stuck PowerOnVM_Task or a lease stuck 'initializing' raises within timeout."""

    def test_upload_client_has_a_per_operation_timeout(self, monkeypatch):
        """Every socket operation of the disk upload is bounded; the whole stream is not."""
        built: dict[str, Any] = {}
        monkeypatch.setattr(ovf, "load_settings", MagicMock())
        monkeypatch.setattr(ovf, "build_ssl_context", lambda settings: True)
        monkeypatch.setattr(ovf.httpx, "Client", lambda **kw: built.update(kw))

        ovf._default_client()

        timeout = built["timeout"]
        assert timeout is not None
        assert None not in (timeout.connect, timeout.read, timeout.write, timeout.pool)

    def test_power_on_task_timeout_mapped_to_valueerror(self, env, tmp_path):
        env["run_task"].side_effect = TaskTimeout("vCenter task did not finish within 1s.")
        with pytest.raises(ValueError, match="failed to power on"):
            _run(env, _spec(_ovf_file(tmp_path), power_on=True), submit=True, timeout=1)

    def test_lease_stuck_initializing_times_out_at_provision_ovf_level(
        self, env, monkeypatch, tmp_path
    ):
        env["lease"].state = vim.HttpNfcLease.State.initializing
        # start capture, deadline check #1 (not yet expired), deadline check #2 (expired)
        clock = iter([0.0, 0.0, 999.0])
        monkeypatch.setattr(ovf, "_monotonic", lambda: next(clock))
        sleep_spy = MagicMock(name="_sleep")
        monkeypatch.setattr(ovf, "_sleep", sleep_spy)

        with pytest.raises(ValueError, match="failed to become ready"):
            _run(env, _spec(_ovf_file(tmp_path)), submit=True, timeout=1)

        env["lease"].HttpNfcLeaseAbort.assert_called_once()

    def test_wait_lease_ready_stuck_initializing_raises_timeouterror(self, monkeypatch):
        lease = MagicMock(name="lease")
        lease.state = vim.HttpNfcLease.State.initializing
        clock = iter([0.0, 0.0, 999.0])
        monkeypatch.setattr(ovf, "_monotonic", lambda: next(clock))
        monkeypatch.setattr(ovf, "_sleep", MagicMock())

        with pytest.raises(TimeoutError, match="1s"):
            ovf._wait_lease_ready(lease, 1)

    def test_wait_lease_ready_already_ready_returns_immediately(self, monkeypatch):
        lease = MagicMock(name="lease")
        lease.state = vim.HttpNfcLease.State.ready
        clock_calls: list[None] = []

        def _clock() -> float:
            clock_calls.append(None)
            # Would be "expired" if ever re-checked -- proves the already-ready
            # lease short-circuits the loop body entirely.
            return 999.0

        monkeypatch.setattr(ovf, "_monotonic", _clock)
        sleep_spy = MagicMock()
        monkeypatch.setattr(ovf, "_sleep", sleep_spy)

        ovf._wait_lease_ready(lease, 1)

        assert len(clock_calls) == 1  # only the unconditional pre-loop `start` capture
        sleep_spy.assert_not_called()


class TestDiskProvisioning:
    """The import spec params carry the spec's disk_provisioning (thin keeps the template thin)."""

    @pytest.mark.parametrize(("value", "expected"), [("thin", "thin"), (None, "thick")])
    def test_import_params_disk_provisioning(self, env, tmp_path, value, expected):
        extra = {} if value is None else {"disk_provisioning": value}
        spec = _spec(_ova_file(tmp_path), kind="ova", guest_inject=False)
        spec = spec.model_copy(update={"source": spec.source.model_copy(update=extra)})
        _run(env, spec)
        params = env["ovf_manager"].CreateImportSpec.call_args.args[3]
        assert isinstance(params, vim.OvfManager.CreateImportSpecParams)
        assert params.diskProvisioning == expected


class TestSourcePath:
    """The source file is checked before anything else."""

    @pytest.mark.parametrize("kind", ["ovf", "ova"])
    def test_missing_source_no_mint(self, env, monkeypatch, tmp_path, kind):
        prepare = MagicMock(name="prepare")
        monkeypatch.setattr(ovf.inject, "prepare", prepare)
        spec = _spec(str(tmp_path / f"gone.{kind}"), kind=kind)
        with pytest.raises(ValueError, match="source file not found"):
            _run(env, spec, submit=True)
        prepare.assert_not_called()
        env["si"].RetrieveContent.assert_not_called()


class TestGuestInjectSkip:
    """A skipped guest-inject is reported on the live path and stores no credential."""

    @pytest.fixture
    def spies(self, monkeypatch):
        seen: dict[str, Any] = {"submit": [], "finalize": []}

        def _prepare(flag, *, submit):
            seen["submit"].append(submit)
            if not flag:
                return _DISABLED_PLAN, None
            return _ENABLED_PLAN, "<pw-3>" if submit else None

        monkeypatch.setattr(ovf.inject, "prepare", _prepare)
        monkeypatch.setattr(ovf, "wait_for_ip", lambda *a, **k: "192.0.2.123")
        monkeypatch.setattr(
            ovf.inject,
            "finalize",
            lambda vm, **kw: seen["finalize"].append(vm) or _OK_FINALIZE_RESULT,
        )
        return seen

    def test_inject_skip_live_submit_reports_and_stores_nothing(self, env, spies, tmp_path, caplog):
        with caplog.at_level("WARNING"):
            res = _run(env, _spec(_ovf_file(tmp_path)), submit=True)
        assert res.guest_inject_skipped is not None
        assert "guestinfo.userdata" in res.guest_inject_skipped
        assert spies["submit"] == [False]  # no vault preflight, no password minted
        assert spies["finalize"] == []  # nothing stored for a login the guest never got
        assert res.finalize is None
        assert any("guest-inject SKIPPED" in rec.message for rec in caplog.records)

    def test_inject_skip_dry_run_result_carries_the_reason(self, env, spies, tmp_path):
        assert _run(env, _spec(_ovf_file(tmp_path))).guest_inject_skipped is not None

    def test_inject_skip_absent_when_the_descriptor_supports_it(self, env, spies, tmp_path):
        res = _run(env, _spec(_guestinfo_ovf_file(tmp_path)), submit=True)
        assert res.guest_inject_skipped is None
        assert spies["submit"] == [True]
        assert spies["finalize"] == ["appliance1"]

    def test_inject_skip_not_reported_when_injection_is_off(self, env, spies, tmp_path):
        res = _run(env, _spec(_ovf_file(tmp_path), guest_inject=False), submit=True)
        assert res.guest_inject_skipped is None


class TestHardwareFields:
    """Written hardware fields reach the imported VM's configSpec."""

    @pytest.fixture
    def config_spec(self, env):
        """A real ConfigSpec carrying what a BIOS descriptor would produce."""
        spec = vim.vm.ConfigSpec(guestId="otherLinux64Guest", firmware="bios")
        env["import_result"].importSpec.configSpec = spec
        return spec

    @pytest.mark.parametrize(
        ("fields", "attr", "expected"),
        [
            ({"guest_id": "ubuntu64Guest"}, "guestId", "ubuntu64Guest"),
            ({"firmware": "efi"}, "firmware", "efi"),
            ({"nested_hv": True}, "nestedHVEnabled", True),
            ({"annotation": "built by toolkit"}, "annotation", "built by toolkit"),
        ],
        ids=["guest_id", "firmware", "nested_hv", "annotation"],
    )
    def test_hardware_fields_applied(self, env, tmp_path, config_spec, fields, attr, expected):
        _run(env, _spec(_ovf_file(tmp_path), **fields))
        assert getattr(config_spec, attr) == expected

    def test_hardware_fields_secure_boot_sets_boot_option_and_efi(self, env, tmp_path, config_spec):
        _run(env, _spec(_ovf_file(tmp_path), efi_secure_boot=True))
        assert config_spec.bootOptions.efiSecureBootEnabled is True
        assert config_spec.firmware == "efi"

    def test_hardware_fields_unwritten_keep_the_descriptor_values(self, env, tmp_path, config_spec):
        _run(env, _spec(_ovf_file(tmp_path)))
        assert config_spec.guestId == "otherLinux64Guest"
        assert config_spec.firmware == "bios"
        assert config_spec.nestedHVEnabled is None
        assert config_spec.annotation is None
        assert config_spec.bootOptions is None


class TestResizeSalvage:
    """A failure between the import and power-on still persists the minted password."""

    @pytest.fixture
    def calls(self, env, monkeypatch):
        seen: list[dict[str, Any]] = []
        monkeypatch.setattr(ovf.inject, "prepare", lambda *a, **k: (_ENABLED_PLAN, "<pw-3>"))
        monkeypatch.setattr(
            ovf.inject,
            "finalize",
            lambda vm, **kw: seen.append(kw) or _OK_FINALIZE_RESULT,
        )
        env["vm"].config.hardware.device = _hardware_devices_with_disk(4 * 1024 * 1024)
        return seen

    @pytest.mark.parametrize("size_gb", [150, 1], ids=["task_fails", "shrink_refused"])
    def test_resize_failure_keeps_credential(self, env, calls, tmp_path, size_gb):
        env["run_task"].side_effect = RuntimeError("reconfig boom")
        spec = _spec(_guestinfo_ovf_file(tmp_path), disks=[{"size_gb": size_gb}])
        with pytest.raises(ValueError, match="resize|smaller"):
            _run(env, spec, submit=True)
        seen = [(c["password"], c["ip"], c["skip_store"]) for c in calls]
        assert seen == [("<pw-3>", None, False)]

    def test_resize_failure_keeps_credential_when_the_vm_is_not_found(
        self, env, calls, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(ovf, "find_vm", lambda *a, **k: None)
        with pytest.raises(ValueError, match="could not be found"):
            _run(env, _spec(_guestinfo_ovf_file(tmp_path)), submit=True)
        assert [c["password"] for c in calls] == ["<pw-3>"]
