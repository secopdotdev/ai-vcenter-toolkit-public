"""Tests for vcenter.guest.growdisk — in-guest filesystem grow (hermetic, mocked paramiko)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import paramiko
import pytest

import vcenter.guest.growdisk as growdisk_mod
from vcenter.guest.growdisk import (
    GrowDiskError,
    _grow_filesystem,
    _grow_partition,
    _root_device_and_partition,
    _run,
    grow_disk,
)
from vcenter.guest.sshconfig import known_hosts_path


@pytest.fixture(autouse=True)
def _temp_home(monkeypatch, tmp_path_factory) -> None:
    """These paths touch ~/.ssh/known_hosts.d; never the real one."""
    home = str(tmp_path_factory.mktemp("home"))
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)


def _mock_exec_command(exit_status: int = 0, stdout_text: str = "", stderr_text: str = ""):
    stdout = MagicMock()
    stdout.channel.recv_exit_status.return_value = exit_status
    stdout.read.return_value = stdout_text.encode("utf-8")
    stderr = MagicMock()
    stderr.read.return_value = stderr_text.encode("utf-8")
    return MagicMock(return_value=(MagicMock(), stdout, stderr))


def _sequenced_exec_command(*responses: tuple[int, str, str]):
    """A client.exec_command replacement that returns *responses* in order."""
    calls = iter(responses)

    def _exec(_command, **_kw):
        exit_status, out, err = next(calls)
        stdout = MagicMock()
        stdout.channel.recv_exit_status.return_value = exit_status
        stdout.read.return_value = out.encode("utf-8")
        stderr = MagicMock()
        stderr.read.return_value = err.encode("utf-8")
        return MagicMock(), stdout, stderr

    return _exec


class TestRun:
    def test_returns_exit_stdout_stderr(self) -> None:
        client = MagicMock()
        client.exec_command = _mock_exec_command(exit_status=0, stdout_text="ok")
        status, out, err = _run(client, "true")
        assert status == 0
        assert out == "ok"
        assert err == ""

    def test_sudo_prefixes_command(self) -> None:
        client = MagicMock()
        client.exec_command = _mock_exec_command(exit_status=0)
        _run(client, "growpart /dev/sda 1", sudo=True)
        called_cmd = client.exec_command.call_args[0][0]
        assert called_cmd == "sudo growpart /dev/sda 1"


class TestRootDeviceAndPartition:
    def test_resolves_standard_sata_device(self) -> None:
        client = MagicMock()
        client.exec_command = _sequenced_exec_command(
            (0, "/dev/sda1\n", ""),
            (0, "sda\n", ""),
        )
        whole_disk, partition = _root_device_and_partition(client)
        assert whole_disk == "/dev/sda"
        assert partition == "1"

    def test_resolves_nvme_device(self) -> None:
        client = MagicMock()
        client.exec_command = _sequenced_exec_command(
            (0, "/dev/nvme0n1p1\n", ""),
            (0, "nvme0n1\n", ""),
        )
        whole_disk, partition = _root_device_and_partition(client)
        assert whole_disk == "/dev/nvme0n1"
        assert partition == "1"

    def test_findmnt_failure_raises(self) -> None:
        client = MagicMock()
        client.exec_command = _sequenced_exec_command((1, "", "not found"))
        with pytest.raises(GrowDiskError, match="Could not resolve root filesystem"):
            _root_device_and_partition(client)

    def test_lsblk_failure_raises(self) -> None:
        client = MagicMock()
        client.exec_command = _sequenced_exec_command(
            (0, "/dev/sda1\n", ""),
            (1, "", "no such device"),
        )
        with pytest.raises(GrowDiskError, match="Could not resolve parent disk"):
            _root_device_and_partition(client)


class TestGrowPartition:
    def test_success_returns_false(self) -> None:
        client = MagicMock()
        client.exec_command = _mock_exec_command(exit_status=0, stdout_text="CHANGED")
        assert _grow_partition(client, "/dev/sda", "1") is False

    def test_nochange_returns_true(self) -> None:
        client = MagicMock()
        client.exec_command = _mock_exec_command(exit_status=1, stdout_text="NOCHANGE: ...")
        assert _grow_partition(client, "/dev/sda", "1") is True

    def test_failure_raises(self) -> None:
        client = MagicMock()
        client.exec_command = _mock_exec_command(exit_status=1, stderr_text="not a partition")
        with pytest.raises(GrowDiskError, match="growpart"):
            _grow_partition(client, "/dev/sda", "1")


class TestGrowFilesystem:
    def test_ext4_uses_resize2fs(self) -> None:
        client = MagicMock()
        client.exec_command = _sequenced_exec_command(
            (0, "ext4\n", ""),
            (0, "", ""),
        )
        fstype, tool = _grow_filesystem(client)
        assert fstype == "ext4"
        assert tool == "resize2fs"

    def test_xfs_uses_xfs_growfs(self) -> None:
        client = MagicMock()
        client.exec_command = _sequenced_exec_command(
            (0, "xfs\n", ""),
            (0, "", ""),
        )
        fstype, tool = _grow_filesystem(client)
        assert fstype == "xfs"
        assert tool == "xfs_growfs"

    def test_btrfs_uses_btrfs_resize(self) -> None:
        client = MagicMock()
        client.exec_command = _sequenced_exec_command(
            (0, "btrfs\n", ""),
            (0, "", ""),
        )
        fstype, tool = _grow_filesystem(client)
        assert fstype == "btrfs"
        assert tool == "btrfs filesystem resize"

    def test_unsupported_fstype_raises(self) -> None:
        client = MagicMock()
        client.exec_command = _sequenced_exec_command((0, "zfs\n", ""))
        with pytest.raises(GrowDiskError, match="Unsupported root filesystem"):
            _grow_filesystem(client)

    def test_resize_tool_failure_raises(self) -> None:
        client = MagicMock()
        client.exec_command = _sequenced_exec_command(
            (0, "ext4\n", ""),
            (1, "", "device busy"),
        )
        with pytest.raises(GrowDiskError, match="resize2fs failed"):
            _grow_filesystem(client)

    def test_detect_failure_raises(self) -> None:
        client = MagicMock()
        client.exec_command = _sequenced_exec_command((1, "", "no such mountpoint"))
        with pytest.raises(GrowDiskError, match="Could not detect root filesystem"):
            _grow_filesystem(client)


class TestGrowDisk:
    def test_end_to_end_success(self, monkeypatch, tmp_path: Path) -> None:
        key_path = tmp_path / "vcenter_vms"
        client = MagicMock()
        client.exec_command = _sequenced_exec_command(
            (0, "/dev/sda1\n", ""),  # findmnt SOURCE
            (0, "sda\n", ""),  # lsblk PKNAME
            (0, "CHANGED\n", ""),  # growpart
            (0, "ext4\n", ""),  # findmnt FSTYPE
            (0, "", ""),  # resize2fs
        )
        monkeypatch.setattr(paramiko, "SSHClient", lambda: client)

        result = grow_disk("192.0.2.5", key_path=key_path)
        assert result.device == "/dev/sda"
        assert result.partition == "1"
        assert result.fstype == "ext4"
        assert result.grow_tool == "resize2fs"
        assert result.already_full_size is False
        client.close.assert_called_once()

    def test_connect_auth_failure_raises(self, monkeypatch, tmp_path: Path) -> None:
        key_path = tmp_path / "vcenter_vms"
        bad_client = MagicMock()
        bad_client.connect.side_effect = paramiko.AuthenticationException()
        monkeypatch.setattr(paramiko, "SSHClient", lambda: bad_client)

        with pytest.raises(GrowDiskError, match="Key authentication"):
            grow_disk("192.0.2.5", key_path=key_path)

    def test_connect_network_failure_raises(self, monkeypatch, tmp_path: Path) -> None:
        key_path = tmp_path / "vcenter_vms"
        bad_client = MagicMock()
        bad_client.connect.side_effect = OSError("unreachable")
        monkeypatch.setattr(paramiko, "SSHClient", lambda: bad_client)

        with pytest.raises(GrowDiskError, match="Could not connect"):
            grow_disk("192.0.2.5", key_path=key_path)


class TestMain:
    def test_main_reports_success(self, monkeypatch, capsys, tmp_path: Path) -> None:
        def fake_grow_disk(host, *, user="devops", port=22, key_path=None):
            from vcenter.guest.growdisk import GrowDiskResult

            return GrowDiskResult(
                host=host,
                device="/dev/sda",
                partition="1",
                fstype="ext4",
                grow_tool="resize2fs",
                already_full_size=False,
            )

        monkeypatch.setattr(growdisk_mod, "grow_disk", fake_grow_disk)
        rc = growdisk_mod._main(["--host", "192.0.2.5", "--submit"])
        assert rc == 0
        assert "grow_tool=resize2fs" in capsys.readouterr().out

    def test_main_reports_error(self, monkeypatch, capsys) -> None:
        def fake_grow_disk(host, *, user="devops", port=22, key_path=None):
            raise GrowDiskError("boom")

        monkeypatch.setattr(growdisk_mod, "grow_disk", fake_grow_disk)
        rc = growdisk_mod._main(["--host", "192.0.2.5", "--submit"])
        assert rc == 1
        assert "error: boom" in capsys.readouterr().out


@pytest.mark.parametrize("as_json", [False, True])
def test_dry_run_without_submit_touches_nothing(monkeypatch, capsys, as_json: bool) -> None:
    """No --submit: no SSH connection and no grow."""
    monkeypatch.setattr(growdisk_mod, "grow_disk", MagicMock(side_effect=AssertionError("grow")))
    monkeypatch.setattr(paramiko, "SSHClient", MagicMock(side_effect=AssertionError("ssh")))
    argv = ["--host", "192.0.2.5"] + (["--json"] if as_json else [])

    assert growdisk_mod._main(argv) == 0

    out = capsys.readouterr().out
    if as_json:
        assert json.loads(out) == {"dry_run": True, "host": "192.0.2.5", "user": "devops"}
    else:
        assert "[DRY-RUN]" in out and "devops@192.0.2.5" in out and "growpart" in out


def test_dry_run_flags_listed_in_help(capsys) -> None:
    with pytest.raises(SystemExit):
        growdisk_mod._main(["--help"])
    out = capsys.readouterr().out
    assert "--submit" in out and "--json" in out


@pytest.mark.parametrize("changed", [False, True], ids=["loaded", "changed_key_refused"])
def test_host_key_verified_growdisk(monkeypatch, tmp_path: Path, changed: bool) -> None:
    """Known hosts are loaded before connecting, so a changed key is refused."""
    monkeypatch.setenv("HOME", str(tmp_path))
    client = MagicMock()
    stdout = MagicMock()
    stdout.channel.recv_exit_status.return_value = 0
    client.exec_command.return_value = (MagicMock(), stdout, MagicMock())
    if changed:
        client.connect.side_effect = paramiko.BadHostKeyException(
            "192.0.2.5", MagicMock(), MagicMock()
        )
    monkeypatch.setattr(paramiko, "SSHClient", lambda: client)

    if changed:
        with pytest.raises(GrowDiskError, match="ssh-keygen -R 192.0.2.5"):
            growdisk_mod._connect("192.0.2.5", "devops", tmp_path / "k", 22)
    else:
        growdisk_mod._connect("192.0.2.5", "devops", tmp_path / "k", 22)

    names = [c[0] for c in client.mock_calls]
    assert names.index("load_host_keys") < names.index("connect")
    client.load_host_keys.assert_called_with(str(known_hosts_path()))
    assert known_hosts_path().is_file()
