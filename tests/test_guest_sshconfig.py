"""Tests for vcenter.guest.sshconfig — append-only ~/.ssh/config onboarding."""

from __future__ import annotations

import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

import paramiko
import pytest

import vcenter.guest.sshconfig as sshconfig_mod
from vcenter.guest.sshconfig import (
    _main,
    _ssh_dir,
    evict_stale_host_key,
    known_hosts_path,
    onboard_vm,
    render_block,
)


def _patch_home(monkeypatch, tmp_path: Path) -> Path:
    """Route sshconfig's Path.home()-derived ~/.ssh into tmp_path."""
    monkeypatch.setattr(sshconfig_mod, "_ssh_dir", lambda: tmp_path / ".ssh")
    return tmp_path / ".ssh"


class TestRenderBlock:
    def test_contains_markers_and_host_fields(self, monkeypatch, tmp_path: Path) -> None:
        ssh_dir = _patch_home(monkeypatch, tmp_path)
        block = render_block("myvm", "192.0.2.5", Path("/home/devops/.ssh/vcenter_vms"))
        assert "# >>> vcenter-toolkit myvm >>>" in block
        assert "# <<< vcenter-toolkit myvm <<<" in block
        assert "Host myvm" in block
        assert "HostName 192.0.2.5" in block
        assert "User devops" in block
        assert "IdentityFile /home/devops/.ssh/vcenter_vms" in block
        assert f"UserKnownHostsFile {ssh_dir / 'known_hosts.d' / 'vcenter-vms'}" in block
        assert "StrictHostKeyChecking accept-new" in block


class TestKnownHostsPath:
    def test_returns_known_hosts_d_under_ssh_dir(self, monkeypatch, tmp_path: Path) -> None:
        ssh_dir = _patch_home(monkeypatch, tmp_path)
        assert known_hosts_path() == ssh_dir / "known_hosts.d" / "vcenter-vms"


class TestEvictStaleHostKey:
    def test_invokes_ssh_keygen_with_exact_argv(self, monkeypatch, tmp_path: Path) -> None:
        known_hosts_file = tmp_path / "known_hosts.d" / "vcenter-vms"
        calls: list[list[str]] = []

        def fake_run(argv, **kwargs):  # noqa: ANN001, ANN003, ANN202
            calls.append(argv)
            return subprocess.CompletedProcess(argv, 0)

        monkeypatch.setattr(subprocess, "run", fake_run)
        evict_stale_host_key("192.0.2.5", known_hosts_file=known_hosts_file)

        assert calls == [["ssh-keygen", "-R", "192.0.2.5", "-f", str(known_hosts_file)]]

    def test_never_uses_shell_true(self, monkeypatch, tmp_path: Path) -> None:
        known_hosts_file = tmp_path / "known_hosts.d" / "vcenter-vms"
        captured_kwargs: dict = {}

        def fake_run(argv, **kwargs):  # noqa: ANN001, ANN003, ANN202
            captured_kwargs.update(kwargs)
            return subprocess.CompletedProcess(argv, 0)

        monkeypatch.setattr(subprocess, "run", fake_run)
        evict_stale_host_key("192.0.2.5", known_hosts_file=known_hosts_file)

        assert captured_kwargs.get("shell") is not True

    def test_creates_parent_dir_mode_0700(self, monkeypatch, tmp_path: Path) -> None:
        known_hosts_file = tmp_path / "known_hosts.d" / "vcenter-vms"
        monkeypatch.setattr(
            subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, 0)
        )
        evict_stale_host_key("192.0.2.5", known_hosts_file=known_hosts_file)
        assert oct(known_hosts_file.parent.stat().st_mode)[-3:] == "700"

    def test_creates_known_hosts_file_mode_0600(self, monkeypatch, tmp_path: Path) -> None:
        known_hosts_file = tmp_path / "known_hosts.d" / "vcenter-vms"
        monkeypatch.setattr(
            subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, 0)
        )
        evict_stale_host_key("192.0.2.5", known_hosts_file=known_hosts_file)
        assert known_hosts_file.is_file()
        assert oct(known_hosts_file.stat().st_mode)[-3:] == "600"

    def test_idempotent_on_missing_file_does_not_raise(self, monkeypatch, tmp_path: Path) -> None:
        known_hosts_file = tmp_path / "known_hosts.d" / "vcenter-vms"
        monkeypatch.setattr(
            subprocess, "run", lambda argv, **kw: subprocess.CompletedProcess(argv, 0)
        )
        # First-run case: neither the directory nor the file exists yet.
        evict_stale_host_key("192.0.2.5", known_hosts_file=known_hosts_file)

    def test_calling_twice_does_not_raise_and_invokes_ssh_keygen_both_times(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        known_hosts_file = tmp_path / "known_hosts.d" / "vcenter-vms"
        calls: list[list[str]] = []

        def fake_run(argv, **kwargs):  # noqa: ANN001, ANN003, ANN202
            calls.append(argv)
            return subprocess.CompletedProcess(argv, 0)

        monkeypatch.setattr(subprocess, "run", fake_run)
        evict_stale_host_key("192.0.2.5", known_hosts_file=known_hosts_file)
        evict_stale_host_key("192.0.2.5", known_hosts_file=known_hosts_file)

        assert len(calls) == 2
        assert calls[0] == calls[1]

    def test_resolves_default_known_hosts_file_when_omitted(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        ssh_dir = _patch_home(monkeypatch, tmp_path)
        calls: list[list[str]] = []

        def fake_run(argv, **kwargs):  # noqa: ANN001, ANN003, ANN202
            calls.append(argv)
            return subprocess.CompletedProcess(argv, 0)

        monkeypatch.setattr(subprocess, "run", fake_run)
        evict_stale_host_key("192.0.2.5")

        expected_path = str(ssh_dir / "known_hosts.d" / "vcenter-vms")
        assert calls == [["ssh-keygen", "-R", "192.0.2.5", "-f", expected_path]]


class TestOnboardVm:
    def test_creates_include_file_mode_0600(self, monkeypatch, tmp_path: Path) -> None:
        ssh_dir = _patch_home(monkeypatch, tmp_path)
        key = tmp_path / "key"
        include_path = onboard_vm("myvm", "192.0.2.5", key)

        assert include_path == ssh_dir / "config.d" / "vcenter-vms"
        assert include_path.is_file()
        assert oct(include_path.stat().st_mode)[-3:] == "600"

    def test_include_file_contains_host_block(self, monkeypatch, tmp_path: Path) -> None:
        _patch_home(monkeypatch, tmp_path)
        key = tmp_path / "key"
        include_path = onboard_vm("myvm", "192.0.2.5", key)
        content = include_path.read_text(encoding="utf-8")
        assert "Host myvm" in content
        assert "HostName 192.0.2.5" in content

    def test_prepends_include_line_to_ssh_config_once(self, monkeypatch, tmp_path: Path) -> None:
        ssh_dir = _patch_home(monkeypatch, tmp_path)
        key = tmp_path / "key"
        onboard_vm("myvm", "192.0.2.5", key)

        config = (ssh_dir / "config").read_text(encoding="utf-8")
        assert config.count("Include config.d/vcenter-vms") == 1

    def test_second_call_does_not_duplicate_include_line(self, monkeypatch, tmp_path: Path) -> None:
        ssh_dir = _patch_home(monkeypatch, tmp_path)
        key = tmp_path / "key"
        onboard_vm("myvm", "192.0.2.5", key)
        onboard_vm("myvm", "192.0.2.6", key)

        config = (ssh_dir / "config").read_text(encoding="utf-8")
        assert config.count("Include config.d/vcenter-vms") == 1

    def test_rerun_with_new_ip_replaces_only_that_vms_block(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        ssh_dir = _patch_home(monkeypatch, tmp_path)
        key = tmp_path / "key"
        onboard_vm("vm-a", "192.0.2.1", key)
        onboard_vm("vm-b", "192.0.2.2", key)
        onboard_vm("vm-a", "192.0.2.99", key)

        content = (ssh_dir / "config.d" / "vcenter-vms").read_text(encoding="utf-8")
        assert "HostName 192.0.2.99" in content
        assert "HostName 192.0.2.1" not in content
        assert "HostName 192.0.2.2" in content
        assert content.count("Host vm-a") == 1
        assert content.count("Host vm-b") == 1

    def test_preserves_human_line_outside_markers(self, monkeypatch, tmp_path: Path) -> None:
        ssh_dir = _patch_home(monkeypatch, tmp_path)
        include_dir = ssh_dir / "config.d"
        include_dir.mkdir(parents=True)
        sentinel = "# hand-written note from the operator\n"
        (include_dir / "vcenter-vms").write_text(sentinel, encoding="utf-8")

        key = tmp_path / "key"
        onboard_vm("myvm", "192.0.2.5", key)

        content = (include_dir / "vcenter-vms").read_text(encoding="utf-8")
        assert sentinel.strip() in content
        assert "Host myvm" in content

    def test_creates_ssh_dir_mode_0700(self, monkeypatch, tmp_path: Path) -> None:
        ssh_dir = _patch_home(monkeypatch, tmp_path)
        key = tmp_path / "key"
        onboard_vm("myvm", "192.0.2.5", key)
        assert oct((ssh_dir / "config.d").stat().st_mode)[-3:] == "700"

    def test_existing_ssh_config_without_trailing_newline_gets_include_prepended(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        ssh_dir = _patch_home(monkeypatch, tmp_path)
        ssh_dir.mkdir(parents=True)
        (ssh_dir / "config").write_text("Host other\n    HostName 1.2.3.4", encoding="utf-8")

        key = tmp_path / "key"
        onboard_vm("myvm", "192.0.2.5", key)

        config = (ssh_dir / "config").read_text(encoding="utf-8")
        assert config.startswith("Include config.d/vcenter-vms\n")
        assert "Host other" in config


class TestSshDir:
    def test_returns_dot_ssh_under_home(self, monkeypatch, tmp_path: Path) -> None:
        monkeypatch.setattr(sshconfig_mod.Path, "home", classmethod(lambda cls: tmp_path))
        assert _ssh_dir() == tmp_path / ".ssh"


class TestMainCli:
    def test_sync_writes_block_and_prints_path(self, monkeypatch, tmp_path: Path, capsys) -> None:
        ssh_dir = _patch_home(monkeypatch, tmp_path)
        key = tmp_path / "vcenter_vms"
        rc = _main(["sync", "--vm", "myvm", "--ip", "192.0.2.5", "--key", str(key)])
        assert rc == 0
        out = capsys.readouterr().out.strip()
        assert out == str(ssh_dir / "config.d" / "vcenter-vms")
        content = (ssh_dir / "config.d" / "vcenter-vms").read_text(encoding="utf-8")
        assert "Host myvm" in content
        assert "HostName 192.0.2.5" in content
        assert str(key) in content

    def test_sync_uses_default_key_path_when_omitted(
        self, monkeypatch, tmp_path: Path, capsys
    ) -> None:
        ssh_dir = _patch_home(monkeypatch, tmp_path)
        default_key = tmp_path / "default_vcenter_vms"
        monkeypatch.setenv("VCENTER_GUEST_SSH_KEY", str(default_key))

        rc = _main(["sync", "--vm", "myvm", "--ip", "192.0.2.5"])
        assert rc == 0
        content = (ssh_dir / "config.d" / "vcenter-vms").read_text(encoding="utf-8")
        assert str(default_key) in content

    def test_missing_required_args_rejected_by_argparse(self) -> None:
        with pytest.raises(SystemExit):
            _main(["sync", "--vm", "myvm"])

    def test_no_subcommand_exits_nonzero(self) -> None:
        with pytest.raises(SystemExit):
            _main([])


class TestReplaceBlockCorrupt:
    def test_orphan_begin_marker_raises(self) -> None:
        from vcenter.guest.sshconfig import _replace_block

        existing = "# >>> vcenter-toolkit myvm >>>\nHost myvm\n"  # no matching end marker
        with pytest.raises(ValueError, match="no matching end marker"):
            _replace_block(existing, "myvm", "BLOCK")


def test_sshconfig_concurrent_writers_keep_every_block(monkeypatch, tmp_path: Path) -> None:
    """Parallel provisions must not lose each other's Host block."""
    ssh_dir = _patch_home(monkeypatch, tmp_path)
    real = sshconfig_mod._replace_block

    def _slow(existing: str, vm: str, block: str) -> str:
        time.sleep(0.05)  # widens the read-modify-write window every writer shares
        return real(existing, vm, block)

    monkeypatch.setattr(sshconfig_mod, "_replace_block", _slow)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(
            pool.map(lambda i: onboard_vm(f"vm{i}", f"192.0.2.{i + 1}", tmp_path / "key"), range(4))
        )

    include = ssh_dir / "config.d" / "vcenter-vms"
    lines = include.read_text(encoding="utf-8").splitlines()
    assert sorted(line for line in lines if line.startswith("Host ")) == [
        "Host vm0",
        "Host vm1",
        "Host vm2",
        "Host vm3",
    ]
    assert list(ssh_dir.rglob("*.tmp")) == []


def test_sshconfig_concurrent_writer_gives_up_on_a_held_lock(monkeypatch, tmp_path: Path) -> None:
    """A lock that is never released is an error, not an unbounded wait or a blind write."""
    ssh_dir = _patch_home(monkeypatch, tmp_path)
    monkeypatch.setattr(sshconfig_mod, "_LOCK_TIMEOUT", 0.1)
    with sshconfig_mod._writer_lock(), pytest.raises(ValueError, match="locked"):
        onboard_vm("vm0", "192.0.2.1", tmp_path / "key")
    assert not (ssh_dir / "config.d" / "vcenter-vms").exists()


def test_guest_username_override_reaches_the_host_block(monkeypatch, tmp_path: Path) -> None:
    ssh_dir = _patch_home(monkeypatch, tmp_path)
    monkeypatch.setenv("VCENTER_GUEST_USERNAME", "opsuser")
    onboard_vm("vm0", "192.0.2.1", tmp_path / "key")
    text = (ssh_dir / "config.d" / "vcenter-vms").read_text(encoding="utf-8")
    assert "    User opsuser\n" in text
    assert "devops" not in text.replace(str(tmp_path), "")


@pytest.mark.parametrize(
    ("vm", "ip", "username"),
    [
        ("web1", "192.0.2.5\n    ProxyCommand touch /tmp/x", None),
        ("web1", "fe80::1%eth0\n    ProxyCommand x", None),
        ("web1", "evil.example", None),
        ("web1", "", None),
        ("web1\nHost *", "192.0.2.5", None),
        ("web 1", "192.0.2.5", None),
        ("", "192.0.2.5", None),
        ("web1", "192.0.2.5", "devops\n    ProxyCommand x"),
    ],
)
def test_sshconfig_rejects_newline_and_non_ip(
    monkeypatch, tmp_path: Path, vm: str, ip: str, username: str | None
) -> None:
    """Guest-reported values must not be able to add SSH directives."""
    ssh_dir = _patch_home(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="SSH config"):
        onboard_vm(vm, ip, tmp_path / "key", username=username)
    assert not (ssh_dir / "config.d" / "vcenter-vms").exists()
    assert not (ssh_dir / "config").exists()


def test_sshconfig_rejects_newline_but_takes_ipv6(monkeypatch, tmp_path: Path) -> None:
    _patch_home(monkeypatch, tmp_path)
    assert "HostName fd00::5" in render_block("web1", "fd00::5", tmp_path / "key")


@pytest.mark.parametrize("caller", ["growdisk", "firstlogon", "verify_key_login", "networking"])
def test_unparseable_known_hosts_is_an_error_naming_the_file(
    monkeypatch, tmp_path: Path, caller: str
) -> None:
    """Every caller reports its own error type and never connects."""
    from vcenter import networking
    from vcenter.guest import firstlogon, growdisk

    _patch_home(monkeypatch, tmp_path)
    known = known_hosts_path()
    known.parent.mkdir(parents=True)
    known.write_text("192.0.2.7 ssh-ed25519 AAAA!notbase64\n")
    connect = MagicMock()
    monkeypatch.setattr(paramiko.SSHClient, "connect", connect)
    key = tmp_path / "key"
    calls = {
        "growdisk": (
            growdisk.GrowDiskError,
            lambda: growdisk._connect("192.0.2.5", "u", key, 22),
        ),
        "firstlogon": (
            firstlogon.FirstLogonError,
            lambda: firstlogon._connect("192.0.2.5", "u", "not-a-password", 22),
        ),
        "verify_key_login": (
            firstlogon.FirstLogonError,
            lambda: firstlogon._verify_key_login("192.0.2.5", "u", key, 22),
        ),
        "networking": (
            networking.NetworkingError,
            lambda: networking._apply_static_netplan(
                "192.0.2.5",
                "00:50:56:00:00:01",
                "192.0.2.5",
                24,
                "192.0.2.1",
                nameservers=["192.0.2.2"],
                ssh_user="u",
                key_path=key,
                vm="v",
                rollback_dir=tmp_path,
            ),
        ),
    }
    error, call = calls[caller]

    with pytest.raises(error) as excinfo:
        call()

    assert str(known) in str(excinfo.value)
    connect.assert_not_called()
