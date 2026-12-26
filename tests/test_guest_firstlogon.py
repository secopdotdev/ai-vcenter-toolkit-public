"""Tests for vcenter.guest.firstlogon — first-logon SSH onboarding (hermetic, mocked paramiko)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import paramiko
import pytest

import vcenter.guest.firstlogon as firstlogon_mod
from vcenter.guest.firstlogon import (
    FirstLogonError,
    _configure_passwordless_sudo,
    _install_pubkey,
    _read_password,
    _run,
    _verify_key_login,
    first_logon,
)
from vcenter.guest.sshconfig import known_hosts_path


@pytest.fixture(autouse=True)
def _temp_home(monkeypatch, tmp_path_factory) -> None:
    """These paths touch ~/.ssh/known_hosts.d; never the real one."""
    home = str(tmp_path_factory.mktemp("home"))
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)


def _mock_exec_command(exit_status: int = 0, stderr_text: str = ""):
    stdout = MagicMock()
    stdout.channel.recv_exit_status.return_value = exit_status
    stderr = MagicMock()
    stderr.read.return_value = stderr_text.encode("utf-8")
    return MagicMock(return_value=(MagicMock(), stdout, stderr))


class TestReadPassword:
    def test_reads_from_env_var(self, monkeypatch) -> None:
        monkeypatch.setenv("MY_PW", "s3cret")
        assert _read_password("MY_PW") == "s3cret"

    def test_missing_env_var_raises(self, monkeypatch) -> None:
        monkeypatch.delenv("MISSING_PW", raising=False)
        with pytest.raises(FirstLogonError, match="unset or empty"):
            _read_password("MISSING_PW")

    def test_no_tty_no_env_raises(self, monkeypatch) -> None:
        monkeypatch.setattr("sys.stdin.isatty", lambda: False)
        with pytest.raises(FirstLogonError, match="No TTY"):
            _read_password(None)

    def test_prompts_interactively_when_tty(self, monkeypatch) -> None:
        monkeypatch.setattr("sys.stdin.isatty", lambda: True)
        monkeypatch.setattr(firstlogon_mod.getpass, "getpass", lambda _prompt: "typed-pw")
        assert _read_password(None) == "typed-pw"


class TestRun:
    def test_returns_exit_status_and_stderr(self) -> None:
        client = MagicMock()
        client.exec_command = _mock_exec_command(exit_status=0, stderr_text="")
        status, err = _run(client, "true")
        assert status == 0
        assert err == ""

    def test_nonzero_exit_surfaces_stderr(self) -> None:
        client = MagicMock()
        client.exec_command = _mock_exec_command(exit_status=1, stderr_text="boom")
        status, err = _run(client, "false")
        assert status == 1
        assert err == "boom"


class TestInstallPubkey:
    def test_success_runs_idempotent_script(self) -> None:
        client = MagicMock()
        client.exec_command = _mock_exec_command(exit_status=0)
        _install_pubkey(client, "devops", "ssh-ed25519 AAAA... vcenter-toolkit-guest")
        script = client.exec_command.call_args[0][0]
        assert "/home/devops/.ssh/authorized_keys" in script
        assert "grep -qxF" in script

    def test_root_user_uses_root_home(self) -> None:
        client = MagicMock()
        client.exec_command = _mock_exec_command(exit_status=0)
        _install_pubkey(client, "root", "ssh-ed25519 AAAA... k")
        script = client.exec_command.call_args[0][0]
        assert "/root/.ssh/authorized_keys" in script

    def test_failure_raises(self) -> None:
        client = MagicMock()
        client.exec_command = _mock_exec_command(exit_status=1, stderr_text="permission denied")
        with pytest.raises(FirstLogonError, match="permission denied"):
            _install_pubkey(client, "devops", "ssh-ed25519 AAAA... k")

    def test_single_quotes_in_key_are_escaped(self) -> None:
        client = MagicMock()
        client.exec_command = _mock_exec_command(exit_status=0)
        _install_pubkey(client, "devops", "ssh-ed25519 AAAA'injected k")
        script = client.exec_command.call_args[0][0]
        assert "'\\''" in script


class TestConfigurePasswordlessSudo:
    def test_success_uses_visudo_check(self) -> None:
        client = MagicMock()
        client.exec_command = _mock_exec_command(exit_status=0)
        _configure_passwordless_sudo(client, "devops")
        script = client.exec_command.call_args[0][0]
        assert "visudo -cf" in script
        assert "90-devops-nopasswd" in script
        assert "NOPASSWD:ALL" in script

    def test_failure_raises(self) -> None:
        client = MagicMock()
        client.exec_command = _mock_exec_command(exit_status=1, stderr_text="syntax error")
        with pytest.raises(FirstLogonError, match="syntax error"):
            _configure_passwordless_sudo(client, "devops")


class TestVerifyKeyLogin:
    def test_success_returns_true(self, monkeypatch) -> None:
        mock_client = MagicMock()
        mock_client.exec_command = _mock_exec_command(exit_status=0)
        monkeypatch.setattr(paramiko, "SSHClient", lambda: mock_client)
        assert _verify_key_login("192.0.2.5", "devops", Path("/fake/key"), 22) is True

    def test_ssh_exception_returns_false(self, monkeypatch) -> None:
        mock_client = MagicMock()
        mock_client.connect.side_effect = paramiko.SSHException("nope")
        monkeypatch.setattr(paramiko, "SSHClient", lambda: mock_client)
        assert _verify_key_login("192.0.2.5", "devops", Path("/fake/key"), 22) is False

    def test_os_error_returns_false(self, monkeypatch) -> None:
        mock_client = MagicMock()
        mock_client.connect.side_effect = OSError("unreachable")
        monkeypatch.setattr(paramiko, "SSHClient", lambda: mock_client)
        assert _verify_key_login("192.0.2.5", "devops", Path("/fake/key"), 22) is False


class TestFirstLogon:
    def test_end_to_end_success(self, monkeypatch, tmp_path: Path) -> None:
        key_path = tmp_path / "vcenter_vms"
        monkeypatch.setattr(firstlogon_mod, "ensure_keypair", lambda _path: "ssh-ed25519 AAAA... k")

        connect_client = MagicMock()
        connect_client.exec_command = _mock_exec_command(exit_status=0)
        verify_client = MagicMock()
        verify_client.exec_command = _mock_exec_command(exit_status=0)

        clients = iter([connect_client, verify_client])
        monkeypatch.setattr(paramiko, "SSHClient", lambda: next(clients))

        result = first_logon("192.0.2.5", "ubuntu", "randompw", key_path=key_path)
        assert result.pubkey_installed is True
        assert result.passwordless_sudo is True
        assert result.key_login_verified is True
        connect_client.close.assert_called_once()

    def test_password_auth_failure_raises(self, monkeypatch, tmp_path: Path) -> None:
        key_path = tmp_path / "vcenter_vms"
        monkeypatch.setattr(firstlogon_mod, "ensure_keypair", lambda _path: "ssh-ed25519 AAAA... k")
        bad_client = MagicMock()
        bad_client.connect.side_effect = paramiko.AuthenticationException()
        monkeypatch.setattr(paramiko, "SSHClient", lambda: bad_client)

        with pytest.raises(FirstLogonError, match="Password authentication"):
            first_logon("192.0.2.5", "ubuntu", "wrongpw", key_path=key_path)


class TestMain:
    def test_main_reports_success(self, monkeypatch, capsys) -> None:
        monkeypatch.setenv("TEST_PW", "randompw")

        def fake_first_logon(host, user, password, *, port=22, key_path=None):
            from vcenter.guest.firstlogon import FirstLogonResult

            return FirstLogonResult(
                host=host,
                user=user,
                pubkey_installed=True,
                passwordless_sudo=True,
                key_login_verified=True,
            )

        monkeypatch.setattr(firstlogon_mod, "first_logon", fake_first_logon)
        rc = firstlogon_mod._main(
            ["--host", "192.0.2.5", "--user", "ubuntu", "--password-env", "TEST_PW", "--submit"]
        )
        assert rc == 0
        assert "key_login_verified=True" in capsys.readouterr().out

    def test_main_warns_when_key_login_unverified(self, monkeypatch, capsys) -> None:
        monkeypatch.setenv("TEST_PW", "randompw")

        def fake_first_logon(host, user, password, *, port=22, key_path=None):
            from vcenter.guest.firstlogon import FirstLogonResult

            return FirstLogonResult(
                host=host,
                user=user,
                pubkey_installed=True,
                passwordless_sudo=True,
                key_login_verified=False,
            )

        monkeypatch.setattr(firstlogon_mod, "first_logon", fake_first_logon)
        rc = firstlogon_mod._main(
            ["--host", "192.0.2.5", "--user", "ubuntu", "--password-env", "TEST_PW", "--submit"]
        )
        assert rc == 2
        assert "warning" in capsys.readouterr().out

    def test_main_reports_error_on_bad_password(self, monkeypatch, capsys) -> None:
        monkeypatch.delenv("MISSING_PW", raising=False)
        rc = firstlogon_mod._main(
            ["--host", "192.0.2.5", "--user", "ubuntu", "--password-env", "MISSING_PW", "--submit"]
        )
        assert rc == 1
        assert "error" in capsys.readouterr().out


def test_failed_key_setup_is_not_masked(monkeypatch, tmp_path: Path) -> None:
    """Run the real script with a failing 'chmod 700': the append must not rescue it."""
    scripts: list[str] = []
    monkeypatch.setattr(
        firstlogon_mod, "_run", lambda client, script: scripts.append(script) or (0, "")
    )
    _install_pubkey(MagicMock(), "u", "ssh-ed25519 AAAA key")
    script = scripts[0].replace("/home/u", str(tmp_path))
    broken = 'chmod() { [ "$1" != 700 ] && command chmod "$@"; }; ' + script

    failed = subprocess.run(["sh", "-c", broken], capture_output=True, check=False)  # noqa: S603, S607
    assert failed.returncode != 0
    assert not (tmp_path / ".ssh" / "authorized_keys").exists()

    for _ in range(2):  # healthy host: append once, then idempotent
        done = subprocess.run(["sh", "-c", script], check=False)  # noqa: S603, S607
        assert done.returncode == 0
    assert (tmp_path / ".ssh" / "authorized_keys").read_text() == "ssh-ed25519 AAAA key\n"


@pytest.mark.parametrize("as_json", [False, True])
def test_dry_run_without_submit_touches_nothing(monkeypatch, capsys, as_json: bool) -> None:
    """No --submit: no password read, no keypair, no SSH connection."""
    for name in ("first_logon", "_read_password", "ensure_keypair"):
        monkeypatch.setattr(firstlogon_mod, name, MagicMock(side_effect=AssertionError(name)))
    monkeypatch.setattr(paramiko, "SSHClient", MagicMock(side_effect=AssertionError("ssh")))
    argv = ["--host", "192.0.2.5", "--user", "ubuntu"] + (["--json"] if as_json else [])

    assert firstlogon_mod._main(argv) == 0

    out = capsys.readouterr().out
    if as_json:
        assert json.loads(out) == {"dry_run": True, "host": "192.0.2.5", "user": "ubuntu"}
    else:
        assert "[DRY-RUN]" in out and "ubuntu@192.0.2.5" in out and "sudo" in out


def test_dry_run_flags_listed_in_help(capsys) -> None:
    with pytest.raises(SystemExit):
        firstlogon_mod._main(["--help"])
    out = capsys.readouterr().out
    assert "--submit" in out and "--json" in out


@pytest.mark.parametrize("changed", [False, True], ids=["loaded", "changed_key_refused"])
def test_host_key_verified_firstlogon_password_session(
    monkeypatch, tmp_path: Path, changed: bool
) -> None:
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
        with pytest.raises(FirstLogonError, match="ssh-keygen -R 192.0.2.5"):
            firstlogon_mod._connect("192.0.2.5", "ubuntu", "pw", 22)
    else:
        firstlogon_mod._connect("192.0.2.5", "ubuntu", "pw", 22)

    names = [c[0] for c in client.mock_calls]
    assert names.index("load_host_keys") < names.index("connect")
    client.load_host_keys.assert_called_with(str(known_hosts_path()))
    assert known_hosts_path().is_file()


@pytest.mark.parametrize("changed", [False, True], ids=["loaded", "changed_key_refused"])
def test_host_key_verified_firstlogon_key_login(monkeypatch, tmp_path: Path, changed: bool) -> None:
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
        with pytest.raises(FirstLogonError, match="ssh-keygen -R 192.0.2.5"):
            _verify_key_login("192.0.2.5", "ubuntu", tmp_path / "k", 22)
    else:
        _verify_key_login("192.0.2.5", "ubuntu", tmp_path / "k", 22)

    names = [c[0] for c in client.mock_calls]
    assert names.index("load_host_keys") < names.index("connect")
    client.load_host_keys.assert_called_with(str(known_hosts_path()))
    assert known_hosts_path().is_file()


def test_verify_key_login_is_false_when_the_command_never_finishes(monkeypatch) -> None:
    def unfinished(client, command):
        raise firstlogon_mod.FirstLogonError("did not finish")

    monkeypatch.setattr(firstlogon_mod.paramiko, "SSHClient", MagicMock())
    monkeypatch.setattr(firstlogon_mod, "_load_known_hosts", lambda client: None)
    monkeypatch.setattr(firstlogon_mod, "_run", unfinished)

    assert firstlogon_mod._verify_key_login("h", "u", Path("k"), 22) is False
