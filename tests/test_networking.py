"""Tests for vcenter.networking — MAC/IP discovery -> NetBox reserve -> static netplan.

Hermetic: vcenter.inventory.find_vm, vcenter.netbox.reserve and paramiko are all
monkeypatched; no real vCenter/NetBox/SSH calls.
"""

from __future__ import annotations

import base64
import json
import stat
import subprocess
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import paramiko
import pytest

import vcenter.networking as networking_mod
from vcenter.guest.sshconfig import known_hosts_path
from vcenter.networking import NetworkingError, apply_static_ip

DNS = ["192.0.2.2"]


@pytest.fixture(autouse=True)
def _temp_home(monkeypatch, tmp_path_factory) -> None:
    """These paths touch ~/.ssh/known_hosts.d; never the real one."""
    home = str(tmp_path_factory.mktemp("home"))
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)


@contextmanager
def _raising_ctx(exc: Exception):
    raise exc
    yield  # pragma: no cover


@contextmanager
def _fake_ctx(value: object):
    yield value


def _nic(mac: str | None, addresses: list[str]) -> SimpleNamespace:
    return SimpleNamespace(macAddress=mac, ipAddress=addresses)


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch):
    si = MagicMock(name="si")
    content = MagicMock(name="content")
    si.RetrieveContent.return_value = content

    vm = MagicMock(name="vm")
    vm.guest.net = [_nic("00:50:56:00:ab:cd", ["192.0.2.150"])]

    find_vm_spy = MagicMock(name="find_vm", return_value=vm)
    monkeypatch.setattr(networking_mod, "find_vm", find_vm_spy)

    reserve = MagicMock(name="reserve", return_value=None)
    monkeypatch.setattr(networking_mod.netbox, "reserve", reserve)

    ssh_client = MagicMock(name="ssh_client")
    stdout = MagicMock()
    stdout.channel.recv_exit_status.return_value = 0
    stdout.read.return_value = b""  # netplan capture: no existing files
    stderr = MagicMock()
    stderr.read.return_value = b""
    ssh_client.exec_command.return_value = (MagicMock(), stdout, stderr)
    monkeypatch.setattr(paramiko, "SSHClient", lambda: ssh_client)

    return {
        "si": si,
        "vm": vm,
        "find_vm": find_vm_spy,
        "reserve": reserve,
        "ssh_client": ssh_client,
        "stderr": stderr,
    }


class TestDryRun:
    def test_dry_run_discovers_only_no_mutation(self, env, tmp_path: Path) -> None:
        result = apply_static_ip(
            env["si"],
            "v",
            prefix_len=24,
            gateway="192.0.2.1",
            nameservers=DNS,
            ssh_key=tmp_path / "k",
        )
        assert result.dry_run is True
        assert result.ip == "192.0.2.150"
        assert result.mac == "00:50:56:00:ab:cd"
        assert result.netbox_applied is False
        assert result.guest_applied is False
        env["reserve"].assert_not_called()
        env["ssh_client"].connect.assert_not_called()


class TestSubmit:
    def test_submit_reserves_then_applies_netplan(self, env, tmp_path: Path) -> None:
        result = apply_static_ip(
            env["si"],
            "v",
            prefix_len=24,
            gateway="192.0.2.1",
            nameservers=DNS,
            ssh_key=tmp_path / "k",
            submit=True,
        )
        assert result.dry_run is False
        assert result.netbox_applied is True
        assert result.guest_applied is True

        env["reserve"].assert_called_once_with(
            "192.0.2.150", "00:50:56:00:ab:cd", description="vcenter-toolkit: v"
        )
        env["ssh_client"].connect.assert_called_once()
        applied_script = env["ssh_client"].exec_command.call_args[0][0]
        assert "00:50:56:00:ab:cd" in applied_script
        assert "192.0.2.150/24" in applied_script
        assert "192.0.2.1" in applied_script
        assert "netplan apply" in applied_script

    def test_netbox_reservation_failure_raises(self, env, tmp_path: Path) -> None:
        env["reserve"].side_effect = networking_mod.netbox.NetboxError("HTTP 403")
        with pytest.raises(NetworkingError, match="NetBox reservation"):
            apply_static_ip(
                env["si"],
                "v",
                prefix_len=24,
                gateway="192.0.2.1",
                nameservers=DNS,
                ssh_key=tmp_path / "k",
                submit=True,
            )
        env["ssh_client"].connect.assert_not_called()

    def test_netplan_apply_failure_raises(self, env, tmp_path: Path) -> None:
        env["stderr"].read.return_value = b"netplan: config error"
        stdout = MagicMock()
        stdout.channel.recv_exit_status.return_value = 1
        captured = env["ssh_client"].exec_command.return_value
        env["ssh_client"].exec_command.side_effect = [
            captured,
            (MagicMock(), stdout, env["stderr"]),
        ]
        with pytest.raises(NetworkingError, match="netplan apply"):
            apply_static_ip(
                env["si"],
                "v",
                prefix_len=24,
                gateway="192.0.2.1",
                nameservers=DNS,
                ssh_key=tmp_path / "k",
                submit=True,
            )


class TestDiscovery:
    def test_vm_not_found_raises(self, env) -> None:
        env["find_vm"].return_value = None
        with pytest.raises(NetworkingError, match="not found in inventory"):
            apply_static_ip(env["si"], "v", prefix_len=24, gateway="192.0.2.1", nameservers=DNS)

    def test_nic_with_no_ipv4_raises(self, env) -> None:
        env["vm"].guest.net = [_nic("00:50:56:00:ab:cd", [])]
        with pytest.raises(NetworkingError, match="no NIC with both a MAC"):
            apply_static_ip(env["si"], "v", prefix_len=24, gateway="192.0.2.1", nameservers=DNS)

    def test_nic_with_no_mac_skipped(self, env) -> None:
        env["vm"].guest.net = [
            _nic(None, ["192.0.2.99"]),
            _nic("aa:bb:cc:dd:ee:ff", ["192.0.2.151"]),
        ]
        result = apply_static_ip(
            env["si"], "v", prefix_len=24, gateway="192.0.2.1", nameservers=DNS
        )
        assert result.mac == "aa:bb:cc:dd:ee:ff"
        assert result.ip == "192.0.2.151"

    def test_ipv6_address_skipped(self, env) -> None:
        env["vm"].guest.net = [_nic("00:50:56:00:ab:cd", ["fe80::1", "192.0.2.150"])]
        result = apply_static_ip(
            env["si"], "v", prefix_len=24, gateway="192.0.2.1", nameservers=DNS
        )
        assert result.ip == "192.0.2.150"


class TestMain:
    def test_main_reports_error(self, monkeypatch, capsys) -> None:
        monkeypatch.setattr(
            networking_mod,
            "vcenter_session",
            lambda **_kw: _raising_ctx(NetworkingError("boom")),
        )
        rc = networking_mod._main(["--name", "v", "--gateway", "192.0.2.1", "--dns", "192.0.2.2"])
        assert rc == 1
        assert "error: boom" in capsys.readouterr().out

    def test_ro_preflight_forces_no_submit(self, monkeypatch) -> None:
        """--ro preflight disables --submit: no NetBox write, no in-guest netplan apply."""
        apply_spy = MagicMock(name="apply_static_ip")
        captured: dict[str, object] = {}

        def fake_session(**kwargs):  # noqa: ANN003, ANN202
            captured["role"] = kwargs.get("role")
            return _fake_ctx(MagicMock(name="si"))

        monkeypatch.setattr(networking_mod, "apply_static_ip", apply_spy)
        monkeypatch.setattr(networking_mod, "vcenter_session", fake_session)

        rc = networking_mod._main(
            ["--name", "v", "--gateway", "192.0.2.1", "--dns", "192.0.2.2", "--submit", "--ro"]
        )

        assert rc == 0
        assert captured["role"] == "ro"
        assert apply_spy.call_args.kwargs["submit"] is False


@pytest.mark.parametrize("changed", [False, True], ids=["loaded", "changed_key_refused"])
def test_host_key_verified_networking(monkeypatch, tmp_path: Path, changed: bool) -> None:
    """Known hosts are loaded before connecting, so a changed key is refused."""
    monkeypatch.setenv("HOME", str(tmp_path))
    client = MagicMock()
    stdout = MagicMock()
    stdout.channel.recv_exit_status.return_value = 0
    stdout.read.return_value = b""
    client.exec_command.return_value = (MagicMock(), stdout, MagicMock())
    if changed:
        client.connect.side_effect = paramiko.BadHostKeyException(
            "192.0.2.5", MagicMock(), MagicMock()
        )
    monkeypatch.setattr(paramiko, "SSHClient", lambda: client)

    def apply() -> None:
        networking_mod._apply_static_netplan(
            "192.0.2.5",
            "00:50:56:00:00:01",
            "192.0.2.5",
            24,
            "192.0.2.1",
            nameservers=DNS,
            ssh_user="devops",
            key_path=tmp_path / "k",
            vm="v",
            rollback_dir=tmp_path,
        )

    if changed:
        with pytest.raises(NetworkingError, match="ssh-keygen -R 192.0.2.5"):
            apply()
    else:
        apply()

    names = [c[0] for c in client.mock_calls]
    assert names.index("load_host_keys") < names.index("connect")
    client.load_host_keys.assert_called_with(str(known_hosts_path()))
    assert known_hosts_path().is_file()


def _apply(env, tmp_path: Path, **overrides):
    kwargs = {
        "prefix_len": 24,
        "gateway": "192.0.2.1",
        "nameservers": DNS,
        "ssh_key": tmp_path / "k",
        "submit": True,
        "rollback_dir": tmp_path / "rb",
    } | overrides
    return apply_static_ip(env["si"], "v", **kwargs)


def test_dns_is_written_into_the_netplan(env, tmp_path: Path) -> None:
    _apply(env, tmp_path, nameservers=["192.0.2.2", "1.1.1.1"])
    script = env["ssh_client"].exec_command.call_args[0][0]
    assert "      nameservers:\n        addresses: [192.0.2.2, 1.1.1.1]\n" in script


def test_the_netplan_never_renames_the_interface(env, tmp_path: Path) -> None:
    """Boot-time waits (systemd-networkd-wait-online) key on the interface name."""
    _apply(env, tmp_path)
    script = env["ssh_client"].exec_command.call_args[0][0]
    assert "macaddress:" in script
    assert "set-name" not in script


@pytest.mark.parametrize(
    "nameservers", [[], ["127.0.0.53"], ["0.0.0.0"], ["224.0.0.1"], ["dns.lan"], ["::1"]]
)
def test_dns_refused_before_any_change(env, tmp_path: Path, nameservers: list[str]) -> None:
    with pytest.raises(NetworkingError, match="DNS"):
        _apply(env, tmp_path, nameservers=nameservers)
    env["reserve"].assert_not_called()
    env["ssh_client"].connect.assert_not_called()


def test_dns_is_required_on_the_command_line(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        networking_mod._main(["--name", "v", "--gateway", "192.0.2.1"])
    assert exc.value.code == 2
    assert "--dns" in capsys.readouterr().err


@pytest.mark.parametrize("submit", [False, True])
@pytest.mark.parametrize(
    "gateway",
    [
        "198.51.100.1",
        "192.0.2.150",
        "192.0.2.0",
        "192.0.2.255",
        "192.0.2.1\n  x: y",
        "fd00::1",
        "gw",
    ],
)
def test_gateway_refused_before_any_change(env, tmp_path: Path, gateway: str, submit: bool) -> None:
    with pytest.raises(NetworkingError, match="gateway"):
        _apply(env, tmp_path, gateway=gateway, submit=submit)
    env["reserve"].assert_not_called()
    env["ssh_client"].connect.assert_not_called()


@pytest.mark.parametrize(
    ("mac", "prefix_len", "message"),
    [("00:50:56:00:ab:cd\n  x: y", 24, "MAC"), ("00:50:56:00:ab:cd", 33, "prefix")],
)
def test_gateway_inputs_mac_and_prefix_refused(
    env, tmp_path: Path, mac: str, prefix_len: int, message: str
) -> None:
    env["vm"].guest.net = [_nic(mac, ["192.0.2.150"])]
    with pytest.raises(NetworkingError, match=message):
        _apply(env, tmp_path, prefix_len=prefix_len)
    env["reserve"].assert_not_called()


def _exec_results(env, capture: bytes, *statuses: int) -> None:
    results = []
    for status in statuses:
        stdout = MagicMock()
        stdout.channel.recv_exit_status.return_value = status
        stdout.read.return_value = capture
        results.append((MagicMock(), stdout, env["stderr"]))
    env["ssh_client"].exec_command.side_effect = results


_OLD = "network:\n  version: 2\n"
_CAPTURE = b"/etc/netplan/50-cloud-init.yaml\n" + base64.b64encode(_OLD.encode()) + b"\n"


@pytest.mark.parametrize("previous", [None, _OLD + "# 'old' $HOME `x`\n"], ids=["new", "replaced"])
@pytest.mark.parametrize("fail_on", ["", "generate", "apply"])
def test_failed_apply_restores_the_previous_static_file(
    env, tmp_path: Path, previous: str | None, fail_on: str
) -> None:
    """The sent script runs for real against a temp directory with a stub netplan."""
    capture = b""
    if previous is not None:
        capture = (
            b"/etc/netplan/90-vcenter-static.yaml\n" + base64.b64encode(previous.encode()) + b"\n"
        )
    _exec_results(env, capture, 0, 0)
    _apply(env, tmp_path)
    script = env["ssh_client"].exec_command.call_args[0][0]

    etc, stubs, log = tmp_path / "etc", tmp_path / "bin", tmp_path / "netplan.log"
    etc.mkdir()
    stubs.mkdir()
    (stubs / "sudo").write_text('#!/bin/sh\nexec "$@"\n')
    (stubs / "netplan").write_text(f'#!/bin/sh\necho "$1" >> {log}\n[ "$1" != "{fail_on}" ]\n')
    for stub in stubs.iterdir():
        stub.chmod(0o755)
    static = etc / "90-vcenter-static.yaml"
    if previous is not None:
        static.write_text(previous)

    done = subprocess.run(  # noqa: S603 - the module's own script, stubbed PATH
        ["sh", "-c", script.replace("/etc/netplan", str(etc))],  # noqa: S607
        env={"PATH": f"{stubs}:/usr/bin:/bin"},
        capture_output=True,
        timeout=20,
    )

    assert done.returncode == (1 if fail_on else 0)
    assert log.read_text().split() == (
        ["generate"] if fail_on == "generate" else ["generate", "apply"]
    )
    if not fail_on:
        assert "addresses: [192.0.2.150/24]" in static.read_text()
    elif previous is None:
        assert not static.exists()
    else:
        assert static.read_text() == previous


@pytest.mark.parametrize(("status", "message"), [(1, "was put back"), (2, "could NOT be put back")])
def test_failed_apply_says_whether_the_file_was_restored(
    env, tmp_path: Path, status: int, message: str
) -> None:
    _exec_results(env, _CAPTURE, 0, status)
    with pytest.raises(NetworkingError, match=message):
        _apply(env, tmp_path)


@pytest.mark.parametrize("apply_status", [0, 1])
def test_rollback_artifact_written_before_apply(env, tmp_path: Path, apply_status: int) -> None:
    _exec_results(env, _CAPTURE, 0, apply_status)

    if apply_status:
        with pytest.raises(NetworkingError, match="netplan-rollback-v-"):
            _apply(env, tmp_path)
    else:
        result = _apply(env, tmp_path)
        assert result.rollback_path is not None

    [artifact] = (tmp_path / "rb").glob("netplan-rollback-v-*.json")
    assert stat.S_IMODE(artifact.stat().st_mode) == 0o600
    payload = json.loads(artifact.read_text())
    assert payload["files"] == {"/etc/netplan/50-cloud-init.yaml": _OLD}
    assert payload["added_file"] == "/etc/netplan/90-vcenter-static.yaml"
    assert payload["host"] == "192.0.2.150"


@pytest.mark.parametrize(
    ("capture", "status"),
    [(b"", 1), (b"/etc/netplan/x.yaml\n", 0), (b"/etc/netplan/x.yaml\n!!\n", 0)],
)
def test_rollback_capture_failure_applies_nothing(
    env, tmp_path: Path, capture: bytes, status: int
) -> None:
    _exec_results(env, capture, status)
    with pytest.raises(NetworkingError, match="nothing was changed in the guest"):
        _apply(env, tmp_path)
    assert env["ssh_client"].exec_command.call_count == 1


def test_rollback_dir_unwritable_applies_nothing(env, tmp_path: Path) -> None:
    (tmp_path / "rb").write_text("a file, not a directory")
    with pytest.raises(NetworkingError, match="nothing was changed in the guest"):
        _apply(env, tmp_path)
    assert env["ssh_client"].exec_command.call_count == 1


def _on_apply(env, apply_call) -> None:
    """Run *apply_call* when the second remote command (the apply) is sent."""
    captured = env["ssh_client"].exec_command.return_value
    calls: list[str] = []

    def exec_command(script: str, timeout: float | None = None):
        calls.append(script)
        return captured if len(calls) == 1 else apply_call(captured)

    env["ssh_client"].exec_command.side_effect = exec_command


def test_rollback_path_is_logged_before_the_apply_is_sent(env, tmp_path: Path, caplog) -> None:
    seen: list[str] = []

    def apply_call(result):
        seen.append(caplog.text)
        return result

    _on_apply(env, apply_call)
    with caplog.at_level("INFO", logger="vcenter.networking"):
        _apply(env, tmp_path)

    assert "netplan-rollback-v-" in seen[0]


def test_apply_wait_is_bounded(env, tmp_path: Path, monkeypatch) -> None:
    """The guest drops off the network: no exit status ever arrives."""
    monkeypatch.setattr(networking_mod, "_APPLY_TIMEOUT_S", 0.05, raising=False)
    channel = SimpleNamespace(
        status_event=threading.Event(),
        recv_exit_status=lambda: pytest.fail("waited without a bound"),
    )
    stdout = SimpleNamespace(channel=channel)
    _on_apply(env, lambda _result: (None, stdout, env["stderr"]))

    with pytest.raises(NetworkingError, match=r"did not finish.*netplan-rollback-v-"):
        _apply(env, tmp_path)


@pytest.mark.parametrize("error", [paramiko.SSHException("session not active"), TimeoutError()])
@pytest.mark.parametrize("where", ["send", "read_stderr"])
def test_apply_transport_error_names_the_rollback(
    env, tmp_path: Path, error: Exception, where: str
) -> None:
    def apply_call(result):
        if where == "send":
            raise error
        stdout = MagicMock()
        stdout.channel.recv_exit_status.return_value = 1
        env["stderr"].read.side_effect = error
        return None, stdout, env["stderr"]

    _on_apply(env, apply_call)

    with pytest.raises(NetworkingError, match=r"did not finish.*netplan-rollback-v-"):
        _apply(env, tmp_path)


def test_apply_without_an_exit_status_is_unknown(env, tmp_path: Path) -> None:
    _exec_results(env, _CAPTURE, 0, -1)
    with pytest.raises(NetworkingError, match=r"did not finish.*netplan-rollback-v-"):
        _apply(env, tmp_path)
