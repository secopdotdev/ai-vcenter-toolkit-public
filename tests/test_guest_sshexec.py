"""Bounds on remote commands in the guest. Loopback only; no guest contact."""

from __future__ import annotations

import socket
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import paramiko
import pytest
from paramiko.common import AUTH_SUCCESSFUL, OPEN_SUCCEEDED

from vcenter import networking
from vcenter.guest import firstlogon, growdisk, sshexec


def _silent_client() -> MagicMock:
    """A client whose command never reports an exit status (the link died without closing)."""
    channel = SimpleNamespace(
        status_event=threading.Event(),
        recv_exit_status=lambda: pytest.fail("waited without a bound"),
    )
    stdout = SimpleNamespace(channel=channel, read=lambda: b"")
    client = MagicMock()
    client.exec_command.return_value = (None, stdout, stdout)
    return client


@pytest.mark.parametrize(
    ("module", "error"),
    [(firstlogon, firstlogon.FirstLogonError), (growdisk, growdisk.GrowDiskError)],
    ids=["firstlogon", "growdisk"],
)
def test_exit_status_wait_has_a_timeout(
    module: Any, error: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(module, "_COMMAND_WAIT_S", 0.05, raising=False)
    with pytest.raises(error, match="no exit status within"):
        module._run(_silent_client(), "true")


class _NoExecReply(paramiko.ServerInterface):
    """Opens the channel, then never answers the exec request (or drops the link there)."""

    def __init__(self, sock: socket.socket, drop: bool, release: threading.Event) -> None:
        self.sock, self.drop, self.release = sock, drop, release

    def get_allowed_auths(self, username: str) -> str:
        return "publickey"

    def check_auth_publickey(self, username: str, key: paramiko.PKey) -> int:
        return AUTH_SUCCESSFUL

    def check_channel_request(self, kind: str, chanid: int) -> int:
        return OPEN_SUCCEEDED

    def check_channel_exec_request(self, channel: paramiko.Channel, command: bytes) -> bool:
        if self.drop:
            self.sock.shutdown(socket.SHUT_RDWR)
        else:
            self.release.wait(30)  # blocks the server's transport thread: no reply is sent
        return False


@pytest.fixture(params=[False, True], ids=["silent", "dropped"])
def ssh_server(request: pytest.FixtureRequest) -> Iterator[int]:
    listener = socket.create_server(("127.0.0.1", 0))
    release = threading.Event()
    transports: list[paramiko.Transport] = []

    def serve() -> None:
        sock, _ = listener.accept()
        transport = paramiko.Transport(sock)
        transports.append(transport)
        transport.add_server_key(paramiko.RSAKey.generate(2048))
        transport.start_server(server=_NoExecReply(sock, request.param, release))

    threading.Thread(target=serve, daemon=True).start()
    yield listener.getsockname()[1]
    release.set()
    for transport in transports:
        transport.close()
    listener.close()


def test_dropped_guest_at_the_exec_reply_fails_networking(
    ssh_server: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    key_path = tmp_path / "key"
    paramiko.RSAKey.generate(2048).write_private_key_file(str(key_path))

    class Loopback(paramiko.SSHClient):
        def connect(self, hostname: str, **kw: Any) -> None:
            super().connect(hostname, **{**kw, "port": ssh_server})

    monkeypatch.setattr(paramiko, "SSHClient", Loopback)
    monkeypatch.setattr(sshexec, "_REPLY_TIMEOUT_S", 1.0, raising=False)
    outcome: list[BaseException] = []

    def apply() -> None:
        try:
            networking._apply_static_netplan(
                "127.0.0.1",
                "00:50:56:00:ab:cd",
                "192.0.2.150",
                24,
                "192.0.2.1",
                nameservers=("192.0.2.1",),
                ssh_user="devops",
                key_path=key_path,
                vm="v",
                rollback_dir=tmp_path,
            )
        except BaseException as exc:  # noqa: BLE001 - the thread hands every failure to the test
            outcome.append(exc)

    worker = threading.Thread(target=apply, daemon=True)
    worker.start()
    worker.join(15)

    assert not worker.is_alive(), "waited for the exec reply without a bound"
    assert isinstance(outcome[0], networking.NetworkingError)
    assert "nothing was changed" in str(outcome[0])
