"""Bounded waits on a remote command: paramiko alone can block for ever on a dead link."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import paramiko

# Channel open plus the server's answer to the exec request, not the command itself.
_REPLY_TIMEOUT_S = 30.0


def exec_command(client: paramiko.SSHClient, command: str, *, timeout: float) -> Any:
    """``client.exec_command`` that cannot wait for ever for the server's exec reply.

    paramiko bounds the channel open and the reads with *timeout*, but not that reply.

    Raises:
        TimeoutError: no reply; the client is closed.
        paramiko.SSHException: the request failed or the connection dropped.
    """
    done: list[Any] = []
    failed: list[BaseException] = []

    def send() -> None:
        try:
            done.append(client.exec_command(command, timeout=timeout))  # noqa: S601
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller's thread
            failed.append(exc)

    # A thread, not a timer that closes the client: a channel torn down just before paramiko
    # arms its reply event is never signalled again, so only abandoning the wait is certain.
    worker = threading.Thread(target=send, daemon=True)
    worker.start()
    worker.join(_REPLY_TIMEOUT_S)
    if worker.is_alive():
        client.close()
        raise TimeoutError(f"no reply to the exec request within {_REPLY_TIMEOUT_S:g}s")
    if failed:
        if isinstance(failed[0], EOFError):
            import paramiko

            raise paramiko.SSHException("the connection dropped") from failed[0]
        raise failed[0]
    return done[0]


def exit_status(channel: paramiko.Channel, timeout: float) -> int:
    """The remote exit status, waiting at most *timeout* seconds (-1: none was sent).

    Raises:
        TimeoutError: no status and the channel is still open (the link may be gone).
    """
    # recv_exit_status() alone waits for ever on a link that died without closing.
    if not channel.status_event.wait(timeout):
        raise TimeoutError(f"no exit status within {timeout:g}s")
    return channel.recv_exit_status()
