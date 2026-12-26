# pyright: reportCallIssue=false, reportAttributeAccessIssue=false
"""Loopback-only socket tests for the bounded ESXi session used by NUT shutdown.

The real ``SmartConnect`` runs against a listener on 127.0.0.1 that accepts and never answers.
Any connect to another address is a hermeticity violation.
"""

from __future__ import annotations

import datetime
import signal
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from vcenter.esxi_host import (
    DeadlineExceeded,
    EsxiSettings,
    esxi_session,
    tcp_answers,
    with_hard_deadline,
)


class _HermeticityViolation(BaseException):  # noqa: N818 — BaseException so no `except Exception` hides it
    """A test reached a non-loopback address."""


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch: pytest.MonkeyPatch) -> None:
    real_connect = socket.socket.connect

    def loopback_only(self: socket.socket, address: object) -> None:
        host = address[0] if isinstance(address, tuple) else address
        if host != "127.0.0.1":
            raise _HermeticityViolation(f"connect to {host!r} is not loopback")
        real_connect(self, address)  # type: ignore[arg-type]

    monkeypatch.setattr("socket.socket.connect", loopback_only)
    monkeypatch.setenv("ESXI_USERNAME", "shutdown-svc-user")
    monkeypatch.setenv("ESXI_PASSWORD", "sentinel-not-a-real-secret")


def _self_signed_pem(path: Path) -> None:
    now = datetime.datetime.now(datetime.UTC)
    key = rsa.generate_private_key(65537, 2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "loopback-host")])
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
        .sign(key, hashes.SHA256())
    )
    path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


@pytest.fixture
def _silent_listener() -> Iterator[int]:
    """Bind 127.0.0.1:0, accept in a daemon thread and never answer; yield the port."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(5)
    held: list[socket.socket] = []
    stop = threading.Event()

    def accept_loop() -> None:
        srv.settimeout(0.2)
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except OSError:
                continue
            held.append(conn)  # keep it open, say nothing

    threading.Thread(target=accept_loop, daemon=True).start()
    try:
        yield srv.getsockname()[1]
    finally:
        stop.set()
        for conn in held:
            conn.close()
        srv.close()


def test_first_request_to_a_silent_host_is_bounded(tmp_path: Path, _silent_listener: int) -> None:
    pem = tmp_path / "pin.pem"
    _self_signed_pem(pem)
    settings = EsxiSettings(
        host="127.0.0.1", port=_silent_listener, tls_ca_file=str(pem), connect_timeout=2.0
    )
    raised: list[BaseException] = []

    def run() -> None:
        try:
            with esxi_session(settings):
                pass
        except BaseException as exc:  # noqa: BLE001 — record whatever the session raised
            raised.append(exc)

    start = time.monotonic()
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(10)
    elapsed = time.monotonic() - start
    assert not thread.is_alive(), "the first request to a silent host was not bounded"
    assert raised, "the session to a silent host did not raise"
    assert isinstance(raised[0], OSError), repr(raised[0])
    assert elapsed < 6.0, f"took {elapsed:.1f}s"


# ---------------------------------------------------------------------------
# The hard deadline and the TCP probe, on real loopback sockets
# ---------------------------------------------------------------------------


@pytest.fixture
def _alarm_untouched() -> Iterator[None]:
    """Put the previous SIGALRM handler and real-time timer back, whatever a test did."""
    handler = signal.getsignal(signal.SIGALRM)
    timer = signal.getitimer(signal.ITIMER_REAL)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, handler)
        if timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, *timer)


def test_hard_deadline_interrupts_a_blocked_socket_read(_alarm_untouched: None) -> None:
    """No socket timeout is set: only the alarm can end this ``recv``."""
    a, b = socket.socketpair()
    previous = signal.getsignal(signal.SIGALRM)
    try:
        start = time.monotonic()
        with pytest.raises(DeadlineExceeded):
            with_hard_deadline(1.0, lambda: b.recv(1))
        elapsed = time.monotonic() - start
    finally:
        a.close()
        b.close()
    assert 0.9 <= elapsed <= 3.0, f"took {elapsed:.2f}s"
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
    assert signal.getsignal(signal.SIGALRM) is previous


def test_hard_deadline_is_not_swallowed_by_except_exception(_alarm_untouched: None) -> None:
    a, b = socket.socketpair()

    def guarded() -> object:
        try:
            return b.recv(1)
        except Exception:  # noqa: BLE001 - a per-VM handler like the ones in shutdown_host
            return "swallowed"

    try:
        with pytest.raises(DeadlineExceeded):
            with_hard_deadline(0.3, guarded)
    finally:
        a.close()
        b.close()


def test_with_hard_deadline_returns_the_value_and_disarms(_alarm_untouched: None) -> None:
    previous = signal.getsignal(signal.SIGALRM)
    start = time.monotonic()
    assert with_hard_deadline(5.0, lambda: 7) == 7
    assert time.monotonic() - start < 1.0
    assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
    assert signal.getsignal(signal.SIGALRM) is previous


def test_with_hard_deadline_restores_a_handler_the_caller_had_installed(
    _alarm_untouched: None,
) -> None:
    def mine(_signum: int, _frame: object) -> None:  # pragma: no cover - must never run
        raise AssertionError("the caller's handler ran")

    signal.signal(signal.SIGALRM, mine)
    assert with_hard_deadline(5.0, lambda: None) is None
    assert signal.getsignal(signal.SIGALRM) is mine


def test_tcp_answers_true_for_a_live_listener(_silent_listener: int) -> None:
    assert tcp_answers("127.0.0.1", _silent_listener, timeout=2.0) is True


def test_tcp_answers_false_when_connect_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A closed loopback port is not used: some network stacks accept a connection to it."""
    for error in (ConnectionRefusedError, TimeoutError):
        monkeypatch.setattr("socket.create_connection", MagicMock(side_effect=error("down")))
        assert tcp_answers("127.0.0.1", 9, timeout=0.5) is False
