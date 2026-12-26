"""Tests for the web UI's shared vCenter session. SmartConnect is faked; no vCenter contact."""

from __future__ import annotations

import contextlib
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest
from pyVmomi import vim

from vcenter import client
from vcenter.config import Settings
from vcenter.web import session


@pytest.fixture(autouse=True)
def _offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """No settings file, no credential, no network; each test starts with no session."""
    settings = Settings(host="h", user="u", user_ro="ro-u", tls_insecure=True)
    monkeypatch.setattr(session, "load_settings", lambda: settings)
    monkeypatch.setattr(session, "require_password", lambda s, role: "pw")
    monkeypatch.setattr(session, "_si", None)
    monkeypatch.setattr(session, "_login_rejected", False, raising=False)

    def _no_network(**kw: Any) -> None:
        raise AssertionError("SmartConnect not faked by this test")

    monkeypatch.setattr(client, "SmartConnect", _no_network)


def _content(current: object = "a-session") -> SimpleNamespace:
    return SimpleNamespace(sessionManager=SimpleNamespace(currentSession=current))


CONTENT = _content()


class FakeSi:
    """A session that answers, or raises ``error``; records whether the lock was held."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.locked: list[bool] = []

    def RetrieveContent(self) -> object:
        self.locked.append(session._lock.locked())
        if self.error:
            raise self.error
        return CONTENT


def _connects(monkeypatch: pytest.MonkeyPatch, *results: object) -> list[object]:
    """Fake SmartConnect handing out ``results`` in order (an exception is raised)."""
    made: list[object] = []
    queue = list(results)

    def connect(**kw: Any) -> object:
        result = queue.pop(0)
        made.append(result)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(client, "SmartConnect", connect)
    return made


def test_session_is_shared_and_read_under_the_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    si = FakeSi()
    made = _connects(monkeypatch, si)
    assert [session.get_content(), session.get_content()] == [CONTENT, CONTENT]
    assert made == [si]
    assert si.locked == [True, True]


@pytest.mark.parametrize("disconnect_fails", [False, True])
def test_session_reconnects_once_with_the_retry_under_the_lock(
    monkeypatch: pytest.MonkeyPatch, disconnect_fails: bool
) -> None:
    dead, fresh = FakeSi(ConnectionError("expired")), FakeSi()
    made = _connects(monkeypatch, fresh)
    monkeypatch.setattr(session, "_si", dead)
    closed: list[object] = []

    def disconnect(si: object) -> None:
        closed.append(si)
        if disconnect_fails:
            raise OSError("already gone")

    monkeypatch.setattr(session, "Disconnect", disconnect)
    assert session.get_content() is CONTENT
    assert closed == [dead]
    assert made == [fresh]
    assert dead.locked == [True]
    assert fresh.locked == [True]


def test_session_failed_reconnect_drops_the_dead_session(monkeypatch: pytest.MonkeyPatch) -> None:
    dead, fresh = FakeSi(ConnectionError("expired")), FakeSi()
    made = _connects(monkeypatch, TimeoutError("down"), fresh)
    monkeypatch.setattr(session, "_si", dead)
    monkeypatch.setattr(session, "Disconnect", lambda si: None)
    with pytest.raises(TimeoutError):
        session.get_content()
    assert session.get_content() is CONTENT
    assert len(dead.locked) == 1, "the disconnected session must not be used again"
    assert made[-1] is fresh


def test_session_concurrent_requests_reconnect_only_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Several request threads hitting an expired session make one new login."""
    workers = 4
    together = threading.Barrier(workers, timeout=0.5)

    class Expired:
        def RetrieveContent(self) -> str:
            # Holds every thread that can get in here at once; under the lock only one can.
            with contextlib.suppress(threading.BrokenBarrierError):
                together.wait()
            raise ConnectionError("expired")

    made = _connects(monkeypatch, *[FakeSi() for _ in range(workers)])
    monkeypatch.setattr(session, "_si", Expired())
    monkeypatch.setattr(session, "Disconnect", lambda si: None)
    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(session.get_content) for _ in range(workers)]
        assert [f.result(timeout=10) for f in futures] == [CONTENT] * workers
    assert len(made) == 1


def test_session_soap_timeout_is_set_and_connects_as_ro(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class Si:
        def RetrieveContent(self) -> object:
            return CONTENT

    monkeypatch.setattr(client, "SmartConnect", lambda **kw: seen.update(kw) or Si())
    assert session.get_content() is CONTENT
    assert seen["user"] == "ro-u"
    assert seen["httpConnectionTimeout"] == client.SOAP_TIMEOUT


def test_expired_session_is_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    """RetrieveContent answers without a login; only currentSession shows the expiry."""

    class Expired:
        def RetrieveContent(self) -> object:
            return _content(current=None)

    fresh = FakeSi()
    made = _connects(monkeypatch, fresh)
    stale = Expired()
    monkeypatch.setattr(session, "_si", stale)
    closed: list[object] = []
    monkeypatch.setattr(session, "Disconnect", closed.append)

    assert session.get_content() is CONTENT
    assert (made, closed) == ([fresh], [stale])


@pytest.mark.parametrize("had_session", [False, True], ids=["first_login", "reconnect"])
def test_rejected_login_is_not_retried(monkeypatch: pytest.MonkeyPatch, had_session: bool) -> None:
    """Every further attempt with the same password counts towards an account lockout."""
    made = _connects(monkeypatch, vim.fault.InvalidLogin(), FakeSi(), FakeSi())
    if had_session:
        monkeypatch.setattr(session, "_si", FakeSi(ConnectionError("expired")))
        monkeypatch.setattr(session, "Disconnect", lambda si: None)

    for _ in range(3):
        with pytest.raises(session.LoginRejectedError, match="restart"):
            session.get_content()

    assert len(made) == 1


def test_rejected_login_latch_ignores_other_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    made = _connects(monkeypatch, TimeoutError("down"), FakeSi())
    with pytest.raises(TimeoutError):
        session.get_content()
    assert session.get_content() is CONTENT
    assert len(made) == 2
