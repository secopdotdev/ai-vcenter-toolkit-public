import socket
import ssl
import threading

import pytest

from vcenter import client
from vcenter.config import Settings


def test_ca_file_uses_default_context(monkeypatch):
    captured = {}
    sentinel = ssl.create_default_context()
    monkeypatch.setattr(
        client.ssl,
        "create_default_context",
        lambda cafile=None: captured.update(cafile=cafile) or sentinel,
    )
    settings = Settings(host="h", user="u", tls_ca_file="C:\\certs\\vc.pem")
    assert client.build_ssl_context(settings) is sentinel
    assert captured["cafile"] == "C:\\certs\\vc.pem"


def test_insecure_returns_unverified_and_warns(monkeypatch, caplog):
    sentinel = ssl._create_unverified_context()
    monkeypatch.setattr(client.ssl, "_create_unverified_context", lambda: sentinel)
    settings = Settings(host="h", user="u", tls_insecure=True)
    with caplog.at_level("WARNING"):
        assert client.build_ssl_context(settings) is sentinel
    assert "TLS verification DISABLED" in caplog.text


def test_no_trust_raises():
    with pytest.raises(ValueError, match="No TLS trust configured"):
        client.build_ssl_context(Settings(host="h", user="u"))


def test_session_connects_and_disconnects(monkeypatch):
    calls = {}
    monkeypatch.setattr(client, "require_password", lambda s, role="ro": "pw")
    monkeypatch.setattr(client, "build_ssl_context", lambda s: "CTX")
    monkeypatch.setattr(
        client,
        "SmartConnect",
        lambda **kw: calls.update(connect=kw) or "SI",
    )
    monkeypatch.setattr(client, "Disconnect", lambda si: calls.setdefault("disconnect", si))
    settings = Settings(host="h", user="u", user_ro="ro-u", port=443, tls_insecure=True)
    # Default role is "ro" -> connects as the read-only UPN.
    with client.vcenter_session(settings) as si:
        assert si == "SI"
    assert calls["connect"]["host"] == "h"
    assert calls["connect"]["user"] == "ro-u"
    assert calls["connect"]["pwd"] == "pw"
    assert calls["connect"]["sslContext"] == "CTX"
    assert calls["disconnect"] == "SI"


def test_soap_timeout_bounds_a_vcenter_that_never_answers(monkeypatch):
    """The real SmartConnect against a loopback listener that accepts and stays silent."""
    monkeypatch.setattr(client, "require_password", lambda s, role="ro": "pw")
    monkeypatch.setattr(client, "SOAP_TIMEOUT", 0.5)
    ambient = socket.getdefaulttimeout()
    raised: list[BaseException] = []
    with socket.create_server(("127.0.0.1", 0)) as server:
        settings = Settings(
            host="127.0.0.1",
            user="u",
            user_ro="ro-u",
            port=server.getsockname()[1],
            tls_insecure=True,
        )

        def connect() -> None:
            try:
                with client.vcenter_session(settings):
                    pass
            except BaseException as exc:  # noqa: BLE001 - reported to the test thread
                raised.append(exc)

        thread = threading.Thread(target=connect, daemon=True)
        thread.start()
        thread.join(timeout=10)
        hung = thread.is_alive()
    assert not hung, "vcenter_session had no socket timeout"
    assert raised and isinstance(raised[0], TimeoutError)
    assert socket.getdefaulttimeout() == ambient


def test_soap_timeout_reaches_the_stub_and_the_default_is_restored(monkeypatch):
    seen = {}
    monkeypatch.setattr(client, "require_password", lambda s, role="ro": "pw")
    monkeypatch.setattr(client, "build_ssl_context", lambda s: "CTX")
    monkeypatch.setattr(
        client,
        "SmartConnect",
        lambda **kw: seen.update(kw, ambient=socket.getdefaulttimeout()) or "SI",
    )
    monkeypatch.setattr(client, "Disconnect", lambda si: None)
    before = socket.getdefaulttimeout()
    with client.vcenter_session(Settings(host="h", user="u", user_ro="ro-u")):
        assert socket.getdefaulttimeout() == before
    assert seen["httpConnectionTimeout"] == client.SOAP_TIMEOUT
    assert seen["ambient"] == client.SOAP_TIMEOUT


def test_overlapping_connects_restore_the_process_default(monkeypatch):
    entered = {"a": threading.Event(), "b": threading.Event()}
    release = {"a": threading.Event(), "b": threading.Event()}

    def fake_connect(**kw):
        entered[kw["host"]].set()
        release[kw["host"]].wait(timeout=5)
        return "SI"

    monkeypatch.setattr(client, "SmartConnect", fake_connect)
    before = socket.getdefaulttimeout()
    socket.setdefaulttimeout(None)
    try:
        threads = {
            h: threading.Thread(
                target=client.bounded_smart_connect, kwargs={"host": h}, daemon=True
            )
            for h in ("a", "b")
        }
        threads["a"].start()
        assert entered["a"].wait(timeout=5)
        threads["b"].start()
        entered["b"].wait(timeout=0.5)  # without a lock b enters while a is still inside
        for h in ("a", "b"):
            release[h].set()
            threads[h].join(timeout=5)
        assert socket.getdefaulttimeout() is None
    finally:
        socket.setdefaulttimeout(before)


def test_session_role_selects_upn(monkeypatch):
    """role="rw" connects as the read-write UPN; role="admin" as the break-glass user."""
    seen = {}
    monkeypatch.setattr(
        client, "require_password", lambda s, role="ro": seen.update(role=role) or "pw"
    )
    monkeypatch.setattr(client, "build_ssl_context", lambda s: "CTX")
    monkeypatch.setattr(client, "SmartConnect", lambda **kw: seen.update(connect=kw) or "SI")
    monkeypatch.setattr(client, "Disconnect", lambda si: None)
    settings = Settings(host="h", user="admin-u", user_ro="ro-u", user_rw="rw-u", tls_insecure=True)

    with client.vcenter_session(settings, role="rw"):
        pass
    assert seen["role"] == "rw"
    assert seen["connect"]["user"] == "rw-u"

    with client.vcenter_session(settings, role="admin"):
        pass
    assert seen["connect"]["user"] == "admin-u"
