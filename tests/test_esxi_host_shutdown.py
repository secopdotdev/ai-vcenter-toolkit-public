# pyright: reportCallIssue=false, reportAttributeAccessIssue=false
# (pyVmomi 9.1 ships partial stubs: vim.* DataObject constructors are untyped.)
"""Hermetic tests for the pinned, bounded ESXi session used by NUT shutdown.

No real network: the TLS handshakes run over ``socket.socketpair()``.
"""

from __future__ import annotations

import datetime
import http.client
import inspect
import itertools
import json
import re
import signal
import socket
import ssl
import threading
import types
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, PropertyMock

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from pyVmomi import vim, vmodl

from vcenter.esxi_host import (
    _PROBE_TIMEOUT,
    ASSUMED_UPS_RUNTIME,
    CONFIRM_TIMEOUT,
    DEADLINE_SLACK,
    DEFAULT_VM_TIMEOUT,
    HOST_CALL_TIMEOUT,
    HOST_POWEROFF_ALLOWANCE,
    HOST_PRIVILEGE,
    HOST_RESERVE,
    LOGIN_ALLOWANCE,
    MIN_DEADLINE,
    POWEROFF_PASS,
    PYTHON_SLACK,
    RESERVE_PAD,
    SESSION_TIMEOUT,
    SHUTDOWN_PRIVILEGES,
    TRIGGER_LATENCY,
    VM_PRIVILEGE,
    CredentialMissing,
    DeadlineExceeded,
    EsxiSettings,
    PinFileInvalid,
    TlsRejected,
    _load_esxi_creds,
    _main,
    _pinned_context,
    _selects_shutdown,
    _single_host,
    _tools_state,
    confirm_host_down,
    esxi_session,
    granted_privileges,
    missing_privileges,
    read_pin_pem,
    shutdown_account_ok,
    shutdown_blockers,
    shutdown_exit_code,
    shutdown_host,
    shutdown_settings,
    tcp_answers,
    with_hard_deadline,
)
from vcenter.tasks import TaskError, TaskTimeout

# ---------------------------------------------------------------------------
# Hermeticity: SmartConnect and socket.connect are unreachable
# ---------------------------------------------------------------------------


class _HermeticityViolation(BaseException):  # noqa: N818 — BaseException so no `except Exception` hides it
    """A test reached a socket connect or a real ESXi connection."""


def _blocked(*_a: object, **_k: object) -> None:
    raise _HermeticityViolation("test reached the network")


@pytest.fixture(autouse=True)
def _hermetic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ESXI_HOST", "esxi.example.com")
    monkeypatch.setattr("vcenter.esxi_host.SmartConnect", _blocked)
    monkeypatch.setattr("socket.socket.connect", _blocked)


# ---------------------------------------------------------------------------
# Certificate helpers
# ---------------------------------------------------------------------------

_USER = "shutdown-svc-user"
_SENTINEL = "sentinel-not-a-real-secret"  # noqa: S105 — test sentinel


def _name(cn: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])


def _pem(cert: x509.Certificate) -> bytes:
    return cert.public_bytes(serialization.Encoding.PEM)


def _key_pem(key: rsa.RSAPrivateKey) -> bytes:
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    )


def _cert(tmp_path: Path, name: str, *, days: int = 3650) -> tuple[Path, Path, bytes]:
    """Self-signed cert with NO basicConstraints, NO authorityKeyIdentifier, no SAN.

    ``days=-1`` gives an already-expired one. Returns (cert_path, key_path, der).
    """
    now = datetime.datetime.now(datetime.UTC)
    key = rsa.generate_private_key(65537, 2048)
    if days < 0:
        not_before = now - datetime.timedelta(days=2)
        not_after = now - datetime.timedelta(days=1)
    else:
        not_before = now - datetime.timedelta(days=1)
        not_after = now + datetime.timedelta(days=days)
    cert = (
        x509.CertificateBuilder()
        .subject_name(_name(name))
        .issuer_name(_name(name))
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .sign(key, hashes.SHA256())
    )
    cert_path = tmp_path / f"{name}.pem"
    key_path = tmp_path / f"{name}.key"
    cert_path.write_bytes(_pem(cert))
    key_path.write_bytes(_key_pem(key))
    return cert_path, key_path, cert.public_bytes(serialization.Encoding.DER)


def _signed(
    subject: str,
    issuer: str,
    issuer_key: rsa.RSAPrivateKey,
    key: rsa.RSAPrivateKey,
    *,
    ca: bool,
) -> x509.Certificate:
    now = datetime.datetime.now(datetime.UTC)
    builder = (
        x509.CertificateBuilder()
        .subject_name(_name(subject))
        .issuer_name(_name(issuer))
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=3650))
        .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
    )
    if not ca:
        builder = builder.add_extension(
            x509.SubjectAlternativeName([x509.DNSName("esxi.test")]), critical=False
        ).add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
    return builder.sign(issuer_key, hashes.SHA256())


class _CaSigned:
    """A CA with the leaf it signs, plus a rogue CA with a certificate for the same subject."""

    def __init__(self, tmp_path: Path) -> None:
        ca_key = rsa.generate_private_key(65537, 2048)
        leaf_key = rsa.generate_private_key(65537, 2048)
        rogue_key = rsa.generate_private_key(65537, 2048)
        evil_key = rsa.generate_private_key(65537, 2048)
        ca = _signed("REAL-CA", "REAL-CA", ca_key, ca_key, ca=True)
        leaf = _signed("esxi", "REAL-CA", ca_key, leaf_key, ca=False)
        rogue = _signed("ROGUE-CA", "ROGUE-CA", rogue_key, rogue_key, ca=True)
        evil = _signed("esxi", "ROGUE-CA", rogue_key, evil_key, ca=False)
        self.leaf_pem = tmp_path / "leaf.pem"
        self.leaf_pem.write_bytes(_pem(leaf))
        self.ca_pem = tmp_path / "ca.pem"
        self.ca_pem.write_bytes(_pem(ca))
        self.rogue_ca_pem = tmp_path / "rogue-ca.pem"
        self.rogue_ca_pem.write_bytes(_pem(rogue))
        self.evil_pem = tmp_path / "evil.pem"
        self.evil_pem.write_bytes(_pem(evil))
        self.evil_key = tmp_path / "evil.key"
        self.evil_key.write_bytes(_key_pem(evil_key))
        self.leaf_key = tmp_path / "leaf.key"
        self.leaf_key.write_bytes(_key_pem(leaf_key))


def _handshake(server_cert: Path, server_key: Path, client_ctx: ssl.SSLContext) -> bytes:
    """Real TLS handshake over a socketpair (no ``connect``); return the client's peer DER.

    Raises the client's ``ssl.SSLError``.
    """
    server_side, client_side = socket.socketpair()
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(str(server_cert), str(server_key))

    def serve() -> None:
        try:
            with server_ctx.wrap_socket(server_side, server_side=True):
                pass
        except (ssl.SSLError, OSError):
            pass

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        with client_ctx.wrap_socket(client_side) as tls:
            der = tls.getpeercert(True)
            assert der is not None
            return der
    finally:
        client_side.close()
        thread.join(5)


# ---------------------------------------------------------------------------
# Pinned context
# ---------------------------------------------------------------------------


def test_pinned_context_accepts_the_pinned_self_signed_leaf(tmp_path: Path) -> None:
    cert_path, key_path, der = _cert(tmp_path, "host")
    assert _handshake(cert_path, key_path, _pinned_context(str(cert_path))) == der


def test_pinned_context_refuses_a_different_certificate(tmp_path: Path) -> None:
    pin_path, _, _ = _cert(tmp_path, "pinned")
    other_cert, other_key, _ = _cert(tmp_path, "other")
    with pytest.raises(ssl.SSLCertVerificationError):
        _handshake(other_cert, other_key, _pinned_context(str(pin_path)))


def test_pinned_context_refuses_an_expired_pinned_certificate(tmp_path: Path) -> None:
    cert_path, key_path, _ = _cert(tmp_path, "old", days=-1)
    with pytest.raises(ssl.SSLCertVerificationError):
        _handshake(cert_path, key_path, _pinned_context(str(cert_path)))


def test_pinned_context_flags(tmp_path: Path) -> None:
    cert_path, _, _ = _cert(tmp_path, "host")
    ctx = _pinned_context(str(cert_path))
    assert ctx.check_hostname is False
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.verify_flags & ssl.VERIFY_X509_PARTIAL_CHAIN
    assert not ctx.verify_flags & ssl.VERIFY_X509_STRICT


def test_pin_file_with_two_certificates_is_refused(tmp_path: Path) -> None:
    first, _, _ = _cert(tmp_path, "first")
    second, _, _ = _cert(tmp_path, "second")
    both = tmp_path / "both.pem"
    both.write_bytes(first.read_bytes() + second.read_bytes())
    with pytest.raises(PinFileInvalid):
        read_pin_pem(str(both))
    with pytest.raises(PinFileInvalid):
        _pinned_context(str(both))


def _shape_empty(_c: bytes) -> bytes:
    return b""


def _shape_hello(_c: bytes) -> bytes:
    return b"hello"


def _shape_with_key(c: bytes) -> bytes:
    key = _key_pem(rsa.generate_private_key(65537, 2048))
    pkcs8 = (
        b"-----BEGIN "
        + b"PRIVATE KEY-----\n"
        + key.split(b"\n", 1)[1].rsplit(b"-----END", 1)[0]
        + b"-----END "
        + b"PRIVATE KEY-----\n"
    )
    return c + pkcs8


def _shape_junk(c: bytes) -> bytes:
    return c + b"junk\n"


def _shape_truncated(c: bytes) -> bytes:
    return c[: len(c) // 2]


def _shape_three(c: bytes) -> bytes:
    return c * 3


def _shape_oversize(c: bytes) -> bytes:
    return c + b"\n" * (16 * 1024)


@pytest.mark.parametrize(
    "shape",
    [
        _shape_empty,
        _shape_hello,
        _shape_with_key,
        _shape_junk,
        _shape_truncated,
        _shape_three,
        _shape_oversize,
    ],
)
def test_pin_file_shapes_refused(tmp_path: Path, shape: object) -> None:
    cert_path, _, _ = _cert(tmp_path, "host")
    bad = tmp_path / "bad.pem"
    bad.write_bytes(shape(cert_path.read_bytes()))
    with pytest.raises(PinFileInvalid):
        read_pin_pem(str(bad))


def test_pin_file_missing_or_non_ascii_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PinFileInvalid):
        read_pin_pem(str(tmp_path / "does-not-exist.pem"))
    cert_path, _, _ = _cert(tmp_path, "host")
    bad = tmp_path / "bad.pem"
    bad.write_bytes(cert_path.read_bytes() + b"\xff\xfe")
    with pytest.raises(PinFileInvalid):
        read_pin_pem(str(bad))


@pytest.mark.parametrize("variant", ["plain", "crlf", "trailing-blank-lines"])
def test_pin_file_one_certificate_is_accepted(tmp_path: Path, variant: str) -> None:
    cert_path, _, _ = _cert(tmp_path, "host")
    data = cert_path.read_bytes()
    if variant == "crlf":
        data = data.replace(b"\n", b"\r\n")
    elif variant == "trailing-blank-lines":
        data += b"\n\n  \n"
    pin = tmp_path / "pin.pem"
    pin.write_bytes(data)
    block = read_pin_pem(str(pin))
    assert block.count("-----BEGIN CERTIFICATE-----") == 1
    assert "-----END CERTIFICATE-----" in block
    _pinned_context(str(pin))  # builds


def test_rogue_ca_chain_pin_is_refused_and_leaf_only_pin_refuses_the_rogue_server(
    tmp_path: Path,
) -> None:
    pki = _CaSigned(tmp_path)
    poisoned = tmp_path / "leaf-plus-rogue.pem"
    poisoned.write_bytes(pki.leaf_pem.read_bytes() + pki.rogue_ca_pem.read_bytes())
    with pytest.raises(PinFileInvalid):
        _pinned_context(str(poisoned))
    # Control: the leaf-only pin refuses a server presenting the rogue-signed certificate.
    with pytest.raises(ssl.SSLCertVerificationError):
        _handshake(pki.evil_pem, pki.evil_key, _pinned_context(str(pki.leaf_pem)))
    # And the genuine CA-signed leaf is accepted by its own single-certificate pin.
    assert _handshake(pki.leaf_pem, pki.leaf_key, _pinned_context(str(pki.leaf_pem)))


# ---------------------------------------------------------------------------
# esxi_session
# ---------------------------------------------------------------------------


@pytest.fixture
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ESXI_USERNAME", _USER)
    monkeypatch.setenv("ESXI_PASSWORD", _SENTINEL)


# A value that is neither None (the ambient default) nor SESSION_TIMEOUT, so a missing or
# wrong restore cannot be mistaken for the ambient state.
_AMBIENT_SENTINEL = 7.5


@pytest.fixture(autouse=True)
def _sentinel_default_timeout() -> Iterator[None]:
    """Start every test with a sentinel process default timeout; put the original back after."""
    original = socket.getdefaulttimeout()
    socket.setdefaulttimeout(_AMBIENT_SENTINEL)
    try:
        yield
    finally:
        socket.setdefaulttimeout(original)


def test_session_with_ca_file_passes_pinned_context_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _env: None
) -> None:
    cert_path, _, _ = _cert(tmp_path, "host")
    seen: dict[str, object] = {}

    def fake_connect(**kwargs: object) -> MagicMock:
        seen["timeout_at_connect"] = socket.getdefaulttimeout()
        return MagicMock()

    connect = MagicMock(side_effect=fake_connect)
    monkeypatch.setattr("vcenter.esxi_host.SmartConnect", connect)
    monkeypatch.setattr("vcenter.esxi_host.Disconnect", MagicMock())
    settings = EsxiSettings(host="h", tls_ca_file=str(cert_path), connect_timeout=SESSION_TIMEOUT)
    with esxi_session(settings):
        assert socket.getdefaulttimeout() == SESSION_TIMEOUT
    kwargs = connect.call_args.kwargs
    assert kwargs["sslContext"].verify_mode == ssl.CERT_REQUIRED
    assert kwargs["httpConnectionTimeout"] == SESSION_TIMEOUT
    assert connect.call_count == 1
    assert seen["timeout_at_connect"] == SESSION_TIMEOUT


def test_default_timeout_is_restored_after_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _env: None
) -> None:
    cert_path, _, _ = _cert(tmp_path, "host")
    settings = EsxiSettings(host="h", tls_ca_file=str(cert_path), connect_timeout=SESSION_TIMEOUT)
    monkeypatch.setattr("vcenter.esxi_host.Disconnect", MagicMock())
    # The autouse fixture set the sentinel; make that explicit and distinct from the session value.
    socket.setdefaulttimeout(_AMBIENT_SENTINEL)
    assert _AMBIENT_SENTINEL != SESSION_TIMEOUT

    # (a) normal exit
    monkeypatch.setattr("vcenter.esxi_host.SmartConnect", MagicMock())
    with esxi_session(settings):
        assert socket.getdefaulttimeout() == SESSION_TIMEOUT
    assert socket.getdefaulttimeout() == _AMBIENT_SENTINEL

    # (b) an exception inside the with-block
    with pytest.raises(RuntimeError, match="inside"), esxi_session(settings):
        raise RuntimeError("inside")
    assert socket.getdefaulttimeout() == _AMBIENT_SENTINEL

    # (c) SmartConnect raising
    monkeypatch.setattr("vcenter.esxi_host.SmartConnect", MagicMock(side_effect=OSError("boom")))
    with pytest.raises(OSError, match="boom"), esxi_session(settings):
        pass
    assert socket.getdefaulttimeout() == _AMBIENT_SENTINEL


def test_timeout_is_restored_only_after_disconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _env: None
) -> None:
    cert_path, _, _ = _cert(tmp_path, "host")
    seen: list[float | None] = []
    monkeypatch.setattr("vcenter.esxi_host.SmartConnect", MagicMock())
    monkeypatch.setattr(
        "vcenter.esxi_host.Disconnect",
        MagicMock(side_effect=lambda _si: seen.append(socket.getdefaulttimeout())),
    )
    settings = EsxiSettings(host="h", tls_ca_file=str(cert_path), connect_timeout=SESSION_TIMEOUT)
    with esxi_session(settings):
        pass
    assert seen == [SESSION_TIMEOUT]  # logout is still bounded
    assert socket.getdefaulttimeout() == _AMBIENT_SENTINEL


def test_session_without_ca_file_is_unverified_only_on_the_opt_out(
    monkeypatch: pytest.MonkeyPatch, _env: None
) -> None:
    connect = MagicMock()
    monkeypatch.setattr("vcenter.esxi_host.SmartConnect", connect)
    monkeypatch.setattr("vcenter.esxi_host.Disconnect", MagicMock())
    with esxi_session(EsxiSettings(host="h", tls_insecure=True)):
        assert socket.getdefaulttimeout() == _AMBIENT_SENTINEL
    assert socket.getdefaulttimeout() == _AMBIENT_SENTINEL
    kwargs = connect.call_args.kwargs
    assert kwargs["sslContext"].verify_mode == ssl.CERT_NONE
    assert "httpConnectionTimeout" not in kwargs


def test_empty_ca_file_is_refused_and_never_falls_back_to_unverified(
    monkeypatch: pytest.MonkeyPatch, _env: None
) -> None:
    connect = MagicMock()
    monkeypatch.setattr("vcenter.esxi_host.SmartConnect", connect)
    monkeypatch.setattr("vcenter.esxi_host.Disconnect", MagicMock())
    with pytest.raises(PinFileInvalid), esxi_session(EsxiSettings(host="h", tls_ca_file="")):
        pass
    assert connect.call_count == 0


def test_pin_is_the_text_read_once_not_a_second_read_of_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file_cert, _, _ = _cert(tmp_path, "on-disk")
    read_cert, read_key, der = _cert(tmp_path, "as-read")
    block = read_pin_pem(str(read_cert))
    monkeypatch.setattr("vcenter.esxi_host.read_pin_pem", lambda _path: block)
    ctx = _pinned_context(str(file_cert))  # the file on disk holds a different certificate
    # The context trusts the text that was read (cadata), not whatever the path holds later.
    assert _handshake(read_cert, read_key, ctx) == der


def test_ssl_failure_becomes_tls_rejected_and_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _env: None
) -> None:
    cert_path, _, _ = _cert(tmp_path, "host")
    connect = MagicMock(side_effect=ssl.SSLCertVerificationError("x"))
    monkeypatch.setattr("vcenter.esxi_host.SmartConnect", connect)
    monkeypatch.setattr("vcenter.esxi_host.Disconnect", MagicMock())
    settings = EsxiSettings(host="h", tls_ca_file=str(cert_path), connect_timeout=SESSION_TIMEOUT)
    with pytest.raises(TlsRejected, match="do not retry"), esxi_session(settings):
        pass
    assert connect.call_count == 1


def test_no_env_password_is_a_missing_credential(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ESXI_PASSWORD", raising=False)
    with pytest.raises(CredentialMissing):
        _load_esxi_creds()


def test_env_credential_is_returned(_env: None) -> None:
    assert _load_esxi_creds() == (_USER, _SENTINEL)


def test_disconnect_failure_is_swallowed(monkeypatch: pytest.MonkeyPatch, _env: None) -> None:
    monkeypatch.setattr("vcenter.esxi_host.SmartConnect", MagicMock())
    disconnect = MagicMock(side_effect=OSError("host went away"))
    monkeypatch.setattr("vcenter.esxi_host.Disconnect", disconnect)
    with esxi_session(EsxiSettings(host="h", tls_insecure=True)):
        pass
    assert disconnect.call_count == 1


def test_session_without_a_host_never_connects(monkeypatch: pytest.MonkeyPatch, _env: None) -> None:
    connect = MagicMock()
    monkeypatch.setattr("vcenter.esxi_host.SmartConnect", connect)
    with (
        pytest.raises(ValueError, match="no ESXi host"),
        esxi_session(EsxiSettings(tls_insecure=True)),
    ):
        pass
    connect.assert_not_called()


def test_default_settings_are_unchanged() -> None:
    assert EsxiSettings() == EsxiSettings(
        host="",
        port=443,
        tls_insecure=False,
        tls_ca_file=None,
        connect_timeout=None,
    )


# ---------------------------------------------------------------------------
# Shutdown guards (pure functions)
# ---------------------------------------------------------------------------

_NO_SUPPORT = "host shutdown not supported or unknown (capability.shutdownSupported)"


def _vm(
    name: str = "web1", power_state: str = "poweredOn", tools: str = "running"
) -> dict[str, object]:
    return {"name": name, "power_state": power_state, "tools": tools}


def _blockers(
    *,
    submit: bool = False,
    supported: bool | None = True,
    connection_state: str | None = "connected",
    missing: list[str] | None = None,
    vms: list[dict[str, object]] | None = None,
    stuck_vms: str = "poweroff",
) -> tuple[list[str], list[str]]:
    return shutdown_blockers(
        submit=submit,
        supported=supported,
        connection_state=connection_state,
        missing=missing or [],
        vms=[_vm()] if vms is None else vms,
        stuck_vms=stuck_vms,
    )


@pytest.mark.parametrize(
    ("username", "expected"),
    [
        ("shutdown-svc", True),
        ("root", False),
        ("ROOT", False),
        (" root ", False),
        ("", False),
        (None, False),
    ],
)
def test_shutdown_account_ok(username: str | None, expected: bool) -> None:
    assert shutdown_account_ok(username) is expected


def test_privilege_constants() -> None:
    assert HOST_PRIVILEGE == "Host.Config.Maintenance"
    assert VM_PRIVILEGE == "VirtualMachine.Interact.PowerOff"
    assert SHUTDOWN_PRIVILEGES == (HOST_PRIVILEGE, VM_PRIVILEGE)


@pytest.mark.parametrize(
    ("granted", "expected"),
    [
        (None, [HOST_PRIVILEGE, VM_PRIVILEGE]),
        (set(), [HOST_PRIVILEGE, VM_PRIVILEGE]),
        ({HOST_PRIVILEGE}, [VM_PRIVILEGE]),
        ({HOST_PRIVILEGE, VM_PRIVILEGE}, []),
        ({HOST_PRIVILEGE, VM_PRIVILEGE, "System.View", "Host.Config.Power"}, []),
        ({"System.View", "Host.Config.Power"}, [HOST_PRIVILEGE, VM_PRIVILEGE]),
    ],
)
def test_missing_privileges(granted: set[str] | None, expected: list[str]) -> None:
    assert missing_privileges(granted, SHUTDOWN_PRIVILEGES) == expected


def test_blockers_clean_plan_is_empty() -> None:
    assert _blockers() == ([], [])


@pytest.mark.parametrize("supported", [None, False])
def test_dry_run_unsupported_or_unknown_support_blocks(supported: bool | None) -> None:
    assert _blockers(supported=supported) == ([_NO_SUPPORT], [])


@pytest.mark.parametrize(
    ("state", "text"),
    [
        ("disconnected", "host connection state is disconnected"),
        ("notResponding", "host connection state is notResponding"),
        (None, "host connection state is unknown"),
    ],
)
def test_dry_run_connection_state_blocks(state: str | None, text: str) -> None:
    assert _blockers(connection_state=state) == ([text], [])


def test_dry_run_a_state_that_is_not_connected_blocks_whatever_it_says() -> None:
    assert _blockers(connection_state="weird") == (["host connection state is weird"], [])


def test_dry_run_missing_privilege_blocks() -> None:
    got = _blockers(missing=["Host.Config.Maintenance on host"])
    assert got == (["missing privilege Host.Config.Maintenance on host"], [])


def test_dry_run_unknown_vm_power_state_blocks() -> None:
    got = _blockers(vms=[_vm(power_state="unknown")])
    assert got == (["vm web1 power state unknown"], [])


@pytest.mark.parametrize("tools", ["not-running", "unknown"])
def test_dry_run_abort_policy_blocks_a_powered_on_vm_without_tools(tools: str) -> None:
    got = _blockers(vms=[_vm(tools=tools)], stuck_vms="abort")
    assert got == (["vm web1 has no running VMware Tools and stuck_vms is abort"], [])


@pytest.mark.parametrize("tools", ["not-running", "unknown"])
def test_poweroff_policy_only_warns_about_a_vm_without_tools(tools: str) -> None:
    got = _blockers(vms=[_vm(tools=tools)], stuck_vms="poweroff")
    assert got == ([], ["vm web1 has no running VMware Tools: it will be powered off hard"])


@pytest.mark.parametrize("stuck", ["poweroff", "abort"])
@pytest.mark.parametrize("state", ["poweredOff", "suspended"])
@pytest.mark.parametrize("submit", [False, True])
def test_a_vm_that_is_not_powered_on_never_blocks_or_warns(
    stuck: str, state: str, submit: bool
) -> None:
    vms = [_vm(power_state=state, tools="not-running")]
    got = _blockers(submit=submit, vms=vms, stuck_vms=stuck)
    assert got == ([], [])


def test_dry_run_has_no_warning_when_every_vm_has_tools() -> None:
    assert _blockers(vms=[_vm("a"), _vm("b")], stuck_vms="abort") == ([], [])


@pytest.mark.parametrize(
    ("supported", "state", "missing", "vms", "text"),
    [
        (None, "connected", [], [_vm()], _NO_SUPPORT),
        (False, "connected", [], [_vm()], _NO_SUPPORT),
        (True, None, [], [_vm()], "host connection state is unknown"),
        (
            True,
            "connected",
            ["Host.Config.Maintenance on host"],
            [_vm()],
            "missing privilege Host.Config.Maintenance on host",
        ),
        (True, "connected", [], [_vm(power_state="unknown")], "vm web1 power state unknown"),
    ],
)
def test_submit_demotes_unknown_and_missing_to_warnings(
    supported: bool | None,
    state: str | None,
    missing: list[str],
    vms: list[dict[str, object]],
    text: str,
) -> None:
    got = _blockers(
        submit=True, supported=supported, connection_state=state, missing=missing, vms=vms
    )
    assert got == ([], [text])


@pytest.mark.parametrize("state", ["disconnected", "notResponding"])
def test_submit_still_blocks_a_host_known_not_connected(state: str) -> None:
    got = _blockers(submit=True, connection_state=state)
    assert got == ([f"host connection state is {state}"], [])


def test_submit_abort_policy_still_blocks_a_vm_without_tools() -> None:
    got = _blockers(submit=True, vms=[_vm(tools="not-running")], stuck_vms="abort")
    assert got == (["vm web1 has no running VMware Tools and stuck_vms is abort"], [])


def test_submit_poweroff_policy_still_warns_about_tools() -> None:
    got = _blockers(submit=True, vms=[_vm(tools="unknown")], stuck_vms="poweroff")
    assert got == ([], ["vm web1 has no running VMware Tools: it will be powered off hard"])


@pytest.mark.parametrize("policy", ["", "ABORT", "Poweroff", "weird"])
def test_dry_run_unknown_stuck_vms_policy_blocks_a_vm_without_tools(policy: str) -> None:
    got = _blockers(vms=[_vm(tools="not-running")], stuck_vms=policy)
    assert got == (
        [f"vm web1 has no running VMware Tools and stuck_vms is unrecognised ({policy!r})"],
        [],
    )


@pytest.mark.parametrize("policy", ["", "ABORT", "Poweroff", "weird"])
def test_submit_unknown_stuck_vms_policy_is_only_a_warning(policy: str) -> None:
    got = _blockers(submit=True, vms=[_vm(tools="not-running")], stuck_vms=policy)
    assert got == (
        [],
        [f"vm web1 has no running VMware Tools and stuck_vms is unrecognised ({policy!r})"],
    )


def test_blockers_accumulate_in_a_fixed_order() -> None:
    blockers, warnings = _blockers(
        supported=None,
        connection_state="disconnected",
        missing=["Host.Config.Maintenance on host", "VirtualMachine.Interact.PowerOff on vm b"],
        vms=[
            _vm("b", power_state="unknown"),
            _vm("a", tools="not-running"),
            _vm("c", power_state="unknown"),
        ],
        stuck_vms="abort",
    )
    assert blockers == [
        _NO_SUPPORT,
        "host connection state is disconnected",
        "missing privilege Host.Config.Maintenance on host",
        "missing privilege VirtualMachine.Interact.PowerOff on vm b",
        "vm b power state unknown",
        "vm a has no running VMware Tools and stuck_vms is abort",
        "vm c power state unknown",
    ]
    assert warnings == []


def test_submit_warnings_keep_the_same_fixed_order() -> None:
    blockers, warnings = _blockers(
        submit=True,
        supported=None,
        connection_state=None,
        missing=["Host.Config.Maintenance on host"],
        vms=[_vm("b", power_state="unknown"), _vm("a", tools="not-running")],
        stuck_vms="poweroff",
    )
    assert blockers == []
    assert warnings == [
        _NO_SUPPORT,
        "host connection state is unknown",
        "missing privilege Host.Config.Maintenance on host",
        "vm b power state unknown",
        "vm a has no running VMware Tools: it will be powered off hard",
    ]


def test_blockers_do_not_mutate_their_inputs() -> None:
    vms = [_vm()]
    missing = ["Host.Config.Maintenance on host"]
    before: tuple[object, ...] = (list(vms), list(missing), dict(vms[0]))
    _blockers(vms=vms, missing=missing)
    assert (vms, missing, vms[0]) == before


@pytest.mark.parametrize(
    ("outcome", "code"),
    [
        ("planned", 0),
        ("requested", 0),
        ("blocked", 1),
        ("aborted", 1),
        ("refused", 1),
        ("unconfirmed", 1),
        ("weird", 1),
        ("", 1),
        ("REQUESTED", 1),
    ],
)
def test_exit_code_by_outcome(outcome: str, code: int) -> None:
    assert shutdown_exit_code(outcome) == code


class _Clock:
    """Injected clock: ``sleep`` advances it, so no test ever waits."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _confirm(
    answers: Callable[[], bool], clock: _Clock, *, timeout: float = 15.0, interval: float = 2.0
) -> bool:
    return confirm_host_down(
        answers,
        timeout=timeout,
        interval=interval,
        sleep=clock.sleep,
        monotonic=clock.monotonic,
    )


def test_confirm_host_down_needs_consecutive_silent_probes() -> None:
    clock = _Clock()
    seq = iter([False, True, False, False, False])
    calls = 0

    def probe() -> bool:
        nonlocal calls
        calls += 1
        return next(seq)

    assert _confirm(probe, clock) is True
    assert calls == 5


def test_confirm_host_down_interleaved_answers_never_confirm() -> None:
    clock = _Clock()
    pattern = itertools.cycle([False, False, True])
    assert _confirm(lambda: next(pattern), clock) is False
    assert clock.now >= 15.0


def test_confirm_host_down_false_when_the_host_always_answers() -> None:
    clock = _Clock()
    seen: list[float] = []

    def probe() -> bool:
        seen.append(clock.now)
        return True

    assert _confirm(probe, clock, timeout=15.0, interval=2.0) is False
    assert max(seen) <= 15.0 + 2.0
    assert clock.now <= 15.0 + 2.0


def test_confirm_host_down_true_when_already_silent() -> None:
    clock = _Clock()
    calls = 0

    def probe() -> bool:
        nonlocal calls
        calls += 1
        return False

    assert _confirm(probe, clock) is True
    assert calls == 3
    assert clock.sleeps == [2.0, 2.0]


def test_confirm_host_down_a_raising_probe_counts_as_answering() -> None:
    clock = _Clock()

    def probe() -> bool:
        raise RuntimeError("probe broke")

    assert _confirm(probe, clock) is False


def test_confirm_host_down_a_raising_probe_resets_the_silent_count() -> None:
    clock = _Clock()
    steps: list[object] = [False, False, RuntimeError("x"), False, False, False]
    it = iter(steps)

    def probe() -> bool:
        step = next(it)
        if isinstance(step, Exception):
            raise step
        assert isinstance(step, bool)
        return step

    assert _confirm(probe, clock) is True
    assert next(it, "done") == "done"  # all six probes were needed


def test_confirm_host_down_a_probe_returning_none_never_confirms() -> None:
    clock = _Clock()
    calls = 0

    def probe() -> bool:
        nonlocal calls
        calls += 1
        return cast("bool", None)  # a buggy probe that forgot to return: unknown is not down

    assert _confirm(probe, clock) is False
    assert calls > 3


@pytest.mark.parametrize("junk", [0, "", None, [], 0.0])
def test_confirm_host_down_only_an_explicit_false_is_silence(junk: object) -> None:
    clock = _Clock()
    assert _confirm(lambda: cast("bool", junk), clock) is False


@pytest.mark.parametrize(
    ("timeout", "interval"),
    [
        (float("nan"), 2.0),
        (float("inf"), 2.0),
        (-1.0, 2.0),
        (15.0, float("nan")),
        (15.0, float("inf")),
        (15.0, -2.0),
    ],
)
def test_confirm_host_down_rejects_a_non_finite_or_negative_budget(
    timeout: float, interval: float
) -> None:
    clock = _Clock()
    calls = 0

    def probe() -> bool:
        nonlocal calls
        calls += 1
        return True

    with pytest.raises(ValueError, match="finite"):
        _confirm(probe, clock, timeout=timeout, interval=interval)
    assert calls == 0


def test_confirm_host_down_does_not_swallow_a_base_exception() -> None:
    clock = _Clock()

    class _Deadline(BaseException):  # noqa: N818 — stands in for DeadlineExceeded
        pass

    def probe() -> bool:
        raise _Deadline

    with pytest.raises(_Deadline):
        _confirm(probe, clock)


def test_confirm_host_down_zero_timeout_probes_once_and_gives_up() -> None:
    clock = _Clock()
    calls = 0

    def probe() -> bool:
        nonlocal calls
        calls += 1
        return True

    assert _confirm(probe, clock, timeout=0.0) is False
    assert calls == 1


def test_default_budget_fits_the_assumed_ups_runtime() -> None:
    assert ASSUMED_UPS_RUNTIME == 120.0
    path = TRIGGER_LATENCY + (DEFAULT_VM_TIMEOUT + DEADLINE_SLACK) + HOST_POWEROFF_ALLOWANCE
    assert path == 110.0
    assert path <= ASSUMED_UPS_RUNTIME


def test_budget_constants_are_consistent() -> None:
    assert HOST_RESERVE == POWEROFF_PASS + HOST_CALL_TIMEOUT + CONFIRM_TIMEOUT + RESERVE_PAD == 30.0
    assert DEADLINE_SLACK == LOGIN_ALLOWANCE + HOST_RESERVE + PYTHON_SLACK == 45.0
    assert MIN_DEADLINE == 40.0
    assert MIN_DEADLINE == LOGIN_ALLOWANCE + HOST_RESERVE + 2
    assert SESSION_TIMEOUT <= LOGIN_ALLOWANCE
    rows = [
        TRIGGER_LATENCY,
        LOGIN_ALLOWANCE,
        DEFAULT_VM_TIMEOUT,
        POWEROFF_PASS,
        HOST_CALL_TIMEOUT,
        CONFIRM_TIMEOUT,
        PYTHON_SLACK + RESERVE_PAD,
        HOST_POWEROFF_ALLOWANCE,
        10.0,  # margin
    ]
    assert len(rows) == 9
    assert sum(rows) == ASSUMED_UPS_RUNTIME


def test_default_vm_timeout_is_tens_of_seconds() -> None:
    assert DEFAULT_VM_TIMEOUT == 25.0
    assert 10.0 <= DEFAULT_VM_TIMEOUT <= 60.0


# ---------------------------------------------------------------------------
# shutdown_host orchestration
#
# Hosts and VMs are MagicMock ManagedObjects; role data and faults are REAL vim/vmodl objects.
# The clock is injected: `sleep` advances it, so no test ever waits.
# ---------------------------------------------------------------------------

_ON = vim.VirtualMachinePowerState.poweredOn
_OFF = vim.VirtualMachinePowerState.poweredOff
_TOOLS_RUNNING = vim.GuestInfo.ToolsRunningStatus.guestToolsRunning
_TOOLS_SCRIPTS = vim.GuestInfo.ToolsRunningStatus.guestToolsExecutingScripts
_TOOLS_DOWN = vim.GuestInfo.ToolsRunningStatus.guestToolsNotRunning


@dataclass
class _V:
    """Spec of one fake VM."""

    name: str
    power: str = "on"
    tools: bool = True
    stuck: bool = False  # never reaches poweredOff, neither by ShutdownGuest nor by PowerOffVM_Task
    stops_after: int = 1  # sleeps after a ShutdownGuest before the guest is off
    guest_error: BaseException | None = None
    off_error: BaseException | None = None
    state_error: BaseException | None = None  # raised by every power-state read after the plan
    final: Any = None  # the state it reaches when it stops (default poweredOff)


class _Sim(_Clock):
    """Clock plus the shared mutation record of one world."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[tuple[str, object]] = []
        self.vms: dict[str, MagicMock] = {}
        self.pending: list[list[Any]] = []  # [remaining sleeps, state dict]
        self.host_called = 0
        self.now_at_host: list[float] = []
        self.sleeps_at_host: list[int] = []
        self.answers: Iterator[bool] = iter([True, True])
        self.probes = 0
        self.probe_cost = 0.0
        self.off_cost = 0.0

    def sleep(self, seconds: float) -> None:
        super().sleep(seconds)
        for item in list(self.pending):
            item[0] -= 1
            if item[0] <= 0:
                item[1]["state"] = item[2]
                self.pending.remove(item)

    def host_answers(self) -> bool:
        self.probes += 1
        self.now += self.probe_cost
        if not self.host_called:
            return True
        return next(self.answers, False)


def _role(role_id: int, privileges: Iterable[str]) -> Any:
    return vim.AuthorizationManager.Role(
        roleId=role_id, name=f"role{role_id}", privilege=list(privileges)
    )


def _fake_vm(spec: _V, sim: _Sim, role_id: int) -> MagicMock:
    vm = MagicMock()
    vm.name = spec.name
    vm._moId = f"vm-{spec.name}"
    vm.datastore = []
    vm.effectiveRole = [role_id]
    vm.guest.toolsRunningStatus = _TOOLS_RUNNING if spec.tools else _TOOLS_DOWN
    st: dict[str, Any] = {"state": _ON if spec.power == "on" else _OFF, "reads": 0}

    def read_state() -> object:
        st["reads"] += 1
        if st["reads"] > 1 and spec.state_error is not None:
            raise spec.state_error
        return st["state"]

    type(vm.runtime).powerState = PropertyMock(side_effect=read_state)

    def guest() -> None:
        sim.calls.append(("guest", spec.name))
        err = spec.guest_error
        if err is None or isinstance(err, vim.fault.TaskInProgress):
            if not spec.stuck:
                sim.pending.append([spec.stops_after, st, spec.final or _OFF])
        if err is not None:
            raise err

    def off() -> object:
        sim.calls.append(("off", spec.name))
        sim.now += sim.off_cost
        if spec.off_error is not None:
            raise spec.off_error
        if not spec.stuck:
            st["state"] = _OFF
        return MagicMock()

    vm.ShutdownGuest.side_effect = guest
    vm.PowerOffVM_Task.side_effect = off
    return vm


_UNSET: Any = object()


def _world(
    vms: Sequence[_V | str] = (),
    *,
    host_privileges: Sequence[str] | None = (HOST_PRIVILEGE,),
    vm_privileges: Sequence[str] | Mapping[str, Sequence[str]] = (VM_PRIVILEGE,),
    supported: object = True,
    state: str = "connected",
    answers: Iterable[bool] | None = None,
    host_errors: Iterable[BaseException | None] = (),
    host_vm: Any = _UNSET,
) -> tuple[MagicMock, MagicMock, list[tuple[str, object]], _Sim]:
    """``(si, host, calls, clock)``; ``calls`` holds ("guest"|"off", name) and ("host", force)."""
    sim = _Sim()
    if answers is not None:
        sim.answers = iter(answers)
    specs = [_V(v) if isinstance(v, str) else v for v in vms]
    roles = [_role(5, host_privileges or [])]
    fake_vms: list[MagicMock] = []
    for i, spec in enumerate(specs):
        privs = (
            vm_privileges.get(spec.name, (VM_PRIVILEGE,))
            if isinstance(vm_privileges, Mapping)
            else vm_privileges
        )
        roles.append(_role(10 + i, privs))
        fake_vm = _fake_vm(spec, sim, 10 + i)
        sim.vms[spec.name] = fake_vm
        fake_vms.append(fake_vm)
    roles.append(_role(99, ["Some.Other.Privilege"]))

    host = MagicMock()
    host.effectiveRole = [5] if host_privileges is not None else None
    host.capability.shutdownSupported = supported
    host.runtime.connectionState = state
    host.runtime.inMaintenanceMode = False
    if host_vm is _UNSET:
        host.vm = fake_vms
    elif isinstance(host_vm, BaseException):
        type(host).vm = PropertyMock(side_effect=host_vm)
    else:
        host.vm = host_vm
    errs = iter(host_errors)

    def shutdown_host_task(*, force: bool) -> object:
        sim.calls.append(("host", force))
        sim.host_called += 1
        sim.now_at_host.append(sim.now)
        sim.sleeps_at_host.append(len(sim.sleeps))
        err = next(errs, None)
        if err is not None:
            raise err
        return MagicMock()

    host.ShutdownHost_Task.side_effect = shutdown_host_task

    cv = MagicMock()
    cv.view = [host]
    content = MagicMock()
    content.viewManager.CreateContainerView.return_value = cv
    content.authorizationManager.roleList = roles
    si = MagicMock()
    si.RetrieveContent.return_value = content
    return si, host, sim.calls, sim


@pytest.fixture(autouse=True)
def _rt(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """``run_task`` is patched; it must never poll a MagicMock task for real."""
    mock = MagicMock(return_value=None)
    monkeypatch.setattr("vcenter.esxi_host.run_task", mock)
    return mock


def _run(
    world: tuple[MagicMock, MagicMock, list[tuple[str, object]], _Sim],
    *,
    submit: bool = True,
    **kw: Any,
) -> dict[str, Any]:
    si, _host, _calls, sim = world
    return cast(
        "dict[str, Any]",
        shutdown_host(
            si,
            submit=submit,
            host_answers=sim.host_answers,
            sleep=sim.sleep,
            monotonic=sim.monotonic,
            **kw,
        ),
    )


def _fake_content(n_hosts: int) -> MagicMock:
    cv = MagicMock()
    cv.view = [MagicMock() for _ in range(n_hosts)]
    content = MagicMock()
    content.viewManager.CreateContainerView.return_value = cv
    return content


@pytest.mark.parametrize("n", [0, 2])
def test_single_host_rejects_zero_and_two_hosts(n: int) -> None:
    content = _fake_content(n)
    with pytest.raises(ValueError, match=f"expected exactly one HostSystem, found {n}"):
        _single_host(content)
    content.viewManager.CreateContainerView.return_value.Destroy.assert_called_once()


def test_single_host_returns_the_one_host_and_destroys_the_view() -> None:
    content = _fake_content(1)
    cv = content.viewManager.CreateContainerView.return_value
    assert _single_host(content) is cv.view[0]
    cv.Destroy.assert_called_once()


def test_granted_privileges_is_the_union_of_the_effective_roles() -> None:
    content = MagicMock()
    content.authorizationManager.roleList = [
        _role(5, ["a", "b"]),
        _role(7, ["b", "c"]),
        _role(9, ["z"]),
    ]
    entity = MagicMock()
    entity.effectiveRole = [5, 7]
    assert granted_privileges(content, entity) == {"a", "b", "c"}


@pytest.mark.parametrize("effective", [None, []])
def test_granted_privileges_unreadable_effective_role_is_unknown(effective: object) -> None:
    content = MagicMock()
    content.authorizationManager.roleList = [_role(5, ["a"])]
    entity = MagicMock()
    entity.effectiveRole = effective
    assert granted_privileges(content, entity) is None


def test_granted_privileges_a_role_missing_from_the_role_list_is_unknown() -> None:
    content = MagicMock()
    content.authorizationManager.roleList = [_role(5, ["a"])]
    entity = MagicMock()
    entity.effectiveRole = [5, 8]
    assert granted_privileges(content, entity) is None


def test_granted_privileges_unreadable_role_list_is_unknown_link_error_propagates() -> None:
    content = MagicMock()
    entity = MagicMock()
    entity.effectiveRole = [5]
    content.authorizationManager.roleList = None
    assert granted_privileges(content, entity) is None
    type(content.authorizationManager).roleList = PropertyMock(side_effect=ConnectionResetError())
    with pytest.raises(ConnectionResetError):
        granted_privileges(content, entity)


def test_dry_run_reads_and_changes_nothing() -> None:
    world = _world(["a", "b"])
    result = _run(world, submit=False)
    _si, host, calls, sim = world
    assert result["dry_run"] is True
    assert result["outcome"] == "planned"
    assert calls == []
    assert host.method_calls == []
    assert all(vm.method_calls == [] for vm in sim.vms.values())
    assert [row["name"] for row in result["vms"]] == ["a", "b"]
    assert result["blocked"] == []
    assert result["missing_privileges"] == []
    assert result["shutdown_supported"] is True
    assert result["connection_state"] == "connected"
    assert result["in_maintenance_mode"] is False
    assert sim.probes == 0


def test_dry_run_blocked_when_a_privilege_is_missing() -> None:
    result = _run(_world(["a"], host_privileges=[]), submit=False)
    assert result["outcome"] == "blocked"
    assert result["missing_privileges"] == [f"{HOST_PRIVILEGE} on host"]
    assert f"missing privilege {HOST_PRIVILEGE} on host" in result["blocked"]


def test_dry_run_blocked_when_shutdown_support_is_unknown() -> None:
    result = _run(_world(["a"], supported=None), submit=False)
    assert result["outcome"] == "blocked"
    assert result["shutdown_supported"] is None
    assert any("shutdownSupported" in b for b in result["blocked"])


def test_unreadable_vm_power_state_blocks() -> None:
    world = _world(["a"])
    type(world[3].vms["a"].runtime).powerState = PropertyMock(
        side_effect=vmodl.fault.ManagedObjectNotFound()
    )
    result = _run(world, submit=False)
    assert result["outcome"] == "blocked"
    assert any("power state unknown" in b for b in result["blocked"])


def test_dry_run_with_unknown_privileges_is_blocked() -> None:
    result = _run(_world(["a"], host_privileges=None), submit=False)
    assert result["outcome"] == "blocked"
    assert f"{HOST_PRIVILEGE} on host" in result["missing_privileges"]


def test_host_role_has_both_but_a_vm_role_has_none_is_reported_per_vm() -> None:
    world = _world(
        ["web1", "web2"], host_privileges=SHUTDOWN_PRIVILEGES, vm_privileges={"web1": ()}
    )
    result = _run(world, submit=False)
    assert result["missing_privileges"] == [f"{VM_PRIVILEGE} on vm web1"]
    assert result["outcome"] == "blocked"
    ok = _run(_world(["web1", "web2"], host_privileges=SHUTDOWN_PRIVILEGES), submit=False)
    assert ok["missing_privileges"] == []
    assert ok["outcome"] == "planned"


def test_vm_privilege_is_only_read_for_powered_on_vms() -> None:
    world = _world([_V("web1", power="off")], vm_privileges=())
    assert _run(world, submit=False)["missing_privileges"] == []


def test_dry_run_warns_about_a_vm_without_tools_under_poweroff() -> None:
    result = _run(_world([_V("web1", tools=False)]), submit=False)
    assert result["outcome"] == "planned"
    assert any("web1" in w for w in result["warnings"])


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (_TOOLS_RUNNING, "running"),
        (_TOOLS_SCRIPTS, "running"),
        (_TOOLS_DOWN, "not-running"),
        ("guestToolsUnmanaged", "unknown"),
        (None, "unknown"),
    ],
)
def test_tools_state_values(status: object, expected: str) -> None:
    vm = MagicMock()
    vm.guest.toolsRunningStatus = status
    assert _tools_state(vm) == expected


def test_tools_executing_scripts_counts_as_running() -> None:
    vm = MagicMock()
    vm.guest.toolsRunningStatus = _TOOLS_SCRIPTS
    assert _tools_state(vm) == "running"


def test_tools_not_running_and_unknown_values_and_a_vanished_vm() -> None:
    vm = MagicMock()
    gone = vmodl.fault.ManagedObjectNotFound()
    type(vm.guest).toolsRunningStatus = PropertyMock(side_effect=gone)
    assert _tools_state(vm) == "unknown"


def test_submit_guest_shuts_down_every_tools_vm_then_requests_the_host_once() -> None:
    world = _world(["a", "b"])
    result = _run(world)
    assert world[2] == [("guest", "a"), ("guest", "b"), ("host", True)]
    assert result["outcome"] == "requested"
    assert result["host_confirmed_down"] is True
    assert result["dry_run"] is False
    assert result["stopped_guest"] == ["a", "b"]
    assert result["still_on"] == []
    assert result["host_attempts"] == 1
    assert shutdown_exit_code(result["outcome"]) == 0


def test_submit_only_ever_calls_the_allow_listed_methods() -> None:
    world = _world(["a", _V("b", tools=False), _V("c", stuck=True)])
    _run(world)
    _si, host, _calls, sim = world
    assert {c[0] for c in host.method_calls} == {"ShutdownHost_Task"}
    for vm in sim.vms.values():
        assert {c[0] for c in vm.method_calls} <= {"ShutdownGuest", "PowerOffVM_Task"}


def test_host_is_not_requested_while_a_vm_is_still_on_inside_the_timeout() -> None:
    world = _world([_V("a", stops_after=3)])
    result = _run(world)
    assert world[3].sleeps_at_host == [3]
    assert world[2] == [("guest", "a"), ("host", True)]
    assert result["outcome"] == "requested"
    assert result["powered_off"] == []


def test_stuck_vm_is_powered_off_after_the_timeout_under_poweroff() -> None:
    world = _world([_V("a", stuck=True)])
    result = _run(world, vm_timeout=30, poll_interval=5)
    assert world[2] == [("guest", "a"), ("off", "a"), ("host", True)]
    assert result["powered_off"] == ["a"]
    assert world[3].now_at_host[0] == 30


def test_power_off_pass_does_not_wait_per_vm(_rt: MagicMock) -> None:
    world = _world([_V(f"v{i}", stuck=True) for i in range(5)])
    _run(world, vm_timeout=10, poll_interval=5)
    assert _rt.call_count == 1  # the host task only


def test_many_stuck_vms_stay_inside_the_deadline() -> None:
    names = [f"v{i:02d}" for i in range(40)]
    world = _world([_V(n, stuck=True) for n in names])
    world[3].off_cost = 0.25
    deadline_at = 25 + DEADLINE_SLACK
    result = _run(world, vm_timeout=25, deadline_at=deadline_at)
    calls = world[2]
    assert world[3].now <= deadline_at
    assert calls[-1] == ("host", True)
    offs = [c[1] for c in calls if c[0] == "off"]
    assert 0 < len(offs) <= int(POWEROFF_PASS / 0.25)
    assert result["powered_off"] == offs
    skipped = [n for n in names if n not in offs]
    assert skipped
    hits = [w for w in result["warnings"] if "skipped" in w]
    assert len(hits) == 1
    assert all(n in hits[0] for n in skipped)
    assert result["outcome"] == "requested"


def test_vm_wait_ends_early_when_the_deadline_is_near() -> None:
    world = _world([_V("a", stuck=True)])
    result = _run(world, vm_timeout=600, deadline_at=60.0)
    reached = world[3].now_at_host[0]
    assert abs(reached - (60.0 - HOST_RESERVE)) < 1.0
    assert 60.0 - reached >= HOST_RESERVE
    assert result["outcome"] == "requested"


def test_default_vm_timeout_is_used_when_not_given() -> None:
    world = _world([_V("a", stuck=True)])
    _run(world)
    assert DEFAULT_VM_TIMEOUT <= world[3].now_at_host[0] < DEFAULT_VM_TIMEOUT + 2


def test_unconfirmed_retry_is_skipped_when_no_time_is_left() -> None:
    world = _world([], answers=itertools.repeat(True))
    result = _run(world, deadline_at=24.0)
    assert result["host_attempts"] == 1
    assert result["outcome"] == "unconfirmed"
    assert 24.0 - world[3].now < HOST_CALL_TIMEOUT + 6


def test_expired_deadline_still_requests_the_host() -> None:
    world = _world(["a", "b"])
    result = _run(world, deadline_at=-1.0)
    assert world[2] == [("host", True)]
    assert result["still_on"] == ["a", "b"]
    assert result["host_attempts"] == 1
    # No time is left to watch the host go silent, so there is no success claim.
    assert result["outcome"] == "unconfirmed"
    assert result["host_confirmed_down"] is False
    assert world[3].probes == 0
    assert any("observe" in w or "time" in w for w in result["warnings"])


def test_confirm_budget_is_clipped_to_the_time_left() -> None:
    # confirm_host_down can run timeout + interval + one probe's
    # own timeout; the time left must cover that, so the hard deadline never fires inside it.
    world = _world([], answers=itertools.repeat(True))
    world[3].probe_cost = _PROBE_TIMEOUT  # a probe that hangs for its whole timeout
    result = _run(world, deadline_at=12.0)
    assert result["outcome"] == "unconfirmed"
    assert world[3].probes > 0
    assert world[3].now <= 12.0


@pytest.mark.parametrize("left", [0.0, 3.0, 4.9])
def test_no_observation_is_started_that_could_outlive_the_deadline(left: float) -> None:
    world = _world([])
    result = _run(world, deadline_at=left)
    assert world[3].probes == 0
    assert result["outcome"] == "unconfirmed"
    assert result["host_confirmed_down"] is False


def test_stuck_vm_aborts_under_abort_and_the_host_is_untouched() -> None:
    world = _world([_V("a", stuck=True)])
    result = _run(world, stuck_vms="abort", vm_timeout=10, poll_interval=2)
    assert result["outcome"] == "aborted"
    assert not any(c[0] in ("host", "off") for c in world[2])
    assert result["still_on"] == ["a"]
    assert shutdown_exit_code(result["outcome"]) == 1


def test_abort_policy_with_a_vm_without_tools_is_blocked_under_submit() -> None:
    world = _world([_V("a", tools=False)])
    result = _run(world, stuck_vms="abort")
    assert result["outcome"] == "blocked"
    assert world[2] == []


def test_vm_without_tools_is_powered_off_at_once_not_after_the_timeout() -> None:
    world = _world([_V("a", tools=False)])
    result = _run(world, vm_timeout=25, poll_interval=2)
    assert world[2] == [("off", "a"), ("host", True)]
    assert world[3].sleeps_at_host[0] < 25 / 2
    assert result["powered_off"] == ["a"]
    assert result["still_on"] == []


def test_blocked_submit_calls_nothing() -> None:
    world = _world(["a"], state="disconnected")
    result = _run(world)
    _si, host, calls, sim = world
    assert result["outcome"] == "blocked"
    assert calls == []
    assert host.method_calls == []
    assert all(vm.method_calls == [] for vm in sim.vms.values())


def test_task_in_progress_on_one_vm_does_not_stop_the_host_request() -> None:
    world = _world([_V("a", guest_error=vim.fault.TaskInProgress()), "b"])
    result = _run(world)
    assert ("guest", "b") in world[2]
    assert "a" in result["stopped_guest"]  # polled as in progress until it is off
    assert world[2][-1] == ("host", True)
    assert result["still_on"] == []
    assert result["outcome"] == "requested"


def test_no_permission_on_one_vm_is_recorded_and_the_host_is_still_requested() -> None:
    world = _world([_V("a", stuck=True, guest_error=vim.fault.NoPermission()), "b"])
    result = _run(world)
    assert result["errors"]["a"] == "NoPermission"
    assert "a" in result["still_on"]
    assert ("guest", "b") in world[2]
    assert result["outcome"] == "requested"


def test_vm_vanished_during_the_run_is_skipped() -> None:
    world = _world(
        [
            _V("a", guest_error=vmodl.fault.ManagedObjectNotFound()),
            _V("b", state_error=vmodl.fault.ManagedObjectNotFound()),
            "c",
        ]
    )
    result = _run(world)
    assert result["errors"]["a"] == "ManagedObjectNotFound"
    assert "a" not in result["still_on"]
    assert "b" not in result["still_on"]
    assert ("guest", "c") in world[2]
    assert result["outcome"] == "requested"


@pytest.mark.parametrize("err", [vim.fault.TaskInProgress(), RuntimeError("boom")])
def test_power_off_fault_does_not_stop_the_host_request(err: BaseException) -> None:
    world = _world([_V("a", stuck=True, off_error=err), "b"])
    result = _run(world, vm_timeout=10, poll_interval=5)
    assert result["errors"]["a"] == type(err).__name__.rsplit(".", 1)[-1]
    assert "a" in result["still_on"]
    assert result["outcome"] == "requested"
    assert world[2][-1] == ("host", True)


def test_link_error_on_a_vm_call_skips_remaining_vm_work_and_goes_to_the_host() -> None:
    world = _world([_V("a", guest_error=TimeoutError()), "b"])
    result = _run(world)
    assert world[2] == [("guest", "a"), ("host", True)]
    assert result["outcome"] == "requested"
    assert result["still_on"] == ["a", "b"]


def test_unknown_privileges_warn_but_request_under_submit() -> None:
    world = _world(["a"], host_privileges=None)
    result = _run(world)
    assert result["blocked"] == []
    assert any(HOST_PRIVILEGE in w for w in result["warnings"])
    assert ("host", True) in world[2]
    assert result["outcome"] == "requested"


def test_unknown_shutdown_support_warns_but_requests_under_submit() -> None:
    world = _world(["a"], supported=None)
    result = _run(world)
    assert result["blocked"] == []
    assert any("shutdownSupported" in w for w in result["warnings"])
    assert result["outcome"] == "requested"


def test_unknown_vm_state_warns_and_proceeds_under_submit() -> None:
    world = _world(["a"])
    type(world[3].vms["a"].runtime).powerState = PropertyMock(
        side_effect=vmodl.fault.ManagedObjectNotFound()
    )
    result = _run(world)
    assert result["blocked"] == []
    assert any("power state unknown" in w for w in result["warnings"])
    assert ("host", True) in world[2]


def test_known_missing_privilege_under_submit_still_requests_and_warns() -> None:
    world = _world(["a"], host_privileges=[], host_errors=[vim.fault.NoPermission()])
    result = _run(world)
    assert result["blocked"] != [] or result["outcome"] == "refused"
    assert any(HOST_PRIVILEGE in w for w in result["warnings"])
    assert ("host", True) in world[2]
    assert result["outcome"] == "refused"  # hostd then refuses authoritatively


_LINK_LOST = [
    ConnectionResetError(),
    http.client.RemoteDisconnected(),
    BrokenPipeError(),
    vmodl.fault.HostCommunication(),
    vmodl.fault.HostNotConnected(),
]


@pytest.mark.parametrize("where", ["call", "task"])
@pytest.mark.parametrize("err", _LINK_LOST, ids=lambda e: type(e).__name__)
def test_link_lost_then_host_goes_silent_is_requested(
    err: BaseException, where: str, _rt: MagicMock
) -> None:
    world = _world(["a"], answers=[], host_errors=[err] if where == "call" else ())
    if where == "task":
        _rt.side_effect = err
    result = _run(world)
    assert result["outcome"] == "requested"
    assert result["host_attempts"] == 1
    assert result["host_confirmed_down"] is True
    assert sum(1 for c in world[2] if c[0] == "host") == 1


def test_link_lost_but_host_keeps_answering_is_retried_once_then_unconfirmed() -> None:
    world = _world(
        [], answers=itertools.repeat(True), host_errors=itertools.repeat(ConnectionResetError())
    )
    result = _run(world)
    assert [c for c in world[2] if c[0] == "host"] == [("host", True), ("host", True)]
    assert result["outcome"] == "unconfirmed"
    assert shutdown_exit_code(result["outcome"]) == 1
    assert result["host_confirmed_down"] is False
    assert result["host_attempts"] == 2


def test_request_that_never_reached_the_host_then_second_attempt_succeeds() -> None:
    world = _world(
        [],
        answers=itertools.chain(itertools.repeat(True, 9), itertools.repeat(False)),
        host_errors=[ConnectionResetError()],
    )
    result = _run(world)
    assert result["outcome"] == "requested"
    assert result["host_attempts"] == 2
    assert result["host_confirmed_down"] is True


def test_task_timeout_with_host_still_answering_is_not_requested(_rt: MagicMock) -> None:
    assert issubclass(TaskTimeout, OSError)  # why TaskTimeout is checked before the link tuple
    _rt.side_effect = TaskTimeout("still running")
    world = _world([], answers=itertools.repeat(True))
    result = _run(world)
    assert result["outcome"] == "unconfirmed"
    assert shutdown_exit_code(result["outcome"]) == 1
    assert result["host_confirmed_down"] is False
    # the TaskTimeout branch's own wording; the OSError branch would say "ended with TaskTimeout"
    timeout_note = "the shutdown task was still running at its timeout"
    assert any(timeout_note in w for w in result["warnings"])
    assert not any("ended with TaskTimeout" in w for w in result["warnings"])


def test_task_timeout_then_host_silent_is_requested(_rt: MagicMock) -> None:
    _rt.side_effect = TaskTimeout("still running")
    result = _run(_world([], answers=[]))
    assert result["outcome"] == "requested"


def test_run_task_gets_a_timeout_clipped_to_the_time_left(_rt: MagicMock) -> None:
    _run(_world([]), deadline_at=30.0)
    assert 0 <= _rt.call_args.kwargs["timeout"] <= HOST_CALL_TIMEOUT
    _rt.reset_mock()
    _run(_world([]), deadline_at=-5.0)
    assert _rt.call_args.kwargs["timeout"] == 0


@pytest.mark.parametrize(
    ("where", "err"),
    [
        ("call", vim.fault.InvalidState()),
        ("call", vim.fault.NoPermission()),
        ("call", vmodl.fault.NotSupported()),
        ("task", TaskError("vCenter task failed: refused", None)),
    ],
    ids=["InvalidState", "NoPermission", "NotSupported", "TaskError"],
)
def test_refusal_faults_are_refused_not_requested(
    where: str, err: BaseException, _rt: MagicMock
) -> None:
    world = _world(["a"], host_errors=[err] if where == "call" else ())
    if where == "task":
        _rt.side_effect = err
    result = _run(world)
    assert result["outcome"] == "refused"
    assert result["blocked"]
    assert result["host_attempts"] == 1
    assert sum(1 for c in world[2] if c[0] == "host") == 1
    assert world[3].probes == 0
    assert shutdown_exit_code(result["outcome"]) == 1


def test_task_success_but_host_keeps_answering_is_unconfirmed() -> None:
    world = _world([], answers=itertools.repeat(True))
    result = _run(world)
    assert result["outcome"] == "unconfirmed"
    assert result["host_confirmed_down"] is False


def test_a_host_call_that_fails_in_an_unknown_way_is_never_a_success() -> None:
    world = _world([], answers=itertools.repeat(True), host_errors=itertools.repeat(KeyError("x")))
    result = _run(world)
    assert result["outcome"] == "unconfirmed"
    assert any("KeyError" in w for w in result["warnings"])


def test_second_run_with_all_vms_off_requests_again_harmlessly() -> None:
    world = _world([_V("a", power="off"), _V("b", power="off")])
    result = _run(world)
    assert world[2] == [("host", True)]
    assert result["outcome"] == "requested"
    assert result["still_on"] == []


def test_no_credential_or_pin_path_in_the_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ESXI_PASSWORD", _SENTINEL)
    monkeypatch.setenv("ESXI_TLS_CA_FILE", "/sentinel/pin/path.pem")
    monkeypatch.setenv("ESXI_USERNAME", _USER)
    world = _world(["a"], host_errors=[vim.fault.NoPermission()])
    text = json.dumps(_run(world))
    assert _SENTINEL not in text
    assert "/sentinel/pin/path.pem" not in text
    assert _USER not in text


# An unreadable VM list is never an empty list for the guards.
_UNREADABLE_LISTS = {
    "raises": RuntimeError("property fetch failed"),
    "none": None,
    "int": 5,
    "string": "web1",
}


@pytest.mark.parametrize("variant", list(_UNREADABLE_LISTS))
def test_unreadable_vm_list_is_never_passed_to_the_guards_as_empty(
    variant: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[Mapping[str, object]]] = []
    import vcenter.esxi_host as module

    real = module.shutdown_blockers

    def spy(**kw: Any) -> tuple[list[str], list[str]]:
        seen.append(list(kw["vms"]))
        return real(**kw)

    monkeypatch.setattr(module, "shutdown_blockers", spy)
    world = _world(["a"], host_vm=_UNREADABLE_LISTS[variant])
    result = _run(world, submit=False)
    assert seen
    assert seen[0] != []
    assert any(row["power_state"] == "unknown" for row in seen[0])
    assert result["vms"] != []
    assert result["outcome"] == "blocked"
    assert any("VM list unreadable" in b for b in result["blocked"])
    assert world[2] == []


@pytest.mark.parametrize("variant", list(_UNREADABLE_LISTS))
def test_unreadable_vm_list_warns_under_submit_and_the_host_shutdown_is_still_attempted(
    variant: str,
) -> None:
    world = _world(["a"], host_vm=_UNREADABLE_LISTS[variant])
    result = _run(world)
    assert result["blocked"] == []
    assert any("VM list unreadable" in w for w in result["warnings"])
    assert world[2] == [("host", True)]  # no VM call: there is no VM list to act on
    assert result["outcome"] == "requested"
    assert result["vms"] != []


def test_unreadable_vm_list_does_not_hide_a_hard_stop_under_submit() -> None:
    world = _world(["a"], host_vm=None, state="disconnected")
    result = _run(world)
    assert result["outcome"] == "blocked"
    assert world[2] == []


def test_a_readable_empty_vm_list_is_a_clean_plan() -> None:
    result = _run(_world([]), submit=False)
    assert result["vms"] == []
    assert result["outcome"] == "planned"


@pytest.mark.parametrize(
    "kw",
    [
        {"vm_timeout": float("nan")},
        {"vm_timeout": -1.0},
        {"poll_interval": 0.0},
        {"poll_interval": float("inf")},
        {"confirm_timeout": float("nan")},
        {"confirm_timeout": -1.0},
        {"deadline_at": float("nan")},
    ],
)
def test_non_finite_or_negative_budget_is_refused_before_any_call(kw: dict[str, Any]) -> None:
    world = _world(["a"])
    with pytest.raises(ValueError, match="finite"):
        _run(world, **kw)
    assert world[2] == []


# ---------------------------------------------------------------------------
# Failed reads, the guest-phase end, abort, link loss, per-VM keys
# ---------------------------------------------------------------------------


def _guest_calls(world: tuple[MagicMock, MagicMock, list[tuple[str, object]], _Sim]) -> list[str]:
    return [str(c[1]) for c in world[2] if c[0] == "guest"]


def test_a_failed_datastore_read_still_gets_a_guest_shutdown_not_a_hard_power_off() -> None:
    world = _world(["web", "db"])
    type(world[3].vms["web"]).datastore = PropertyMock(side_effect=RuntimeError("inaccessible"))
    result = _run(world)
    assert world[2] == [("guest", "web"), ("guest", "db"), ("host", True)]
    assert result["powered_off"] == []
    assert [row["name"] for row in result["vms"]] == ["web", "db"]  # the name survived the fault
    assert result["vms"][0]["power_state"] == "poweredOn"


def test_one_transient_timeout_on_a_state_read_does_not_blank_the_rows() -> None:
    world = _world(["a", "b", "c"])
    runtime = world[3].vms["a"].runtime
    real = type(runtime).__dict__["powerState"].side_effect
    reads = {"n": 0}

    def flaky() -> object:
        reads["n"] += 1
        if reads["n"] == 1:
            raise TimeoutError("timed out")  # instant: a transient fault, not a hung connection
        return real()

    type(runtime).powerState = PropertyMock(side_effect=flaky)
    result = _run(world)
    assert _guest_calls(world) == ["a", "b", "c"]
    assert result["powered_off"] == []
    assert [row["name"] for row in result["vms"]] == ["a", "b", "c"]
    assert result["outcome"] == "requested"


def test_a_vm_with_unknown_tools_gets_a_guest_shutdown_first() -> None:
    world = _world(["a"])
    world[3].vms["a"].guest.toolsRunningStatus = "guestToolsUnmanaged"  # tools: unknown
    result = _run(world)
    assert world[2] == [("guest", "a"), ("host", True)]
    assert result["powered_off"] == []


@pytest.mark.parametrize("fault", [vim.fault.ToolsUnavailable(), vim.fault.InvalidState()])
def test_guest_shutdown_refused_for_lack_of_tools_falls_through_to_a_hard_power_off(
    fault: BaseException,
) -> None:
    world = _world([_V("a", guest_error=fault)])
    result = _run(world)
    assert world[2] == [("guest", "a"), ("off", "a"), ("host", True)]
    assert result["powered_off"] == ["a"]


def test_a_hung_read_stops_all_further_reads() -> None:
    world = _world(["a", "b", "c"])
    sim = world[3]
    runtime = world[3].vms["a"].runtime
    slow = {"n": 0}

    def hung() -> object:
        slow["n"] += 1
        if slow["n"] == 1:
            sim.now += SESSION_TIMEOUT  # a real socket timeout takes this long
            raise TimeoutError("timed out")
        return _ON

    type(runtime).powerState = PropertyMock(side_effect=hung)
    name_reads = PropertyMock(return_value="b")
    type(world[3].vms["b"]).name = name_reads
    result = _run(world)
    assert name_reads.call_count == 0  # no read after the hung one
    assert result["outcome"] == "requested"
    assert _guest_calls(world)  # the clean attempt is still made (it will meet the dead link)


def test_three_fast_link_errors_in_a_row_stop_further_reads() -> None:
    world = _world(["a", "b"])
    a = world[3].vms["a"]
    # facts, then the fallback state read, then the fallback name read: three in a row
    type(a.runtime).powerState = PropertyMock(side_effect=ConnectionResetError())
    type(a).name = PropertyMock(side_effect=ConnectionResetError())
    name_reads = PropertyMock(return_value="b")
    type(world[3].vms["b"]).name = name_reads
    _run(world)
    assert name_reads.call_count == 0


def _costed_world(
    names: Sequence[str], *, call_cost: float, read_cost: float
) -> tuple[MagicMock, MagicMock, list[tuple[str, object]], _Sim]:
    world = _world([_V(n, stuck=True) for n in names])
    sim = world[3]
    for vm in sim.vms.values():
        inner_read = type(vm.runtime).__dict__["powerState"].side_effect

        def read(inner_read: Callable[[], object] = inner_read) -> object:
            sim.now += read_cost
            return inner_read()

        type(vm.runtime).powerState = PropertyMock(side_effect=read)
        for method in (vm.ShutdownGuest, vm.PowerOffVM_Task):
            inner_call = method.side_effect

            def call(inner_call: Callable[[], object] = inner_call) -> object:
                sim.now += call_cost
                return inner_call()

            method.side_effect = call
    return world


def test_slow_vm_calls_and_reads_never_push_the_host_request_into_its_reserve() -> None:
    names = [f"v{i:02d}" for i in range(40)]
    world = _costed_world(names, call_cost=0.5, read_cost=0.25)
    deadline_at = 25 + DEADLINE_SLACK
    result = _run(world, vm_timeout=25, deadline_at=deadline_at)
    assert deadline_at - world[3].now_at_host[0] >= HOST_RESERVE
    assert world[3].now <= deadline_at
    assert result["outcome"] == "requested"
    assert world[2][-1] == ("host", True)


def test_slow_no_tools_vms_never_push_the_host_request_into_its_reserve() -> None:
    world = _world([_V(f"v{i:02d}", tools=False, stuck=True) for i in range(40)])
    for vm in world[3].vms.values():
        inner = vm.PowerOffVM_Task.side_effect

        def off(inner: Callable[[], object] = inner) -> object:
            world[3].now += 1.0
            return inner()

        vm.PowerOffVM_Task.side_effect = off
    deadline_at = 25 + DEADLINE_SLACK
    result = _run(world, vm_timeout=25, deadline_at=deadline_at)
    assert deadline_at - world[3].now_at_host[0] >= HOST_RESERVE
    assert result["outcome"] == "requested"
    assert any("skipped" in w for w in result["warnings"])


def test_vms_not_reached_before_the_guest_phase_ends_are_named_in_the_warning() -> None:
    world = _costed_world(["a", "b", "c", "d"], call_cost=10.0, read_cost=0.0)
    result = _run(world, vm_timeout=25, deadline_at=25 + 20 + HOST_RESERVE - 20)
    assert result["still_on"]  # not all of them were reached
    assert any("skipped" in w for w in result["warnings"])


def test_the_vms_the_last_poll_just_read_are_not_read_again() -> None:
    world = _world([_V("a", stuck=True)])
    reads = type(world[3].vms["a"].runtime).__dict__["powerState"]
    _run(world, vm_timeout=10, poll_interval=5)
    # the plan, two polls, one look at the VM after its power-off: no extra re-read in between
    assert reads.call_count == 4


def test_abort_never_powers_off_a_vm_whose_guest_shutdown_found_no_tools() -> None:
    world = _world([_V("a", stuck=True, guest_error=vim.fault.ToolsUnavailable())])
    result = _run(world, stuck_vms="abort", vm_timeout=6)
    assert result["outcome"] == "aborted"
    assert not [c for c in world[2] if c[0] in ("off", "host")]


def test_abort_never_powers_off_a_vm_whose_state_was_unreadable_at_plan_time() -> None:
    world = _world([_V("a", stuck=True)])
    vm = world[3].vms["a"]
    vm.guest.toolsRunningStatus = _TOOLS_DOWN
    reads = {"n": 0}

    def read() -> object:
        reads["n"] += 1
        if reads["n"] <= 2:  # the facts read and the fallback read
            raise RuntimeError("unreadable at plan time")
        return _ON

    type(vm.runtime).powerState = PropertyMock(side_effect=read)
    result = _run(world, stuck_vms="abort", vm_timeout=6)
    assert result["outcome"] == "aborted"
    assert not [c for c in world[2] if c[0] in ("off", "host")]


def test_an_unreadable_state_during_the_wait_counts_as_still_on() -> None:
    world = _world([_V("a", state_error=RuntimeError("unreadable"))])
    result = _run(world, vm_timeout=6, poll_interval=2)
    assert ("off", "a") in world[2]  # never taken for "off"
    assert result["powered_off"] == ["a"]


def test_a_suspended_vm_counts_as_stopped() -> None:
    final = vim.VirtualMachinePowerState.suspended
    world = _world([_V("a", final=final)])
    result = _run(world, vm_timeout=10)
    assert not [c for c in world[2] if c[0] == "off"]
    assert result["still_on"] == []


def test_a_link_error_on_a_power_off_stops_the_remaining_power_offs() -> None:
    world = _world([_V("a", tools=False, off_error=TimeoutError()), _V("b", tools=False)])
    result = _run(world)
    assert world[2] == [("off", "a"), ("host", True)]
    assert result["outcome"] == "requested"


def test_a_link_loss_in_the_pass_is_reported_as_such_not_as_a_budget_skip() -> None:
    world = _world(
        [_V("a", stuck=True, off_error=TimeoutError()), _V("b", stuck=True), _V("c", stuck=True)]
    )
    result = _run(world, vm_timeout=6, poll_interval=3)
    warnings = result["warnings"]
    assert not any("budget" in w for w in warnings)
    assert any("link to the host lost" in w and "b" in w and "c" in w for w in warnings)
    assert [c for c in world[2] if c[0] == "off"] == [("off", "a")]


def test_two_unreadable_vms_do_not_share_one_key() -> None:
    world = _world(
        [
            _V("a", guest_error=vim.fault.NoPermission(), stuck=True),
            _V("b", guest_error=vim.fault.NoPermission(), stuck=True),
        ]
    )
    for name in "ab":
        type(world[3].vms[name]).name = PropertyMock(side_effect=RuntimeError("no name"))
    result = _run(world, vm_timeout=4)
    assert len(result["errors"]) == 2
    assert all(key.startswith("unknown (") for key in result["errors"])
    assert len(set(result["still_on"])) == 2


def test_two_vms_with_the_same_name_do_not_share_one_key() -> None:
    world = _world(
        [_V("dup", guest_error=vim.fault.NoPermission(), stuck=True), _V("dup2", stuck=True)]
    )
    type(world[3].vms["dup2"]).name = PropertyMock(return_value="dup")
    world[3].vms["dup2"]._moId = "vm-other"
    result = _run(world, vm_timeout=4)
    assert result["errors"] and all(k.startswith("dup (") for k in result["errors"])
    assert len(set(result["still_on"])) == 2


# ---------------------------------------------------------------------------
# shutdown subcommand, hard deadline, exit codes
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _alarm_untouched() -> Iterator[None]:
    """Whatever a test does to SIGALRM or the real-time timer, put the originals back."""
    handler = signal.getsignal(signal.SIGALRM)
    timer = signal.getitimer(signal.ITIMER_REAL)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, handler)
        if timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, *timer)


def _timer_is_off() -> bool:
    return signal.getitimer(signal.ITIMER_REAL)[0] == 0


def _cli_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, user: str | None = _USER) -> Path:
    """The three shutdown variables, with a real one-certificate pin file."""
    pin, _key, _der = _cert(tmp_path, "pin")
    if user is None:
        monkeypatch.delenv("ESXI_USERNAME", raising=False)
    else:
        monkeypatch.setenv("ESXI_USERNAME", user)
    monkeypatch.setenv("ESXI_PASSWORD", _SENTINEL)
    monkeypatch.setenv("ESXI_TLS_CA_FILE", str(pin))
    return pin


def _patch_session(
    monkeypatch: pytest.MonkeyPatch,
    si: Any = None,
    *,
    connect_error: BaseException | None = None,
    disconnect_error: BaseException | None = None,
) -> tuple[MagicMock, MagicMock]:
    connect = MagicMock(return_value=si if si is not None else MagicMock())
    if connect_error is not None:
        connect.side_effect = connect_error
    disconnect = MagicMock(side_effect=disconnect_error)
    monkeypatch.setattr("vcenter.esxi_host.SmartConnect", connect)
    monkeypatch.setattr("vcenter.esxi_host.Disconnect", disconnect)
    return connect, disconnect


def _stub_shutdown(
    monkeypatch: pytest.MonkeyPatch,
    result: dict[str, object] | None = None,
    *,
    error: BaseException | None = None,
) -> MagicMock:
    mock = MagicMock(return_value=result or {"outcome": "planned", "dry_run": True})
    if error is not None:
        mock.side_effect = error
    monkeypatch.setattr("vcenter.esxi_host.shutdown_host", mock)
    return mock


def _out(capsys: pytest.CaptureFixture[str]) -> Any:
    """The single JSON object on stdout (fails if there is more than one document)."""
    return json.loads(capsys.readouterr().out)


def _inject_clock(monkeypatch: pytest.MonkeyPatch, sim: _Sim) -> None:
    """Run the REAL shutdown_host on the simulated clock and probe, so nothing really waits."""
    real = shutdown_host

    def wrapped(si: Any, **kw: Any) -> dict[str, object]:
        kw.pop("deadline_at", None)
        kw.pop("host_answers", None)
        return real(
            si, host_answers=sim.host_answers, sleep=sim.sleep, monotonic=sim.monotonic, **kw
        )

    monkeypatch.setattr("vcenter.esxi_host.shutdown_host", wrapped)


# ---- shutdown_settings ----

_MSG_USER = "ESXI_USERNAME must be set to a non-root account for shutdown"
_MSG_PASSWORD = "ESXI_PASSWORD is not set"  # noqa: S105 — an error text, not a credential
_MSG_CA = "ESXI_TLS_CA_FILE must name a readable file holding exactly one certificate"


def _good_env(tmp_path: Path, **over: str | None) -> dict[str, str]:
    pin, _key, _der = _cert(tmp_path, "pin")
    env: dict[str, str | None] = {
        "ESXI_USERNAME": _USER,
        "ESXI_PASSWORD": _SENTINEL,
        "ESXI_TLS_CA_FILE": str(pin),
    }
    env.update(over)
    return {k: v for k, v in env.items() if v is not None}


def test_shutdown_settings_returns_pinned_bounded_settings(tmp_path: Path) -> None:
    env = _good_env(tmp_path)
    base = EsxiSettings(host="198.51.100.23", port=8443)
    got = shutdown_settings(base, env)
    assert got.connect_timeout == SESSION_TIMEOUT == 5.0
    assert got.tls_ca_file == env["ESXI_TLS_CA_FILE"]
    assert (got.host, got.port) == ("198.51.100.23", 8443)
    assert base.connect_timeout is None  # the input is not mutated


@pytest.mark.parametrize(
    ("over", "message"),
    [
        ({"ESXI_USERNAME": None}, _MSG_USER),
        ({"ESXI_USERNAME": ""}, _MSG_USER),
        ({"ESXI_USERNAME": "root"}, _MSG_USER),
        ({"ESXI_USERNAME": "  ROOT "}, _MSG_USER),
        ({"ESXI_PASSWORD": None}, _MSG_PASSWORD),
        ({"ESXI_PASSWORD": ""}, _MSG_PASSWORD),
        ({"ESXI_TLS_CA_FILE": None}, _MSG_CA),
        ({"ESXI_TLS_CA_FILE": ""}, _MSG_CA),
        ({"ESXI_TLS_CA_FILE": "/nonexistent/pin.pem"}, _MSG_CA),
    ],
)
def test_shutdown_settings_rules(tmp_path: Path, over: dict[str, str | None], message: str) -> None:
    with pytest.raises(ValueError) as caught:
        shutdown_settings(EsxiSettings(), _good_env(tmp_path, **over))
    assert str(caught.value) == message


def test_shutdown_settings_refuses_a_pin_file_with_two_certificates(tmp_path: Path) -> None:
    a, _ka, _da = _cert(tmp_path, "a")
    b, _kb, _db = _cert(tmp_path, "b")
    both = tmp_path / "both.pem"
    both.write_bytes(a.read_bytes() + b.read_bytes())
    with pytest.raises(ValueError) as caught:
        shutdown_settings(EsxiSettings(), _good_env(tmp_path, ESXI_TLS_CA_FILE=str(both)))
    assert str(caught.value) == _MSG_CA
    assert str(both) not in str(caught.value)


def test_shutdown_settings_reads_only_the_mapping_it_is_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ESXI_USERNAME", _USER)
    monkeypatch.setenv("ESXI_PASSWORD", _SENTINEL)
    monkeypatch.setenv("ESXI_TLS_CA_FILE", str(_cert(tmp_path, "p")[0]))
    with pytest.raises(ValueError, match="ESXI_USERNAME"):
        shutdown_settings(EsxiSettings(), {})


# ---- the hard deadline primitive ----


def test_deadline_exceeded_is_not_an_exception() -> None:
    assert issubclass(DeadlineExceeded, BaseException)
    assert not issubclass(DeadlineExceeded, Exception)


def test_with_hard_deadline_returns_the_value_restores_the_handler_and_disarms() -> None:
    before = signal.getsignal(signal.SIGALRM)
    assert with_hard_deadline(30.0, lambda: 7) == 7
    assert _timer_is_off()
    assert signal.getsignal(signal.SIGALRM) is before


def test_with_hard_deadline_arms_the_timer_while_fn_runs_and_installs_its_own_handler() -> None:
    before = signal.getsignal(signal.SIGALRM)
    seen: dict[str, Any] = {}

    def fn() -> None:
        seen["remaining"] = signal.getitimer(signal.ITIMER_REAL)[0]
        seen["handler"] = signal.getsignal(signal.SIGALRM)

    with_hard_deadline(30.0, fn)
    assert 29.0 < seen["remaining"] <= 30.0
    assert seen["handler"] is not before


def test_with_hard_deadline_disarms_and_restores_when_fn_raises() -> None:
    before = signal.getsignal(signal.SIGALRM)

    def boom() -> None:
        raise RuntimeError("fn failed")

    with pytest.raises(RuntimeError, match="fn failed"):
        with_hard_deadline(30.0, boom)
    assert _timer_is_off()
    assert signal.getsignal(signal.SIGALRM) is before


@pytest.mark.parametrize("seconds", [0.0, -1.0, float("nan"), float("inf"), 1e300])
def test_with_hard_deadline_refuses_a_budget_it_cannot_arm(seconds: float) -> None:
    """0 would disarm the timer (no deadline at all) and a huge value overflows setitimer."""
    before = signal.getsignal(signal.SIGALRM)
    ran: list[int] = []
    with pytest.raises(ValueError, match="deadline"):
        with_hard_deadline(seconds, lambda: ran.append(1))
    assert not ran
    assert _timer_is_off()
    assert signal.getsignal(signal.SIGALRM) is before


# ---- tcp_answers ----


def test_tcp_answers_default_timeout_equals_the_probe_timeout() -> None:
    """The budget arithmetic of shutdown_host assumes one probe blocks at most _PROBE_TIMEOUT."""
    assert inspect.signature(tcp_answers).parameters["timeout"].default == _PROBE_TIMEOUT


@pytest.mark.parametrize("error", [ConnectionRefusedError, TimeoutError, OSError, socket.gaierror])
def test_tcp_answers_false_for_any_oserror_with_the_timeout_passed_through(
    monkeypatch: pytest.MonkeyPatch, error: type[OSError]
) -> None:
    create = MagicMock(side_effect=error("down"))
    monkeypatch.setattr("socket.create_connection", create)
    assert tcp_answers("192.0.2.11", 443, timeout=1.5) is False
    create.assert_called_once_with(("192.0.2.11", 443), timeout=1.5)


def test_tcp_answers_true_and_closes_the_socket_when_connect_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = MagicMock()
    conn.__enter__.return_value = conn
    create = MagicMock(return_value=conn)
    monkeypatch.setattr("socket.create_connection", create)
    assert tcp_answers("192.0.2.11", 443) is True
    create.assert_called_once_with(("192.0.2.11", 443), timeout=_PROBE_TIMEOUT)
    conn.__exit__.assert_called_once()


# ---- parser ----


def _flag_names(text: str) -> set[str]:
    return set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", text))


def test_shutdown_help_exits_0_and_names_the_flags(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        _main(["shutdown", "--help"])
    assert caught.value.code == 0
    flags = _flag_names(capsys.readouterr().out)
    assert {
        "--submit",
        "--ro",
        "--vm-timeout",
        "--overall-deadline",
        "--stuck-vms",
        "--json",
    } <= flags
    assert "--deadline" not in flags  # not a flag


def test_main_help_lists_shutdown(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        _main(["--help"])
    assert caught.value.code == 0
    assert "shutdown" in capsys.readouterr().out


def test_ro_and_submit_are_mutually_exclusive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli_env(monkeypatch, tmp_path)
    connect, _d = _patch_session(monkeypatch)
    stub = _stub_shutdown(monkeypatch)
    with pytest.raises(SystemExit) as caught:
        _main(["shutdown", "--ro", "--submit"])
    assert caught.value.code == 2
    assert "error" in _out(capsys)
    assert connect.call_count == 0
    assert stub.call_count == 0


_BAD_NUMBERS = ["0", "-5", "-0.0", "nan", "inf", "-inf", "abc", ""]


@pytest.mark.parametrize("value", _BAD_NUMBERS)
def test_vm_timeout_must_be_positive_and_finite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    value: str,
) -> None:
    _cli_env(monkeypatch, tmp_path)
    connect, _d = _patch_session(monkeypatch)
    stub = _stub_shutdown(monkeypatch)
    with pytest.raises(SystemExit) as caught:
        _main(["shutdown", f"--vm-timeout={value}"])
    assert caught.value.code == 2
    assert "vm-timeout" in _out(capsys)["error"]
    assert connect.call_count == 0
    assert stub.call_count == 0


def test_vm_timeout_default_is_25(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _cli_env(monkeypatch, tmp_path)
    _patch_session(monkeypatch)
    stub = _stub_shutdown(monkeypatch)
    assert _main(["shutdown"]) == 0
    assert stub.call_args.kwargs["vm_timeout"] == DEFAULT_VM_TIMEOUT == 25.0


@pytest.mark.parametrize("value", [*_BAD_NUMBERS[1:], "39", "39.99", "0.5"])
def test_overall_deadline_must_be_finite_and_at_least_the_minimum(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    value: str,
) -> None:
    _cli_env(monkeypatch, tmp_path)
    connect, _d = _patch_session(monkeypatch)
    stub = _stub_shutdown(monkeypatch)
    with pytest.raises(SystemExit) as caught:
        _main(["shutdown", f"--overall-deadline={value}"])
    assert caught.value.code == 2
    assert "overall-deadline" in _out(capsys)["error"]
    assert connect.call_count == 0
    assert stub.call_count == 0


def test_overall_deadline_of_the_minimum_is_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _cli_env(monkeypatch, tmp_path)
    _patch_session(monkeypatch)
    stub = _stub_shutdown(monkeypatch)
    assert _main(["shutdown", "--overall-deadline", "40"]) == 0
    assert MIN_DEADLINE == 40.0
    assert stub.call_count == 1


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        ([], 25.0 + 45.0),
        (["--vm-timeout", "100"], 100.0 + 45.0),
        (["--vm-timeout", "100", "--overall-deadline", "60"], 60.0),
        (["--overall-deadline", "40"], 40.0),
    ],
)
def test_deadline_at_is_the_clock_plus_the_deadline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str], expected: float
) -> None:
    _cli_env(monkeypatch, tmp_path)
    _patch_session(monkeypatch)
    stub = _stub_shutdown(monkeypatch)
    monkeypatch.setattr("vcenter.esxi_host.time", types.SimpleNamespace(monotonic=lambda: 1000.0))
    assert _main(["shutdown", *argv]) == 0
    assert stub.call_args.kwargs["deadline_at"] == 1000.0 + expected


@pytest.mark.parametrize("flag", ["--confirm-timeout=5", "--poll-interval=2", "--deadline=70"])
def test_the_budget_knobs_beyond_the_two_documented_ones_do_not_exist(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flag: str
) -> None:
    """shutdown_host's confirm/poll arguments are not exposed: its own ValueError is unreachable."""
    _cli_env(monkeypatch, tmp_path)
    connect, _d = _patch_session(monkeypatch)
    with pytest.raises(SystemExit) as caught:
        _main(["shutdown", flag])
    assert caught.value.code == 2
    assert connect.call_count == 0


def test_stuck_vms_choices_and_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli_env(monkeypatch, tmp_path)
    connect, _d = _patch_session(monkeypatch)
    stub = _stub_shutdown(monkeypatch)
    assert _main(["shutdown"]) == 0
    assert stub.call_args.kwargs["stuck_vms"] == "poweroff"
    assert _main(["shutdown", "--stuck-vms", "abort"]) == 0
    assert stub.call_args.kwargs["stuck_vms"] == "abort"
    assert _main(["shutdown", "--stuck-vms", "poweroff"]) == 0
    capsys.readouterr()
    calls_before = connect.call_count
    with pytest.raises(SystemExit) as caught:
        _main(["shutdown", "--stuck-vms", "ignore"])
    assert caught.value.code == 2
    assert "error" in _out(capsys)
    assert connect.call_count == calls_before


@pytest.mark.parametrize("value", ["1e10", "1e12", "1e300"])
def test_a_budget_too_large_to_arm_exits_2_before_any_connect(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    value: str,
) -> None:
    _cli_env(monkeypatch, tmp_path)
    connect, _d = _patch_session(monkeypatch)
    stub = _stub_shutdown(monkeypatch)
    assert _main(["shutdown", "--vm-timeout", value]) == 2
    assert "error" in _out(capsys)
    assert connect.call_count == 0
    assert stub.call_count == 0
    assert _timer_is_off()


@pytest.mark.parametrize(
    "argv",
    [
        ["--vm-timeout", "5e-324"],
        ["--vm-timeout", "3600"],
        ["--overall-deadline", "40", "--vm-timeout", "1000"],
        ["--overall-deadline", "40", "--vm-timeout", "5e-324", "--stuck-vms", "abort"],
    ],
)
def test_every_valid_cli_call_gets_past_shutdown_hosts_own_validation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> None:
    """The real shutdown_host runs (dry-run): a ValueError from it would be exit 2 here."""
    _cli_env(monkeypatch, tmp_path)
    si, _h, _c, _sim = _world(["a"])
    _patch_session(monkeypatch, si)
    assert _main(["shutdown", *argv]) == 0
    assert _out(capsys)["outcome"] == "planned"


# ---- dry-run, --ro, --submit, exit mapping ----


def test_main_shutdown_dry_run_exits_0_and_prints_one_json_plan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli_env(monkeypatch, tmp_path)
    si, _h, calls, _sim = _world(["a", "b"])
    connect, disconnect = _patch_session(monkeypatch, si)
    assert _main(["shutdown"]) == 0
    out = _out(capsys)
    assert out["outcome"] == "planned"
    assert out["dry_run"] is True
    assert calls == []  # nothing was called on any ManagedObject
    assert connect.call_count == 1
    disconnect.assert_called_once()


def test_main_shutdown_dry_run_passes_submit_false(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _cli_env(monkeypatch, tmp_path)
    _patch_session(monkeypatch)
    stub = _stub_shutdown(monkeypatch)
    assert _main(["shutdown"]) == 0
    assert stub.call_args.kwargs["submit"] is False


def test_ro_flag_never_submits(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _cli_env(monkeypatch, tmp_path)
    _patch_session(monkeypatch)
    stub = _stub_shutdown(monkeypatch)
    assert _main(["shutdown", "--ro"]) == 0
    assert stub.call_args.kwargs["submit"] is False


def test_submit_flag_submits_and_json_flag_is_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli_env(monkeypatch, tmp_path)
    _patch_session(monkeypatch)
    stub = _stub_shutdown(monkeypatch, {"outcome": "requested", "dry_run": False})
    assert _main(["shutdown", "--submit", "--json"]) == 0
    assert stub.call_args.kwargs["submit"] is True
    assert _out(capsys)["outcome"] == "requested"


def test_the_host_probe_is_tcp_answers_on_the_configured_host_and_port(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _cli_env(monkeypatch, tmp_path)
    _patch_session(monkeypatch)
    stub = _stub_shutdown(monkeypatch)
    probe = MagicMock(return_value=False)
    monkeypatch.setattr("vcenter.esxi_host.tcp_answers", probe)
    assert _main(["--esxi-host", "198.51.100.87", "--esxi-port", "8443", "shutdown"]) == 0
    assert stub.call_args.kwargs["host_answers"]() is False
    probe.assert_called_once_with("198.51.100.87", 8443)


@pytest.mark.parametrize(
    ("outcome", "code"),
    [
        ("planned", 0),
        ("requested", 0),
        ("blocked", 1),
        ("refused", 1),
        ("aborted", 1),
        ("unconfirmed", 1),
        ("something-new", 1),
    ],
)
def test_main_shutdown_exit_code_follows_the_outcome(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    outcome: str,
    code: int,
) -> None:
    _cli_env(monkeypatch, tmp_path)
    _patch_session(monkeypatch)
    _stub_shutdown(monkeypatch, {"outcome": outcome, "dry_run": False})
    assert _main(["shutdown", "--submit"]) == code
    assert _out(capsys)["outcome"] == outcome


def test_main_shutdown_submit_exits_0_even_when_disconnect_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli_env(monkeypatch, tmp_path)
    world = _world(["a"])
    _inject_clock(monkeypatch, world[3])
    _connect, disconnect = _patch_session(
        monkeypatch, world[0], disconnect_error=OSError("host is gone")
    )
    assert _main(["shutdown", "--submit"]) == 0
    out = _out(capsys)
    assert out["outcome"] == "requested"
    assert out["host_confirmed_down"] is True
    disconnect.assert_called_once()


def test_main_shutdown_a_host_that_keeps_answering_exits_1_unconfirmed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli_env(monkeypatch, tmp_path)
    world = _world(["a"], answers=itertools.repeat(True))
    _inject_clock(monkeypatch, world[3])
    _patch_session(monkeypatch, world[0])
    assert _main(["shutdown", "--submit"]) == 1
    assert _out(capsys)["outcome"] == "unconfirmed"


# ---- exit 2 before any connection ----


@pytest.mark.parametrize(
    ("setup", "message"),
    [
        ("root", _MSG_USER),
        ("no-user", _MSG_USER),
        ("no-password", _MSG_PASSWORD),
        ("no-ca", _MSG_CA),
        ("missing-ca", _MSG_CA),
        ("two-certs", _MSG_CA),
    ],
)
def test_main_shutdown_bad_environment_exits_2_without_connecting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    setup: str,
    message: str,
) -> None:
    pin = _cli_env(monkeypatch, tmp_path)
    if setup == "root":
        monkeypatch.setenv("ESXI_USERNAME", "root")
    elif setup == "no-user":
        monkeypatch.delenv("ESXI_USERNAME")
    elif setup == "no-password":
        monkeypatch.delenv("ESXI_PASSWORD")
    elif setup == "no-ca":
        monkeypatch.delenv("ESXI_TLS_CA_FILE")
    elif setup == "missing-ca":
        monkeypatch.setenv("ESXI_TLS_CA_FILE", str(tmp_path / "absent.pem"))
    else:
        other, _k, _d = _cert(tmp_path, "other")
        two = tmp_path / "two.pem"
        two.write_bytes(pin.read_bytes() + other.read_bytes())
        monkeypatch.setenv("ESXI_TLS_CA_FILE", str(two))
    connect, _disc = _patch_session(monkeypatch)
    stub = _stub_shutdown(monkeypatch)
    assert _main(["shutdown", "--submit"]) == 2
    assert _out(capsys) == {"error": message}
    assert connect.call_count == 0
    assert stub.call_count == 0
    assert _timer_is_off()


def test_main_shutdown_login_rejected_exits_3_single_attempt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli_env(monkeypatch, tmp_path)
    connect, _d = _patch_session(monkeypatch, connect_error=vim.fault.InvalidLogin())
    assert _main(["shutdown", "--submit"]) == 3
    assert connect.call_count == 1
    assert _out(capsys) == {"error": "login rejected: stop, do not retry"}


def test_main_shutdown_tls_rejected_exits_2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli_env(monkeypatch, tmp_path)
    connect, _d = _patch_session(
        monkeypatch, connect_error=ssl.SSLCertVerificationError("self-signed certificate")
    )
    assert _main(["shutdown", "--submit"]) == 2
    assert connect.call_count == 1
    assert "does not match ESXI_TLS_CA_FILE" in _out(capsys)["error"]


@pytest.mark.parametrize("error", [OSError("no route to host"), TimeoutError("timed out")])
def test_main_shutdown_cannot_connect_exits_2(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    error: OSError,
) -> None:
    _cli_env(monkeypatch, tmp_path)
    connect, _d = _patch_session(monkeypatch, connect_error=error)
    assert _main(["shutdown", "--submit"]) == 2
    assert connect.call_count == 1
    assert "cannot reach the host" in _out(capsys)["error"]


def test_main_shutdown_unreadable_host_exits_2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli_env(monkeypatch, tmp_path)
    _connect, disconnect = _patch_session(monkeypatch)
    _stub_shutdown(monkeypatch, error=ValueError("expected exactly one host, found 0"))
    assert _main(["shutdown", "--submit"]) == 2
    assert _out(capsys) == {"error": "expected exactly one host, found 0"}
    disconnect.assert_called_once()


def test_main_shutdown_an_unexpected_error_exits_2_as_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli_env(monkeypatch, tmp_path)
    _patch_session(monkeypatch)
    _stub_shutdown(monkeypatch, error=RuntimeError("surprise"))
    assert _main(["shutdown", "--submit"]) == 2
    assert _out(capsys) == {"error": "surprise"}


def test_main_shutdown_hard_deadline_exits_1_unconfirmed_and_disconnects(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli_env(monkeypatch, tmp_path)
    _connect, disconnect = _patch_session(monkeypatch)
    _stub_shutdown(monkeypatch, error=DeadlineExceeded())
    assert _main(["shutdown", "--submit"]) == 1
    out = _out(capsys)
    assert out["outcome"] == "unconfirmed"
    assert "overall deadline of 70 s" in out["error"]
    disconnect.assert_called_once()  # the session closed before the deadline was reported
    assert _timer_is_off()


def test_main_shutdown_hard_deadline_is_armed_for_the_deadline_while_the_body_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _cli_env(monkeypatch, tmp_path)
    _patch_session(monkeypatch)
    remaining: list[float] = []

    def probe(*_a: object, **_k: object) -> dict[str, object]:
        remaining.append(signal.getitimer(signal.ITIMER_REAL)[0])
        return {"outcome": "planned", "dry_run": True}

    monkeypatch.setattr("vcenter.esxi_host.shutdown_host", probe)
    assert _main(["shutdown", "--overall-deadline", "50"]) == 0
    assert 49.0 < remaining[0] <= 50.0
    assert _timer_is_off()


# ---- no credential anywhere ----


def test_shutdown_output_and_logs_hold_no_credential(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    pin = _cli_env(monkeypatch, tmp_path)
    caplog.set_level("DEBUG")
    # a success
    world = _world(["a"])
    _inject_clock(monkeypatch, world[3])
    _patch_session(monkeypatch, world[0])
    assert _main(["shutdown", "--submit"]) == 0
    # a block (dry-run, no privilege on the host)
    blocked = _world(["a"], host_privileges=[])
    _patch_session(monkeypatch, blocked[0])
    assert _main(["shutdown"]) == 1
    # a login rejection
    _patch_session(monkeypatch, connect_error=vim.fault.InvalidLogin())
    assert _main(["shutdown", "--submit"]) == 3
    captured = capsys.readouterr()
    everything = captured.out + captured.err + caplog.text
    for secret in (_SENTINEL, str(pin), _USER):
        assert secret not in everything


# ---- the other subcommands ----


def test_other_subcommands_keep_their_exit_codes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ESXI_TLS_CA_FILE", raising=False)
    monkeypatch.setenv("ESXI_TLS_INSECURE", "true")
    monkeypatch.setenv("ESXI_PASSWORD", _SENTINEL)
    monkeypatch.setattr("vcenter.esxi_host.Disconnect", MagicMock())
    monkeypatch.setattr("vcenter.esxi_host.SmartConnect", MagicMock(side_effect=Exception("boom")))
    assert _main(["list-vms"]) == 1
    login = MagicMock(side_effect=vim.fault.InvalidLogin())
    monkeypatch.setattr("vcenter.esxi_host.SmartConnect", login)
    assert _main(["facts"]) == 2
    assert _main(["list-vms"]) == 2
    assert login.call_count == 2


# ---- JSON on every argparse error, late alarm, disarm order ----

_SHUTDOWN_ARG_ERRORS = [
    ["shutdown", "--bogus"],
    ["shutdown", "--confirm-timeout", "5"],
    ["shutdown", "extra"],
    ["shutdown", "--submit", "--ro"],
    ["shutdown", "--vm-timeout", "nan"],
    ["shutdown", "--overall-deadline", "10"],
    ["shutdown", "--vm-timeout"],
    ["shutdown", "--stuck-vms", "nope"],
    ["--esxi-port", "abc", "shutdown"],
    ["--esxi-host", "h", "--esxi-port=abc", "shutdown", "--submit"],
]


@pytest.mark.parametrize("argv", _SHUTDOWN_ARG_ERRORS)
def test_every_argparse_error_on_a_shutdown_call_is_one_json_error_and_exit_2(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> None:
    _cli_env(monkeypatch, tmp_path)
    connect, _d = _patch_session(monkeypatch)
    with pytest.raises(SystemExit) as caught:
        _main(argv)
    assert caught.value.code == 2
    assert isinstance(_out(capsys)["error"], str)
    assert connect.call_count == 0


@pytest.mark.parametrize(
    "argv",
    [["--bogus", "list-vms"], ["list-vms", "--bogus"], ["power", "--vm", "shutdown"], ["nope"]],
)
def test_argparse_errors_on_other_subcommands_stay_plain_text(
    capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    with pytest.raises(SystemExit) as caught:
        _main(argv)
    assert caught.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "usage:" in captured.err


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["shutdown"], True),
        (["--esxi-host", "shutdown", "list-vms"], False),
        (["--esxi-host=h", "--esxi-port", "1", "shutdown"], True),
        (["power", "--vm", "shutdown"], False),
        (["--bogus", "shutdown"], True),
        ([], False),
    ],
)
def test_selects_shutdown(argv: list[str], expected: bool) -> None:
    assert _selects_shutdown(argv) is expected


def test_an_alarm_during_disconnect_keeps_the_result_already_obtained(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The deadline lands inside Disconnect AFTER shutdown_host returned requested."""
    _cli_env(monkeypatch, tmp_path)

    def slow_disconnect(_si: object) -> None:
        raise DeadlineExceeded()

    _patch_session(monkeypatch)
    monkeypatch.setattr("vcenter.esxi_host.Disconnect", slow_disconnect)
    _stub_shutdown(monkeypatch, {"outcome": "requested", "dry_run": False})
    assert _main(["shutdown", "--submit"]) == 0
    assert _out(capsys)["outcome"] == "requested"
    assert _timer_is_off()


def test_an_alarm_before_shutdown_host_returns_is_still_unconfirmed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli_env(monkeypatch, tmp_path)
    _patch_session(monkeypatch)
    _stub_shutdown(monkeypatch, error=DeadlineExceeded())
    assert _main(["shutdown", "--submit"]) == 1
    assert _out(capsys)["outcome"] == "unconfirmed"


def test_with_hard_deadline_disarms_the_timer_before_restoring_the_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stray alarm must never reach the restored (possibly default, fatal) handler."""
    order: list[str] = []
    real_itimer = signal.setitimer
    real_signal = signal.signal

    def itimer(which: int, seconds: float, *rest: float) -> tuple[float, float]:
        order.append(f"itimer:{seconds:g}")
        return real_itimer(which, seconds, *rest)

    def sig(num: int, handler: Any) -> Any:
        order.append("signal")
        return real_signal(num, handler)

    monkeypatch.setattr(signal, "setitimer", itimer)
    monkeypatch.setattr(signal, "signal", sig)
    assert with_hard_deadline(30.0, lambda: 1) == 1
    assert order == ["signal", "itimer:30", "itimer:0", "signal"]
