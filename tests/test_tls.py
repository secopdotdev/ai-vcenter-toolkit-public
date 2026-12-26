"""Hermetic tests for vcenter.tls — no real network I/O to any host.

All socket/SSL interaction is monkeypatched; `fetch_server_chain` itself is
mocked at the module level in the CLI tests so no real TLS handshake ever
occurs anywhere in this file.
"""

from __future__ import annotations

import datetime
import ssl

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from vcenter import tls


def _make_self_signed_der(*, sans: list[str] | None = None) -> bytes:
    """Build a real self-signed certificate (DER bytes) for hermetic tests."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test.example.com")])
    builder = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.now(datetime.UTC))
        .not_valid_after(datetime.datetime.now(datetime.UTC) + datetime.timedelta(days=1))
    )
    if sans:
        builder = builder.add_extension(
            x509.SubjectAlternativeName([x509.DNSName(s) for s in sans]),
            critical=False,
        )
    cert = builder.sign(key, hashes.SHA256())
    return cert.public_bytes(serialization.Encoding.DER)


# ---------------------------------------------------------------------------
# Test 1: fetch_server_chain
# ---------------------------------------------------------------------------


def test_fetch_server_chain_returns_der_list_and_closes_socket(monkeypatch):
    der = _make_self_signed_der(sans=["test.example.com"])
    closed = {"sock": False, "wrapped": False}

    class FakeWrapped:
        def get_unverified_chain(self):
            return [der]

        def close(self):
            closed["wrapped"] = True

    class FakeContext:
        def __init__(self):
            self.check_hostname = True
            self.verify_mode = ssl.CERT_REQUIRED

        def wrap_socket(self, sock, server_hostname=None):
            assert server_hostname == "vcenter.example.com"
            return FakeWrapped()

    class FakeSocket:
        def close(self):
            closed["sock"] = True

    monkeypatch.setattr(tls.ssl, "create_default_context", lambda: FakeContext())
    monkeypatch.setattr(tls.socket, "create_connection", lambda addr, timeout=None: FakeSocket())

    chain = tls.fetch_server_chain("vcenter.example.com", 443)

    assert chain == [der]
    assert closed["wrapped"] is True


# ---------------------------------------------------------------------------
# Test 2: leaf_thumbprint
# ---------------------------------------------------------------------------


def test_leaf_thumbprint_is_uppercase_colon_separated():
    der = _make_self_signed_der()
    import hashlib

    expected_hex = hashlib.sha256(der).hexdigest().upper()
    expected = ":".join(expected_hex[i : i + 2] for i in range(0, len(expected_hex), 2))

    thumb = tls.leaf_thumbprint(der)

    assert thumb == expected
    assert thumb == thumb.upper()
    assert ":" in thumb
    # Never a bare hexdigest string
    assert thumb != hashlib.sha256(der).hexdigest()


# ---------------------------------------------------------------------------
# Test 3: leaf_sans
# ---------------------------------------------------------------------------


def test_leaf_sans_returns_dns_names():
    der = _make_self_signed_der(sans=["test.example.com", "alt.example.com"])

    sans = tls.leaf_sans(der)

    assert sans == ["test.example.com", "alt.example.com"]


def test_leaf_sans_returns_empty_list_when_no_san_extension():
    der = _make_self_signed_der(sans=None)

    sans = tls.leaf_sans(der)

    assert sans == []


# ---------------------------------------------------------------------------
# Test 4: check_hostname_match
# ---------------------------------------------------------------------------


def test_check_hostname_match_true_case_insensitive():
    assert tls.check_hostname_match("VCenter.Example.com", ["vcenter.example.com"]) is True


def test_check_hostname_match_false_when_absent():
    assert tls.check_hostname_match("other.example.com", ["vcenter.example.com"]) is False


# ---------------------------------------------------------------------------
# Test 5: write_chain_pem
# ---------------------------------------------------------------------------


def test_write_chain_pem_writes_pem_and_creates_parent_dirs(tmp_path):
    der1 = _make_self_signed_der(sans=["leaf.example.com"])
    der2 = _make_self_signed_der(sans=["intermediate.example.com"])
    out_path = tmp_path / "nested" / "dir" / "chain.pem"

    tls.write_chain_pem([der1, der2], out_path)

    assert out_path.exists()
    content = out_path.read_text()
    assert content.count("-----BEGIN CERTIFICATE-----") == 2
    assert ssl.DER_cert_to_PEM_cert(der1) in content
    assert ssl.DER_cert_to_PEM_cert(der2) in content


def test_write_chain_pem_is_idempotent(tmp_path):
    der = _make_self_signed_der()
    out_path = tmp_path / "chain.pem"

    tls.write_chain_pem([der], out_path)
    first = out_path.read_bytes()
    tls.write_chain_pem([der], out_path)
    second = out_path.read_bytes()

    assert first == second


def test_write_chain_pem_refuses_to_replace_a_different_file(tmp_path):
    out_path = tmp_path / "chain.pem"
    out_path.write_text("the pin already in use\n")

    with pytest.raises(FileExistsError):
        tls.write_chain_pem([_make_self_signed_der()], out_path)

    assert out_path.read_text() == "the pin already in use\n"


# ---------------------------------------------------------------------------
# Test 6: CLI dry-run vs submit
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_fetch(monkeypatch):
    der = _make_self_signed_der(sans=["vcenter.example.com"])

    def _fake_fetch(host, port=443, timeout=10.0):
        return [der]

    monkeypatch.setattr(tls, "fetch_server_chain", _fake_fetch)
    return der


def test_cli_dry_run_prints_marker_and_does_not_write(mock_fetch, tmp_path, capsys):
    out_path = tmp_path / "chain.pem"

    rc = tls._main(["--host", "vcenter.example.com", "--out", str(out_path)])

    captured = capsys.readouterr()
    assert rc == 0
    assert "[DRY-RUN]" in captured.out
    assert "vcenter.example.com" in captured.out
    assert not out_path.exists()


def test_cli_submit_writes_file_and_prints_confirmation(mock_fetch, tmp_path, capsys):
    out_path = tmp_path / "chain.pem"

    rc = tls._main(["--host", "vcenter.example.com", "--out", str(out_path), "--submit"])

    captured = capsys.readouterr()
    assert rc == 0
    assert "[WRITTEN]" in captured.out
    assert out_path.exists()


def test_cli_submit_over_a_different_file_exits_1(mock_fetch, tmp_path, capsys):
    out_path = tmp_path / "chain.pem"
    out_path.write_text("the pin already in use\n")

    rc = tls._main(["--host", "vcenter.example.com", "--out", str(out_path), "--submit"])

    captured = capsys.readouterr()
    assert rc == 1
    assert "[WRITTEN]" not in captured.out
    assert "already exists" in captured.err
    assert out_path.read_text() == "the pin already in use\n"


def test_cli_never_touches_tls_insecure_or_creds(mock_fetch, tmp_path, monkeypatch):
    """CLI must never reference VCENTER_TLS_INSECURE or call vcenter.creds/vcenter_session."""
    monkeypatch.delenv("VCENTER_TLS_INSECURE", raising=False)
    out_path = tmp_path / "chain.pem"

    tls._main(["--host", "vcenter.example.com", "--out", str(out_path), "--submit"])

    # If tls.py imported require_password/vcenter_session, this attribute would
    # exist on the module; assert it does not.
    assert not hasattr(tls, "require_password")
    assert not hasattr(tls, "vcenter_session")
    assert "VCENTER_TLS_INSECURE" not in list(vars(tls).keys())


def test_cli_warns_on_hostname_san_mismatch(tmp_path, monkeypatch, capsys):
    der = _make_self_signed_der(sans=["someother.example.com"])
    monkeypatch.setattr(tls, "fetch_server_chain", lambda host, port=443, timeout=10.0: [der])
    out_path = tmp_path / "chain.pem"

    tls._main(["--host", "vcenter.example.com", "--out", str(out_path)])

    captured = capsys.readouterr()
    # Warning is loud but goes to stderr (this repo's convention for warnings,
    # e.g. backup.py); stdout carries the normal thumbprint/SAN report.
    assert "[WARNING]" in captured.err
    assert "SAN" in captured.err


# ---------------------------------------------------------------------------
# --ro preflight
# ---------------------------------------------------------------------------


def test_help_lists_ro_preflight(capsys):
    with pytest.raises(SystemExit):
        tls._main(["--help"])
    assert "--ro " in capsys.readouterr().out


def test_ro_preflight_writes_nothing(mock_fetch, tmp_path, capsys):
    out_path = tmp_path / "chain.pem"

    rc = tls._main(["--host", "vcenter.example.com", "--out", str(out_path), "--submit", "--ro"])

    assert rc == 0
    assert "[PREFLIGHT]" in capsys.readouterr().out
    assert not out_path.exists()


def test_ro_preflight_fails_on_a_name_the_certificate_does_not_cover(mock_fetch, capsys):
    assert tls._main(["--host", "192.0.2.12", "--ro"]) == 1
