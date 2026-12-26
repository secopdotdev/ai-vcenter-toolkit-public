"""Every esxi_host subcommand honours ESXI_TLS_CA_FILE, and a bad pin fails closed (exit 2).

Guards against only ``shutdown`` using the pin while other subcommands connect with an
unverified context. The tests record the settings the session is opened with, and never open
a connection.
"""

from __future__ import annotations

import datetime
import json
import ssl
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from vcenter.esxi_host import (
    EsxiSettings,
    LoginRejected,
    PinFileInvalid,
    TlsRejected,
    _main,
    pinned_settings,
    screenshot,
)

_ARGVS: dict[str, list[str]] = {
    "list-vms": ["list-vms"],
    "power": ["power", "--vm", "x", "--action", "on"],
    "screenshot": ["screenshot", "--vm", "x", "--out", "shot.png"],
    "facts": ["facts"],
    "devices": ["devices"],
}


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("ESXI_TLS_CA_FILE", "ESXI_TLS_INSECURE", "ESXI_USERNAME", "ESXI_PASSWORD"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ESXI_HOST", "esxi.example.com")


def _pin(tmp_path: Path, name: str = "pin") -> Path:
    key = rsa.generate_private_key(65537, 2048)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=30))
        .sign(key, hashes.SHA256())
    )
    path = tmp_path / f"{name}.pem"
    path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return path


def _record_sessions(
    monkeypatch: pytest.MonkeyPatch, raises: Exception | None = None
) -> list[EsxiSettings | None]:
    """Replace esxi_session with a recorder that stops the command right after it is opened."""
    seen: list[EsxiSettings | None] = []

    @contextmanager
    def fake(settings: EsxiSettings | None = None) -> Iterator[Any]:
        seen.append(settings)
        raise raises if raises is not None else LoginRejected("stop")
        yield  # pragma: no cover

    monkeypatch.setattr("vcenter.esxi_host.esxi_session", fake)
    return seen


# --- the shared helper -------------------------------------------------------------------------


def test_pinned_settings_leaves_unset_and_empty_unchanged() -> None:
    base = EsxiSettings()
    assert pinned_settings(base, {}) is base
    assert pinned_settings(base, {"ESXI_TLS_CA_FILE": ""}) is base


def test_pinned_settings_sets_the_pin(tmp_path: Path) -> None:
    pin = _pin(tmp_path)
    got = pinned_settings(EsxiSettings(), {"ESXI_TLS_CA_FILE": str(pin)})
    assert got.tls_ca_file == str(pin)


@pytest.mark.parametrize("which", ["missing", "bundle", "not-pem"])
def test_pinned_settings_unusable_pin_raises_without_naming_the_path(
    tmp_path: Path, which: str
) -> None:
    if which == "missing":
        bad = tmp_path / "nope.pem"
    elif which == "bundle":
        bad = tmp_path / "bundle.pem"
        bad.write_bytes(_pin(tmp_path, "a").read_bytes() + _pin(tmp_path, "b").read_bytes())
    else:
        bad = tmp_path / "junk.pem"
        bad.write_text("not a certificate")
    with pytest.raises(PinFileInvalid) as info:
        pinned_settings(EsxiSettings(), {"ESXI_TLS_CA_FILE": str(bad)})
    assert str(bad) not in str(info.value)


def test_pinned_settings_required_without_a_pin_raises() -> None:
    with pytest.raises(PinFileInvalid, match="ESXI_TLS_CA_FILE"):
        pinned_settings(EsxiSettings(), {}, required=True)


# --- every subcommand ---------------------------------------------------------------------------


@pytest.mark.parametrize("sub", list(_ARGVS))
def test_every_subcommand_opens_its_session_with_the_pin(
    sub: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pin = _pin(tmp_path)
    monkeypatch.setenv("ESXI_TLS_CA_FILE", str(pin))
    seen = _record_sessions(monkeypatch)
    _main(_ARGVS[sub])
    assert [s.tls_ca_file if s else "no settings" for s in seen] == [str(pin)]


@pytest.mark.parametrize("sub", list(_ARGVS))
def test_without_a_pin_the_default_is_unchanged(sub: str, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _record_sessions(monkeypatch)
    _main(_ARGVS[sub])
    assert [s.tls_ca_file if s else "no settings" for s in seen] == [None]


@pytest.mark.parametrize("sub", list(_ARGVS))
def test_an_unusable_pin_exits_2_before_any_connection(
    sub: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad = tmp_path / "nope.pem"
    monkeypatch.setenv("ESXI_TLS_CA_FILE", str(bad))
    seen = _record_sessions(monkeypatch)
    assert _main(_ARGVS[sub]) == 2
    assert seen == []
    out = capsys.readouterr()
    assert str(bad) not in out.out + out.err


@pytest.mark.parametrize("sub", list(_ARGVS))
def test_a_certificate_mismatch_exits_2_on_every_subcommand(
    sub: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _record_sessions(monkeypatch, raises=TlsRejected("host certificate does not match"))
    assert _main(_ARGVS[sub]) == 2


def test_a_certificate_mismatch_prints_json_with_json_flag(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _record_sessions(monkeypatch, raises=TlsRejected("host certificate does not match"))
    assert _main(["list-vms", "--json"]) == 2
    assert "does not match" in json.loads(capsys.readouterr().out)["error"]


# --- the screenshot download (its own HTTPS client) -----------------------------------------------


def _screenshot_world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> MagicMock:
    monkeypatch.setattr("vcenter.esxi_host._find_vm", MagicMock())
    monkeypatch.setattr("vcenter.esxi_host.run_task", MagicMock(return_value="[ds1] vm/shot.png"))
    monkeypatch.setattr("vcenter.esxi_host._load_esxi_creds", MagicMock(return_value=("u", "p")))
    client = MagicMock()
    client.__enter__.return_value = client
    client.get.return_value.content = b"PNG"
    factory = MagicMock(return_value=client)
    monkeypatch.setattr("vcenter.esxi_host.httpx.Client", factory)
    return factory


def test_screenshot_download_verifies_against_the_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = _screenshot_world(monkeypatch, tmp_path)
    pin = _pin(tmp_path)
    settings = EsxiSettings(tls_ca_file=str(pin))
    screenshot(MagicMock(), settings, "x", str(tmp_path / "o.png"), submit=True)
    verify = factory.call_args.kwargs["verify"]
    assert isinstance(verify, ssl.SSLContext)
    assert verify.verify_mode == ssl.CERT_REQUIRED


def test_screenshot_download_with_the_tls_opt_out_is_unverified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = _screenshot_world(monkeypatch, tmp_path)
    settings = EsxiSettings(tls_insecure=True)
    screenshot(MagicMock(), settings, "x", str(tmp_path / "o.png"), submit=True)
    assert factory.call_args.kwargs["verify"] is False


# --- esxi_session() with no settings ------------------------------------------------------------


def _record_connect(monkeypatch: pytest.MonkeyPatch) -> list[ssl.SSLContext]:
    from vcenter import esxi_host

    seen: list[ssl.SSLContext] = []

    def fake(**kwargs: Any) -> object:
        seen.append(kwargs["sslContext"])
        return object()

    monkeypatch.setattr(esxi_host, "SmartConnect", fake)
    monkeypatch.setattr(esxi_host, "Disconnect", lambda si: None)
    monkeypatch.setenv("ESXI_PASSWORD", "x")
    return seen


def test_default_session_uses_the_host_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vcenter.esxi_host import esxi_session

    _record_connect(monkeypatch)
    connect = MagicMock()
    monkeypatch.setattr("vcenter.esxi_host.SmartConnect", connect)
    monkeypatch.setenv("ESXI_TLS_CA_FILE", str(_pin(tmp_path)))
    with esxi_session():
        pass
    assert connect.call_args.kwargs["host"] == "esxi.example.com"


def test_default_session_honours_the_pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vcenter.esxi_host import esxi_session

    seen = _record_connect(monkeypatch)
    monkeypatch.setenv("ESXI_TLS_CA_FILE", str(_pin(tmp_path)))
    with esxi_session():
        pass
    assert [c.verify_mode for c in seen] == [ssl.CERT_REQUIRED]


def test_default_session_bad_pin_fails_before_login(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vcenter.esxi_host import esxi_session

    seen = _record_connect(monkeypatch)
    monkeypatch.setenv("ESXI_TLS_CA_FILE", str(tmp_path / "missing.pem"))
    with pytest.raises(PinFileInvalid), esxi_session():
        pass
    assert seen == []


# --- an unpinned session needs the explicit opt-out ---------------------------------------


def test_esxi_tls_insecure_false_refuses_an_unpinned_session_before_any_login(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vcenter.esxi_host import esxi_session

    seen = _record_connect(monkeypatch)
    assert EsxiSettings().tls_insecure is False
    with pytest.raises(PinFileInvalid) as err, esxi_session():
        pass
    assert "ESXI_TLS_CA_FILE" in str(err.value)
    assert "ESXI_TLS_INSECURE=true" in str(err.value)
    assert seen == []


def test_esxi_tls_insecure_false_cli_exits_2_naming_the_opt_out(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = _record_connect(monkeypatch)
    assert _main(["list-vms", "--json"]) == 2
    assert "ESXI_TLS_INSECURE=true" in json.loads(capsys.readouterr().out)["error"]
    assert seen == []


@pytest.mark.parametrize("value", ["false", "", "0", "tru"])
def test_esxi_tls_insecure_false_values_do_not_opt_out(
    value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vcenter.esxi_host import esxi_session

    seen = _record_connect(monkeypatch)
    monkeypatch.setenv("ESXI_TLS_INSECURE", value)
    with pytest.raises(PinFileInvalid), esxi_session():
        pass
    assert seen == []


@pytest.mark.parametrize("value", ["true", "TRUE", "1"])
def test_tls_opt_out_connects_unverified(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from vcenter.esxi_host import esxi_session

    seen = _record_connect(monkeypatch)
    monkeypatch.setenv("ESXI_TLS_INSECURE", value)
    with esxi_session():
        pass
    assert [c.verify_mode for c in seen] == [ssl.CERT_NONE]


def test_a_pin_wins_over_the_tls_opt_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vcenter.esxi_host import esxi_session

    seen = _record_connect(monkeypatch)
    monkeypatch.setenv("ESXI_TLS_INSECURE", "true")
    monkeypatch.setenv("ESXI_TLS_CA_FILE", str(_pin(tmp_path)))
    with esxi_session():
        pass
    assert [c.verify_mode for c in seen] == [ssl.CERT_REQUIRED]


def test_esxi_tls_insecure_false_screenshot_download_still_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    factory = _screenshot_world(monkeypatch, tmp_path)
    screenshot(MagicMock(), EsxiSettings(), "x", str(tmp_path / "o.png"), submit=True)
    assert factory.call_args.kwargs["verify"] is True


def test_the_tls_opt_out_does_not_satisfy_the_shutdown_pin(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(PinFileInvalid):
        pinned_settings(EsxiSettings(), {"ESXI_TLS_INSECURE": "true"}, required=True)
