"""vcenter.netbox: the NetBox static-IP reservation. The HTTP layer is faked; no network."""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from vcenter import netbox

IP = "192.0.2.150"
MAC = "00:50:56:00:ab:cd"


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NETBOX_API_URL", "https://netbox.example/api/")
    monkeypatch.setenv("NETBOX_API_KEY", "k")
    monkeypatch.setenv("NETBOX_API_TOKEN", "t")
    monkeypatch.delenv("NETBOX_HOST_HEADER", raising=False)


def _fake_api(monkeypatch: pytest.MonkeyPatch, existing: list[dict[str, Any]]) -> list[Any]:
    """Replace the opener; returns the list the sent requests are appended to."""
    sent: list[Any] = []

    def urlopen(req: Any, timeout: float) -> MagicMock:
        sent.append(req)
        body = {"results": existing} if req.get_method() == "GET" else {"id": 7}
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(body).encode()
        return response

    monkeypatch.setattr(netbox._OPENER, "open", urlopen)
    return sent


def test_new_address_is_posted_with_the_lowercased_mac(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _fake_api(monkeypatch, [])
    netbox.reserve(IP, MAC.upper(), description="d")
    get, post = sent
    assert get.full_url == f"https://netbox.example/api/ipam/ip-addresses/?address={IP}"
    assert post.get_method() == "POST"
    assert post.full_url == "https://netbox.example/api/ipam/ip-addresses/"
    assert post.get_header("Authorization") == "Bearer nbt_k.t"
    assert json.loads(post.data) == {
        "status": "reserved",
        "custom_fields": {"discovered_mac": MAC},
        "address": f"{IP}/32",
        "description": "d",
    }


def test_existing_address_is_patched_by_id(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _fake_api(monkeypatch, [{"id": 42}])
    netbox.reserve(IP, MAC, description="d")
    patch = sent[1]
    assert patch.get_method() == "PATCH"
    assert patch.full_url == "https://netbox.example/api/ipam/ip-addresses/42/"
    assert json.loads(patch.data) == {
        "status": "reserved",
        "custom_fields": {"discovered_mac": MAC},
    }


@pytest.mark.parametrize(
    "url", ["", "http://netbox:8080/api", "http://192.0.2.20/api", "netbox.example/api"]
)
def test_missing_or_plain_http_url_is_refused_before_any_request(
    monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    sent = _fake_api(monkeypatch, [])
    monkeypatch.setenv("NETBOX_API_URL", url)
    with pytest.raises(netbox.NetboxError, match="NETBOX_API_URL"):
        netbox.reserve(IP, MAC, description="d")
    assert sent == []


def test_plain_http_to_loopback_is_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _fake_api(monkeypatch, [])
    monkeypatch.setenv("NETBOX_API_URL", "http://127.0.0.1:18080/api")
    netbox.reserve(IP, MAC, description="d")
    assert len(sent) == 2


def test_unset_url_is_refused_like_a_blank_one(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _fake_api(monkeypatch, [])
    monkeypatch.delenv("NETBOX_API_URL")
    with pytest.raises(netbox.NetboxError, match="NETBOX_API_URL"):
        netbox.reserve(IP, MAC, description="d")
    assert sent == []


@pytest.mark.parametrize(
    ("url", "configured", "expected"),
    [
        # A tunnel to NetBox itself: the default name, which its ALLOWED_HOSTS accepts.
        ("http://127.0.0.1:18080/api", None, "localhost"),
        ("http://[::1]:18080/api", None, "localhost"),
        # A published https name routes on its own Host.
        ("https://netbox.example/api", None, None),
        ("https://netbox.example/api", "netbox.internal", "netbox.internal"),
        ("http://127.0.0.1:18080/api", "netbox.internal", "netbox.internal"),
        ("http://127.0.0.1:18080/api", "", None),  # set but blank: urllib's own Host
    ],
)
def test_host_header(
    monkeypatch: pytest.MonkeyPatch, url: str, configured: str | None, expected: str | None
) -> None:
    sent = _fake_api(monkeypatch, [])
    monkeypatch.setenv("NETBOX_API_URL", url)
    if configured is not None:
        monkeypatch.setenv("NETBOX_HOST_HEADER", configured)
    netbox.reserve(IP, MAC, description="d")
    assert [req.get_header("Host") for req in sent] == [expected, expected]


@pytest.mark.parametrize("name", ["NETBOX_API_KEY", "NETBOX_API_TOKEN"])
def test_missing_credential_is_refused_before_any_request(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    sent = _fake_api(monkeypatch, [])
    monkeypatch.delenv(name)
    with pytest.raises(netbox.NetboxError, match=name):
        netbox.reserve(IP, MAC, description="d")
    assert sent == []


@pytest.mark.parametrize(("ip", "mac"), [("192.0.2.999", MAC), (IP, "00-50-56-00-ab-cd")])
def test_malformed_input_is_refused_before_any_request(
    monkeypatch: pytest.MonkeyPatch, ip: str, mac: str
) -> None:
    sent = _fake_api(monkeypatch, [])
    with pytest.raises(netbox.NetboxError, match="malformed"):
        netbox.reserve(ip, mac, description="d")
    assert sent == []


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_a_redirect_is_refused_and_the_token_goes_nowhere_else(
    monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    seen: list[str] = []

    class Redirecting(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - the http.server hook name
            seen.append(self.path)
            self.send_response(status)
            self.send_header("Location", "/elsewhere")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Redirecting)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("NETBOX_API_URL", f"http://127.0.0.1:{server.server_port}/api")
    try:
        with pytest.raises(netbox.NetboxError, match=str(status)):
            netbox.reserve(IP, MAC, description="d")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert seen == [f"/api/ipam/ip-addresses/?address={IP}"]


def test_http_failure_is_a_netbox_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        netbox._OPENER, "open", MagicMock(side_effect=urllib.error.URLError("refused"))
    )
    with pytest.raises(netbox.NetboxError, match="refused"):
        netbox.reserve(IP, MAC, description="d")


# ---------------------------------------------------------------------------
# addresses_in: the read-only list netscan checks candidates against.
# Record shape: the NetBox 4 OpenAPI schema.
# ---------------------------------------------------------------------------

CIDR = "192.0.2.0/24"
BASE = "https://netbox.example/api/ipam/ip-addresses/"


def _record(
    record_id: int, address: str, *, dns_name: str = "", description: str = ""
) -> dict[str, Any]:
    return {
        "id": record_id,
        "address": address,
        "family": {"value": 4, "label": "IPv4"},
        "status": {"value": "reserved", "label": "Reserved"},
        "assigned_object": None,
        "dns_name": dns_name,
        "description": description,
    }


def _page(results: list[Any], count: int, following: Any = None) -> dict[str, Any]:
    return {"count": count, "next": following, "previous": None, "results": results}


def _fake_pages(monkeypatch: pytest.MonkeyPatch, *replies: Any) -> list[Any]:
    """Answer successive requests with *replies*: bytes are sent raw, exceptions raised."""
    sent: list[Any] = []

    def urlopen(req: Any, timeout: float) -> MagicMock:
        sent.append(req)
        reply = replies[len(sent) - 1]
        if isinstance(reply, Exception):
            raise reply
        response = MagicMock()
        raw = reply if isinstance(reply, bytes) else json.dumps(reply).encode()
        response.__enter__.return_value.read.return_value = raw
        return response

    monkeypatch.setattr(netbox._OPENER, "open", urlopen)
    return sent


def test_addresses_in_reads_every_page_with_gets_to_the_configured_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # NetBox builds `next` from the Host header it was sent, so only its query is usable.
    following = "http://localhost/api/ipam/ip-addresses/?limit=1&offset=1&parent=192.0.2.0%2F24"
    sent = _fake_pages(
        monkeypatch,
        _page([_record(1, "192.0.2.5/24", dns_name="nas.lan")], 2, following),
        _page([_record(2, "192.0.2.6/32", description="printer")], 2),
    )
    assert netbox.addresses_in(CIDR) == [
        ("192.0.2.5", "nas.lan (reserved)"),
        ("192.0.2.6", "printer (reserved)"),
    ]
    assert [req.get_method() for req in sent] == ["GET", "GET"]
    assert [req.data for req in sent] == [None, None]
    assert sent[0].full_url == f"{BASE}?parent=192.0.2.0%2F24&limit=1000"
    assert sent[1].full_url == f"{BASE}?limit=1&offset=1&parent=192.0.2.0%2F24"


def test_addresses_in_names_an_unlabelled_record_and_drops_other_networks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [_record(9, "192.0.2.7/24"), _record(10, "198.51.100.7/24"), _record(11, "fe80::1/64")]
    _fake_pages(monkeypatch, _page(rows, 3))
    assert netbox.addresses_in(CIDR) == [("192.0.2.7", "record 9 (reserved)")]


def test_addresses_in_accepts_an_empty_list(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_pages(monkeypatch, _page([], 0))
    assert netbox.addresses_in(CIDR) == []


ONE = _record(1, "192.0.2.5/24")
MORE = f"{BASE}?offset=1"


@pytest.mark.parametrize(
    "replies",
    [
        (b"",),
        (b"<html>login</html>",),
        ([ONE],),
        ({"results": [ONE], "next": None},),  # no count
        ({"count": 1, "results": [ONE]},),  # no next
        ({"count": 1, "next": None},),  # no results
        (_page([ONE], 2),),  # short of the count
        (_page([{"id": 1}], 1),),
        (_page([{"address": "192.0.2.5/24"}], 1),),
        (_page([{"id": 1, "address": 167772165}], 1),),
        (_page([{"id": 1, "address": "192.0.2.999/24"}], 1),),
        (_page(["192.0.2.5/24"], 1),),
        (_page([ONE], 2, 5),),  # next is not a URL
        (_page([ONE], 2, MORE), _page([ONE], 2, MORE)),  # no progress
        (_page([ONE], 2, MORE), _page([ONE], 2)),  # the same record twice
        (_page([ONE], 3, MORE), _page([_record(2, "192.0.2.6/24")], 2)),  # the count moved
        (_page([ONE], 2, MORE), urllib.error.URLError("reset")),
        (http.client.IncompleteRead(b"{"),),
    ],
)
def test_addresses_in_refuses_anything_but_the_whole_well_formed_list(
    monkeypatch: pytest.MonkeyPatch, replies: tuple[Any, ...]
) -> None:
    _fake_pages(monkeypatch, *replies)
    with pytest.raises(netbox.NetboxError):
        netbox.addresses_in(CIDR)


@pytest.mark.parametrize("name", ["NETBOX_API_KEY", "NETBOX_API_TOKEN"])
def test_a_credential_with_a_line_break_is_refused_without_being_quoted(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    sent = _fake_pages(monkeypatch)
    monkeypatch.setenv(name, "hunter2\n")
    with pytest.raises(netbox.NetboxError, match=name) as caught:
        netbox.addresses_in(CIDR)
    assert "hunter2" not in str(caught.value)
    assert sent == []


def test_the_opener_ignores_proxies_from_the_environment() -> None:
    # A fresh interpreter: the opener is built at import time, from the environment then.
    code = (
        "import urllib.request as u; from vcenter import netbox; "
        "print(sum(bool(h.proxies) for h in netbox._OPENER.handlers "
        "if isinstance(h, u.ProxyHandler)))"
    )
    env = {**os.environ, "http_proxy": "http://192.0.2.1:3128", "no_proxy": ""}
    out = subprocess.run(  # noqa: S603 - fixed argv
        [sys.executable, "-c", code],
        env=env,
        cwd=Path(netbox.__file__).parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.stdout.strip() == "0", out.stderr[-800:]
