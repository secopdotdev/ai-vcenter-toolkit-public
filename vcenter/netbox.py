"""Reserve a static IP in NetBox for a vcenter-provisioned VM, or list the ones it holds.

NetBox is the single reservation authority. This module writes only the
``status=reserved`` + ``custom_fields.discovered_mac`` intent; it never touches a DHCP or
DNS server, and nothing shipped here syncs one from NetBox. The caller picks an IP outside
the live DHCP pool.
:func:`addresses_in` is the read-only side (``vcenter.netscan --netbox``): GET only.

Create a text custom field ``discovered_mac`` on IP addresses first: a stock NetBox has no
such field and refuses the write.

Environment (only): ``NETBOX_API_URL`` (https, or http to
loopback such as an SSH tunnel; blank or unset is refused), ``NETBOX_API_KEY``,
``NETBOX_API_TOKEN`` and optionally ``NETBOX_HOST_HEADER`` (unset: ``localhost``
for a loopback URL, else the URL's own host; blank: the URL's own host). Redirects are
refused. The token is a NetBox V2 token sent as ``Bearer nbt_<key>.<secret>``; a bare
``Token`` header parses as v1 and silently returns 403.

Write shape: GET by address, POST if absent else PATCH by id, so re-running with the same
(ip, mac) is safe.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import logging
import os
import re
import urllib.parse
import urllib.request
from typing import Any

logger = logging.getLogger(__name__)

# Lowercase colon-separated hex, checked before any request is built.
_MAC_RE = re.compile(r"([0-9a-f]{2}:){5}[0-9a-f]{2}")
_LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})


class NetboxError(RuntimeError):
    """The reservation was refused or the NetBox request failed."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """urllib re-sends Authorization to wherever a redirect points; refuse them all."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None  # the 3xx then surfaces as an HTTPError


# No proxy, whatever the environment says: a proxy would get the token in clear on a loopback URL.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def _api_url() -> str:
    url = os.environ.get("NETBOX_API_URL", "").rstrip("/")
    parts = urllib.parse.urlsplit(url)
    if parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in _LOOPBACK):
        return url
    raise NetboxError(
        "NETBOX_API_URL must be set to an https URL (or http to loopback): the API "
        "token is never sent in clear text over the network"
    )


def _auth() -> str:
    values = []
    for name in ("NETBOX_API_KEY", "NETBOX_API_TOKEN"):
        value = os.environ.get(name, "")
        if not value:
            raise NetboxError(f"{name} is not set")
        if not value.isprintable():  # http.client would quote the whole header in its error
            raise NetboxError(f"{name} holds a control character")
        values.append(value)
    return f"Bearer nbt_{values[0]}.{values[1]}"


def _http(method: str, url: str, body: dict[str, Any] | None, auth: str) -> dict[str, Any]:
    """Issue one JSON request against the NetBox API and return the body."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)  # noqa: S310 - checked scheme
    req.add_header("Accept", "application/json")
    req.add_header("Authorization", auth)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    # For deployments whose ALLOWED_HOSTS lacks the name in the URL. A loopback URL is a
    # tunnel straight to NetBox, so it defaults to ``localhost``; a published
    # name keeps its own Host, which is what routes it.
    host_header = os.environ.get("NETBOX_HOST_HEADER")
    if host_header is None and urllib.parse.urlsplit(url).hostname in _LOOPBACK:
        host_header = "localhost"
    if host_header:
        req.add_header("Host", host_header)
    try:
        with _OPENER.open(req, timeout=15) as resp:
            raw = resp.read()
        return json.loads(raw) if raw else {}
    # URLError and HTTPError are OSError; a cut-off reply is an HTTPException.
    except (OSError, ValueError, http.client.HTTPException) as exc:
        raise NetboxError(f"NetBox {method} {url} failed: {exc}") from exc


def addresses_in(cidr: str) -> list[tuple[str, str]]:
    """Return ``(ip, holder)`` for every address NetBox holds inside *cidr*. GET only.

    Raises:
        NetboxError: missing or unsafe configuration, a failed request, or a reply that is
            not the whole, well-formed list (so a partial list is never taken as complete).
    """
    network = ipaddress.ip_network(cidr, strict=False)
    api, auth = _api_url(), _auth()
    query = urllib.parse.urlencode({"parent": str(network), "limit": 1000})
    records: dict[int, tuple[ipaddress.IPv4Address | ipaddress.IPv6Address, str]] = {}
    counts: set[int] = set()
    while True:
        url = f"{api}/ipam/ip-addresses/?{query}"
        page: Any = _http("GET", url, None, auth)
        before = len(records)
        try:
            count, following = page["count"], page["next"]
            counts.add(count)
            for record in page["results"]:
                record_id, address = record["id"], record["address"]
                if not isinstance(record_id, int) or not isinstance(address, str):
                    raise TypeError("id must be a number and address a string")
                name = record.get("dns_name") or record.get("description") or f"record {record_id}"
                status = (record.get("status") or {}).get("value")
                holder = f"{name} ({status})" if status else str(name)
                records[record_id] = (ipaddress.ip_interface(address).ip, holder)
            if following is None:
                break
            # NetBox builds `next` from the Host header it was sent, so take only its query:
            # the token goes to the configured URL and nowhere else.
            query = urllib.parse.urlsplit(following).query
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise NetboxError(f"NetBox GET {url} gave an unexpected reply: {exc!r}") from exc
        if len(records) == before:
            raise NetboxError(f"NetBox GET {url}: the next page adds no address")
    # A count that moved between pages means the list shifted under the offset paging.
    if len(counts) != 1 or len(records) != count:
        raise NetboxError(f"NetBox listed {len(records)} of {count!r} addresses in {network}")
    return [(str(ip), holder) for ip, holder in records.values() if ip in network]


def build_request(
    existing: dict[str, Any] | None, ip: str, mac: str, description: str
) -> tuple[str, str, dict[str, Any]]:
    """Return ``(method, path, body)`` for the create-or-update write (PURE)."""
    body: dict[str, Any] = {"status": "reserved", "custom_fields": {"discovered_mac": mac}}
    if existing is None:
        body["address"] = f"{ip}/32"
        body["description"] = description
        return "POST", "/ipam/ip-addresses/", body
    return "PATCH", f"/ipam/ip-addresses/{existing['id']}/", body


def reserve(ip: str, mac: str, *, description: str) -> None:
    """Create or update the reservation of *ip* for *mac*.

    Raises:
        NetboxError: bad input, missing or unsafe configuration (nothing was sent), or a
            failed request.
    """
    mac = mac.strip().lower()
    try:
        ipaddress.ip_address(ip)
    except ValueError as exc:
        raise NetboxError(f"malformed IP {ip!r}") from exc
    if not _MAC_RE.fullmatch(mac):
        raise NetboxError(f"malformed MAC {mac!r} (expected aa:bb:cc:dd:ee:ff)")
    api, auth = _api_url(), _auth()
    found = _http("GET", f"{api}/ipam/ip-addresses/?address={ip}", None, auth)
    results = found.get("results") or []
    method, path, body = build_request(results[0] if results else None, ip, mac, description)
    result = _http(method, f"{api}{path}", body, auth)
    logger.info("NetBox %s reserved %s for %s (record id=%s)", method, ip, mac, result.get("id"))
