"""TestClient route tests for explore routes — no live vCenter dependency.

All routes call get_content() inside asyncio.to_thread() closures.  We patch
that symbol in the route module namespace so the live connection is never
attempted.  Inventory functions (all_of, host_summary, etc.) are patched to
return controlled data; template rendering exercises the full Jinja2 stack.
"""

from __future__ import annotations

import re
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from tests.web.builders import (
    CLUSTER_NAME,
    DEGRADED_DS_NAME,
    DS_NAME,
    HOST_NAME,
    MOUNTS,
    UnreadableDatastore,
    build_cluster,
    build_datastore,
    build_host,
    build_vm,
)
from vcenter.web.app import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1")


# ── Dashboard ────────────────────────────────────────────────────────────────


def test_dashboard_ok(client: TestClient) -> None:
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", return_value=[]),
    ):
        r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


# ── API summary ──────────────────────────────────────────────────────────────


def test_api_summary_ok(client: TestClient) -> None:
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", return_value=[]),
    ):
        r = client.get("/api/summary")
    assert r.status_code == 200
    assert "application/json" in r.headers["content-type"]


def test_api_summary_counts_zero_with_empty_inventory(client: TestClient) -> None:
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", return_value=[]),
    ):
        data = client.get("/api/summary").json()
    assert data["hosts"] == 0
    assert data["vms_total"] == 0
    assert data["vms_on"] == 0
    assert data["datastores"] == 0
    assert data["clusters"] == 0


# ── Hosts ────────────────────────────────────────────────────────────────────

_HOST_NAME = "esxi01.example.com"


def test_hosts_list_ok(client: TestClient) -> None:
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", return_value=[]),
    ):
        r = client.get("/hosts")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_host_detail_ok(client: TestClient) -> None:
    mock_h = MagicMock()
    mock_h.name = _HOST_NAME
    mock_h.vm = []
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", return_value=[mock_h]),
        patch("vcenter.web.routes.explore.host_summary", return_value={"name": _HOST_NAME}),
        patch("vcenter.web.routes.explore.host_network_detail", return_value=[]),
        patch("vcenter.web.routes.explore.host_hba_detail", return_value=[]),
        patch("vcenter.web.routes.explore.host_scsi_lun_detail", return_value=[]),
        patch("vcenter.web.routes.explore.host_filesystem_detail", return_value=[]),
    ):
        r = client.get(f"/hosts/{_HOST_NAME}")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_host_detail_not_found(client: TestClient) -> None:
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", return_value=[]),
    ):
        r = client.get("/hosts/no-such-host")
    assert r.status_code == 404


# ── Virtual Machines ─────────────────────────────────────────────────────────

_VM_NAME = "web-01"


def test_vms_list_ok(client: TestClient) -> None:
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", return_value=[]),
    ):
        r = client.get("/vms")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_vms_list_host_filter_applied(client: TestClient) -> None:
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", return_value=[]),
    ):
        r = client.get("/vms?host_filter=esxi01.example.com")
    assert r.status_code == 200


def test_vm_detail_ok(client: TestClient) -> None:
    mock_vm = MagicMock()
    mock_vm.name = _VM_NAME
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", return_value=[mock_vm]),
        patch(
            "vcenter.web.routes.explore.vm_summary",
            return_value={"name": _VM_NAME, "power_state": "poweredOn"},
        ),
    ):
        r = client.get(f"/vms/{_VM_NAME}")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_vm_detail_not_found(client: TestClient) -> None:
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", return_value=[]),
    ):
        r = client.get("/vms/no-such-vm")
    assert r.status_code == 404


# ── Datastores ───────────────────────────────────────────────────────────────

_DS_NAME = "datastore1"


def test_datastores_list_ok(client: TestClient) -> None:
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", return_value=[]),
    ):
        r = client.get("/datastores")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


_DS_SUMMARY = {
    "name": _DS_NAME,
    "ds_type": "VMFS",
    "url": "/vmfs/volumes/abc",
    "accessible": True,
    "maintenance_mode": "normal",
    "capacity_gb": 0,
    "used_gb": 0,
    "free_gb": 0,
    "used_pct": 0,
}


def test_datastore_detail_ok(client: TestClient) -> None:
    mock_ds = MagicMock()
    mock_ds.summary.name = _DS_NAME
    mock_ds.vm = []
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", return_value=[mock_ds]),
        patch("vcenter.web.routes.explore.datastore_summary", return_value=_DS_SUMMARY),
        patch("vcenter.web.routes.explore.datastore_host_mounts", return_value=[]),
    ):
        r = client.get(f"/datastores/{_DS_NAME}")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_datastore_detail_vm_ref_failure_is_swallowed(client: TestClient) -> None:
    """Broken VM refs in a datastore are silently dropped — page still renders."""
    mock_ds = MagicMock()
    mock_ds.summary.name = _DS_NAME
    mock_ds.vm = [MagicMock()]  # one stale ref
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", return_value=[mock_ds]),
        patch("vcenter.web.routes.explore.datastore_summary", return_value=_DS_SUMMARY),
        patch("vcenter.web.routes.explore.datastore_host_mounts", return_value=[]),
        patch(
            "vcenter.web.routes.explore.vm_summary",
            side_effect=AttributeError("stale ref"),
        ),
    ):
        r = client.get(f"/datastores/{_DS_NAME}")
    assert r.status_code == 200


def test_datastore_detail_not_found(client: TestClient) -> None:
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", return_value=[]),
    ):
        r = client.get("/datastores/no-such-ds")
    assert r.status_code == 404


# ── Clusters ─────────────────────────────────────────────────────────────────


def test_clusters_list_ok(client: TestClient) -> None:
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", return_value=[]),
    ):
        r = client.get("/clusters")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


# ── Error handler ─────────────────────────────────────────────────────────────


def test_error_handler_returns_503_on_connection_failure() -> None:
    """A ConnectionError from get_content triggers the global handler → 503 error page."""
    # raise_server_exceptions=False lets the app's exception_handler return the 503
    # response rather than TestClient re-raising the ConnectionError to the test.
    client_no_raise = TestClient(app, base_url="http://127.0.0.1", raise_server_exceptions=False)
    with patch(
        "vcenter.web.routes.explore.get_content",
        side_effect=ConnectionError("vCenter refused"),
    ):
        r = client_no_raise.get("/")
    assert r.status_code == 503


# ── Rendered bodies: populated inventory ─────────────────────────────────────
#
# Everything above patches every inventory helper and asserts a status code, so
# a serialiser or template that mangles real data still passes.  The tests below
# patch only get_content/all_of, let the real vcenter.inventory serialisers run
# against populated MoRefs, and assert on r.text.


def test_dashboard_renders_populated_inventory(client: TestClient, all_of_stub) -> None:
    vms = [
        build_vm("web-01"),
        build_vm("web-02"),
        build_vm("db-01", power_state="poweredOff"),
    ]
    stub = all_of_stub(
        hosts=[build_host(vms=vms)],
        vms=vms,
        datastores=[build_datastore()],
        clusters=[build_cluster()],
    )
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", side_effect=stub),
    ):
        r = client.get("/")
    assert r.status_code == 200
    assert HOST_NAME in r.text
    assert "Intel(R) Xeon(R) Gold 6226R" in r.text
    assert "2 powered on" in r.text  # vm_on, not vm_total
    assert DS_NAME in r.text
    assert "500.0 GB free / 2000.0 GB" in r.text


def test_dashboard_survives_unreadable_datastore(client: TestClient, all_of_stub) -> None:
    """One datastore whose summary read faults must not 503 the whole dashboard."""
    stub = all_of_stub(
        hosts=[build_host()],
        datastores=[build_datastore(), UnreadableDatastore()],
    )
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", side_effect=stub),
    ):
        r = client.get("/")
    assert r.status_code == 200
    assert DEGRADED_DS_NAME in r.text
    assert "Unreadable" in r.text
    assert DS_NAME in r.text  # the healthy datastore still renders alongside it


def test_datastores_list_renders_usage(client: TestClient, all_of_stub) -> None:
    stub = all_of_stub(datastores=[build_datastore()])
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", side_effect=stub),
    ):
        r = client.get("/datastores")
    assert r.status_code == 200
    assert "2000.0 GB" in r.text
    assert "75%" in r.text


def test_datastores_list_survives_unreadable_datastore(client: TestClient, all_of_stub) -> None:
    stub = all_of_stub(datastores=[build_datastore(), UnreadableDatastore()])
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", side_effect=stub),
    ):
        r = client.get("/datastores")
    assert r.status_code == 200
    assert "Unreadable" in r.text
    assert "75%" in r.text  # the readable datastore still shows its usage bar


def test_datastore_detail_renders_usage(client: TestClient, all_of_stub) -> None:
    stub = all_of_stub(datastores=[build_datastore()])
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", side_effect=stub),
        patch("vcenter.web.routes.explore.datastore_host_mounts", return_value=MOUNTS),
    ):
        r = client.get(f"/datastores/{DS_NAME}")
    assert r.status_code == 200
    assert "1500.0 GB used / 2000.0 GB total (75%)" in r.text


def test_datastore_detail_survives_unreadable_sibling(client: TestClient, all_of_stub) -> None:
    """The name scan must not fault on an unreadable MoRef listed before the target."""
    stub = all_of_stub(datastores=[UnreadableDatastore(), build_datastore()])
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", side_effect=stub),
        patch("vcenter.web.routes.explore.datastore_host_mounts", return_value=MOUNTS),
    ):
        r = client.get(f"/datastores/{DS_NAME}")
    assert r.status_code == 200
    assert "1500.0 GB used / 2000.0 GB total (75%)" in r.text


def test_datastore_detail_of_unreadable_datastore(client: TestClient, all_of_stub) -> None:
    stub = all_of_stub(datastores=[UnreadableDatastore()])
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", side_effect=stub),
        patch("vcenter.web.routes.explore.datastore_host_mounts", return_value=[]),
    ):
        r = client.get(f"/datastores/{DEGRADED_DS_NAME}")
    assert r.status_code == 200
    assert "Unreadable" in r.text


def test_hosts_list_renders_populated(client: TestClient, all_of_stub) -> None:
    stub = all_of_stub(hosts=[build_host(vms=[build_vm("web-01")])])
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", side_effect=stub),
    ):
        r = client.get("/hosts")
    assert r.status_code == 200
    assert HOST_NAME in r.text
    assert "Connected" in r.text
    assert "256" in r.text  # memory_gb, from a real vim.host.Summary.HardwareSummary


def test_vms_list_renders_populated(client: TestClient, all_of_stub) -> None:
    stub = all_of_stub(hosts=[build_host()], vms=[build_vm("web-01")])
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", side_effect=stub),
    ):
        r = client.get("/vms")
    assert r.status_code == 200
    assert "web-01" in r.text
    assert "192.0.2.51" in r.text
    assert "8.0" in r.text  # memory_gb == round(8192 / 1024, 1)


def test_clusters_list_renders_populated(client: TestClient, all_of_stub) -> None:
    stub = all_of_stub(clusters=[build_cluster()])
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", side_effect=stub),
    ):
        r = client.get("/clusters")
    assert r.status_code == 200
    assert CLUSTER_NAME in r.text
    assert "HA Off" in r.text
    assert "DRS On" in r.text


# ── htmx wiring ──────────────────────────────────────────────────────────────


def test_dashboard_htmx_targets_return_html(client: TestClient, all_of_stub) -> None:
    """Every hx-get on the dashboard must answer with HTML.

    The stat cards are swapped with hx-swap="outerHTML"; a JSON route behind
    that attribute replaces the four cards with a raw JSON blob on load and on
    every poll, i.e. the landing page destroys its own content.
    """
    stub = all_of_stub(hosts=[build_host()], datastores=[build_datastore()])
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", side_effect=stub),
    ):
        r = client.get("/")
        targets = set(re.findall(r'hx-get="([^"]+)"', r.text))
        assert targets, "dashboard declares no htmx-driven region"
        for target in sorted(targets):
            swapped = client.get(target)
            assert "text/html" in swapped.headers["content-type"], (
                f"hx-get={target} answers with {swapped.headers['content-type']}, "
                "which cannot be swapped into an HTML element"
            )


def test_dashboard_stat_cards_swap_themselves(client: TestClient, all_of_stub) -> None:
    """The polled fragment must exist in the response it selects from."""
    stub = all_of_stub(hosts=[build_host()])
    with (
        patch("vcenter.web.routes.explore.get_content"),
        patch("vcenter.web.routes.explore.all_of", side_effect=stub),
    ):
        r = client.get("/")
    assert 'id="stat-cards"' in r.text
    assert 'hx-select="#stat-cards"' in r.text
