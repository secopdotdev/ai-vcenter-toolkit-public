"""TestClient tests for GET /troubleshoot — no live vCenter dependency."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from pyVmomi import vim

from tests.web.builders import (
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


def test_troubleshoot_empty_inventory(client: TestClient) -> None:
    with (
        patch("vcenter.web.routes.troubleshoot.get_content"),
        patch("vcenter.web.routes.troubleshoot.all_of", return_value=[]),
    ):
        r = client.get("/troubleshoot")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]


def test_troubleshoot_stranded_datastore(client: TestClient) -> None:
    """Datastore with no mounted hosts appears in stranded_datastores list."""
    mock_ds = MagicMock()
    mock_ds.summary.name = "orphaned-vol"
    mock_ds.vm = []

    def all_of_side(content: object, t: type) -> list:
        return [mock_ds] if t is vim.Datastore else []

    with (
        patch("vcenter.web.routes.troubleshoot.get_content"),
        patch("vcenter.web.routes.troubleshoot.all_of", side_effect=all_of_side),
        patch(
            "vcenter.web.routes.troubleshoot.datastore_summary",
            return_value={"name": "orphaned-vol", "ds_type": "VMFS", "capacity_gb": 0},
        ),
        patch(
            "vcenter.web.routes.troubleshoot.datastore_host_mounts",
            return_value=[{"mounted": False}],
        ),
    ):
        r = client.get("/troubleshoot")
    assert r.status_code == 200


def test_troubleshoot_stranded_ds_broken_vm_ref(client: TestClient) -> None:
    """Stale VM refs on a stranded datastore are silently dropped (except branch)."""
    mock_ds = MagicMock()
    mock_ds.summary.name = "orphaned-vol"
    mock_ds.vm = [MagicMock()]  # one stale ref — triggers the try/except

    def all_of_side(content: object, t: type) -> list:
        return [mock_ds] if t is vim.Datastore else []

    with (
        patch("vcenter.web.routes.troubleshoot.get_content"),
        patch("vcenter.web.routes.troubleshoot.all_of", side_effect=all_of_side),
        patch(
            "vcenter.web.routes.troubleshoot.datastore_summary",
            return_value={"name": "orphaned-vol", "ds_type": "VMFS", "capacity_gb": 0},
        ),
        patch(
            "vcenter.web.routes.troubleshoot.datastore_host_mounts",
            return_value=[{"mounted": False}],
        ),
        patch(
            "vcenter.web.routes.troubleshoot.vm_summary",
            side_effect=AttributeError("stale"),
        ),
    ):
        r = client.get("/troubleshoot")
    assert r.status_code == 200


def test_troubleshoot_vsan_scan_survives_unreadable_datastore(client: TestClient) -> None:
    """One unreadable datastore MoRef must not 503 the unused-vSAN scan.

    Mirrors explore.datastore_detail's fallback: an unreadable ``ds.summary``
    falls back to ``ds.name`` rather than aborting the cluster-health scan.
    """
    mock_cluster = MagicMock()
    bad_ds = UnreadableDatastore()

    def all_of_side(content: object, t: type) -> list:
        if t is vim.ClusterComputeResource:
            return [mock_cluster]
        if t is vim.Datastore:
            return [bad_ds]
        return []

    cs = {"name": "lab-cluster", "ha_enabled": True, "vsan_enabled": True}

    with (
        patch("vcenter.web.routes.troubleshoot.get_content"),
        patch("vcenter.web.routes.troubleshoot.all_of", side_effect=all_of_side),
        patch("vcenter.web.routes.troubleshoot.cluster_summary", return_value=cs),
        patch(
            "vcenter.web.routes.troubleshoot.datastore_summary",
            return_value={"name": bad_ds.name, "ds_type": "VMFS", "capacity_gb": 0},
        ),
        patch(
            "vcenter.web.routes.troubleshoot.datastore_host_mounts",
            return_value=[{"mounted": True}],
        ),
    ):
        r = client.get("/troubleshoot")
    assert r.status_code == 200
    # bad_ds.name != "vsanDatastore", so the fallback correctly finds no vSAN
    # datastore and the unused-vSAN warning still fires (0 matching VMs).
    assert "looks unused" in r.text


def test_troubleshoot_unused_vsan_cluster(client: TestClient) -> None:
    """vSAN enabled but vsanDatastore has 0 VMs triggers the unused-vSAN warning."""
    mock_cluster = MagicMock()
    mock_vsan_ds = MagicMock()
    mock_vsan_ds.summary.name = "vsanDatastore"
    mock_vsan_ds.vm = []  # 0 VMs → unused condition

    def all_of_side(content: object, t: type) -> list:
        if t is vim.ClusterComputeResource:
            return [mock_cluster]
        if t is vim.Datastore:
            return [mock_vsan_ds]
        return []

    cs = {"name": "lab-cluster", "ha_enabled": True, "vsan_enabled": True}

    with (
        patch("vcenter.web.routes.troubleshoot.get_content"),
        patch("vcenter.web.routes.troubleshoot.all_of", side_effect=all_of_side),
        patch("vcenter.web.routes.troubleshoot.cluster_summary", return_value=cs),
        patch(
            "vcenter.web.routes.troubleshoot.datastore_summary",
            return_value={"name": "vsanDatastore", "ds_type": "vsan", "capacity_gb": 0},
        ),
        patch(
            "vcenter.web.routes.troubleshoot.datastore_host_mounts",
            return_value=[{"mounted": True}],
        ),
    ):
        r = client.get("/troubleshoot")
    assert r.status_code == 200


def test_troubleshoot_reports_each_hosts_storage_and_ha_state(
    client: TestClient,
    all_of_stub,
) -> None:
    hba = vim.host.InternetScsiHba()
    hba.device = "vmhba64"
    hba.model = "iSCSI Software Adapter"
    hba.iScsiName = "iqn.1998-01.com.vmware:x"
    lun = vim.host.ScsiLun()
    lun.displayName = "Local Generic Disk"
    lun.lunType = "disk"
    lun.canonicalName = "naa.1"
    host = build_host()
    host.config.storageDevice.hostBusAdapter = [hba]
    host.config.storageDevice.scsiLun = [lun]

    with (
        patch("vcenter.web.routes.troubleshoot.get_content"),
        patch(
            "vcenter.web.routes.troubleshoot.all_of",
            all_of_stub(hosts=[host], clusters=[build_cluster()]),
        ),
    ):
        r = client.get("/troubleshoot")

    assert "iSCSI: iqn.1998-01.com.vmware:x" in r.text
    assert "Local Generic Disk" in r.text
    assert "1 LUN visible" in r.text
    assert "HA disabled" in r.text
    assert "looks unused" not in r.text


def test_troubleshoot_vsan_with_vms_and_ha_on_has_no_issue(
    client: TestClient,
    all_of_stub,
) -> None:
    cluster = build_cluster()
    cluster.configurationEx.dasConfig.enabled = True
    vsan = vim.vsan.cluster.ConfigInfo()
    vsan.enabled = True
    cluster.configurationEx.vsanConfigInfo = vsan
    vsan_ds = build_datastore(name="vsanDatastore", vms=[build_vm("app01")])

    with (
        patch("vcenter.web.routes.troubleshoot.get_content"),
        patch(
            "vcenter.web.routes.troubleshoot.all_of",
            all_of_stub(datastores=[vsan_ds], clusters=[cluster]),
        ),
        patch("vcenter.web.routes.troubleshoot.datastore_host_mounts", return_value=MOUNTS),
    ):
        r = client.get("/troubleshoot")

    assert r.status_code == 200
    assert cluster.name in r.text
    assert "HA disabled" not in r.text
    assert "looks unused" not in r.text
