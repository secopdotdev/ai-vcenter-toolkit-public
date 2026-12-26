"""Tests for GET /healthz — no vCenter dependency."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from vcenter.web.app import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1")


def test_healthz_status(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200


def test_healthz_content_type(client: TestClient) -> None:
    response = client.get("/healthz")
    assert "application/json" in response.headers["content-type"]


def test_healthz_body(client: TestClient) -> None:
    response = client.get("/healthz")
    data = response.json()
    assert data["status"] == "ok"
    assert data["version"] == "1"
