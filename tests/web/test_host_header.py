"""The web UI answers only to loopback host names (DNS rebinding). No vCenter dependency."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from vcenter.web.app import app


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.1:8000", "localhost", "localhost:8000"])
def test_loopback_host_is_served(host: str) -> None:
    response = TestClient(app, base_url=f"http://{host}").get("/healthz")
    assert response.status_code == 200


@pytest.mark.parametrize("path", ["/healthz", "/vms", "/static/app.js"])
@pytest.mark.parametrize("host", ["evil.example", "127.0.0.1.evil.example:8000", "192.0.2.5"])
def test_foreign_host_is_refused_before_any_route(host: str, path: str) -> None:
    response = TestClient(app, base_url=f"http://{host}").get(path)
    assert response.status_code == 400
    assert response.text == "Invalid host header"
