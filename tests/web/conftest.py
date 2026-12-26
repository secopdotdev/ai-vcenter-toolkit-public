"""Fixtures shared by the web-UI route tests.

The MoRef stand-ins themselves live in tests/web/builders.py so a test module
can import them by name; this file carries only the wiring.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pytest
from fastapi.testclient import TestClient
from pyVmomi import vim

from vcenter.web.app import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app, base_url="http://127.0.0.1")


@pytest.fixture
def all_of_stub() -> Callable[..., Callable[[object, type], list]]:
    """Factory for an ``all_of`` replacement that dispatches on the vim type.

    Routes call ``all_of`` several times per request with a different type each
    time, so a flat ``return_value`` cannot express a populated inventory.
    """

    def _factory(
        hosts: Sequence[object] = (),
        vms: Sequence[object] = (),
        datastores: Sequence[object] = (),
        clusters: Sequence[object] = (),
    ) -> Callable[[object, type], list]:
        by_type: dict[type, Sequence[object]] = {
            vim.HostSystem: hosts,
            vim.VirtualMachine: vms,
            vim.Datastore: datastores,
            vim.ClusterComputeResource: clusters,
        }

        def _all_of(content: object, vimtype: type) -> list:
            return list(by_type.get(vimtype, ()))

        return _all_of

    return _factory
