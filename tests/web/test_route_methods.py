"""Mechanically enforce that the web UI is read-only at the route table level.

This does not test any one handler — it walks the live ``app.routes`` tree and
fails if a single route anywhere allows a method other than GET/HEAD.  A future
change that adds a POST/PUT/DELETE route (even one nobody wires up a template
for) breaks this test immediately, which is the point: "frozen read-only" is a
property of the whole app, not a convention every route author has to remember.
"""

from __future__ import annotations

from collections.abc import Iterator

from vcenter.web.app import app

_ALLOWED = {"GET", "HEAD"}


def _iter_endpoint_routes(routes: object) -> Iterator[object]:
    """Yield every route object that carries a concrete ``methods`` set.

    Starlette's route table is a tree: a plain ``Route``/``APIRoute`` exposes
    ``methods`` directly, a ``Mount`` (e.g. the static file mount) has no
    ``methods`` of its own, and an included router may appear as a wrapper
    object (``original_router``) rather than pre-flattened into the parent's
    ``routes`` list. Walk all of it rather than assuming one fixed shape.
    """
    for route in routes:  # type: ignore[attr-defined]
        methods = getattr(route, "methods", None)
        if methods:
            yield route
        sub_routes = getattr(route, "routes", None)
        if sub_routes:
            yield from _iter_endpoint_routes(sub_routes)
        original_router = getattr(route, "original_router", None)
        if original_router is not None:
            yield from _iter_endpoint_routes(original_router.routes)


def test_every_route_is_read_only() -> None:
    """Frozen read-only, enforced mechanically: no route may allow a
    method other than GET/HEAD.

    Also asserts the walk actually reached all 11 known routes, so a future
    change to how routers are included can't make this vacuously pass by
    having the walker silently stop descending into them.
    """
    endpoint_routes = list(_iter_endpoint_routes(app.routes))

    paths = {getattr(route, "path", None) for route in endpoint_routes}
    expected_paths = {
        "/healthz",
        "/",
        "/api/summary",
        "/hosts",
        "/hosts/{name:path}",
        "/vms",
        "/vms/{name:path}",
        "/datastores",
        "/datastores/{name:path}",
        "/clusters",
        "/troubleshoot",
    }
    assert expected_paths <= paths, "route walk did not reach every known route"

    offenders = {
        getattr(route, "path", repr(route)): sorted(route.methods)  # type: ignore[attr-defined]
        for route in endpoint_routes
        if not set(route.methods) <= _ALLOWED  # type: ignore[attr-defined]
    }
    assert not offenders, (
        f"non-GET/HEAD methods found on routes (frozen read-only violation): {offenders}"
    )
