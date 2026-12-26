"""Hermetic tests for vcenter.library — no live vCenter required.

All httpx traffic is served by an in-process MockTransport router that records
every request, so assertions are made against the actual METHOD+PATH that hit
the wire (not just the returned dataclass). No network, no sockets to vCenter.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest

from vcenter.library import (
    CreateLibraryResult,
    Library,
    LibraryClient,
    LibraryError,
    LibraryItem,
    _extract_id,
    classify_source,
    create_local_library,
    get_item,
    get_library,
    import_item,
    library_session,
    list_items,
    list_libraries,
    remove_item,
    remove_library,
)

# ---------------------------------------------------------------------------
# Mock-transport router
# ---------------------------------------------------------------------------

_SESSION_TOKEN = "tok-session-123"


def _resp(status: int, body: object | None = None) -> httpx.Response:
    if body is None:
        return httpx.Response(status_code=status, content=b"")
    return httpx.Response(
        status_code=status,
        content=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )


class FakeVCenter:
    """A tiny in-memory Content Library REST server for MockTransport.

    Holds libraries and items as dicts and answers the subset of endpoints the
    module calls. Records every request in ``self.requests`` (method, path).
    Routes are tunable via attributes/overrides so individual tests inject
    errors (auth failure, add-file fault, missing datastore, etc.).
    """

    def __init__(self) -> None:
        self.libraries: dict[str, dict[str, Any]] = {}
        self.items: dict[str, dict[str, Any]] = {}
        self.datastores: dict[str, str] = {"datastore-big": "datastore-99"}
        self.requests: list[tuple[str, str]] = []
        self.login_status = 200
        self.add_file_status = 200
        self.upload_status = 200
        self._seq = 0
        # Override hooks: path-substring -> response (method-agnostic)
        self.overrides: dict[str, httpx.Response] = {}

    # -- helpers --
    def add_library(self, lib_id: str, name: str, type_: str = "LOCAL") -> None:
        self.libraries[lib_id] = {"name": name, "type": type_}

    def add_item(
        self,
        item_id: str,
        library_id: str,
        name: str,
        *,
        type_: str = "ovf",
        size: int = 1024,
        cached: bool = True,
    ) -> None:
        self.items[item_id] = {
            "library_id": library_id,
            "name": name,
            "type": type_,
            "size": size,
            "cached": cached,
        }

    def _next(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}-{self._seq}"

    # -- the MockTransport handler --
    def handler(self, request: httpx.Request) -> httpx.Response:
        method = request.method
        path = request.url.path
        self.requests.append((method, path))

        for sub, resp in self.overrides.items():
            if sub in path:
                return resp

        # session
        if path == "/api/session":
            if method == "POST":
                if self.login_status != 200:
                    return _resp(
                        self.login_status,
                        {
                            "error_type": "UNAUTHENTICATED",
                            "messages": [{"default_message": "Invalid credentials"}],
                        },
                    )
                return _resp(200, _SESSION_TOKEN)
            return _resp(204)  # DELETE logout

        # datastore lookup
        if path == "/api/vcenter/datastore":
            name = request.url.params.get("names")
            ds_id = self.datastores.get(name or "")
            return _resp(200, [{"name": name, "datastore": ds_id}] if ds_id else [])

        # library collection
        if path == "/api/content/library":
            if method == "GET":
                return _resp(200, list(self.libraries.keys()))
        if path == "/api/content/local-library":
            if method == "POST":
                new_id = self._next("lib")
                spec = json.loads(request.content)
                self.libraries[new_id] = {"name": spec["name"], "type": "LOCAL"}
                return _resp(200, new_id)
        if path.startswith("/api/content/library/") and "/item" not in path:
            lib_id = path.rsplit("/", 1)[-1]
            if method == "GET":
                m = self.libraries.get(lib_id)
                return _resp(200, m) if m else _resp(404, {"error_type": "NOT_FOUND"})
        if path.startswith("/api/content/local-library/"):
            lib_id = path.rsplit("/", 1)[-1]
            if method == "DELETE":
                self.libraries.pop(lib_id, None)
                return _resp(204)

        # item collection
        if path == "/api/content/library/item":
            if method == "GET":
                lib_id = request.url.params.get("library_id")
                ids = [i for i, m in self.items.items() if m["library_id"] == lib_id]
                return _resp(200, ids)
            if method == "POST":
                new_id = self._next("item")
                spec = json.loads(request.content)
                self.items[new_id] = {
                    "library_id": spec["library_id"],
                    "name": spec["name"],
                    "type": spec.get("type", "ovf"),
                    "size": 0,
                    "cached": False,
                }
                return _resp(200, new_id)
        if path.startswith("/api/content/library/item/update-session"):
            return self._handle_session(method, path, request)
        if path.startswith("/api/content/library/item/"):
            item_id = path.rsplit("/", 1)[-1]
            if method == "GET":
                m = self.items.get(item_id)
                return _resp(200, m) if m else _resp(404, {"error_type": "NOT_FOUND"})
            if method == "DELETE":
                self.items.pop(item_id, None)
                return _resp(204)

        return _resp(
            404,
            {
                "error_type": "NOT_FOUND",
                "messages": [{"default_message": f"no route {method} {path}"}],
            },
        )

    def _handle_session(self, method: str, path: str, request: httpx.Request) -> httpx.Response:
        # create session
        if path == "/api/content/library/item/update-session" and method == "POST":
            return _resp(200, self._next("session"))
        # add file
        if path.endswith("/file") and method == "POST":
            if self.add_file_status != 200:
                return _resp(
                    self.add_file_status,
                    {
                        "error_type": "INVALID_ARGUMENT",
                        "messages": [{"default_message": "bad file spec"}],
                    },
                )
            spec = json.loads(request.content)
            if spec.get("source_type") == "PUSH":
                return _resp(200, {"upload_endpoint": {"uri": "https://vc.test/upload/abc"}})
            return _resp(200, {})  # PULL: server fetches
        # complete / fail action
        if method == "POST":  # ?action=complete|fail on the session id
            return _resp(204)
        # delete session cleanup
        if method == "DELETE":
            return _resp(204)
        return _resp(404, {})


def _client(vc: FakeVCenter) -> LibraryClient:
    http = httpx.Client(base_url="https://vc.test", transport=httpx.MockTransport(vc.handler))
    c = LibraryClient(http)
    c.login("ro@vsphere.local", "pw")
    return c


def _mutating_calls(vc: FakeVCenter) -> list[tuple[str, str]]:
    """Requests that mutate CONTENT-LIBRARY state (POST/DELETE to content endpoints).

    Excludes /api/session (login/logout) and read GETs — so a dry-run can still
    issue read GETs and session POST/DELETE without counting as a mutation.
    """
    out: list[tuple[str, str]] = []
    for method, path in vc.requests:
        if path == "/api/session":
            continue
        if method in ("POST", "DELETE") and "/content/" in path:
            out.append((method, path))
    return out


# ---------------------------------------------------------------------------
# classify_source
# ---------------------------------------------------------------------------


class TestClassifySource:
    def test_https_is_pull(self) -> None:
        assert classify_source("https://host/appliance.ova") == "PULL"

    def test_http_is_pull(self) -> None:
        assert classify_source("http://host/x.ova") == "PULL"

    def test_local_path_is_push(self) -> None:
        assert classify_source(r"C:\tmp\appliance.ova") == "PUSH"

    def test_relative_path_is_push(self) -> None:
        assert classify_source("appliance.ova") == "PUSH"


# ---------------------------------------------------------------------------
# LibraryError
# ---------------------------------------------------------------------------


class TestLibraryError:
    def test_structured_body(self) -> None:
        resp = _resp(
            400,
            {
                "error_type": "INVALID_ARGUMENT",
                "messages": [{"default_message": "bad spec"}],
            },
        )
        err = LibraryError.from_response(resp)
        assert err.error_type == "INVALID_ARGUMENT"
        assert "bad spec" in str(err)

    def test_multiple_messages_joined(self) -> None:
        resp = _resp(
            400,
            {
                "error_type": "X",
                "messages": [{"default_message": "one"}, {"default_message": "two"}],
            },
        )
        err = LibraryError.from_response(resp)
        assert "one" in str(err) and "two" in str(err)

    def test_non_json_body_falls_back(self) -> None:
        resp = httpx.Response(
            status_code=503, content=b"<html>down</html>", headers={"content-type": "text/html"}
        )
        err = LibraryError.from_response(resp)
        assert err.error_type is None
        assert "503" in str(err)

    def test_empty_body_falls_back(self) -> None:
        err = LibraryError.from_response(httpx.Response(status_code=500, content=b""))
        assert err.error_type is None
        assert "500" in str(err)

    def test_body_without_messages(self) -> None:
        err = LibraryError.from_response(_resp(404, {"error_type": "NOT_FOUND"}))
        assert err.error_type == "NOT_FOUND"
        assert "404" in str(err)

    def test_messages_not_a_list(self) -> None:
        err = LibraryError.from_response(_resp(400, {"error_type": "X", "messages": "nope"}))
        assert err.error_type == "X"
        assert "400" in str(err)

    def test_is_value_error(self) -> None:
        assert isinstance(LibraryError("x"), ValueError)


# ---------------------------------------------------------------------------
# LibraryClient — session lifecycle
# ---------------------------------------------------------------------------


class TestLogin:
    def test_login_sends_basic_and_stores_token(self) -> None:
        vc = FakeVCenter()
        c = _client(vc)
        # token header set; trigger a follow-up GET to verify it travels
        vc.add_library("lib-1", "L1")
        c.list_libraries()
        get_after_login = [r for r in vc.requests if r[1] == "/api/content/library"]
        assert get_after_login
        assert c._http.headers.get("vmware-api-session-id") == _SESSION_TOKEN

    def test_login_failure_raises(self) -> None:
        vc = FakeVCenter()
        vc.login_status = 401
        http = httpx.Client(base_url="https://vc.test", transport=httpx.MockTransport(vc.handler))
        c = LibraryClient(http)
        with pytest.raises(LibraryError) as ei:
            c.login("ro@vsphere.local", "wrong")
        assert ei.value.error_type == "UNAUTHENTICATED"

    def test_logout_clears_header_and_swallows_error(self) -> None:
        vc = FakeVCenter()
        c = _client(vc)
        # make logout DELETE fail; logout must not raise
        vc.overrides["/api/session"] = _resp(500, {"error_type": "INTERNAL"})
        c.logout()
        assert "vmware-api-session-id" not in c._http.headers


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


class TestReads:
    def test_list_libraries(self) -> None:
        vc = FakeVCenter()
        vc.add_library("lib-1", "iso-lib")
        vc.add_library("lib-2", "Other", type_="SUBSCRIBED")
        libs = list_libraries(_client(vc))
        names = {lib.name: lib for lib in libs}
        assert names["iso-lib"].type == "LOCAL"
        assert names["Other"].type == "SUBSCRIBED"
        assert _mutating_calls(vc) == []

    def test_list_libraries_empty(self) -> None:
        assert list_libraries(_client(FakeVCenter())) == []

    def test_get_library_by_name(self) -> None:
        vc = FakeVCenter()
        vc.add_library("lib-7", "Found")
        lib = get_library(_client(vc), "Found")
        assert lib.id == "lib-7"

    def test_get_library_missing_raises(self) -> None:
        with pytest.raises(LibraryError, match="not found"):
            get_library(_client(FakeVCenter()), "ghost")

    def test_find_library_skips_non_match_then_finds(self) -> None:
        """A non-matching library must be skipped before the match (loop branch)."""
        vc = FakeVCenter()
        vc.add_library("lib-a", "Alpha")
        vc.add_library("lib-b", "Beta")
        lib = get_library(_client(vc), "Beta")
        assert lib.id == "lib-b"

    def test_find_item_skips_non_match_then_finds(self) -> None:
        vc = FakeVCenter()
        vc.add_library("lib-1", "L")
        vc.add_item("item-a", "lib-1", "alpha.ova")
        vc.add_item("item-b", "lib-1", "beta.ova", size=2048, cached=True)
        it = get_item(_client(vc), "L", "beta.ova")
        assert it.id == "item-b"

    def test_list_items(self) -> None:
        vc = FakeVCenter()
        vc.add_library("lib-1", "L")
        vc.add_item("item-1", "lib-1", "talos.ova", size=2048)
        vc.add_item("item-2", "lib-1", "ubuntu.ova")
        vc.add_item("item-x", "lib-other", "elsewhere.ova")
        items = list_items(_client(vc), "L")
        assert {i.name for i in items} == {"talos.ova", "ubuntu.ova"}

    def test_get_item_by_name(self) -> None:
        vc = FakeVCenter()
        vc.add_library("lib-1", "L")
        vc.add_item("item-1", "lib-1", "talos.ova", size=2048, cached=True)
        it = get_item(_client(vc), "L", "talos.ova")
        assert it.id == "item-1"
        assert it.size == 2048
        assert it.cached is True

    def test_get_item_missing_raises(self) -> None:
        vc = FakeVCenter()
        vc.add_library("lib-1", "L")
        with pytest.raises(LibraryError, match="not found"):
            get_item(_client(vc), "L", "ghost.ova")

    def test_item_model_null_size_becomes_zero(self) -> None:
        vc = FakeVCenter()
        vc.add_library("lib-1", "L")
        vc.items["item-z"] = {
            "library_id": "lib-1",
            "name": "z",
            "type": "ovf",
            "size": None,
            "cached": False,
        }
        items = list_items(_client(vc), "L")
        assert items[0].size == 0


# ---------------------------------------------------------------------------
# resolve_datastore_id
# ---------------------------------------------------------------------------


class TestResolveDatastore:
    def test_resolves(self) -> None:
        assert _client(FakeVCenter()).resolve_datastore_id("datastore-big") == "datastore-99"

    def test_missing_raises(self) -> None:
        with pytest.raises(LibraryError, match="not found"):
            _client(FakeVCenter()).resolve_datastore_id("nope")


# ---------------------------------------------------------------------------
# create_local_library
# ---------------------------------------------------------------------------


class TestCreateLocalLibrary:
    def test_dry_run_new(self) -> None:
        vc = FakeVCenter()
        r = create_local_library(_client(vc), "iso-lib", "datastore-big", submit=False)
        assert r.dry_run is True
        assert r.action == "create"
        assert r.applied is False
        assert r.library_id is None
        # no mutating call in dry-run...
        assert _mutating_calls(vc) == []

    def test_dry_run_validates_datastore(self) -> None:
        """Dry-run resolves the datastore (fail fast) before previewing."""
        vc = FakeVCenter()
        with pytest.raises(LibraryError, match="Datastore"):
            create_local_library(_client(vc), "New", "ghost-ds", submit=False)

    def test_idempotent_noop_when_exists(self) -> None:
        vc = FakeVCenter()
        vc.add_library("lib-1", "iso-lib")
        r = create_local_library(_client(vc), "iso-lib", "datastore-big", submit=True)
        assert r.action == "no-op"
        assert r.applied is False
        assert r.library_id == "lib-1"
        # no-op must not POST a create / resolve a datastore
        assert _mutating_calls(vc) == []

    def test_submit_creates(self) -> None:
        vc = FakeVCenter()
        r = create_local_library(_client(vc), "iso-lib", "datastore-big", submit=True)
        assert r.applied is True
        assert r.action == "create"
        assert r.library_id is not None
        assert ("POST", "/api/content/local-library") in vc.requests

    def test_submit_body_has_resolved_datastore(self) -> None:
        vc = FakeVCenter()
        captured: dict[str, Any] = {}

        orig = vc.handler

        def spy(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/content/local-library" and request.method == "POST":
                captured.update(json.loads(request.content))
            return orig(request)

        http = httpx.Client(base_url="https://vc.test", transport=httpx.MockTransport(spy))
        c = LibraryClient(http)
        c.login("rw@vsphere.local", "pw")
        create_local_library(c, "iso-lib", "datastore-big", submit=True)
        assert captured["type"] == "LOCAL"
        assert captured["storage_backings"][0]["datastore_id"] == "datastore-99"

    def test_submit_handles_object_wrapped_id(self) -> None:
        """vCenter may return {"id": ...} instead of a bare string for create."""
        vc = FakeVCenter()
        orig = vc.handler

        def spy(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/content/local-library" and request.method == "POST":
                return _resp(200, {"id": "lib-wrapped-7"})
            return orig(request)

        http = httpx.Client(base_url="https://vc.test", transport=httpx.MockTransport(spy))
        c = LibraryClient(http)
        c.login("rw@vsphere.local", "pw")
        r = create_local_library(c, "iso-lib", "datastore-big", submit=True)
        assert r.library_id == "lib-wrapped-7"


# ---------------------------------------------------------------------------
# _extract_id — bare-string vs object-wrapped create responses
# ---------------------------------------------------------------------------


class TestExtractId:
    def test_bare_string_passthrough(self) -> None:
        assert _extract_id("item-42") == "item-42"

    def test_object_id_key(self) -> None:
        assert _extract_id({"id": "item-42"}) == "item-42"

    def test_object_value_key(self) -> None:
        assert _extract_id({"value": "item-99"}) == "item-99"

    def test_object_id_wins_over_value(self) -> None:
        assert _extract_id({"id": "a", "value": "b"}) == "a"

    def test_object_without_known_keys_falls_back_to_str(self) -> None:
        # Neither id nor value → str(dict) (defensive, never expected live).
        assert _extract_id({"x": 1}) == "{'x': 1}"

    def test_non_str_non_dict_falls_back_to_str(self) -> None:
        assert _extract_id(12345) == "12345"


# ---------------------------------------------------------------------------
# import_item
# ---------------------------------------------------------------------------


class TestImportItem:
    def _lib(self) -> FakeVCenter:
        vc = FakeVCenter()
        vc.add_library("lib-1", "iso-lib")
        return vc

    # -- dry-run --
    def test_dry_run_new_url_no_mutation(self) -> None:
        vc = self._lib()
        r = import_item(_client(vc), "iso-lib", "talos", "https://factory/talos.ova", submit=False)
        assert r.dry_run is True
        assert r.action == "create"
        assert r.source_type == "PULL"
        assert _mutating_calls(vc) == []

    def test_dry_run_file_validates_existence(self, tmp_path: Any) -> None:
        vc = self._lib()
        with pytest.raises(LibraryError, match="not found"):
            import_item(
                _client(vc), "iso-lib", "talos", str(tmp_path / "missing.ova"), submit=False
            )

    def test_dry_run_file_ok(self, tmp_path: Any) -> None:
        vc = self._lib()
        ova = tmp_path / "talos.ova"
        ova.write_bytes(b"data")
        r = import_item(_client(vc), "iso-lib", "talos", str(ova), submit=False)
        assert r.source_type == "PUSH"
        assert r.action == "create"
        assert _mutating_calls(vc) == []

    # -- idempotency --
    def test_noop_when_present_and_cached(self) -> None:
        vc = self._lib()
        vc.add_item("item-1", "lib-1", "talos", size=4096, cached=True)
        r = import_item(_client(vc), "iso-lib", "talos", "https://factory/talos.ova", submit=True)
        assert r.action == "no-op"
        assert r.applied is False
        assert _mutating_calls(vc) == []

    def test_reimport_orphan_zero_byte(self) -> None:
        vc = self._lib()
        vc.add_item("item-1", "lib-1", "talos", size=0, cached=True)
        r = import_item(_client(vc), "iso-lib", "talos", "https://factory/talos.ova", submit=True)
        assert r.action == "reimport"
        assert r.item_id == "item-1"  # re-uses existing item, no new create
        assert ("POST", "/api/content/library/item") not in vc.requests
        # session opened + file added
        assert any(p.endswith("/file") and m == "POST" for m, p in vc.requests)

    def test_reimport_orphan_not_cached(self) -> None:
        vc = self._lib()
        vc.add_item("item-1", "lib-1", "talos", size=1024, cached=False)
        r = import_item(_client(vc), "iso-lib", "talos", "https://factory/talos.ova", submit=True)
        assert r.action == "reimport"

    # -- submit URL (PULL) --
    def test_submit_url_pull(self) -> None:
        vc = self._lib()
        r = import_item(_client(vc), "iso-lib", "talos", "https://factory/talos.ova", submit=True)
        assert r.applied is True
        assert r.source_type == "PULL"
        assert r.item_id is not None
        # new item created + session + complete
        assert ("POST", "/api/content/library/item") in vc.requests
        assert any(p.endswith("/file") for _, p in vc.requests)

    def test_submit_url_pull_sends_source_endpoint(self) -> None:
        vc = self._lib()
        captured: list[dict[str, Any]] = []
        orig = vc.handler

        def spy(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/file") and request.method == "POST":
                captured.append(json.loads(request.content))
            return orig(request)

        http = httpx.Client(base_url="https://vc.test", transport=httpx.MockTransport(spy))
        c = LibraryClient(http)
        c.login("rw@vsphere.local", "pw")
        import_item(c, "iso-lib", "talos", "https://factory/talos.ova", submit=True)
        assert captured[0]["source_type"] == "PULL"
        assert captured[0]["source_endpoint"]["uri"] == "https://factory/talos.ova"

    def test_update_session_create_body_is_unwrapped(self) -> None:
        """The create-update-session POST body must carry library_item_id
        at the TOP LEVEL (modern /api/... surface) — NOT wrapped as
        {"create_spec": {...}} (the deprecated /rest/... convention)."""
        vc = self._lib()
        captured: list[dict[str, Any]] = []
        orig = vc.handler

        def spy(request: httpx.Request) -> httpx.Response:
            if (
                request.url.path == "/api/content/library/item/update-session"
                and request.method == "POST"
            ):
                captured.append(json.loads(request.content))
            return orig(request)

        http = httpx.Client(base_url="https://vc.test", transport=httpx.MockTransport(spy))
        c = LibraryClient(http)
        c.login("rw@vsphere.local", "pw")
        import_item(c, "iso-lib", "talos", "https://factory/talos.ova", submit=True)
        assert len(captured) == 1
        body = captured[0]
        assert "create_spec" not in body  # NOT the legacy wrapped shape
        assert set(body) == {"library_item_id"}  # exactly one top-level key
        assert isinstance(body["library_item_id"], str)

    def test_pull_filename_falls_back_to_item_name(self) -> None:
        """A factory URL with no usable trailing filename → add-file name falls
        back to the item --name (never an empty file name)."""
        vc = self._lib()
        captured: list[dict[str, Any]] = []
        orig = vc.handler

        def spy(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/file") and request.method == "POST":
                captured.append(json.loads(request.content))
            return orig(request)

        http = httpx.Client(base_url="https://vc.test", transport=httpx.MockTransport(spy))
        c = LibraryClient(http)
        c.login("rw@vsphere.local", "pw")
        # trailing-slash URL → urlparse(...).path == "/" → Path("/").name == ""
        import_item(c, "iso-lib", "talos-item", "https://factory/", submit=True)
        assert captured[0]["name"] == "talos-item"

    def test_pull_filename_uses_url_basename_when_present(self) -> None:
        """A URL WITH a trailing filename keeps that basename (not the fallback)."""
        vc = self._lib()
        captured: list[dict[str, Any]] = []
        orig = vc.handler

        def spy(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/file") and request.method == "POST":
                captured.append(json.loads(request.content))
            return orig(request)

        http = httpx.Client(base_url="https://vc.test", transport=httpx.MockTransport(spy))
        c = LibraryClient(http)
        c.login("rw@vsphere.local", "pw")
        import_item(c, "iso-lib", "talos-item", "https://factory/real.ova", submit=True)
        assert captured[0]["name"] == "real.ova"

    def test_push_cross_host_upload_uri_rejected(self, tmp_path: Any) -> None:
        """SSRF guard: an upload_endpoint.uri on a DIFFERENT host than base_url is
        rejected before any bytes are streamed."""
        vc = self._lib()
        ova = tmp_path / "talos.ova"
        ova.write_bytes(b"x")
        # add-file PUSH returns an upload URI pointing at an attacker host.
        vc.overrides["/file"] = _resp(
            200, {"upload_endpoint": {"uri": "https://evil.example/steal"}}
        )
        with pytest.raises(LibraryError, match="cross-host"):
            import_item(_client(vc), "iso-lib", "talos", str(ova), submit=True)

    # -- reimport dry-run (no mutation across ALL three action branches) --
    def test_reimport_orphan_zero_byte_dry_run_no_mutation(self) -> None:
        vc = self._lib()
        vc.add_item("item-1", "lib-1", "talos", size=0, cached=True)
        r = import_item(_client(vc), "iso-lib", "talos", "https://factory/talos.ova", submit=False)
        assert r.dry_run is True
        assert r.action == "reimport"
        assert r.item_id == "item-1"
        assert _mutating_calls(vc) == []

    def test_reimport_orphan_not_cached_dry_run_no_mutation(self) -> None:
        vc = self._lib()
        vc.add_item("item-1", "lib-1", "talos", size=1024, cached=False)
        r = import_item(_client(vc), "iso-lib", "talos", "https://factory/talos.ova", submit=False)
        assert r.dry_run is True
        assert r.action == "reimport"
        assert _mutating_calls(vc) == []

    # -- submit file (PUSH) --
    def test_submit_file_push_uploads(self, tmp_path: Any) -> None:
        vc = self._lib()
        ova = tmp_path / "talos.ova"
        ova.write_bytes(b"OVA-BYTES")
        uploaded: list[bytes] = []
        orig = vc.handler

        def spy(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/upload/abc" and request.method == "PUT":
                uploaded.append(request.content)
                return _resp(200)
            return orig(request)

        http = httpx.Client(base_url="https://vc.test", transport=httpx.MockTransport(spy))
        c = LibraryClient(http)
        c.login("rw@vsphere.local", "pw")
        r = import_item(c, "iso-lib", "talos", str(ova), submit=True)
        assert r.applied is True
        assert r.source_type == "PUSH"
        assert uploaded == [b"OVA-BYTES"]

    def test_push_no_upload_uri_raises(self, tmp_path: Any) -> None:
        vc = self._lib()
        ova = tmp_path / "talos.ova"
        ova.write_bytes(b"x")
        # add-file PUSH returns 200 but no upload_endpoint
        vc.overrides["/file"] = _resp(200, {})
        with pytest.raises(LibraryError, match="upload_endpoint"):
            import_item(_client(vc), "iso-lib", "talos", str(ova), submit=True)

    def test_upload_http_error_raises(self, tmp_path: Any) -> None:
        vc = self._lib()
        ova = tmp_path / "talos.ova"
        ova.write_bytes(b"x")
        orig = vc.handler

        def spy(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/upload/abc" and request.method == "PUT":
                return _resp(
                    500, {"error_type": "INTERNAL", "messages": [{"default_message": "disk full"}]}
                )
            return orig(request)

        http = httpx.Client(base_url="https://vc.test", transport=httpx.MockTransport(spy))
        c = LibraryClient(http)
        c.login("rw@vsphere.local", "pw")
        with pytest.raises(LibraryError):
            import_item(c, "iso-lib", "talos", str(ova), submit=True)

    def test_add_file_fault_fails_session_and_raises(self) -> None:
        vc = self._lib()
        vc.add_file_status = 400
        with pytest.raises(LibraryError):
            import_item(_client(vc), "iso-lib", "talos", "https://factory/talos.ova", submit=True)
        # the error path must POST ?action=fail on the session
        assert any("update-session" in p and m == "POST" for m, p in vc.requests)

    def test_import_into_missing_library_raises(self) -> None:
        vc = FakeVCenter()  # no library
        with pytest.raises(LibraryError, match="not found"):
            import_item(_client(vc), "Ghost", "talos", "https://factory/talos.ova", submit=True)


# ---------------------------------------------------------------------------
# Update-session teardown — best-effort suppress branches
# ---------------------------------------------------------------------------


class TestSessionTeardown:
    def test_complete_swallows_delete_failure(self) -> None:
        """complete_update_session: the trailing best-effort DELETE may fail
        without raising (action=complete already succeeded)."""
        vc = FakeVCenter()
        c = _client(vc)
        # POST ?action=complete → 204; DELETE session → 500 (must be swallowed)
        orig = vc.handler

        def spy(request: httpx.Request) -> httpx.Response:
            if "update-session/" in request.url.path and request.method == "DELETE":
                return _resp(500, {"error_type": "INTERNAL"})
            return orig(request)

        c._http._transport = httpx.MockTransport(spy)
        c.complete_update_session("session-1")  # must not raise

    def test_fail_session_swallows_all_errors(self) -> None:
        """fail_update_session must never raise even if action=fail itself errors."""
        vc = FakeVCenter()
        c = _client(vc)

        def spy(request: httpx.Request) -> httpx.Response:
            return _resp(500, {"error_type": "INTERNAL"})

        c._http._transport = httpx.MockTransport(spy)
        c.fail_update_session("session-1")  # must not raise


# ---------------------------------------------------------------------------
# remove_item / remove_library
# ---------------------------------------------------------------------------


class TestRemove:
    def test_rm_item_dry_run(self) -> None:
        vc = FakeVCenter()
        vc.add_library("lib-1", "L")
        vc.add_item("item-1", "lib-1", "talos")
        r = remove_item(_client(vc), "L", "talos", submit=False)
        assert r.dry_run is True
        assert r.applied is False
        assert _mutating_calls(vc) == []

    def test_rm_item_submit(self) -> None:
        vc = FakeVCenter()
        vc.add_library("lib-1", "L")
        vc.add_item("item-1", "lib-1", "talos")
        r = remove_item(_client(vc), "L", "talos", submit=True)
        assert r.applied is True
        assert ("DELETE", "/api/content/library/item/item-1") in vc.requests

    def test_rm_item_missing_raises(self) -> None:
        vc = FakeVCenter()
        vc.add_library("lib-1", "L")
        with pytest.raises(LibraryError, match="not found"):
            remove_item(_client(vc), "L", "ghost", submit=True)

    def test_rm_library_dry_run(self) -> None:
        vc = FakeVCenter()
        vc.add_library("lib-1", "L")
        r = remove_library(_client(vc), "L", submit=False)
        assert r.dry_run is True
        assert _mutating_calls(vc) == []

    def test_rm_library_submit(self) -> None:
        vc = FakeVCenter()
        vc.add_library("lib-1", "L")
        r = remove_library(_client(vc), "L", submit=True)
        assert r.applied is True
        assert ("DELETE", "/api/content/local-library/lib-1") in vc.requests

    def test_rm_library_missing_raises(self) -> None:
        with pytest.raises(LibraryError, match="not found"):
            remove_library(_client(FakeVCenter()), "ghost", submit=True)


# ---------------------------------------------------------------------------
# library_session — lifecycle without real sockets
# ---------------------------------------------------------------------------


class TestLibrarySession:
    def _settings(self) -> Any:
        s = MagicMock()
        s.host = "vc.test"
        s.port = 443
        s.user_for_role.return_value = "ro@vsphere.local"
        return s

    def test_yields_client_and_resolves_role(self, monkeypatch: Any) -> None:
        s = self._settings()
        monkeypatch.setattr("vcenter.library.load_settings", lambda: s)
        rp = MagicMock(return_value="pw")
        monkeypatch.setattr("vcenter.library.require_password", rp)
        monkeypatch.setattr("vcenter.library.build_ssl_context", lambda x: MagicMock())
        monkeypatch.setattr("vcenter.library.LibraryClient.login", lambda self, u, p: None)
        monkeypatch.setattr("vcenter.library.LibraryClient.logout", lambda self: None)
        fake_http = MagicMock()
        fake_http.headers = {}
        monkeypatch.setattr("vcenter.library.httpx.Client", lambda **kw: fake_http)

        with library_session(role="rw") as c:
            assert isinstance(c, LibraryClient)
        rp.assert_called_once_with(s, "rw")
        s.user_for_role.assert_called_once_with("rw")
        fake_http.close.assert_called_once()

    def test_uses_provided_settings(self, monkeypatch: Any) -> None:
        s = self._settings()
        load_spy = MagicMock()
        monkeypatch.setattr("vcenter.library.load_settings", load_spy)
        monkeypatch.setattr("vcenter.library.require_password", lambda *a: "pw")
        monkeypatch.setattr("vcenter.library.build_ssl_context", lambda x: MagicMock())
        monkeypatch.setattr("vcenter.library.LibraryClient.login", lambda self, u, p: None)
        monkeypatch.setattr("vcenter.library.LibraryClient.logout", lambda self: None)
        fake_http = MagicMock()
        fake_http.headers = {}
        monkeypatch.setattr("vcenter.library.httpx.Client", lambda **kw: fake_http)
        with library_session(s, role="ro"):
            pass
        load_spy.assert_not_called()

    def test_closes_http_on_exception(self, monkeypatch: Any) -> None:
        s = self._settings()
        monkeypatch.setattr("vcenter.library.load_settings", lambda: s)
        monkeypatch.setattr("vcenter.library.require_password", lambda *a: "pw")
        monkeypatch.setattr("vcenter.library.build_ssl_context", lambda x: MagicMock())
        monkeypatch.setattr("vcenter.library.LibraryClient.login", lambda self, u, p: None)
        monkeypatch.setattr("vcenter.library.LibraryClient.logout", lambda self: None)
        fake_http = MagicMock()
        fake_http.headers = {}
        monkeypatch.setattr("vcenter.library.httpx.Client", lambda **kw: fake_http)
        with pytest.raises(RuntimeError):
            with library_session(s):
                raise RuntimeError("boom")
        fake_http.close.assert_called_once()


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


class TestResultDataclasses:
    def test_frozen(self) -> None:
        r = CreateLibraryResult(
            dry_run=True, action="create", name="n", datastore="d", library_id=None, applied=False
        )
        with pytest.raises((TypeError, AttributeError)):
            r.applied = True  # type: ignore[misc]

    def test_library_frozen(self) -> None:
        lib = Library(id="x", name="n", type="LOCAL")
        with pytest.raises((TypeError, AttributeError)):
            lib.name = "y"  # type: ignore[misc]

    def test_library_item_frozen(self) -> None:
        it = LibraryItem(id="x", name="n", type="ovf", size=1, cached=True)
        with pytest.raises((TypeError, AttributeError)):
            it.size = 2  # type: ignore[misc]


# ---------------------------------------------------------------------------
# CLI — _main (python -m vcenter.library)
# ---------------------------------------------------------------------------


def _fake_lib_session(monkeypatch: Any, vc: FakeVCenter) -> None:
    """Wire library_session to yield a real LibraryClient backed by FakeVCenter."""
    import contextlib

    @contextlib.contextmanager
    def fake(*args: Any, **kwargs: Any):  # noqa: ANN202
        yield _client(vc)

    monkeypatch.setattr("vcenter.library.library_session", fake)


class TestCli:
    def test_help_exits_0(self) -> None:
        from vcenter.library import _main

        with pytest.raises(SystemExit) as ei:
            _main(["--help"])
        assert ei.value.code == 0

    def test_list_human(self, monkeypatch: Any, capsys: Any) -> None:
        from vcenter.library import _main

        vc = FakeVCenter()
        vc.add_library("lib-1", "iso-lib")
        _fake_lib_session(monkeypatch, vc)
        rc = _main(["list"])
        assert rc == 0
        assert "iso-lib" in capsys.readouterr().out

    def test_list_empty_human(self, monkeypatch: Any, capsys: Any) -> None:
        from vcenter.library import _main

        _fake_lib_session(monkeypatch, FakeVCenter())
        _main(["list"])
        assert "no content libraries" in capsys.readouterr().out

    def test_list_json(self, monkeypatch: Any, capsys: Any) -> None:
        from vcenter.library import _main

        vc = FakeVCenter()
        vc.add_library("lib-1", "iso-lib")
        _fake_lib_session(monkeypatch, vc)
        _main(["list", "--json"])
        data = json.loads(capsys.readouterr().out)
        assert data[0]["name"] == "iso-lib"

    def test_info_human(self, monkeypatch: Any, capsys: Any) -> None:
        from vcenter.library import _main

        vc = FakeVCenter()
        vc.add_library("lib-1", "iso-lib")
        _fake_lib_session(monkeypatch, vc)
        _main(["info", "iso-lib"])
        assert "lib-1" in capsys.readouterr().out

    def test_info_json(self, monkeypatch: Any, capsys: Any) -> None:
        from vcenter.library import _main

        vc = FakeVCenter()
        vc.add_library("lib-1", "iso-lib")
        _fake_lib_session(monkeypatch, vc)
        _main(["info", "iso-lib", "--json"])
        data = json.loads(capsys.readouterr().out)
        assert data["id"] == "lib-1"

    def test_list_items_human_and_empty(self, monkeypatch: Any, capsys: Any) -> None:
        from vcenter.library import _main

        vc = FakeVCenter()
        vc.add_library("lib-1", "L")
        _fake_lib_session(monkeypatch, vc)
        _main(["list-items", "L"])
        assert "no items" in capsys.readouterr().out

    def test_list_items_with_items(self, monkeypatch: Any, capsys: Any) -> None:
        from vcenter.library import _main

        vc = FakeVCenter()
        vc.add_library("lib-1", "L")
        vc.add_item("item-1", "lib-1", "talos", size=2048)
        _fake_lib_session(monkeypatch, vc)
        _main(["list-items", "L"])
        assert "talos" in capsys.readouterr().out

    def test_list_items_json(self, monkeypatch: Any, capsys: Any) -> None:
        from vcenter.library import _main

        vc = FakeVCenter()
        vc.add_library("lib-1", "L")
        vc.add_item("item-1", "lib-1", "talos", size=2048)
        _fake_lib_session(monkeypatch, vc)
        _main(["list-items", "L", "--json"])
        data = json.loads(capsys.readouterr().out)
        assert data[0]["name"] == "talos"

    def test_item_info_human(self, monkeypatch: Any, capsys: Any) -> None:
        from vcenter.library import _main

        vc = FakeVCenter()
        vc.add_library("lib-1", "L")
        vc.add_item("item-1", "lib-1", "talos", size=2048)
        _fake_lib_session(monkeypatch, vc)
        _main(["item-info", "L", "talos"])
        assert "item-1" in capsys.readouterr().out

    def test_create_local_dry_run_human(self, monkeypatch: Any, capsys: Any) -> None:
        from vcenter.library import _main

        _fake_lib_session(monkeypatch, FakeVCenter())
        rc = _main(["create-local", "iso-lib", "--datastore", "datastore-big"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "DRY RUN" in out
        assert "Pass --submit" in out

    def test_create_local_dry_run_noop(self, monkeypatch: Any, capsys: Any) -> None:
        from vcenter.library import _main

        vc = FakeVCenter()
        vc.add_library("lib-1", "iso-lib")
        _fake_lib_session(monkeypatch, vc)
        _main(["create-local", "iso-lib", "--datastore", "datastore-big"])
        assert "no-op" in capsys.readouterr().out

    def test_create_local_submit(self, monkeypatch: Any, capsys: Any) -> None:
        from vcenter.library import _main

        vc = FakeVCenter()
        _fake_lib_session(monkeypatch, vc)
        rc = _main(["create-local", "iso-lib", "--datastore", "datastore-big", "--submit"])
        assert rc == 0
        assert ("POST", "/api/content/local-library") in vc.requests
        assert "DONE" in capsys.readouterr().out

    def test_ro_json_stdout_is_json_only(self, monkeypatch: Any, capsys: Any) -> None:
        from vcenter.library import _main

        _fake_lib_session(monkeypatch, FakeVCenter())
        args = ["create-local", "iso-lib", "--datastore", "datastore-big", "--ro", "--json"]
        assert _main(args) == 0
        assert json.loads(capsys.readouterr().out)["dry_run"] is True

    def test_create_local_json_dry_run(self, monkeypatch: Any, capsys: Any) -> None:
        from vcenter.library import _main

        _fake_lib_session(monkeypatch, FakeVCenter())
        _main(["create-local", "iso-lib", "--datastore", "datastore-big", "--json"])
        data = json.loads(capsys.readouterr().out)  # no DRY RUN prefix pollution
        assert data["dry_run"] is True
        assert data["applied"] is False

    def test_create_local_submit_gating_no_post(self, monkeypatch: Any) -> None:
        """Default (no --submit) must NOT POST a create."""
        from vcenter.library import _main

        vc = FakeVCenter()
        _fake_lib_session(monkeypatch, vc)
        _main(["create-local", "iso-lib", "--datastore", "datastore-big"])
        assert ("POST", "/api/content/local-library") not in vc.requests

    def test_import_item_dry_run_no_mutation(self, monkeypatch: Any, capsys: Any) -> None:
        from vcenter.library import _main

        vc = FakeVCenter()
        vc.add_library("lib-1", "iso-lib")
        _fake_lib_session(monkeypatch, vc)
        _main(["import-item", "iso-lib", "--name", "talos", "--ova", "https://factory/talos.ova"])
        assert "DRY RUN" in capsys.readouterr().out
        assert _mutating_calls(vc) == []

    def test_import_item_dry_run_noop(self, monkeypatch: Any, capsys: Any) -> None:
        """Dry-run import of an already-present cached item prints the no-op preview."""
        from vcenter.library import _main

        vc = FakeVCenter()
        vc.add_library("lib-1", "iso-lib")
        vc.add_item("item-1", "lib-1", "talos", size=4096, cached=True)
        _fake_lib_session(monkeypatch, vc)
        _main(["import-item", "iso-lib", "--name", "talos", "--ova", "https://factory/talos.ova"])
        out = capsys.readouterr().out
        assert "no-op" in out
        assert _mutating_calls(vc) == []

    def test_import_item_submit(self, monkeypatch: Any, capsys: Any) -> None:
        from vcenter.library import _main

        vc = FakeVCenter()
        vc.add_library("lib-1", "iso-lib")
        _fake_lib_session(monkeypatch, vc)
        rc = _main(
            [
                "import-item",
                "iso-lib",
                "--name",
                "talos",
                "--ova",
                "https://factory/talos.ova",
                "--submit",
            ]
        )
        assert rc == 0
        assert "DONE" in capsys.readouterr().out
        assert ("POST", "/api/content/library/item") in vc.requests

    def test_rm_item_submit(self, monkeypatch: Any, capsys: Any) -> None:
        from vcenter.library import _main

        vc = FakeVCenter()
        vc.add_library("lib-1", "L")
        vc.add_item("item-1", "lib-1", "talos")
        _fake_lib_session(monkeypatch, vc)
        monkeypatch.setattr("vcenter.library.run_safety_check", MagicMock())
        _main(["rm-item", "L", "talos", "--submit"])
        assert ("DELETE", "/api/content/library/item/item-1") in vc.requests

    def test_rm_item_submit_denied_by_safety_guard(self, monkeypatch: Any, tmp_path: Any) -> None:
        """An unclassified item with --submit must return exit 4, no DELETE sent."""
        from vcenter.library import _main

        vc = FakeVCenter()
        vc.add_library("lib-1", "L")
        vc.add_item("item-1", "lib-1", "talos")
        _fake_lib_session(monkeypatch, vc)
        cfg = tmp_path / "safety.yaml"
        cfg.write_text("version: 1\nvalidation_test_patterns: []\nowned: {}\n")

        rc = _main(["rm-item", "L", "talos", "--submit", "--safety-config", str(cfg)])

        assert rc == 4
        assert ("DELETE", "/api/content/library/item/item-1") not in vc.requests

    def test_rm_library_dry_run(self, monkeypatch: Any, capsys: Any) -> None:
        from vcenter.library import _main

        vc = FakeVCenter()
        vc.add_library("lib-1", "L")
        _fake_lib_session(monkeypatch, vc)
        _main(["rm-library", "L"])
        assert "DRY RUN" in capsys.readouterr().out
        assert _mutating_calls(vc) == []

    def test_rm_library_submit_denied_by_safety_guard(
        self, monkeypatch: Any, tmp_path: Any
    ) -> None:
        """An unclassified library with --submit must return exit 4, no DELETE sent."""
        from vcenter.library import _main

        vc = FakeVCenter()
        vc.add_library("lib-1", "L")
        _fake_lib_session(monkeypatch, vc)
        cfg = tmp_path / "safety.yaml"
        cfg.write_text("version: 1\nvalidation_test_patterns: []\nowned: {}\n")

        rc = _main(["rm-library", "L", "--submit", "--safety-config", str(cfg)])

        assert rc == 4
        assert _mutating_calls(vc) == []

    def test_ro_preflight_forces_no_mutation(self, monkeypatch: Any, capsys: Any) -> None:
        """--ro preflight on a mutating subcommand disables --submit."""
        from vcenter.library import _main

        vc = FakeVCenter()
        _fake_lib_session(monkeypatch, vc)
        _main(["create-local", "iso-lib", "--datastore", "datastore-big", "--submit", "--ro"])
        out = capsys.readouterr().out
        assert "PREFLIGHT" in out
        assert ("POST", "/api/content/local-library") not in vc.requests

    def test_role_resolution_read_is_ro(self, monkeypatch: Any) -> None:
        """A read action resolves role=ro and submit=False into library_session."""
        from vcenter.library import _main

        captured: dict[str, Any] = {}
        import contextlib

        @contextlib.contextmanager
        def fake(*args: Any, **kwargs: Any):  # noqa: ANN202
            captured["role"] = kwargs.get("role")
            yield _client(FakeVCenter())

        monkeypatch.setattr("vcenter.library.library_session", fake)
        _main(["list"])
        assert captured["role"] == "ro"

    def test_role_resolution_write_is_rw(self, monkeypatch: Any) -> None:
        from vcenter.library import _main

        captured: dict[str, Any] = {}
        import contextlib

        @contextlib.contextmanager
        def fake(*args: Any, **kwargs: Any):  # noqa: ANN202
            captured["role"] = kwargs.get("role")
            yield _client(FakeVCenter())

        monkeypatch.setattr("vcenter.library.library_session", fake)
        _main(["create-local", "L", "--datastore", "datastore-big"])
        assert captured["role"] == "rw"

    def test_ro_preflight_passes_ro_role_to_session(self, monkeypatch: Any, capsys: Any) -> None:
        """--ro --submit on a mutating subcommand opens the session as role=ro
        (the preflight connects read-only), not just 'no POST issued'."""
        from vcenter.library import _main

        captured: dict[str, Any] = {}
        import contextlib

        @contextlib.contextmanager
        def fake(*args: Any, **kwargs: Any):  # noqa: ANN202
            captured["role"] = kwargs.get("role")
            yield _client(FakeVCenter())

        monkeypatch.setattr("vcenter.library.library_session", fake)
        _main(["create-local", "iso-lib", "--datastore", "datastore-big", "--submit", "--ro"])
        assert captured["role"] == "ro"

    def test_auth_failure_propagates(self, monkeypatch: Any) -> None:
        """A login failure inside the session surfaces as LibraryError."""
        import contextlib

        from vcenter.library import _main

        @contextlib.contextmanager
        def fake(*args: Any, **kwargs: Any):  # noqa: ANN202
            vc = FakeVCenter()
            vc.login_status = 401
            http = httpx.Client(
                base_url="https://vc.test", transport=httpx.MockTransport(vc.handler)
            )
            c = LibraryClient(http)
            c.login("ro@vsphere.local", "wrong")  # raises
            yield c

        monkeypatch.setattr("vcenter.library.library_session", fake)
        with pytest.raises(LibraryError):
            _main(["list"])


class TestImportLeavesNoOrphan:
    """A failed import removes the item it created, never one that was there before."""

    @staticmethod
    def _vc() -> FakeVCenter:
        vc = FakeVCenter()
        vc.add_library("lib-1", "iso-lib")
        return vc

    @pytest.mark.parametrize("fail", ["update-session", "add-file"])
    def test_orphan_removed_when_a_later_step_fails(self, fail: str) -> None:
        vc = self._vc()
        if fail == "update-session":
            vc.overrides["update-session"] = _resp(400, {"error_type": "INVALID_ARGUMENT"})
        else:
            vc.add_file_status = 400
        with pytest.raises(LibraryError):
            import_item(_client(vc), "iso-lib", "talos", "https://factory/talos.ova", submit=True)
        assert vc.items == {}

    def test_orphan_reimport_failure_keeps_the_existing_item(self) -> None:
        vc = self._vc()
        vc.add_item("item-1", "lib-1", "talos", size=0, cached=False)
        vc.add_file_status = 400
        with pytest.raises(LibraryError):
            import_item(_client(vc), "iso-lib", "talos", "https://factory/talos.ova", submit=True)
        assert list(vc.items) == ["item-1"]

    def test_orphan_cleanup_failure_keeps_the_original_error(self, caplog: Any) -> None:
        vc = self._vc()
        vc.add_file_status = 400
        client = _client(vc)

        def _boom(item_id: str) -> None:
            raise LibraryError("delete refused")

        client.delete_item = _boom
        with caplog.at_level("WARNING"), pytest.raises(LibraryError, match="bad file spec"):
            import_item(client, "iso-lib", "talos", "https://factory/talos.ova", submit=True)
        assert any("delete refused" in rec.getMessage() for rec in caplog.records)
