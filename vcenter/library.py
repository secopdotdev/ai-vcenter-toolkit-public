"""vCenter Content Library management — REST-over-httpx, STAGE → PAUSE → SUBMIT.

Content Library is a REST-only service (the vSphere Automation API, rooted at
``/api/content/...``); there is no pyVmomi managed object for it. This module
therefore mirrors :mod:`vcenter.backup`'s httpx session pattern (``POST
/api/session`` → ``vmware-api-session-id`` header → TLS/timeout from config)
rather than using ``vcenter_session``/pyVmomi.

Operations
----------
Read-only (role ``ro`` default, no submit gate):
  list_libraries   — GET /api/content/library
  get_library      — GET /api/content/library/{id}   (resolved by name)
  list_items       — GET /api/content/library/item?library_id={id}
  get_item         — GET /api/content/library/item/{id} (resolved by name)

Mutating (role ``rw`` default, ``--ro`` preflight, STAGE → PAUSE → SUBMIT):
  create_local_library — POST /api/content/local-library      (idempotent by name)
  import_item          — create item + update-session upload    (idempotent; re-imports orphans)
  remove_item          — DELETE /api/content/library/item/{id}
  remove_library       — DELETE /api/content/local-library/{id}

``import_item`` supports BOTH a remote URL (PULL — the vCenter fetches it) and a
local file (PUSH — the client streams the bytes). A vCenter that cannot reach a URL
needs the local-file import.

Import and create request bodies follow the documented API shape and have not been
tested against every vCenter version.

Privileges (rw role): ContentLibrary.CreateLocalLibrary / DeleteLocalLibrary /
AddLibraryItem / UpdateLibraryItem / DeleteLibraryItem / UpdateSession /
ReadStorage / ImportStorage (see vcenter/rbac.py).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

from vcenter.cli import (
    add_output_flags,
    add_role_flags,
    configure_logging,
    emit,
    is_ro_preflight,
    resolve_role,
)
from vcenter.client import build_ssl_context
from vcenter.config import Role, Settings, load_settings
from vcenter.creds import require_password
from vcenter.safety import ApprovalRequiredError, OffLimitsError, add_safety_flags, run_safety_check

logger = logging.getLogger(__name__)
logging.Formatter.converter = time.gmtime  # UTC timestamps everywhere

# Read subcommands connect ro; mutating subcommands default to rw.
_READ_ACTIONS = frozenset({"list", "info", "list-items", "item-info"})
_WRITE_ACTIONS = frozenset({"create-local", "import-item", "rm-item", "rm-library"})


# ---------------------------------------------------------------------------
# Wire-shape helpers
# ---------------------------------------------------------------------------


def _extract_id(resp: Any) -> str:
    """Normalise a create-response into a bare ID string.

    The modern ``/api/content/...`` surface returns a created resource's ID as a
    bare JSON string, but defensive handling is cheap: real vCenter (or a future
    surface change) may instead return ``{"id": "..."}`` or ``{"value": "..."}``.
    Returns *resp* unchanged when it is already a ``str``; otherwise pulls ``id``
    then ``value`` from a mapping, falling back to ``str(resp)``.
    """
    if isinstance(resp, str):
        return resp
    if isinstance(resp, dict):
        return str(resp.get("id") or resp.get("value") or resp)
    return str(resp)


# ---------------------------------------------------------------------------
# LibraryError
# ---------------------------------------------------------------------------


class LibraryError(ValueError):
    """Raised when the Content Library REST API returns a non-2xx response.

    Carries the structured ``error_type`` (or ``None``) and a human message built
    from ``messages[].default_message``. Secret values are never interpolated.
    Mirrors :class:`vcenter.backup.ApplianceError`.
    """

    def __init__(self, message: str, *, error_type: str | None = None) -> None:
        super().__init__(message)
        self.error_type: str | None = error_type

    @classmethod
    def from_response(cls, response: httpx.Response) -> LibraryError:
        """Build a ``LibraryError`` from an error response (best-effort parse)."""
        error_type: str | None = None
        try:
            body = response.json()
        except ValueError:  # not JSON, or not decodable
            body = None

        if isinstance(body, dict):
            error_type = body.get("error_type") or None
            raw = body.get("messages")
            if isinstance(raw, list):
                parts = [
                    m.get("default_message", "")
                    for m in raw
                    if isinstance(m, dict) and m.get("default_message")
                ]
                message = (
                    "; ".join(parts)
                    if parts
                    else f"HTTP {response.status_code} {response.reason_phrase}"
                )
            else:
                message = f"HTTP {response.status_code} {response.reason_phrase}"
        else:
            message = f"HTTP {response.status_code} {response.reason_phrase}"
        return cls(message, error_type=error_type)


# ---------------------------------------------------------------------------
# Result dataclasses (frozen)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Library:
    """A content library summary."""

    id: str
    name: str
    type: str  # "LOCAL" | "SUBSCRIBED"


@dataclass(frozen=True)
class LibraryItem:
    """A library item summary."""

    id: str
    name: str
    type: str  # e.g. "ovf"
    size: int
    cached: bool


@dataclass(frozen=True)
class CreateLibraryResult:
    """Outcome of create_local_library() — dry-run or live."""

    dry_run: bool
    action: str  # "no-op" | "create"
    name: str
    datastore: str
    library_id: str | None
    applied: bool


@dataclass(frozen=True)
class ImportItemResult:
    """Outcome of import_item() — dry-run or live."""

    dry_run: bool
    action: str  # "no-op" | "create" | "reimport"
    library: str
    item: str
    source: str
    source_type: str  # "PULL" | "PUSH"
    item_id: str | None
    applied: bool


@dataclass(frozen=True)
class RemoveResult:
    """Outcome of remove_item()/remove_library() — dry-run or live."""

    dry_run: bool
    action: str  # "rm-item" | "rm-library"
    target: str
    target_id: str | None
    applied: bool


# ---------------------------------------------------------------------------
# LibraryClient — thin httpx wrapper for the Content Library REST API
# ---------------------------------------------------------------------------


class LibraryClient:
    """httpx wrapper for the vSphere Content Library REST API (``/api/content``).

    Construct with a pre-built ``httpx.Client`` (carrying base_url + TLS), call
    :meth:`login` before any other method and :meth:`logout` when done — or use
    :func:`library_session`. All requests funnel through :meth:`_request`, which
    maps non-2xx responses to :class:`LibraryError`.
    """

    def __init__(self, http: httpx.Client) -> None:
        self._http = http
        self._token: str | None = None

    # -- internal -----------------------------------------------------------

    def _request(self, method: str, path: str, **kw: Any) -> Any:
        """Send *method* + *path*; raise ``LibraryError`` on non-2xx.

        Returns the parsed JSON body, or ``None`` for 204 / empty bodies.
        """
        response = self._http.request(method, path, **kw)
        if response.is_error:
            raise LibraryError.from_response(response)
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    # -- session lifecycle --------------------------------------------------

    def login(self, user: str, password: str) -> None:
        """Authenticate (Basic) and store the session token header.

        ``POST /api/session`` returns the token as a JSON string literal; it is
        stored as the ``vmware-api-session-id`` header for all later calls. Basic
        credentials are sent only on this request.
        """
        token: str = self._request("POST", "/api/session", auth=httpx.BasicAuth(user, password))
        self._token = token
        self._http.headers["vmware-api-session-id"] = token

    def logout(self) -> None:
        """Delete the server-side session (best-effort); clear the token header."""
        try:
            self._request("DELETE", "/api/session")
        except Exception:  # noqa: BLE001, S110  # best-effort teardown
            logger.debug("logout DELETE failed (suppressed — best-effort teardown)")
        finally:
            self._http.headers.pop("vmware-api-session-id", None)
            self._token = None

    # -- library reads ------------------------------------------------------

    def list_library_ids(self) -> list[str]:
        """All library IDs — ``GET /api/content/library``."""
        result: list[str] = self._request("GET", "/api/content/library")
        return list(result or [])

    def get_library_model(self, library_id: str) -> dict[str, Any]:
        """One library's ``LibraryModel`` — ``GET /api/content/library/{id}``."""
        result: dict[str, Any] = self._request("GET", f"/api/content/library/{library_id}")
        return result

    def list_libraries(self) -> list[Library]:
        """Resolve every library ID to a :class:`Library` summary."""
        libs: list[Library] = []
        for lib_id in self.list_library_ids():
            model = self.get_library_model(lib_id)
            libs.append(
                Library(
                    id=lib_id,
                    name=str(model.get("name", "")),
                    type=str(model.get("type", "")),
                )
            )
        return libs

    def find_library_by_name(self, name: str) -> Library | None:
        """First library whose ``name`` matches *name*, else ``None``."""
        for lib in self.list_libraries():
            if lib.name == name:
                return lib
        return None

    # -- item reads ---------------------------------------------------------

    def list_item_ids(self, library_id: str) -> list[str]:
        """Item IDs in a library — ``GET /api/content/library/item?library_id=``."""
        result: list[str] = self._request(
            "GET", "/api/content/library/item", params={"library_id": library_id}
        )
        return list(result or [])

    def get_item_model(self, item_id: str) -> dict[str, Any]:
        """One item's ``ItemModel`` — ``GET /api/content/library/item/{id}``."""
        result: dict[str, Any] = self._request("GET", f"/api/content/library/item/{item_id}")
        return result

    def list_items(self, library_id: str) -> list[LibraryItem]:
        """Resolve every item ID in a library to a :class:`LibraryItem`."""
        items: list[LibraryItem] = []
        for item_id in self.list_item_ids(library_id):
            items.append(self._item_from_model(item_id, self.get_item_model(item_id)))
        return items

    @staticmethod
    def _item_from_model(item_id: str, model: dict[str, Any]) -> LibraryItem:
        size = model.get("size")
        return LibraryItem(
            id=item_id,
            name=str(model.get("name", "")),
            type=str(model.get("type", "")),
            size=int(size) if size is not None else 0,
            cached=bool(model.get("cached", False)),
        )

    def find_item_by_name(self, library_id: str, name: str) -> LibraryItem | None:
        """First item in *library_id* whose ``name`` matches, else ``None``."""
        for item in self.list_items(library_id):
            if item.name == name:
                return item
        return None

    # -- datastore lookup (for create-local backing) ------------------------

    def resolve_datastore_id(self, name: str) -> str:
        """Resolve a datastore display name to its MoRef.

        ``GET /api/vcenter/datastore?names={name}`` → ``[{datastore, name, ...}]``.
        Raises ``LibraryError`` if no datastore matches.
        """
        result: list[dict[str, Any]] = self._request(
            "GET", "/api/vcenter/datastore", params={"names": name}
        )
        for ds in result or []:
            if ds.get("name") == name:
                return str(ds["datastore"])
        raise LibraryError(f"Datastore {name!r} not found in vCenter inventory.")

    # -- mutations ----------------------------------------------------------

    def create_local_library(self, name: str, datastore_id: str) -> str:
        """Create a local library backed by *datastore_id*; return its ID.

        ``POST /api/content/local-library`` with a ``client_token`` for safe
        retries (the caller has already checked existence-by-name for idempotency).
        """
        spec = {
            "name": name,
            "type": "LOCAL",
            "storage_backings": [{"type": "DATASTORE", "datastore_id": datastore_id}],
        }
        # The per-call client_token only deduplicates a network-level RETRY of
        # THIS request; it grants no cross-call idempotency. Operator-level
        # idempotency is the by-name list-then-create in create_local_library()
        # (there is a benign single-operator TOCTOU window between the list and
        # the create — acceptable for this toolkit).
        token = str(uuid.uuid4())
        result = self._request(
            "POST",
            "/api/content/local-library",
            params={"client_token": token},
            json=spec,
        )
        return _extract_id(result)

    def delete_local_library(self, library_id: str) -> None:
        """``DELETE /api/content/local-library/{id}`` (async cache purge)."""
        self._request("DELETE", f"/api/content/local-library/{library_id}")

    def create_item(self, library_id: str, name: str, item_type: str = "ovf") -> str:
        """Create an empty library item; return its ID.

        ``POST /api/content/library/item`` body = ``ItemModel`` (library_id, name,
        type). OVF/OVA packages require ``type="ovf"``.
        """
        # Modern /api/... surface flattens the single-spec body to top-level
        # fields (per the official add-file curl example), unlike legacy /rest/...
        # which wrapped it.
        spec = {"library_id": library_id, "name": name, "type": item_type}
        result = self._request("POST", "/api/content/library/item", json=spec)
        return _extract_id(result)

    def delete_item(self, item_id: str) -> None:
        """``DELETE /api/content/library/item/{id}`` (async content removal)."""
        self._request("DELETE", f"/api/content/library/item/{item_id}")

    def create_update_session(self, item_id: str) -> str:
        """Open an update session on an item; return its ID.

        ``POST /api/content/library/item/update-session`` body carries the
        ``library_item_id`` at the TOP LEVEL (modern ``/api/...`` surface), NOT
        wrapped as ``{"create_spec": {...}}`` — that wrapped form is the
        deprecated ``/rest/com/vmware/content/...`` convention. The modern surface
        flattens single-spec bodies (corroborated by the official ``?action=fail``
        curl sending ``{"client_error_message": ...}`` unwrapped and the add-file
        curl example).
        """
        spec = {"library_item_id": item_id}
        result = self._request(
            "POST",
            "/api/content/library/item/update-session",
            json=spec,
        )
        return _extract_id(result)

    def add_file_pull(self, session_id: str, name: str, uri: str) -> dict[str, Any]:
        """Add a file to a session via PULL (server fetches *uri*).

        ``POST .../update-session/{id}/file`` with ``source_type=PULL`` and a
        ``source_endpoint.uri``. Used for URL/datastore imports.
        """
        spec = {
            "name": name,
            "source_type": "PULL",
            "source_endpoint": {"uri": uri},
        }
        result: dict[str, Any] = self._request(
            "POST",
            f"/api/content/library/item/update-session/{session_id}/file",
            json=spec,
        )
        return result

    def add_file_push(self, session_id: str, name: str) -> str:
        """Add a file to a session via PUSH; return the client upload URI.

        ``POST .../update-session/{id}/file`` with ``source_type=PUSH``. The
        response carries ``upload_endpoint.uri`` to which the client PUTs bytes.
        """
        spec = {"name": name, "source_type": "PUSH"}
        result: dict[str, Any] = self._request(
            "POST",
            f"/api/content/library/item/update-session/{session_id}/file",
            json=spec,
        )
        upload = result.get("upload_endpoint") or {}
        uri = upload.get("uri")
        if not uri:
            raise LibraryError(f"PUSH add-file for {name!r} returned no upload_endpoint.uri.")
        return str(uri)

    def upload_file(self, upload_uri: str, file_path: Path) -> None:
        """Stream *file_path* bytes to the session's PUSH ``upload_uri`` (PUT).

        SSRF guard: the server-returned ``upload_uri`` must live on the SAME host
        (``netloc``) as our authenticated base URL, so a malicious/compromised
        response cannot redirect the byte stream (and any forwarded session token)
        to an attacker-controlled host.
        """
        if urlparse(upload_uri).netloc != urlparse(str(self._http.base_url)).netloc:
            raise LibraryError(
                f"Refusing PUSH upload to cross-host URI {upload_uri!r} "
                f"(expected host {urlparse(str(self._http.base_url)).netloc!r})."
            )
        with file_path.open("rb") as fh:
            response = self._http.request("PUT", upload_uri, content=fh)
        if response.is_error:
            raise LibraryError.from_response(response)

    def complete_update_session(self, session_id: str) -> None:
        """``POST .../update-session/{id}?action=complete`` then best-effort delete."""
        self._request(
            "POST",
            f"/api/content/library/item/update-session/{session_id}",
            params={"action": "complete"},
        )
        try:
            self._request("DELETE", f"/api/content/library/item/update-session/{session_id}")
        except Exception:  # noqa: BLE001, S110  # best-effort cleanup
            logger.debug("update-session delete failed (suppressed — best-effort)")

    def fail_update_session(self, session_id: str) -> None:
        """Best-effort ``?action=fail`` + delete a session after an import error."""
        try:
            self._request(
                "POST",
                f"/api/content/library/item/update-session/{session_id}",
                params={"action": "fail"},
            )
            self._request("DELETE", f"/api/content/library/item/update-session/{session_id}")
        except Exception:  # noqa: BLE001, S110  # best-effort teardown
            logger.debug("update-session fail/delete failed (suppressed)")


# ---------------------------------------------------------------------------
# library_session context manager
# ---------------------------------------------------------------------------


@contextmanager
def library_session(
    settings: Settings | None = None, *, role: Role = "ro"
) -> Iterator[LibraryClient]:
    """Open an authenticated Content Library REST session as *role*.

    Mirrors :func:`vcenter.backup.appliance_session`: TLS context + timeouts from
    config, login as the role's UPN, yield the client, unconditionally logout +
    close on exit. Reads use ``role="ro"``; mutations use ``role="rw"``.
    """
    resolved = settings or load_settings()
    password = require_password(resolved, role)
    upn = resolved.user_for_role(role)
    ssl_context = build_ssl_context(resolved)

    http = httpx.Client(
        base_url=f"https://{resolved.host}:{resolved.port}",
        verify=ssl_context,
        # read = per-chunk response wait (long for slow PULL server-side fetches);
        # write = per-chunk request send — raised for large OVA PUSH uploads (the
        # streamed PUT bytes flow on the WRITE timeout, not read). 30s connect.
        timeout=httpx.Timeout(30.0, read=600.0, write=600.0),
    )
    client = LibraryClient(http)
    try:
        client.login(upn, password)
        yield client
    finally:
        client.logout()
        http.close()


# ---------------------------------------------------------------------------
# Source classification (URL PULL vs local-file PUSH)
# ---------------------------------------------------------------------------


def classify_source(source: str) -> Literal["PULL", "PUSH"]:
    """Return ``"PULL"`` for an http(s) URL, ``"PUSH"`` for a local path.

    A value with an ``http``/``https`` scheme is fetched by the vCenter (PULL).
    Anything else is treated as a local filesystem path streamed by the client
    (PUSH) — a vCenter may be unable to reach a URL, so local files must be supported.
    """
    parsed = urlparse(source)
    if parsed.scheme in ("http", "https"):
        return "PULL"
    return "PUSH"


# ---------------------------------------------------------------------------
# Read operations (pure — take a LibraryClient)
# ---------------------------------------------------------------------------


def list_libraries(client: LibraryClient) -> list[Library]:
    """List all content libraries."""
    return client.list_libraries()


def get_library(client: LibraryClient, name: str) -> Library:
    """Resolve a library by name; raise ``LibraryError`` if absent."""
    lib = client.find_library_by_name(name)
    if lib is None:
        raise LibraryError(f"Library {name!r} not found.")
    return lib


def list_items(client: LibraryClient, library: str) -> list[LibraryItem]:
    """List items in the named library."""
    lib = get_library(client, library)
    return client.list_items(lib.id)


def get_item(client: LibraryClient, library: str, item: str) -> LibraryItem:
    """Resolve an item by name within a library; raise if absent."""
    lib = get_library(client, library)
    found = client.find_item_by_name(lib.id, item)
    if found is None:
        raise LibraryError(f"Item {item!r} not found in library {library!r}.")
    return found


# ---------------------------------------------------------------------------
# Mutating operations — STAGE → PAUSE → SUBMIT (idempotent)
# ---------------------------------------------------------------------------


def create_local_library(
    client: LibraryClient,
    name: str,
    datastore: str,
    *,
    submit: bool = False,
) -> CreateLibraryResult:
    """Create a local library *name* backed by *datastore* (idempotent by name).

    If a library called *name* already exists → ``no-op``. Otherwise, on
    ``submit`` resolve the datastore to its MoRef and POST the create. The
    datastore is resolved in BOTH modes so a dry-run still validates it exists.
    """
    existing = client.find_library_by_name(name)
    if existing is not None:
        return CreateLibraryResult(
            dry_run=not submit,
            action="no-op",
            name=name,
            datastore=datastore,
            library_id=existing.id,
            applied=False,
        )

    # Validate the datastore in both modes (fail fast, real preview).
    datastore_id = client.resolve_datastore_id(datastore)

    if not submit:
        return CreateLibraryResult(
            dry_run=True,
            action="create",
            name=name,
            datastore=datastore,
            library_id=None,
            applied=False,
        )

    library_id = client.create_local_library(name, datastore_id)
    logger.info("Local library %r created (id=%s).", name, library_id)
    return CreateLibraryResult(
        dry_run=False,
        action="create",
        name=name,
        datastore=datastore,
        library_id=library_id,
        applied=True,
    )


def _is_orphan(item: LibraryItem) -> bool:
    """True if an item exists but has no cached content (0-byte / not cached).

    Such an item is re-imported.
    """
    return (not item.cached) or item.size == 0


def _discard_item(client: LibraryClient, item_id: str) -> None:
    """Best-effort delete of an item a failed import created; never masks that failure."""
    try:
        client.delete_item(item_id)
    except Exception as exc:  # noqa: BLE001 -- the import error is the one to raise
        logger.warning("Could not delete the empty library item %s: %s", item_id, exc)


def import_item(
    client: LibraryClient,
    library: str,
    name: str,
    source: str,
    *,
    submit: bool = False,
) -> ImportItemResult:
    """Import an OVA/OVF into *library* as item *name* (idempotent).

    - Item absent → ``create``: new item + update-session import.
    - Item present but orphaned (0-byte / not cached) → ``reimport`` into it.
    - Item present and cached → ``no-op``.

    *source* may be a URL (PULL — vCenter fetches it) or a local file path
    (PUSH — client streams the bytes). The branch is chosen by
    :func:`classify_source`.
    """
    source_type = classify_source(source)
    lib = get_library(client, library)
    existing = client.find_item_by_name(lib.id, name)

    if existing is not None and not _is_orphan(existing):
        return ImportItemResult(
            dry_run=not submit,
            action="no-op",
            library=library,
            item=name,
            source=source,
            source_type=source_type,
            item_id=existing.id,
            applied=False,
        )

    action = "reimport" if existing is not None else "create"

    # Validate a PUSH source file exists in both modes (fail fast, real preview).
    if source_type == "PUSH":
        src_path = Path(source)
        if not src_path.is_file():
            raise LibraryError(f"Local OVA file not found: {source!r}.")

    if not submit:
        return ImportItemResult(
            dry_run=True,
            action=action,
            library=library,
            item=name,
            source=source,
            source_type=source_type,
            item_id=existing.id if existing is not None else None,
            applied=False,
        )

    if source_type == "PULL":
        # Derive the on-disk file name from the URL path; a factory URL with no
        # usable trailing filename (e.g. "https://factory/" or a path ending in a
        # slash) yields "" — fall back to the item --name so the add-file spec is
        # never sent an empty name.
        file_name = Path(urlparse(source).path).name or name
    else:
        file_name = Path(source).name
    item_id = existing.id if existing is not None else None
    session_id: str | None = None
    try:
        if item_id is None:
            item_id = client.create_item(lib.id, name)
        session_id = client.create_update_session(item_id)
        if source_type == "PULL":
            client.add_file_pull(session_id, file_name, source)
        else:
            upload_uri = client.add_file_push(session_id, file_name)
            client.upload_file(upload_uri, Path(source))
        client.complete_update_session(session_id)
    except Exception:
        if session_id is not None:
            client.fail_update_session(session_id)
        # Only an item this call created; a re-imported one was there before.
        if existing is None and item_id is not None:
            _discard_item(client, item_id)
        raise

    logger.info("Imported %r into library %r (item=%s, %s).", name, library, item_id, source_type)
    return ImportItemResult(
        dry_run=False,
        action=action,
        library=library,
        item=name,
        source=source,
        source_type=source_type,
        item_id=item_id,
        applied=True,
    )


def remove_item(
    client: LibraryClient,
    library: str,
    item: str,
    *,
    submit: bool = False,
) -> RemoveResult:
    """Delete *item* from *library* (STAGE → PAUSE → SUBMIT)."""
    target = get_item(client, library, item)
    if not submit:
        return RemoveResult(
            dry_run=True,
            action="rm-item",
            target=item,
            target_id=target.id,
            applied=False,
        )
    client.delete_item(target.id)
    logger.info("Removed item %r (id=%s) from library %r.", item, target.id, library)
    return RemoveResult(
        dry_run=False,
        action="rm-item",
        target=item,
        target_id=target.id,
        applied=True,
    )


def remove_library(
    client: LibraryClient,
    name: str,
    *,
    submit: bool = False,
) -> RemoveResult:
    """Delete the local library *name* (STAGE → PAUSE → SUBMIT)."""
    target = get_library(client, name)
    if not submit:
        return RemoveResult(
            dry_run=True,
            action="rm-library",
            target=name,
            target_id=target.id,
            applied=False,
        )
    client.delete_local_library(target.id)
    logger.info("Removed local library %r (id=%s).", name, target.id)
    return RemoveResult(
        dry_run=False,
        action="rm-library",
        target=name,
        target_id=target.id,
        applied=True,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vcenter.library",
        description="Manage vCenter Content Libraries (dry-run by default).",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    # -- reads (ro; no submit gate, --json only) ----------------------------
    p_list = sub.add_parser("list", help="List all content libraries.")
    add_output_flags_read(p_list)
    add_role_flags(p_list, default_role="ro", include_preflight=False)

    p_info = sub.add_parser("info", help="Show a library's detail.")
    p_info.add_argument("library", help="Library name.")
    add_output_flags_read(p_info)
    add_role_flags(p_info, default_role="ro", include_preflight=False)

    p_li = sub.add_parser("list-items", help="List items in a library.")
    p_li.add_argument("library", help="Library name.")
    add_output_flags_read(p_li)
    add_role_flags(p_li, default_role="ro", include_preflight=False)

    p_ii = sub.add_parser("item-info", help="Show a library item's detail.")
    p_ii.add_argument("library", help="Library name.")
    p_ii.add_argument("item", help="Item name.")
    add_output_flags_read(p_ii)
    add_role_flags(p_ii, default_role="ro", include_preflight=False)

    # -- mutations (rw default; --submit + --ro preflight) ------------------
    p_cl = sub.add_parser("create-local", help="Create a local library (idempotent).")
    p_cl.add_argument("name", help="New library name.")
    p_cl.add_argument("--datastore", required=True, help="Backing datastore name.")
    add_output_flags(p_cl)
    add_role_flags(p_cl, default_role="rw")

    p_imp = sub.add_parser(
        "import-item", help="Import an OVA/OVF item from a URL or local file (idempotent)."
    )
    p_imp.add_argument("library", help="Target library name.")
    p_imp.add_argument("--name", required=True, help="Item name.")
    p_imp.add_argument("--ova", required=True, help="OVA source: a URL or a local file path.")
    add_output_flags(p_imp)
    add_role_flags(p_imp, default_role="rw")

    p_ri = sub.add_parser("rm-item", help="Delete an item from a library.")
    p_ri.add_argument("library", help="Library name.")
    p_ri.add_argument("item", help="Item name.")
    add_output_flags(p_ri)
    add_safety_flags(p_ri)
    add_role_flags(p_ri, default_role="rw")

    p_rl = sub.add_parser("rm-library", help="Delete a local library.")
    p_rl.add_argument("name", help="Library name.")
    add_output_flags(p_rl)
    add_safety_flags(p_rl)
    add_role_flags(p_rl, default_role="rw")

    return parser


def add_output_flags_read(parser: argparse.ArgumentParser) -> None:
    """Read subcommands take only ``--json`` (no ``--submit`` — they never mutate)."""
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit a machine-readable JSON object instead of a human-readable line.",
    )


def _human_read(action: str, payload: Any) -> str:
    """Pre-render the human line for a read action."""
    if action == "list":
        libs: list[Library] = payload
        if not libs:
            return "(no content libraries)"
        return "\n".join(f"{lib.name}  [{lib.type}]  id={lib.id}" for lib in libs)
    if action == "info":
        lib2: Library = payload
        return f"{lib2.name}  [{lib2.type}]  id={lib2.id}"
    if action == "list-items":
        items: list[LibraryItem] = payload
        if not items:
            return "(no items)"
        return "\n".join(
            f"{it.name}  [{it.type}]  size={it.size}  cached={it.cached}  id={it.id}"
            for it in items
        )
    # item-info
    it2: LibraryItem = payload
    return f"{it2.name}  [{it2.type}]  size={it2.size}  cached={it2.cached}  id={it2.id}"


def _emit_read(action: str, payload: Any, *, as_json: bool) -> None:
    """Emit a read result as JSON (list/obj) or the human line."""
    if as_json:
        import json

        if isinstance(payload, list):
            from dataclasses import asdict

            print(json.dumps([asdict(p) for p in payload], sort_keys=True))
        else:
            emit(payload, as_json=True, human="")
    else:
        print(_human_read(action, payload))


def _print_dry_run(result: Any) -> None:
    """Print the STAGE → PAUSE preview for a mutating dry-run result."""
    if isinstance(result, CreateLibraryResult):
        if result.action == "no-op":
            print(
                f"[DRY RUN] create-local '{result.name}' — already exists "
                f"(id={result.library_id}); no-op."
            )
        else:
            print(
                f"[DRY RUN] create-local '{result.name}' on datastore "
                f"'{result.datastore}'\nPass --submit to execute."
            )
    elif isinstance(result, ImportItemResult):
        if result.action == "no-op":
            print(
                f"[DRY RUN] import-item '{result.item}' into '{result.library}' — "
                f"already present and cached (id={result.item_id}); no-op."
            )
        else:
            print(
                f"[DRY RUN] import-item '{result.item}' into '{result.library}' "
                f"({result.action}, {result.source_type}) from '{result.source}'\n"
                "Pass --submit to execute."
            )
    elif isinstance(result, RemoveResult):
        print(
            f"[DRY RUN] {result.action} '{result.target}' (id={result.target_id})\n"
            "Pass --submit to execute."
        )


def _human_mutation(result: Any) -> str:
    """Pre-render the human result line for a mutating action."""
    tag = "[DRY RUN]" if result.dry_run else "[DONE]"
    if isinstance(result, CreateLibraryResult):
        return (
            f"{tag} create-local name={result.name} datastore={result.datastore} "
            f"action={result.action} library_id={result.library_id} applied={result.applied}"
        )
    if isinstance(result, ImportItemResult):
        return (
            f"{tag} import-item library={result.library} item={result.item} "
            f"action={result.action} source_type={result.source_type} "
            f"item_id={result.item_id} applied={result.applied}"
        )
    return (
        f"{tag} {result.action} target={result.target} "
        f"target_id={result.target_id} applied={result.applied}"
    )


def _main(argv: list[str] | None = None) -> int:
    from vcenter.config import load_env_config

    load_env_config()
    configure_logging()
    parser = _build_parser()
    args = parser.parse_args(argv)
    action: str = args.action
    as_json: bool = getattr(args, "as_json", False)

    if action in _READ_ACTIONS:
        role: Role = resolve_role(args, "ro")
        submit = False
    else:
        role = resolve_role(args, "rw")
        submit = bool(getattr(args, "submit", False)) and not is_ro_preflight(args)
        if is_ro_preflight(args) and not as_json:
            print("[PREFLIGHT] read-only validation (role=ro, no mutation)")

    # Safety guard — preview disposition on dry-run; enforce on --submit.
    # "rm-library" discards every item in it (the largest blast radius this
    # module has) and "rm-item" is a genuinely destructive single-item delete;
    # both are gated. "create-local"/"import-item" only add content (nothing
    # existing is discarded), so neither is gated. classify() keys on VM
    # display names, so a library/item name is necessarily unclassified and
    # denies fail-closed unless explicitly owned (same limitation as
    # snapshot's guarded actions).
    if action in ("rm-library", "rm-item"):
        target = args.name if action == "rm-library" else args.item
        try:
            run_safety_check(
                target,
                action,
                safety_config_path=args.safety_config,
                approved=args.approve,
                submit=submit,
                as_json=as_json,
            )
        except ApprovalRequiredError as exc:
            print(f"[SAFETY DENIED] {exc}", file=sys.stderr)
            return 3
        except OffLimitsError as exc:
            print(f"[SAFETY DENIED] {exc}", file=sys.stderr)
            return 4

    with library_session(role=role) as client:
        if action == "list":
            payload: Any = list_libraries(client)
        elif action == "info":
            payload = get_library(client, args.library)
        elif action == "list-items":
            payload = list_items(client, args.library)
        elif action == "item-info":
            payload = get_item(client, args.library, args.item)
        elif action == "create-local":
            payload = create_local_library(client, args.name, args.datastore, submit=submit)
        elif action == "import-item":
            payload = import_item(client, args.library, args.name, args.ova, submit=submit)
        elif action == "rm-item":
            payload = remove_item(client, args.library, args.item, submit=submit)
        else:  # rm-library
            payload = remove_library(client, args.name, submit=submit)

    if action in _READ_ACTIONS:
        _emit_read(action, payload, as_json=as_json)
        return 0

    # mutating: STAGE → PAUSE preview (human, dry-run only), then result line.
    if payload.dry_run and not as_json:
        _print_dry_run(payload)
    emit(payload, as_json=as_json, human=_human_mutation(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
