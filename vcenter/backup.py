"""vCenter file-based backup — request model, secrets holder, REST client, and session.

Building blocks: ``LocationType``, ``BackupSecrets``, ``BackupRequest``.
REST wrapper (httpx): ``ApplianceError``, ``ApplianceClient``, ``appliance_session``.
Orchestration: ``load_backup_secrets``, ``BackupResult``, ``backup``
(STAGE → PAUSE → SUBMIT).
Observability: the local job manifest (``backup history`` and its retention).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    ValidationError,
    field_validator,
    model_validator,
)

from vcenter.client import build_ssl_context
from vcenter.config import Settings, load_env_config, load_settings

logger = logging.getLogger(__name__)
logging.Formatter.converter = time.gmtime  # UTC timestamps everywhere

# Monkeypatchable sleep for tests (vcenter.backup._sleep)
_sleep = time.sleep

#: Local record of submitted jobs, relative to the working directory.
DEFAULT_HISTORY_FILE = Path(".vcenter-backup-history.json")


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _redact(location: str) -> str:
    """Drop any ``user:password@`` from a destination URL before it is stored or logged."""
    parts = urlsplit(location)
    if "@" not in parts.netloc:
        return location
    return urlunsplit(parts._replace(netloc=parts.netloc.rpartition("@")[2]))


# ---------------------------------------------------------------------------
# LocationType
# ---------------------------------------------------------------------------


class LocationType(str, Enum):  # noqa: UP042
    """Backup destination protocol, exactly matching the vCenter REST API values."""

    FTP = "FTP"
    FTPS = "FTPS"
    HTTP = "HTTP"
    HTTPS = "HTTPS"
    NFS = "NFS"
    SCP = "SCP"
    SFTP = "SFTP"
    SMB = "SMB"


# ---------------------------------------------------------------------------
# BackupSecrets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BackupSecrets:
    """Frozen holder for optional backup credentials.

    All fields default to None.  Pass non-None/non-empty values for any
    credential that the target location requires; BackupRequest.to_payload()
    will include them only when present.
    """

    backup_password: str | None = None
    location_user: str | None = None
    location_password: str | None = None

    def __repr__(self) -> str:
        """Mask credential VALUES so a stray ``%r`` / log line cannot leak them.

        Shows only presence ("***" vs "None") for the two password fields;
        ``location_user`` is a username (not a credential value) and is shown.
        """
        bp = "***" if self.backup_password else "None"
        lp = "***" if self.location_password else "None"
        return (
            f"BackupSecrets(backup_password={bp}, "
            f"location_user={self.location_user!r}, location_password={lp})"
        )


# ---------------------------------------------------------------------------
# BackupRequest
# ---------------------------------------------------------------------------


class BackupRequest(BaseModel):
    """Validated, frozen REST request object for a vCenter backup job.

    Validation rules:
    - ``location`` must be non-empty after stripping whitespace.
    - ``parts`` must be non-empty; "common" is always present (auto-prepended
      when missing).
    """

    model_config = ConfigDict(frozen=True)

    location: str
    location_type: LocationType
    parts: tuple[str, ...] = ("common",)
    comment: str | None = None

    @field_validator("location", mode="after")
    @classmethod
    def _location_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("location must not be empty or whitespace")
        return stripped

    @field_validator("parts", mode="after")
    @classmethod
    def _parts_non_empty_with_common(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) == 0:
            raise ValueError("parts must not be empty")
        if "common" not in value:
            return ("common",) + value
        return value

    @model_validator(mode="after")
    def _location_scheme_matches_type(self) -> BackupRequest:
        """Reject ``sftp://`` with type HTTPS and the like; a schemeless path is fine."""
        scheme = urlsplit(self.location).scheme.upper()
        if scheme in LocationType.__members__ and scheme != self.location_type.value:
            raise ValueError(
                f"location scheme {scheme.lower()!r} does not match "
                f"location_type={self.location_type.value!r}"
            )
        return self

    def to_payload(self, secrets: BackupSecrets | None) -> dict[str, object]:
        """Build the flat REST body dict for the vCenter backup API.

        Always includes: ``location``, ``location_type`` (str value), ``parts``
        (as a list).  ``comment`` is included only when truthy.  Each secret
        field is included only when it is present (non-None and non-empty).

        Args:
            secrets: Optional credentials holder.  Pass ``None`` when no
                     authentication is required for the backup destination.

        Returns:
            A plain ``dict[str, object]`` suitable for JSON serialisation.
        """
        payload: dict[str, object] = {
            "location": self.location,
            "location_type": self.location_type.value,
            "parts": list(self.parts),
        }

        if self.comment:
            payload["comment"] = self.comment

        if secrets is not None:
            if secrets.backup_password:
                payload["backup_password"] = secrets.backup_password
            if secrets.location_user:
                payload["location_user"] = secrets.location_user
            if secrets.location_password:
                payload["location_password"] = secrets.location_password

        return payload


# ---------------------------------------------------------------------------
# ApplianceError
# ---------------------------------------------------------------------------


class ApplianceError(ValueError):
    """Raised when the vSphere appliance REST API returns a non-2xx response.

    Carries the ``error_type`` string from the structured error body (or ``None``
    when the body is not that shape), and a human-readable message assembled from
    the ``default_message`` entries.  Secret values (session token, passwords)
    are never included in the message.
    """

    def __init__(self, message: str, *, error_type: str | None = None) -> None:
        super().__init__(message)
        self.error_type: str | None = error_type

    @classmethod
    def from_response(cls, response: httpx.Response) -> ApplianceError:
        """Build an ``ApplianceError`` from an error response.

        Attempts to parse the structured ``{"error_type", "messages": [...]}``
        body.  Falls back to the HTTP status text when the body is absent or
        does not match the expected shape.
        """
        error_type: str | None = None
        message: str

        try:
            body = response.json()
        except ValueError:  # not JSON, or not decodable
            body = None

        if isinstance(body, dict):
            error_type = body.get("error_type") or None
            raw_messages = body.get("messages")
            if isinstance(raw_messages, list):
                parts = [
                    m.get("default_message", "")
                    for m in raw_messages
                    if isinstance(m, dict) and m.get("default_message")
                ]
                message = (
                    "; ".join(parts)
                    if parts
                    else (f"HTTP {response.status_code} {response.reason_phrase}")
                )
            else:
                message = f"HTTP {response.status_code} {response.reason_phrase}"
        else:
            message = f"HTTP {response.status_code} {response.reason_phrase}"

        return cls(message, error_type=error_type)


# ---------------------------------------------------------------------------
# ApplianceClient
# ---------------------------------------------------------------------------


class ApplianceClient:
    """Thin httpx wrapper for the vSphere appliance file-based backup REST API.

    Constructed with a pre-built ``httpx.Client``; call ``login()`` before
    invoking any other methods, and ``logout()`` when done.  Use
    ``appliance_session()`` as a context manager to handle the lifecycle
    automatically.

    All requests funnel through ``_request()``, which maps non-2xx responses to
    ``ApplianceError``.  Secret values (session token, passwords) are never
    logged or included in error messages.
    """

    def __init__(self, http: httpx.Client) -> None:
        # The httpx.Client already carries base_url; the client holds no other state
        # beyond the session token set at login().
        self._http = http
        self._token: str | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _request(self, method: str, path: str, **kw: Any) -> Any:
        """Send *method* + *path* via the shared client; raise on error.

        Returns the parsed JSON body, or ``None`` for 204 / empty bodies.
        Raises ``ApplianceError`` for any non-2xx response.
        """
        response = self._http.request(method, path, **kw)
        if response.is_error:
            raise ApplianceError.from_response(response)
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    def login(self, user: str, password: str) -> None:
        """Authenticate and store the session token.

        Sends ``POST /api/session`` with HTTP Basic auth.  The token returned
        in the response body is stored and added to all subsequent requests via
        the ``vmware-api-session-id`` header.  The Basic credentials are sent
        only for this single request.

        Args:
            user:     vCenter username (e.g. ``administrator@vsphere.local``).
            password: vCenter password (not stored beyond this call).
        """
        result = self._request(
            "POST",
            "/api/session",
            auth=httpx.BasicAuth(user, password),
        )
        # The API returns a JSON string literal, e.g. "0a1b2c3d-..."
        token: str = result
        self._token = token
        self._http.headers["vmware-api-session-id"] = token

    def logout(self) -> None:
        """Delete the server-side session (best-effort).

        Errors are swallowed so teardown never masks the real exception.
        Clears the stored session header regardless of outcome.
        """
        try:
            self._request("DELETE", "/api/session")
        except Exception:  # noqa: BLE001, S110  # intentionally best-effort teardown
            logger.debug("logout DELETE failed (suppressed — best-effort teardown)")
        finally:
            self._http.headers.pop("vmware-api-session-id", None)
            self._token = None

    # ------------------------------------------------------------------
    # Backup discovery
    # ------------------------------------------------------------------

    def list_parts(self) -> list[str]:
        """Return the list of backup-part IDs from the appliance.

        ``GET /api/appliance/recovery/backup/parts`` returns a list of part
        objects (each with an ``id`` field).  Tolerant: if an element is already
        a bare string, it is used as-is.

        Returns:
            List of part ID strings, e.g. ``["common", "seat"]``.
        """
        result: list[Any] = self._request("GET", "/api/appliance/recovery/backup/parts")
        ids: list[str] = []
        for item in result:
            if isinstance(item, str):
                ids.append(item)
            elif isinstance(item, dict):
                ids.append(str(item["id"]))
        return ids

    # ------------------------------------------------------------------
    # Job management
    # ------------------------------------------------------------------

    def running_job_id(self) -> str | None:
        """Return the ID of the first INPROGRESS backup job, or None.

        ``GET /api/appliance/recovery/backup/job`` returns a list of job-ID
        strings.  Each is checked via ``job_status()``; the first whose
        ``state == "INPROGRESS"`` is returned.
        """
        for job_id in self.job_ids():
            status = self.job_status(job_id)
            if status.get("state") == "INPROGRESS":
                return job_id
        return None

    def job_ids(self) -> list[str]:
        """IDs of the backup jobs the appliance still records."""
        result: list[str] = self._request("GET", "/api/appliance/recovery/backup/job")
        return result

    def create_job(self, payload: dict[str, object]) -> dict[str, Any]:
        """Start a new backup job.

        ``POST /api/appliance/recovery/backup/job`` with *payload* as the JSON
        body.  Returns the status dict (fields: ``id``, ``state``, ``progress``,
        ``messages``, ``start_time``, ``end_time``).

        Raises:
            ApplianceError: on any non-2xx response.  ``error_type=FEATURE_IN_USE``
                means a backup is already running.
        """
        result: dict[str, Any] = self._request(
            "POST", "/api/appliance/recovery/backup/job", json=payload
        )
        return result

    def job_status(self, job_id: str) -> dict[str, Any]:
        """Fetch the current status of a backup job.

        ``GET /api/appliance/recovery/backup/job/{job_id}``

        Returns:
            Status dict with ``id``, ``state``, ``progress``, ``messages``,
            ``start_time``, ``end_time``.
        """
        result: dict[str, Any] = self._request(
            "GET", f"/api/appliance/recovery/backup/job/{job_id}"
        )
        return result

    # ------------------------------------------------------------------
    # Local account management
    # ------------------------------------------------------------------

    def set_local_account_password(self, username: str, new_password: str) -> None:
        """Change the OS-level password for a local appliance account.

        ``PATCH /api/appliance/local-accounts/{username}``

        When the logged-in account (see ``appliance_session()``) is an SSO
        administrator, ``old_password`` is not required — the API allows admin-level password
        resets without the current credential.

        Args:
            username:     OS account name, e.g. ``"root"``.
            new_password: New password value; never logged.
        """
        self._request(
            "PATCH",
            f"/api/appliance/local-accounts/{username}",
            json={"password": new_password},
        )


# ---------------------------------------------------------------------------
# appliance_session context manager
# ---------------------------------------------------------------------------


def _backup_login(settings: Settings) -> tuple[str, str]:
    """The (UPN, password) the appliance session logs in with.

    ``VCENTER_USER_BACKUP`` names the account; its password comes only from
    ``VCENTER_PASSWORD_BACKUP``. Either one missing is an error: the SSO admin is never used
    unless the operator names it there.
    """
    if not settings.user_backup:
        raise RuntimeError(
            "VCENTER_USER_BACKUP is not set; backup never logs in as the SSO admin on its own. "
            "Set it to the account for appliance backups and supply VCENTER_PASSWORD_BACKUP "
            "through your secret manager."
        )
    password = os.getenv("VCENTER_PASSWORD_BACKUP")
    if not password:
        raise RuntimeError(
            f"No password for backup account {settings.user_backup}@{settings.host}. "
            "Set VCENTER_PASSWORD_BACKUP (through your secret manager)."
        )
    return settings.user_backup, password


@contextmanager
def appliance_session(settings: Settings | None = None) -> Iterator[ApplianceClient]:
    """Open an authenticated appliance REST session, yielding an ``ApplianceClient``.

    Builds the ``httpx.Client`` (TLS context, 30 s connect / 300 s read timeout),
    logs in, yields the client, and unconditionally logs out + closes the HTTP
    connection on exit.

    Args:
        settings: ``Settings`` instance; if ``None``, calls ``load_settings()``.

    Yields:
        A logged-in ``ApplianceClient`` ready for backup operations.
    """
    resolved = settings or load_settings()
    user, password = _backup_login(resolved)
    ssl_context = build_ssl_context(resolved)

    http = httpx.Client(
        base_url=f"https://{resolved.host}:{resolved.port}",
        verify=ssl_context,
        timeout=httpx.Timeout(30.0, read=300.0),
    )
    client = ApplianceClient(http)
    try:
        client.login(user, password)
        yield client
    finally:
        client.logout()
        http.close()


# ---------------------------------------------------------------------------
# load_backup_secrets
# ---------------------------------------------------------------------------


def load_backup_secrets() -> BackupSecrets:
    """Read backup credentials from environment variables.

    Reads ``VCENTER_BACKUP_PASSWORD``, ``VCENTER_BACKUP_LOCATION_USER``, and
    ``VCENTER_BACKUP_LOCATION_PASSWORD``.  Missing or empty vars resolve to
    ``None``; never logs the values.

    Returns:
        A ``BackupSecrets`` instance (fields are ``None`` when unset/empty).
    """
    return BackupSecrets(
        backup_password=os.getenv("VCENTER_BACKUP_PASSWORD") or None,
        location_user=os.getenv("VCENTER_BACKUP_LOCATION_USER") or None,
        location_password=os.getenv("VCENTER_BACKUP_LOCATION_PASSWORD") or None,
    )


# ---------------------------------------------------------------------------
# BackupResult
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BackupResult:
    """Outcome of a backup() call, returned whether dry-run or live."""

    dry_run: bool
    location: str
    location_type: str
    parts: tuple[str, ...]
    submitted: bool
    job_id: str | None
    state: str | None
    destination_verified: bool = False  # only a SUCCEEDED job proves the destination


#: The one job state that means the archive actually landed at the destination.
SUCCESS_STATE = "SUCCEEDED"


def completed_successfully(result: BackupResult) -> bool:
    """True only for a submitted job the appliance reported as ``SUCCEEDED``.

    Every other outcome is a failure for exit-code purposes, including the two
    that read like success at a glance:

    * ``INPROGRESS`` — ``backup(poll=True)`` hit its ``timeout`` and gave up
      polling while the job was still running.  The backup may finish, may fail,
      or may still be running hours later; the caller does not know which.
    * ``None`` — the appliance reported no state at all (``poll=False``, or a
      ``job_status`` response without a ``state`` key).

    Reporting either as success is strictly worse than reporting a failure: a
    green scheduled run is a run nobody investigates, so the operator believes
    the VCSA is backed up on evidence that never established it.

    Args:
        result: The ``BackupResult`` to judge.  Dry-run results are never
            "successful" here (nothing was submitted) — a CLI that exits 0 on a
            preview must check ``result.dry_run`` itself.

    Returns:
        True iff ``result.submitted`` and the state is ``SUCCESS_STATE``.
    """
    return result.submitted and (result.state or "").upper() == SUCCESS_STATE


# ---------------------------------------------------------------------------
# Job history (local manifest) and retention
# ---------------------------------------------------------------------------


class HistoryError(ValueError):
    """The job manifest exists but cannot be read or written; it is never overwritten."""


def _recorded_at(entry: dict[str, Any]) -> datetime:
    return datetime.fromisoformat(entry["recorded_at"])


def read_history(path: Path) -> list[dict[str, Any]]:
    """The recorded jobs; [] when there is no manifest yet, HistoryError when unreadable."""
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(entries, list) or not all(
            isinstance(e, dict)
            and isinstance(e.get("job_id"), str)
            and _recorded_at(e).tzinfo is not None
            for e in entries
        ):
            raise ValueError("not a list of job records")
    except FileNotFoundError:
        return []
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HistoryError(f"backup history {path} is unreadable: {exc}") from exc
    return entries


def _write_history(path: Path, entries: list[dict[str, Any]]) -> None:
    """Replace the manifest atomically."""
    try:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(entries, handle, indent=2)
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)
    except OSError as exc:
        raise HistoryError(f"cannot write backup history {path}: {exc}") from exc


def _record_job(path: Path, job_id: str, status: dict[str, Any], request: BackupRequest) -> None:
    """Add one submitted job to the manifest; a failure here never changes the outcome."""
    entry = {
        "job_id": job_id,
        "state": status.get("state"),
        "start_time": status.get("start_time"),
        "end_time": status.get("end_time"),
        "location": _redact(request.location),
        "location_type": request.location_type.value,
        "parts": list(request.parts),
        "recorded_at": _utcnow().isoformat(),
    }
    try:
        others = [e for e in read_history(path) if e["job_id"] != job_id]
        _write_history(path, [*others, entry])
    except HistoryError as exc:
        logger.warning("Job %s is not in the backup history: %s", job_id, exc)


def prune_history(
    path: Path, *, days: int | None = None, keep: int | None = None, submit: bool = False
) -> list[str]:
    """Drop manifest records older than *days*, or all but the newest *keep*.

    Returns the job IDs pruned (or that would be, without *submit*). Only the local
    manifest changes; archives at the destination are never touched.
    """
    limits = [n for n in (days, keep) if n is not None]
    if len(limits) != 1:
        raise ValueError("give exactly one of days / keep")
    if limits[0] < 1:
        raise ValueError("days / keep must be at least 1")
    entries = sorted(read_history(path), key=_recorded_at)
    if keep is not None:
        doomed = entries[:-keep]
    else:
        cutoff = _utcnow() - timedelta(days=limits[0])
        doomed = [e for e in entries if _recorded_at(e) < cutoff]
    if submit and doomed:
        _write_history(path, [e for e in entries if e not in doomed])
    return [e["job_id"] for e in doomed]


# ---------------------------------------------------------------------------
# backup — STAGE → PAUSE → SUBMIT
# ---------------------------------------------------------------------------


_TERMINAL_STATES = frozenset({SUCCESS_STATE, "FAILED"})


def backup(
    client: ApplianceClient,
    request: BackupRequest,
    *,
    submit: bool = False,
    secrets: BackupSecrets | None = None,
    allow_unencrypted: bool = False,
    poll: bool = True,
    timeout: int = 1800,
    history_path: Path | None = None,
) -> BackupResult:
    """Trigger a vCenter file-based backup job.

    submit=False (default): validates guards, logs and prints a plan preview.
        Returns ``BackupResult(dry_run=True)``.  No job is created.
    submit=True: validates guards, creates the job, optionally polls to
        completion.  Returns ``BackupResult(dry_run=False, submitted=True)``.

    Safety (all guards fire in BOTH modes — no "preview OK, submit raises" surprise):
        1. Parts check — every part in ``request.parts`` must exist on the
           appliance (``client.list_parts()``); unknown parts raise ValueError.
        2. In-progress check — if a backup job is already running, raises
           ValueError rather than starting a second one.
        3. Encryption guard (submit only) — if ``submit=True`` and neither
           ``secrets.backup_password`` is set nor ``allow_unencrypted=True``,
           raises ValueError to prevent an unencrypted backup by default.

    Args:
        client:            Authenticated ``ApplianceClient`` (injected).
        request:           Validated ``BackupRequest`` describing the target.
        submit:            If False (default), preview only; if True, execute.
        secrets:           Optional credentials for the backup destination and
                           for backup encryption.  Read by ``load_backup_secrets``
                           when None and used here as-is; never logged.
        allow_unencrypted: Set True to permit a submit without a backup password.
                           Security > Functionality — disabled by default.
        poll:              If True (default), poll job_status until terminal state
                           or ``timeout`` seconds elapse.  If False, return
                           immediately with the initial state from create_job.
        timeout:           Maximum seconds to poll before giving up (default 1800).
        history_path:      Manifest that records every submitted job, whatever its
                           outcome. The CLI always passes it.

    Returns:
        A frozen ``BackupResult`` dataclass.

    Raises:
        ValueError: on guard failure or if the final job state is FAILED.
    """
    # ---- STAGE guard 1: parts check (read-only, fires in both modes) --------
    live = client.list_parts()
    unknown = [p for p in request.parts if p not in live]
    if unknown:
        raise ValueError(
            f"Unknown backup part(s): {unknown!r}. Valid parts reported by the appliance: {live!r}."
        )

    # ---- STAGE guard 2: already-in-progress (read-only, fires in both modes) -
    jid = client.running_job_id()
    if jid is not None:
        raise ValueError(
            f"A backup is already in progress (job {jid!r}); refusing to start another."
        )

    # ---- STAGE guard 3: encryption (submit only — dry-run never transmits) ---
    encrypted = bool(secrets and secrets.backup_password)
    if submit and not allow_unencrypted and not encrypted:
        raise ValueError(
            "Refusing to start an unencrypted backup. "
            "Set VCENTER_BACKUP_PASSWORD (env var) to encrypt, "
            "or pass allow_unencrypted=True to override."
        )

    # ---- PAUSE: dry-run preview -----------------------------------------------
    logger.info(
        "Backup preview | location=%s location_type=%s parts=%s encrypted=%s submit=%s",
        _redact(request.location),
        request.location_type.value,
        request.parts,
        encrypted,
        submit,
    )

    if not submit:
        return BackupResult(
            dry_run=True,
            location=request.location,
            location_type=request.location_type.value,
            parts=request.parts,
            submitted=False,
            job_id=None,
            state=None,
        )

    # ---- SUBMIT: create job + optional poll -----------------------------------
    status = client.create_job(request.to_payload(secrets))
    job_id: str = status["id"]
    state: str | None = status.get("state")

    logger.info("Backup job created: id=%s initial_state=%s", job_id, state)

    try:
        if poll:
            deadline = time.monotonic() + timeout
            while state not in _TERMINAL_STATES:
                if time.monotonic() >= deadline:
                    logger.warning(
                        "Backup poll timed out after %ds; last state=%s job=%s",
                        timeout,
                        state,
                        job_id,
                    )
                    break
                _sleep(10)
                status = client.job_status(job_id)
                state = status.get("state")
                logger.info("Backup poll: job=%s state=%s", job_id, state)
    finally:
        # Also on a broken poll: the job exists and must not vanish from history.
        if history_path is not None:
            _record_job(history_path, job_id, status, request)

    if poll:
        if state == "FAILED":
            messages = status.get("messages", [])
            msg_text = "; ".join(
                m.get("default_message", "")
                for m in messages
                if isinstance(m, dict) and m.get("default_message")
            )
            raise ValueError(f"Backup job {job_id!r} failed: {msg_text or 'no message details'}")

    return BackupResult(
        dry_run=False,
        location=request.location,
        location_type=request.location_type.value,
        parts=request.parts,
        submitted=True,
        job_id=job_id,
        state=state,
        destination_verified=(state or "").upper() == SUCCESS_STATE,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _result_to_json(result: BackupResult, *, encrypted: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "dry_run": result.dry_run,
        "location": _redact(result.location),
        "location_type": result.location_type,
        "parts": list(result.parts),
        "submitted": result.submitted,
    }
    if result.dry_run:
        payload["encrypted"] = encrypted
    else:
        payload |= {
            "job_id": result.job_id,
            "state": result.state,
            "destination_verified": result.destination_verified,
        }
    return payload


def _fail(message: str, *, as_json: bool) -> None:
    print(json.dumps({"error": message}) if as_json else f"error: {message}")


def _appliance_jobs() -> list[dict[str, Any]]:
    """The appliance's own job statuses (read-only)."""
    with appliance_session(load_settings()) as client:
        return [{**client.job_status(job_id), "job_id": job_id} for job_id in client.job_ids()]


def _list_history(path: Path, *, limit: int | None, as_json: bool) -> int:
    """Manifest plus the appliance's live view, newest first; 2 when either is unknown."""
    errors: list[str] = []
    jobs: dict[str, dict[str, Any]] = {}
    try:
        jobs = {e["job_id"]: dict(e) for e in read_history(path)}
    except HistoryError as exc:
        errors.append(str(exc))
    try:
        for live in _appliance_jobs():
            job = jobs.setdefault(live["job_id"], {"job_id": live["job_id"]})
            for key in ("state", "start_time", "end_time", "progress"):
                if live.get(key) is not None:
                    job[key] = live[key]
    except (httpx.HTTPError, OSError, ValueError, RuntimeError) as exc:
        errors.append(f"the appliance could not be queried: {exc}")

    ordered = sorted(
        jobs.values(),
        key=lambda j: str(j.get("start_time") or j.get("recorded_at") or ""),
        reverse=True,
    )[:limit]
    if as_json:
        print(json.dumps({"jobs": ordered, "errors": errors}, sort_keys=True))
    else:
        for job in ordered:
            print(
                f"{job.get('start_time') or job.get('recorded_at') or '-'}  "
                f"{str(job.get('state')):<10}  {job['job_id']}  {job.get('location', '-')}"
            )
        if not ordered:
            print("no backup history")
        for error in errors:
            print(f"could not check: {error}")
    return 2 if errors else 0


def _prune_history(
    path: Path, *, days: int | None, keep: int | None, submit: bool, as_json: bool
) -> int:
    try:
        pruned = prune_history(path, days=days, keep=keep, submit=submit)
    except HistoryError as exc:
        _fail(str(exc), as_json=as_json)
        return 2
    if as_json:
        print(json.dumps({"submitted": submit, "pruned": pruned}, sort_keys=True))
    else:
        prefix = "[SUBMITTED] pruned" if submit else "[DRY RUN] would prune"
        print(f"{prefix} {len(pruned)} history record(s): {', '.join(pruned) or '-'}")
    return 0


def _main(argv: list[str] | None = None) -> int:
    load_env_config()
    logging.Formatter.converter = time.gmtime  # UTC timestamps
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ %(levelname)s %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Trigger a vCenter file-based backup (dry-run by default)."
    )
    parser.add_argument(
        "action",
        nargs="?",
        choices=("history",),
        help="'history' lists recorded and appliance backup jobs instead of starting one",
    )
    parser.add_argument("--json", action="store_true", help="Print one JSON object")
    parser.add_argument("--limit", type=int, help="history: show only the newest N jobs")
    parser.add_argument(
        "--prune",
        action="store_true",
        help="history: drop local records (needs --days or --keep, and --submit to apply)",
    )
    parser.add_argument("--days", type=int, help="--prune: drop records older than N days")
    parser.add_argument("--keep", type=int, help="--prune: keep only the newest N records")
    parser.add_argument(
        "--history-file",
        help=f"Job manifest (default: {DEFAULT_HISTORY_FILE} in the working directory)",
    )
    parser.add_argument(
        "--location",
        default=None,
        help="Backup destination URL (default: VCENTER_BACKUP_LOCATION env var)",
    )
    parser.add_argument(
        "--location-type",
        default=None,
        choices=[m.name for m in LocationType],
        help="Backup destination protocol (default: VCENTER_BACKUP_LOCATION_TYPE env var)",
    )
    parser.add_argument(
        "--part",
        action="append",
        dest="parts",
        metavar="PART",
        help="Backup part to include (repeatable); defaults to 'common'",
    )
    parser.add_argument("--comment", default=None, help="Optional backup comment")
    parser.add_argument(
        "--allow-unencrypted",
        action="store_true",
        help="Allow submit without a backup encryption password",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Execute the backup (default is dry-run preview only)",
    )
    parser.add_argument(
        "--no-poll",
        action="store_true",
        help="Return immediately after job creation without polling for completion",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="Maximum seconds to poll (default 1800)",
    )
    parser.add_argument(
        "--ro",
        action="store_true",
        dest="ro_preflight",
        help=(
            "Preflight: log in with the backup login and run every --submit guard, "
            "encryption password included, without creating a job (disables --submit)."
        ),
    )
    args = parser.parse_args(argv)
    if args.ro_preflight:
        args.submit = False
        if not args.json:
            print("[PREFLIGHT] validation only (no backup job)")

    history_path = Path(args.history_file) if args.history_file else DEFAULT_HISTORY_FILE
    limits = [n for n in (args.days, args.keep) if n is not None]
    if args.prune and (args.action != "history" or len(limits) != 1 or limits[0] < 1):
        parser.error("history --prune needs exactly one of --days N / --keep N, N >= 1")
    if limits and not args.prune:
        parser.error("--days/--keep only apply to history --prune")
    if args.limit is not None and (args.action != "history" or args.limit < 1):
        parser.error("--limit is for history and must be at least 1")
    if args.action == "history":
        if args.prune:
            return _prune_history(
                history_path,
                days=args.days,
                keep=args.keep,
                submit=args.submit,
                as_json=args.json,
            )
        return _list_history(history_path, limit=args.limit, as_json=args.json)

    settings = load_settings()

    location = args.location or settings.backup_location
    location_type_name = args.location_type or settings.backup_location_type
    if not location or not location_type_name:
        parser.error(
            "--location/--location-type required (or set VCENTER_BACKUP_LOCATION/"
            "VCENTER_BACKUP_LOCATION_TYPE in .env)"
        )

    parts: list[str] = args.parts if args.parts is not None else ["common"]

    try:
        request = BackupRequest(
            location=location,
            location_type=LocationType[location_type_name],
            parts=tuple(parts),
            comment=args.comment,
        )
    except ValidationError as exc:
        # Only the message: the input may embed a password.
        parser.error(f"invalid backup request: {exc.errors()[0]['msg']}")

    secrets = load_backup_secrets() if args.submit or args.ro_preflight else None
    if (
        args.ro_preflight
        and not args.allow_unencrypted
        and not (secrets and secrets.backup_password)
    ):
        _fail("VCENTER_BACKUP_PASSWORD is not set; --submit would be refused.", as_json=args.json)
        return 1

    try:
        with appliance_session(settings) as client:
            result = backup(
                client,
                request,
                submit=args.submit,
                secrets=secrets,
                allow_unencrypted=args.allow_unencrypted,
                poll=not args.no_poll,
                timeout=args.timeout,
                history_path=history_path,
            )
    except (ValueError, RuntimeError) as exc:
        _fail(str(exc), as_json=args.json)
        return 1

    encrypted = bool(secrets and secrets.backup_password)
    if args.json:
        print(json.dumps(_result_to_json(result, encrypted=encrypted), sort_keys=True))
    else:
        if result.dry_run:
            print(
                f"[DRY RUN] backup\n"
                f"  location      : {_redact(result.location)}\n"
                f"  location_type : {result.location_type}\n"
                f"  parts         : {list(result.parts)}\n"
                f"  encrypted     : {encrypted}\n"
                "Pass --submit to execute."
            )
        prefix = "[DRY RUN]" if result.dry_run else "[SUBMITTED]"
        print(
            f"{prefix} location={_redact(result.location)} location_type={result.location_type} "
            f"parts={list(result.parts)} submitted={result.submitted} "
            f"job_id={result.job_id} state={result.state}"
        )

    # A dry run exits 0 by definition (nothing was submitted). A real submit exits
    # 0 only on SUCCEEDED — an INPROGRESS (poll timed out) or absent state is an
    # unknown outcome, and this return value is what a caller or scheduler reads.
    if result.dry_run:
        return 0
    if not completed_successfully(result):
        logger.error(
            "Backup job %s did not complete: state=%s (only %s counts as success)",
            result.job_id,
            result.state,
            SUCCESS_STATE,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
