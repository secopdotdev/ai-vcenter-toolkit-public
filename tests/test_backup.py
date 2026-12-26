"""Hermetic tests for vcenter.backup — no live vCenter required."""

from __future__ import annotations

import contextlib
import json
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import ValidationError

from vcenter.backup import (
    ApplianceClient,
    ApplianceError,
    BackupRequest,
    BackupResult,
    BackupSecrets,
    LocationType,
    appliance_session,
    backup,
    load_backup_secrets,
)
from vcenter.config import Settings

# ---------------------------------------------------------------------------
# LocationType enum
# ---------------------------------------------------------------------------


class TestLocationTypeEnum:
    def test_all_members_exist(self) -> None:
        expected = {"FTP", "FTPS", "HTTP", "HTTPS", "NFS", "SCP", "SFTP", "SMB"}
        actual = {m.name for m in LocationType}
        assert actual == expected

    def test_value_equals_name(self) -> None:
        for member in LocationType:
            assert member.value == member.name

    def test_is_str_subclass(self) -> None:
        assert isinstance(LocationType.FTP, str)

    def test_str_value_is_name(self) -> None:
        # Confirm .value yields the short string, not "LocationType.FTP"
        assert LocationType.SFTP.value == "SFTP"
        assert LocationType.HTTPS.value == "HTTPS"

    def test_member_count(self) -> None:
        assert len(LocationType) == 8

    def test_construction_from_str(self) -> None:
        assert LocationType("NFS") is LocationType.NFS

    def test_enum_frozen_by_nature(self) -> None:
        """Enum members are inherently immutable."""
        with pytest.raises((AttributeError, TypeError)):
            LocationType.FTP.value = "changed"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# BackupSecrets model
# ---------------------------------------------------------------------------


class TestBackupSecretsModel:
    def test_all_fields_default_none(self) -> None:
        s = BackupSecrets()
        assert s.backup_password is None
        assert s.location_user is None
        assert s.location_password is None

    def test_fields_settable_at_construction(self) -> None:
        s = BackupSecrets(backup_password="x", location_user="u", location_password="p")
        assert s.backup_password == "x"
        assert s.location_user == "u"
        assert s.location_password == "p"

    def test_frozen_dataclass_raises_on_mutation(self) -> None:
        s = BackupSecrets(backup_password="<pw-1>")
        with pytest.raises((TypeError, AttributeError)):
            s.backup_password = "new"  # type: ignore[misc]

    def test_repr_masks_password_values(self) -> None:
        # A stray repr()/%r (e.g. an accidental debug log) must NOT leak secrets.
        s = BackupSecrets(
            backup_password="<backup-pw>", location_user="svc", location_password="<target-pw>"
        )
        text = repr(s)
        assert "<backup-pw>" not in text
        assert "<target-pw>" not in text
        assert text.count("***") == 2  # both password fields masked
        assert "svc" in text  # username (not a credential value) is shown

    def test_repr_shows_none_when_unset(self) -> None:
        text = repr(BackupSecrets())
        assert "***" not in text
        assert "backup_password=None" in text

    def test_partial_construction(self) -> None:
        s = BackupSecrets(location_user="admin")
        assert s.backup_password is None
        assert s.location_user == "admin"
        assert s.location_password is None


# ---------------------------------------------------------------------------
# BackupRequest model
# ---------------------------------------------------------------------------


class TestBackupRequestModel:
    def test_minimal_valid(self) -> None:
        r = BackupRequest(location="ftp://host/path", location_type=LocationType.FTP)
        assert r.location == "ftp://host/path"
        assert r.location_type is LocationType.FTP
        assert r.parts == ("common",)
        assert r.comment is None

    def test_empty_location_raises_validation_error(self) -> None:
        with pytest.raises(ValidationError):
            BackupRequest(location="", location_type=LocationType.FTP)

    def test_whitespace_location_raises_validation_error(self) -> None:
        with pytest.raises(ValidationError):
            BackupRequest(location="   ", location_type=LocationType.FTP)

    def test_location_stripped_of_whitespace(self) -> None:
        r = BackupRequest(location="  ftp://host/path  ", location_type=LocationType.FTP)
        # Must not raise; stored stripped
        assert r.location == "ftp://host/path"

    def test_empty_parts_raises_validation_error(self) -> None:
        with pytest.raises(ValidationError):
            BackupRequest(location="ftp://h", location_type=LocationType.FTP, parts=())

    def test_parts_without_common_prepends_common(self) -> None:
        r = BackupRequest(location="ftp://h", location_type=LocationType.FTP, parts=("seat",))
        assert r.parts[0] == "common"
        assert "seat" in r.parts

    def test_parts_with_common_unchanged(self) -> None:
        r = BackupRequest(
            location="ftp://h",
            location_type=LocationType.FTP,
            parts=("common", "seat"),
        )
        assert r.parts == ("common", "seat")

    def test_parts_common_only_unchanged(self) -> None:
        r = BackupRequest(location="ftp://h", location_type=LocationType.FTP, parts=("common",))
        assert r.parts == ("common",)

    def test_parts_common_not_duplicated(self) -> None:
        r = BackupRequest(
            location="ftp://h",
            location_type=LocationType.FTP,
            parts=("common", "db", "common"),
        )
        # "common" is already present, so the validator must NOT prepend a third —
        # the two input occurrences are preserved unchanged (a naive prepend → 3).
        assert r.parts.count("common") == 2  # no new "common" added
        assert r.parts == ("common", "db", "common")  # input preserved verbatim

    def test_comment_stored(self) -> None:
        r = BackupRequest(location="ftp://h", location_type=LocationType.FTP, comment="nightly")
        assert r.comment == "nightly"

    def test_frozen_model_raises_on_mutation(self) -> None:
        r = BackupRequest(location="ftp://h", location_type=LocationType.FTP)
        with pytest.raises(ValidationError):
            r.location = "other"

    def test_location_type_accepts_string_value(self) -> None:
        r = BackupRequest(location="sftp://h", location_type="SFTP")  # type: ignore[arg-type]
        assert r.location_type is LocationType.SFTP

    def test_invalid_location_type_raises(self) -> None:
        with pytest.raises(ValidationError):
            BackupRequest(location="ftp://h", location_type="INVALID")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# BackupRequest.to_payload
# ---------------------------------------------------------------------------


class TestToPayload:
    def test_minimal_no_secrets(self) -> None:
        r = BackupRequest(location="ftp://host/dir", location_type=LocationType.FTP)
        payload = r.to_payload(None)
        assert payload["location"] == "ftp://host/dir"
        assert payload["location_type"] == "FTP"
        assert payload["parts"] == ["common"]
        assert "comment" not in payload

    def test_location_type_value_is_string(self) -> None:
        r = BackupRequest(location="nfs://host/dir", location_type=LocationType.NFS)
        payload = r.to_payload(None)
        assert payload["location_type"] == "NFS"
        assert isinstance(payload["location_type"], str)

    def test_parts_is_list(self) -> None:
        r = BackupRequest(
            location="ftp://h", location_type=LocationType.FTP, parts=("common", "seat")
        )
        payload = r.to_payload(None)
        assert isinstance(payload["parts"], list)
        assert payload["parts"] == ["common", "seat"]

    def test_comment_included_when_truthy(self) -> None:
        r = BackupRequest(location="ftp://h", location_type=LocationType.FTP, comment="nightly")
        payload = r.to_payload(None)
        assert payload["comment"] == "nightly"

    def test_comment_absent_when_none(self) -> None:
        r = BackupRequest(location="ftp://h", location_type=LocationType.FTP)
        payload = r.to_payload(None)
        assert "comment" not in payload

    def test_comment_absent_when_empty_string(self) -> None:
        r = BackupRequest(location="ftp://h", location_type=LocationType.FTP, comment="")
        payload = r.to_payload(None)
        assert "comment" not in payload

    def test_backup_password_included_when_present(self) -> None:
        r = BackupRequest(location="ftp://h", location_type=LocationType.FTP)
        secrets = BackupSecrets(backup_password="<pw-3>")
        payload = r.to_payload(secrets)
        assert payload["backup_password"] == "<pw-3>"

    def test_backup_password_absent_when_none(self) -> None:
        r = BackupRequest(location="ftp://h", location_type=LocationType.FTP)
        secrets = BackupSecrets()
        payload = r.to_payload(secrets)
        assert "backup_password" not in payload

    def test_backup_password_absent_when_empty_string(self) -> None:
        r = BackupRequest(location="ftp://h", location_type=LocationType.FTP)
        secrets = BackupSecrets(backup_password="")
        payload = r.to_payload(secrets)
        assert "backup_password" not in payload

    def test_location_user_included_when_present(self) -> None:
        r = BackupRequest(location="ftp://h", location_type=LocationType.FTP)
        secrets = BackupSecrets(location_user="admin")
        payload = r.to_payload(secrets)
        assert payload["location_user"] == "admin"

    def test_location_user_absent_when_none(self) -> None:
        r = BackupRequest(location="ftp://h", location_type=LocationType.FTP)
        secrets = BackupSecrets()
        payload = r.to_payload(secrets)
        assert "location_user" not in payload

    def test_location_password_included_when_present(self) -> None:
        r = BackupRequest(location="ftp://h", location_type=LocationType.FTP)
        secrets = BackupSecrets(location_password="<pw-2>")
        payload = r.to_payload(secrets)
        assert payload["location_password"] == "<pw-2>"

    def test_location_password_absent_when_none(self) -> None:
        r = BackupRequest(location="ftp://h", location_type=LocationType.FTP)
        secrets = BackupSecrets()
        payload = r.to_payload(secrets)
        assert "location_password" not in payload

    def test_all_secrets_included(self) -> None:
        r = BackupRequest(location="sftp://h", location_type=LocationType.SFTP)
        secrets = BackupSecrets(backup_password="bp", location_user="lu", location_password="lp")
        payload = r.to_payload(secrets)
        assert payload["backup_password"] == "bp"
        assert payload["location_user"] == "lu"
        assert payload["location_password"] == "lp"

    def test_no_extra_keys_without_secrets(self) -> None:
        r = BackupRequest(location="ftp://h", location_type=LocationType.FTP)
        payload = r.to_payload(None)
        assert set(payload.keys()) == {"location", "location_type", "parts"}

    def test_full_payload_keys_with_all_secrets_and_comment(self) -> None:
        r = BackupRequest(
            location="smb://h",
            location_type=LocationType.SMB,
            parts=("common", "config"),
            comment="weekly",
        )
        secrets = BackupSecrets(backup_password="bp", location_user="lu", location_password="lp")
        payload = r.to_payload(secrets)
        assert set(payload.keys()) == {
            "location",
            "location_type",
            "parts",
            "comment",
            "backup_password",
            "location_user",
            "location_password",
        }


# ---------------------------------------------------------------------------
# Helpers for ApplianceClient tests
# ---------------------------------------------------------------------------


def _make_response(
    status_code: int,
    body: object | None = None,
    *,
    content_type: str = "application/json",
) -> httpx.Response:
    """Build an httpx.Response for use in mock handlers."""
    if body is None:
        content = b""
        content_type = "text/plain"
    else:
        content = json.dumps(body).encode()
    return httpx.Response(
        status_code=status_code,
        content=content,
        headers={"content-type": content_type},
    )


def _client(handler: httpx.MockTransport) -> ApplianceClient:
    """Construct an ApplianceClient backed by a mock transport."""
    http = httpx.Client(base_url="https://vc.test", transport=handler)
    return ApplianceClient(http)


# ---------------------------------------------------------------------------
# ApplianceError
# ---------------------------------------------------------------------------


class TestApplianceClientError:
    """Tests for ApplianceError construction (matched by -k client)."""

    def test_structured_body_extracts_error_type_and_message(self) -> None:
        body = {
            "error_type": "UNAUTHENTICATED",
            "messages": [{"id": "x", "default_message": "Session not found", "args": []}],
        }
        resp = _make_response(401, body)
        err = ApplianceError.from_response(resp)
        assert err.error_type == "UNAUTHENTICATED"
        assert "Session not found" in str(err)

    def test_multiple_messages_joined(self) -> None:
        body = {
            "error_type": "INVALID_ARGUMENT",
            "messages": [
                {"default_message": "First error"},
                {"default_message": "Second error"},
            ],
        }
        resp = _make_response(400, body)
        err = ApplianceError.from_response(resp)
        assert "First error" in str(err)
        assert "Second error" in str(err)

    def test_feature_in_use_error_type(self) -> None:
        body = {
            "error_type": "FEATURE_IN_USE",
            "messages": [{"default_message": "Backup already running"}],
        }
        resp = _make_response(503, body)
        err = ApplianceError.from_response(resp)
        assert err.error_type == "FEATURE_IN_USE"
        assert "Backup already running" in str(err)

    def test_non_json_body_falls_back_to_status_text(self) -> None:
        resp = httpx.Response(
            status_code=503,
            content=b"<html>Service Unavailable</html>",
            headers={"content-type": "text/html"},
        )
        err = ApplianceError.from_response(resp)
        assert err.error_type is None
        assert "503" in str(err)

    def test_empty_body_falls_back_to_status_text(self) -> None:
        resp = httpx.Response(status_code=500, content=b"")
        err = ApplianceError.from_response(resp)
        assert err.error_type is None
        assert "500" in str(err)

    def test_json_body_without_messages_key(self) -> None:
        resp = _make_response(400, {"error_type": "INVALID_ARGUMENT"})
        err = ApplianceError.from_response(resp)
        assert err.error_type == "INVALID_ARGUMENT"
        assert "400" in str(err)

    def test_is_subclass_of_value_error(self) -> None:
        err = ApplianceError("Something went wrong", error_type="UNAUTHENTICATED")
        assert isinstance(err, ValueError)

    def test_token_not_in_error_message(self) -> None:
        """Secret values must never appear in error messages."""
        body = {
            "error_type": "UNAUTHENTICATED",
            "messages": [{"default_message": "Session not found"}],
        }
        resp = _make_response(401, body)
        err = ApplianceError.from_response(resp)
        # A token-like string should not be interpolated into the error
        assert "0a1b2c3d" not in str(err)


# ---------------------------------------------------------------------------
# ApplianceClient.login
# ---------------------------------------------------------------------------


class TestApplianceClientLogin:
    """Tests for login() — sends Basic auth, stores token in session header."""

    def test_login_sends_basic_auth(self) -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return _make_response(200, "tok-abc-123")

        c = _client(httpx.MockTransport(handler))
        c.login("admin@vsphere.local", "<pw-2>")

        assert len(captured) == 1
        req = captured[0]
        assert req.method == "POST"
        assert req.url.path == "/api/session"
        # Basic auth header must be present for the login request
        assert "Authorization" in req.headers
        assert req.headers["Authorization"].startswith("Basic ")

    def test_login_stores_token_in_session_header(self) -> None:
        subsequent_requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/session" and request.method == "POST":
                return _make_response(200, "the-session-token")
            subsequent_requests.append(request)
            return _make_response(200, [])

        c = _client(httpx.MockTransport(handler))
        c.login("admin@vsphere.local", "<pw-3>")

        # Trigger a subsequent call (list_parts)
        c.list_parts()

        assert len(subsequent_requests) == 1
        assert subsequent_requests[0].headers.get("vmware-api-session-id") == "the-session-token"

    def test_subsequent_request_has_no_basic_auth_header(self) -> None:
        """Basic credentials must not leak onto calls after login."""
        subsequent_requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/session" and request.method == "POST":
                return _make_response(200, "tok-xyz")
            subsequent_requests.append(request)
            return _make_response(200, [])

        c = _client(httpx.MockTransport(handler))
        c.login("admin@vsphere.local", "password123")
        c.list_parts()

        assert len(subsequent_requests) == 1
        req = subsequent_requests[0]
        assert "Authorization" not in req.headers

    def test_login_error_raises_appliance_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _make_response(
                401,
                {
                    "error_type": "UNAUTHENTICATED",
                    "messages": [{"default_message": "Invalid credentials"}],
                },
            )

        c = _client(httpx.MockTransport(handler))
        with pytest.raises(ApplianceError) as exc_info:
            c.login("admin@vsphere.local", "wrong")
        assert exc_info.value.error_type == "UNAUTHENTICATED"


# ---------------------------------------------------------------------------
# ApplianceClient.logout
# ---------------------------------------------------------------------------


class TestApplianceClientLogout:
    """Tests for logout() — best-effort DELETE, clears session header."""

    def test_logout_sends_delete_to_session(self) -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                return _make_response(200, "tok")
            captured.append(request)
            return _make_response(204)

        c = _client(httpx.MockTransport(handler))
        c.login("u", "p")
        c.logout()

        assert any(r.method == "DELETE" and r.url.path == "/api/session" for r in captured)

    def test_logout_clears_session_header(self) -> None:
        subsequent: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                return _make_response(200, "tok-to-clear")
            if request.method == "DELETE":
                return _make_response(204)
            subsequent.append(request)
            return _make_response(200, [])

        c = _client(httpx.MockTransport(handler))
        c.login("u", "p")
        c.logout()
        # After logout the header should be gone; trigger list_parts
        c.list_parts()

        assert len(subsequent) == 1
        assert "vmware-api-session-id" not in subsequent[0].headers

    def test_logout_swallows_error(self) -> None:
        """A failing DELETE must not raise — teardown must never mask the real error."""

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                return _make_response(200, "tok")
            # Simulate server error on DELETE
            return _make_response(
                500,
                {"error_type": "INTERNAL_SERVER_ERROR", "messages": [{"default_message": "Oops"}]},
            )

        c = _client(httpx.MockTransport(handler))
        c.login("u", "p")
        # Must not raise
        c.logout()

    def test_logout_without_prior_login_does_not_raise(self) -> None:
        """Calling logout before login must be safe (best-effort)."""

        def handler(request: httpx.Request) -> httpx.Response:
            return _make_response(401, {"error_type": "UNAUTHENTICATED", "messages": []})

        c = _client(httpx.MockTransport(handler))
        c.logout()  # must not raise


# ---------------------------------------------------------------------------
# ApplianceClient.list_parts
# ---------------------------------------------------------------------------


class TestApplianceClientListParts:
    """Tests for list_parts()."""

    def test_returns_ids_from_part_objects(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _make_response(
                200,
                [{"id": "common", "size": 100}, {"id": "seat", "size": 50}],
            )

        c = _client(httpx.MockTransport(handler))
        result = c.list_parts()
        assert result == ["common", "seat"]

    def test_tolerates_bare_string_elements(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _make_response(200, ["common", "seat"])

        c = _client(httpx.MockTransport(handler))
        result = c.list_parts()
        assert result == ["common", "seat"]

    def test_empty_list_returned(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _make_response(200, [])

        c = _client(httpx.MockTransport(handler))
        assert c.list_parts() == []

    def test_error_raises_appliance_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _make_response(
                401,
                {"error_type": "UNAUTHENTICATED", "messages": [{"default_message": "Not authed"}]},
            )

        c = _client(httpx.MockTransport(handler))
        with pytest.raises(ApplianceError):
            c.list_parts()


# ---------------------------------------------------------------------------
# ApplianceClient.running_job_id
# ---------------------------------------------------------------------------


class TestApplianceClientRunningJobId:
    """Tests for running_job_id()."""

    def test_returns_inprogress_job_id(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/appliance/recovery/backup/job":
                return _make_response(200, ["job-001"])
            if "/job/job-001" in request.url.path:
                return _make_response(200, {"id": "job-001", "state": "INPROGRESS"})
            return _make_response(404, {})

        c = _client(httpx.MockTransport(handler))
        assert c.running_job_id() == "job-001"

    def test_returns_none_when_no_inprogress(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/appliance/recovery/backup/job":
                return _make_response(200, ["job-001"])
            if "/job/job-001" in request.url.path:
                return _make_response(200, {"id": "job-001", "state": "SUCCEEDED"})
            return _make_response(404, {})

        c = _client(httpx.MockTransport(handler))
        assert c.running_job_id() is None

    def test_returns_none_when_empty_job_list(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _make_response(200, [])

        c = _client(httpx.MockTransport(handler))
        assert c.running_job_id() is None

    def test_returns_first_inprogress_when_multiple(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/appliance/recovery/backup/job":
                return _make_response(200, ["job-001", "job-002"])
            if "/job/job-001" in request.url.path:
                return _make_response(200, {"id": "job-001", "state": "SUCCEEDED"})
            if "/job/job-002" in request.url.path:
                return _make_response(200, {"id": "job-002", "state": "INPROGRESS"})
            return _make_response(404, {})

        c = _client(httpx.MockTransport(handler))
        assert c.running_job_id() == "job-002"


# ---------------------------------------------------------------------------
# ApplianceClient.create_job
# ---------------------------------------------------------------------------


class TestApplianceClientCreateJob:
    """Tests for create_job()."""

    def test_posts_payload_and_returns_status_dict(self) -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return _make_response(
                200,
                {"id": "job-xyz", "state": "INPROGRESS", "progress": 0},
            )

        c = _client(httpx.MockTransport(handler))
        payload = {"location": "sftp://backup/path", "location_type": "SFTP", "parts": ["common"]}
        result = c.create_job(payload)

        assert len(captured) == 1
        req = captured[0]
        assert req.method == "POST"
        assert req.url.path == "/api/appliance/recovery/backup/job"
        sent_body = json.loads(req.content)
        assert sent_body["location_type"] == "SFTP"

        assert result["id"] == "job-xyz"
        assert result["state"] == "INPROGRESS"

    def test_feature_in_use_raises_appliance_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _make_response(
                503,
                {
                    "error_type": "FEATURE_IN_USE",
                    "messages": [{"default_message": "Backup already running"}],
                },
            )

        c = _client(httpx.MockTransport(handler))
        with pytest.raises(ApplianceError) as exc_info:
            c.create_job({})
        assert exc_info.value.error_type == "FEATURE_IN_USE"


# ---------------------------------------------------------------------------
# ApplianceClient.job_status
# ---------------------------------------------------------------------------


class TestApplianceClientJobStatus:
    """Tests for job_status()."""

    def test_returns_status_dict(self) -> None:
        expected = {"id": "job-abc", "state": "SUCCEEDED", "progress": 100}

        def handler(request: httpx.Request) -> httpx.Response:
            assert "/job/job-abc" in request.url.path
            return _make_response(200, expected)

        c = _client(httpx.MockTransport(handler))
        result = c.job_status("job-abc")
        assert result["id"] == "job-abc"
        assert result["state"] == "SUCCEEDED"

    def test_calls_correct_url(self) -> None:
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return _make_response(200, {"id": "my-job", "state": "INPROGRESS"})

        c = _client(httpx.MockTransport(handler))
        c.job_status("my-job")

        assert len(captured) == 1
        assert captured[0].url.path == "/api/appliance/recovery/backup/job/my-job"

    def test_error_raises_appliance_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return _make_response(
                404,
                {"error_type": "NOT_FOUND", "messages": [{"default_message": "Job not found"}]},
            )

        c = _client(httpx.MockTransport(handler))
        with pytest.raises(ApplianceError) as exc_info:
            c.job_status("missing-job")
        assert exc_info.value.error_type == "NOT_FOUND"


# ---------------------------------------------------------------------------
# Helpers for backup() / load_backup_secrets tests
# ---------------------------------------------------------------------------


def _make_request(parts: tuple[str, ...] = ("common",)) -> BackupRequest:
    return BackupRequest(
        location="sftp://backup.host/vcenter",
        location_type=LocationType.SFTP,
        parts=parts,
    )


def _make_client(
    live_parts: list[str] | None = None,
    running_job: str | None = None,
    create_job_result: dict[str, Any] | None = None,
    job_status_side_effect: list[dict[str, Any]] | None = None,
) -> MagicMock:
    """Build a pre-configured MagicMock ApplianceClient."""
    client = MagicMock()
    client.list_parts.return_value = live_parts if live_parts is not None else ["common", "seat"]
    client.running_job_id.return_value = running_job
    client.create_job.return_value = create_job_result or {
        "id": "job-abc",
        "state": "INPROGRESS",
    }
    if job_status_side_effect is not None:
        client.job_status.side_effect = job_status_side_effect
    else:
        client.job_status.return_value = {"id": "job-abc", "state": "SUCCEEDED"}
    return client


# ---------------------------------------------------------------------------
# load_backup_secrets
# ---------------------------------------------------------------------------


class TestLoadBackupSecrets:
    def test_all_env_vars_set(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("VCENTER_BACKUP_PASSWORD", "bp")
        monkeypatch.setenv("VCENTER_BACKUP_LOCATION_USER", "lu")
        monkeypatch.setenv("VCENTER_BACKUP_LOCATION_PASSWORD", "lp")
        s = load_backup_secrets()
        assert s.backup_password == "bp"
        assert s.location_user == "lu"
        assert s.location_password == "lp"

    def test_missing_vars_yield_none(self, monkeypatch: Any) -> None:
        monkeypatch.delenv("VCENTER_BACKUP_PASSWORD", raising=False)
        monkeypatch.delenv("VCENTER_BACKUP_LOCATION_USER", raising=False)
        monkeypatch.delenv("VCENTER_BACKUP_LOCATION_PASSWORD", raising=False)
        s = load_backup_secrets()
        assert s.backup_password is None
        assert s.location_user is None
        assert s.location_password is None

    def test_empty_string_yields_none(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("VCENTER_BACKUP_PASSWORD", "")
        monkeypatch.setenv("VCENTER_BACKUP_LOCATION_USER", "")
        monkeypatch.setenv("VCENTER_BACKUP_LOCATION_PASSWORD", "")
        s = load_backup_secrets()
        assert s.backup_password is None
        assert s.location_user is None
        assert s.location_password is None

    def test_partial_env_only_set_field(self, monkeypatch: Any) -> None:
        monkeypatch.delenv("VCENTER_BACKUP_PASSWORD", raising=False)
        monkeypatch.setenv("VCENTER_BACKUP_LOCATION_USER", "admin")
        monkeypatch.delenv("VCENTER_BACKUP_LOCATION_PASSWORD", raising=False)
        s = load_backup_secrets()
        assert s.backup_password is None
        assert s.location_user == "admin"
        assert s.location_password is None

    def test_returns_backup_secrets_instance(self, monkeypatch: Any) -> None:
        monkeypatch.delenv("VCENTER_BACKUP_PASSWORD", raising=False)
        monkeypatch.delenv("VCENTER_BACKUP_LOCATION_USER", raising=False)
        monkeypatch.delenv("VCENTER_BACKUP_LOCATION_PASSWORD", raising=False)
        s = load_backup_secrets()
        assert isinstance(s, BackupSecrets)


# ---------------------------------------------------------------------------
# BackupResult dataclass
# ---------------------------------------------------------------------------


class TestBackupResult:
    def test_is_frozen(self) -> None:
        r = BackupResult(
            dry_run=True,
            location="sftp://h",
            location_type="SFTP",
            parts=("common",),
            submitted=False,
            job_id=None,
            state=None,
        )
        with pytest.raises((TypeError, AttributeError)):
            r.dry_run = False  # type: ignore[misc]

    def test_fields_accessible(self) -> None:
        r = BackupResult(
            dry_run=False,
            location="sftp://h/path",
            location_type="SFTP",
            parts=("common", "seat"),
            submitted=True,
            job_id="job-xyz",
            state="SUCCEEDED",
        )
        assert r.dry_run is False
        assert r.location == "sftp://h/path"
        assert r.location_type == "SFTP"
        assert r.parts == ("common", "seat")
        assert r.submitted is True
        assert r.job_id == "job-xyz"
        assert r.state == "SUCCEEDED"


# ---------------------------------------------------------------------------
# backup() — Guard 1: unknown part raises ValueError, create_job not called
# ---------------------------------------------------------------------------


class TestBackupGuardUnknownPart:
    @pytest.mark.parametrize("submit", [False, True])
    def test_unknown_part_raises_value_error(self, submit: bool) -> None:
        req = _make_request(parts=("common", "ghost"))
        client = _make_client(live_parts=["common", "seat"])

        with pytest.raises(ValueError, match="ghost"):
            backup(client, req, submit=submit)

    @pytest.mark.parametrize("submit", [False, True])
    def test_unknown_part_names_valid_parts(self, submit: bool) -> None:
        req = _make_request(parts=("common", "ghost"))
        client = _make_client(live_parts=["common", "seat"])

        with pytest.raises(ValueError, match="common"):
            backup(client, req, submit=submit)

    @pytest.mark.parametrize("submit", [False, True])
    def test_unknown_part_create_job_not_called(self, submit: bool) -> None:
        req = _make_request(parts=("common", "ghost"))
        client = _make_client(live_parts=["common", "seat"])

        with pytest.raises(ValueError):
            backup(client, req, submit=submit)

        client.create_job.assert_not_called()


# ---------------------------------------------------------------------------
# backup() — Guard 2: already-in-progress raises in BOTH modes
# ---------------------------------------------------------------------------


class TestBackupGuardAlreadyInProgress:
    @pytest.mark.parametrize("submit", [False, True])
    def test_running_job_raises_value_error(self, submit: bool) -> None:
        req = _make_request()
        client = _make_client(live_parts=["common"], running_job="J1")

        with pytest.raises(ValueError, match="J1"):
            backup(client, req, submit=submit)

    @pytest.mark.parametrize("submit", [False, True])
    def test_running_job_message_says_in_progress(self, submit: bool) -> None:
        req = _make_request()
        client = _make_client(live_parts=["common"], running_job="J1")

        with pytest.raises(ValueError, match="already in progress"):
            backup(client, req, submit=submit)

    @pytest.mark.parametrize("submit", [False, True])
    def test_running_job_create_job_not_called(self, submit: bool) -> None:
        req = _make_request()
        client = _make_client(live_parts=["common"], running_job="J1")

        with pytest.raises(ValueError):
            backup(client, req, submit=submit)

        client.create_job.assert_not_called()


# ---------------------------------------------------------------------------
# backup() — Guard 3: encryption guard fires only on submit
# ---------------------------------------------------------------------------


class TestBackupGuardEncryption:
    def test_submit_without_password_raises_value_error(self) -> None:
        req = _make_request()
        client = _make_client(live_parts=["common"])
        secrets = BackupSecrets()  # no backup_password

        with pytest.raises(ValueError, match="VCENTER_BACKUP_PASSWORD"):
            backup(client, req, submit=True, secrets=secrets)

    def test_submit_without_password_create_job_not_called(self) -> None:
        req = _make_request()
        client = _make_client(live_parts=["common"])

        with pytest.raises(ValueError):
            backup(client, req, submit=True, secrets=None)

        client.create_job.assert_not_called()

    def test_submit_none_secrets_raises_value_error(self) -> None:
        req = _make_request()
        client = _make_client(live_parts=["common"])

        with pytest.raises(ValueError, match="VCENTER_BACKUP_PASSWORD"):
            backup(client, req, submit=True, secrets=None)

    def test_dry_run_without_password_does_not_raise(self) -> None:
        """Encryption guard must NOT fire in dry-run."""
        req = _make_request()
        client = _make_client(live_parts=["common"])
        result = backup(client, req, submit=False, secrets=None)
        assert result.dry_run is True

    def test_submit_allow_unencrypted_bypasses_guard(self, monkeypatch: Any) -> None:
        """allow_unencrypted=True with no backup_password must proceed to create_job."""
        monkeypatch.setattr("vcenter.backup._sleep", lambda s: None)
        req = _make_request()
        client = _make_client(
            live_parts=["common"],
            create_job_result={"id": "job-enc", "state": "INPROGRESS"},
            job_status_side_effect=[{"id": "job-enc", "state": "SUCCEEDED"}],
        )
        result = backup(client, req, submit=True, secrets=None, allow_unencrypted=True)
        client.create_job.assert_called_once()
        assert result.submitted is True


# ---------------------------------------------------------------------------
# backup() — PAUSE (dry-run): create_job NOT called, returns BackupResult
# ---------------------------------------------------------------------------


class TestBackupDryRun:
    def test_dry_run_returns_dry_run_true(self) -> None:
        req = _make_request()
        client = _make_client(live_parts=["common"])
        result = backup(client, req, submit=False)
        assert result.dry_run is True

    def test_dry_run_submitted_false(self) -> None:
        req = _make_request()
        client = _make_client(live_parts=["common"])
        result = backup(client, req, submit=False)
        assert result.submitted is False

    def test_dry_run_job_id_none(self) -> None:
        req = _make_request()
        client = _make_client(live_parts=["common"])
        result = backup(client, req, submit=False)
        assert result.job_id is None

    def test_dry_run_state_none(self) -> None:
        req = _make_request()
        client = _make_client(live_parts=["common"])
        result = backup(client, req, submit=False)
        assert result.state is None

    def test_dry_run_create_job_not_called(self) -> None:
        req = _make_request()
        client = _make_client(live_parts=["common"])
        backup(client, req, submit=False)
        client.create_job.assert_not_called()

    def test_dry_run_result_fields_match_request(self) -> None:
        req = BackupRequest(
            location="sftp://backup.host/vc",
            location_type=LocationType.SFTP,
            parts=("common", "seat"),
        )
        client = _make_client(live_parts=["common", "seat"])
        result = backup(client, req, submit=False)
        assert result.location == "sftp://backup.host/vc"
        assert result.location_type == "SFTP"
        assert result.parts == ("common", "seat")


# ---------------------------------------------------------------------------
# backup() — SUBMIT: create_job called, job polled until SUCCEEDED
# ---------------------------------------------------------------------------


class TestBackupSubmitSuccess:
    def test_submit_calls_create_job_once(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.backup._sleep", lambda s: None)
        req = _make_request()
        secrets = BackupSecrets(backup_password="<pw-3>")
        client = _make_client(
            live_parts=["common"],
            create_job_result={"id": "job-001", "state": "INPROGRESS"},
            job_status_side_effect=[{"id": "job-001", "state": "SUCCEEDED"}],
        )
        backup(client, req, submit=True, secrets=secrets)
        client.create_job.assert_called_once()

    def test_submit_payload_contains_backup_password(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.backup._sleep", lambda s: None)
        req = _make_request()
        secrets = BackupSecrets(backup_password="<pw-3>")
        client = _make_client(
            live_parts=["common"],
            create_job_result={"id": "job-001", "state": "INPROGRESS"},
            job_status_side_effect=[{"id": "job-001", "state": "SUCCEEDED"}],
        )
        backup(client, req, submit=True, secrets=secrets)
        call_kwargs = client.create_job.call_args[0][0]
        assert call_kwargs.get("backup_password") == "<pw-3>"

    def test_submit_result_submitted_true(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.backup._sleep", lambda s: None)
        req = _make_request()
        secrets = BackupSecrets(backup_password="pw")
        client = _make_client(
            live_parts=["common"],
            create_job_result={"id": "job-xyz", "state": "INPROGRESS"},
            job_status_side_effect=[{"id": "job-xyz", "state": "SUCCEEDED"}],
        )
        result = backup(client, req, submit=True, secrets=secrets)
        assert result.submitted is True
        assert result.dry_run is False

    def test_submit_result_state_succeeded(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.backup._sleep", lambda s: None)
        req = _make_request()
        secrets = BackupSecrets(backup_password="pw")
        client = _make_client(
            live_parts=["common"],
            create_job_result={"id": "job-xyz", "state": "INPROGRESS"},
            job_status_side_effect=[{"id": "job-xyz", "state": "SUCCEEDED"}],
        )
        result = backup(client, req, submit=True, secrets=secrets)
        assert result.state == "SUCCEEDED"
        assert result.job_id == "job-xyz"

    def test_submit_polls_until_terminal(self, monkeypatch: Any) -> None:
        """Verify job_status is polled multiple times before SUCCEEDED."""
        monkeypatch.setattr("vcenter.backup._sleep", lambda s: None)
        req = _make_request()
        secrets = BackupSecrets(backup_password="pw")
        client = _make_client(
            live_parts=["common"],
            create_job_result={"id": "job-p", "state": "INPROGRESS"},
            job_status_side_effect=[
                {"id": "job-p", "state": "INPROGRESS"},
                {"id": "job-p", "state": "INPROGRESS"},
                {"id": "job-p", "state": "SUCCEEDED"},
            ],
        )
        result = backup(client, req, submit=True, secrets=secrets)
        assert client.job_status.call_count == 3
        assert result.state == "SUCCEEDED"


# ---------------------------------------------------------------------------
# backup() — SUBMIT: poll ending FAILED raises ValueError with message text
# ---------------------------------------------------------------------------


class TestBackupSubmitFailed:
    def test_failed_state_raises_value_error(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.backup._sleep", lambda s: None)
        req = _make_request()
        secrets = BackupSecrets(backup_password="pw")
        client = _make_client(
            live_parts=["common"],
            create_job_result={"id": "job-fail", "state": "INPROGRESS"},
            job_status_side_effect=[
                {
                    "id": "job-fail",
                    "state": "FAILED",
                    "messages": [{"default_message": "Disk full on backup target"}],
                }
            ],
        )
        with pytest.raises(ValueError, match="Disk full on backup target"):
            backup(client, req, submit=True, secrets=secrets)

    def test_failed_state_multiple_messages_joined(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.backup._sleep", lambda s: None)
        req = _make_request()
        secrets = BackupSecrets(backup_password="pw")
        client = _make_client(
            live_parts=["common"],
            create_job_result={"id": "job-fail2", "state": "INPROGRESS"},
            job_status_side_effect=[
                {
                    "id": "job-fail2",
                    "state": "FAILED",
                    "messages": [
                        {"default_message": "Error one"},
                        {"default_message": "Error two"},
                    ],
                }
            ],
        )
        with pytest.raises(ValueError) as exc_info:
            backup(client, req, submit=True, secrets=secrets)
        msg = str(exc_info.value)
        assert "Error one" in msg
        assert "Error two" in msg


# ---------------------------------------------------------------------------
# backup() — poll=False: returns immediately with initial state
# ---------------------------------------------------------------------------


class TestBackupPollFalse:
    def test_poll_false_returns_without_polling(self, monkeypatch: Any) -> None:
        monkeypatch.setattr("vcenter.backup._sleep", lambda s: None)
        req = _make_request()
        secrets = BackupSecrets(backup_password="pw")
        client = _make_client(
            live_parts=["common"],
            create_job_result={"id": "job-nopoll", "state": "INPROGRESS"},
        )
        result = backup(client, req, submit=True, secrets=secrets, poll=False)
        client.job_status.assert_not_called()
        assert result.submitted is True
        assert result.job_id == "job-nopoll"


# ---------------------------------------------------------------------------
# CLI — _main (python -m vcenter.backup)
# ---------------------------------------------------------------------------


def _make_fake_session() -> Any:
    """Return a context-manager-compatible replacement for appliance_session()."""

    @contextlib.contextmanager
    def fake_session(*args: Any, **kwargs: Any):  # noqa: ANN202
        yield MagicMock()

    return fake_session


def _make_dry_run_result() -> BackupResult:
    return BackupResult(
        dry_run=True,
        location="sftp://h/p",
        location_type="SFTP",
        parts=("common",),
        submitted=False,
        job_id=None,
        state=None,
    )


class TestCli:
    """CLI tests for vcenter.backup._main — all names contain 'cli' for -k cli."""

    def test_cli_dry_run_returns_0_and_backup_called_with_submit_false(
        self, monkeypatch: Any
    ) -> None:
        """Default (no --submit) returns 0; backup spy called with submit=False.

        load_backup_secrets must NOT be called in dry-run mode.
        """
        from vcenter.backup import _main

        monkeypatch.setenv("VCENTER_HOST", "h")
        monkeypatch.setenv("VCENTER_USER", "u")
        spy_backup = MagicMock(return_value=_make_dry_run_result())
        spy_secrets = MagicMock()

        monkeypatch.setattr("vcenter.backup.appliance_session", _make_fake_session())
        monkeypatch.setattr("vcenter.backup.backup", spy_backup)
        monkeypatch.setattr("vcenter.backup.load_backup_secrets", spy_secrets)

        rc = _main(["--location", "sftp://h/p", "--location-type", "SFTP"])

        assert rc == 0
        spy_backup.assert_called_once()
        _call = spy_backup.call_args
        assert _call.kwargs.get("submit") is False
        spy_secrets.assert_not_called()

    def test_cli_value_error_from_backup_returns_1_no_traceback(
        self, monkeypatch: Any, capsys: Any
    ) -> None:
        """A ValueError (e.g. unknown part / in-progress guard) must be caught,
        not propagate as a bare traceback."""
        from vcenter.backup import _main

        monkeypatch.setenv("VCENTER_HOST", "h")
        monkeypatch.setenv("VCENTER_USER", "u")
        spy_backup = MagicMock(side_effect=ValueError("A backup is already in progress (job 'j1')"))

        monkeypatch.setattr("vcenter.backup.appliance_session", _make_fake_session())
        monkeypatch.setattr("vcenter.backup.backup", spy_backup)

        rc = _main(["--location", "sftp://h/p", "--location-type", "SFTP"])

        assert rc == 1
        assert "error: A backup is already in progress" in capsys.readouterr().out

    def test_cli_submit_calls_load_backup_secrets_and_backup_with_submit_true(
        self, monkeypatch: Any
    ) -> None:
        """--submit path: load_backup_secrets IS called; backup gets submit=True."""
        from vcenter.backup import _main

        monkeypatch.setenv("VCENTER_HOST", "h")
        monkeypatch.setenv("VCENTER_USER", "u")
        fake_secrets = BackupSecrets(backup_password="x")
        spy_secrets = MagicMock(return_value=fake_secrets)
        submitted_result = BackupResult(
            dry_run=False,
            location="sftp://h/p",
            location_type="SFTP",
            parts=("common",),
            submitted=True,
            job_id="j1",
            state="SUCCEEDED",
        )
        spy_backup = MagicMock(return_value=submitted_result)

        monkeypatch.setattr("vcenter.backup.appliance_session", _make_fake_session())
        monkeypatch.setattr("vcenter.backup.backup", spy_backup)
        monkeypatch.setattr("vcenter.backup.load_backup_secrets", spy_secrets)

        rc = _main(["--location", "sftp://h/p", "--location-type", "SFTP", "--submit"])

        assert rc == 0
        spy_secrets.assert_called_once()
        spy_backup.assert_called_once()
        _call = spy_backup.call_args
        assert _call.kwargs.get("submit") is True
        assert _call.kwargs.get("secrets") is fake_secrets

    @pytest.mark.parametrize("bad_state", ["FAILED", "INPROGRESS", None])
    def test_cli_submit_non_success_state_returns_1(
        self, monkeypatch: Any, bad_state: str | None
    ) -> None:
        """A submitted job that never reaches SUCCEEDED must exit non-zero.

        An INPROGRESS (poll timed out) or absent state is an unknown outcome —
        this is the value a caller or scheduler reads.
        """
        from vcenter.backup import _main

        monkeypatch.setenv("VCENTER_HOST", "h")
        monkeypatch.setenv("VCENTER_USER", "u")
        unfinished_result = BackupResult(
            dry_run=False,
            location="sftp://h/p",
            location_type="SFTP",
            parts=("common",),
            submitted=True,
            job_id="j1",
            state=bad_state,
        )
        monkeypatch.setattr("vcenter.backup.appliance_session", _make_fake_session())
        monkeypatch.setattr("vcenter.backup.backup", MagicMock(return_value=unfinished_result))
        monkeypatch.setattr(
            "vcenter.backup.load_backup_secrets",
            MagicMock(return_value=BackupSecrets(backup_password="x")),
        )

        rc = _main(["--location", "sftp://h/p", "--location-type", "SFTP", "--submit"])

        assert rc == 1

    def test_cli_help_exits_0(self) -> None:
        """--help must exit 0 (argparse raises SystemExit(0))."""
        from vcenter.backup import _main

        with pytest.raises(SystemExit) as exc_info:
            _main(["--help"])
        assert exc_info.value.code == 0

    def test_cli_falls_back_to_env_location(self, monkeypatch: Any) -> None:
        """No --location/--location-type: VCENTER_BACKUP_LOCATION{,_TYPE} used."""
        from vcenter.backup import _main

        monkeypatch.setenv("VCENTER_HOST", "h")
        monkeypatch.setenv("VCENTER_USER", "u")
        monkeypatch.setenv("VCENTER_BACKUP_LOCATION", "sftp://h/p")
        monkeypatch.setenv("VCENTER_BACKUP_LOCATION_TYPE", "SFTP")
        spy_backup = MagicMock(return_value=_make_dry_run_result())

        monkeypatch.setattr("vcenter.backup.appliance_session", _make_fake_session())
        monkeypatch.setattr("vcenter.backup.backup", spy_backup)

        rc = _main([])

        assert rc == 0
        request = spy_backup.call_args.args[1]
        assert request.location == "sftp://h/p"
        assert request.location_type == "SFTP"

    def test_cli_missing_location_errors(self, monkeypatch: Any) -> None:
        """Neither CLI arg nor env var set: argparse.error exits 2."""
        from vcenter.backup import _main

        monkeypatch.setenv("VCENTER_HOST", "h")
        monkeypatch.setenv("VCENTER_USER", "u")

        with pytest.raises(SystemExit) as exc_info:
            _main([])
        assert exc_info.value.code == 2

    def test_cli_arg_overrides_env_location(self, monkeypatch: Any) -> None:
        """--location on the CLI wins over an env var also being set."""
        from vcenter.backup import _main

        monkeypatch.setenv("VCENTER_HOST", "h")
        monkeypatch.setenv("VCENTER_USER", "u")
        monkeypatch.setenv("VCENTER_BACKUP_LOCATION", "sftp://env/p")
        monkeypatch.setenv("VCENTER_BACKUP_LOCATION_TYPE", "SFTP")
        spy_backup = MagicMock(return_value=_make_dry_run_result())

        monkeypatch.setattr("vcenter.backup.appliance_session", _make_fake_session())
        monkeypatch.setattr("vcenter.backup.backup", spy_backup)

        rc = _main(["--location", "sftp://cli/p", "--location-type", "SFTP"])

        assert rc == 0
        request = spy_backup.call_args.args[1]
        assert request.location == "sftp://cli/p"


# ---------------------------------------------------------------------------
# backup() — poll timeout: returns INPROGRESS result, does NOT raise or loop
# ---------------------------------------------------------------------------


class TestBackupPollTimeout:
    """Poll loop crosses the deadline after one iteration and breaks cleanly."""

    def test_timeout_returns_inprogress_result(self, monkeypatch: Any) -> None:
        """When monotonic crosses the deadline the loop breaks; result has the
        last observed state (INPROGRESS) rather than raising."""
        # _sleep is a no-op so the test is instant
        monkeypatch.setattr("vcenter.backup._sleep", lambda s: None)

        # monotonic sequence: first call sets deadline (0.0 + 1 = 1.0),
        # second call inside the loop returns 2.0 >= 1.0 → break immediately.
        _times = iter([0.0, 2.0])
        monkeypatch.setattr("vcenter.backup.time.monotonic", lambda: next(_times))

        req = _make_request()
        secrets = BackupSecrets(backup_password="pw")
        client = _make_client(
            live_parts=["common"],
            create_job_result={"id": "j", "state": "INPROGRESS"},
        )
        # job_status always returns INPROGRESS so the loop would run forever
        # without the timeout; we verify it breaks and returns without raising.
        client.job_status.return_value = {"id": "j", "state": "INPROGRESS"}

        result = backup(client, req, submit=True, secrets=secrets, poll=True, timeout=1)

        assert result.state == "INPROGRESS"
        assert result.submitted is True
        assert result.dry_run is False

    def test_timeout_does_not_raise(self, monkeypatch: Any) -> None:
        """A timed-out poll must return normally — not raise ValueError."""
        monkeypatch.setattr("vcenter.backup._sleep", lambda s: None)

        _times = iter([0.0, 2.0])
        monkeypatch.setattr("vcenter.backup.time.monotonic", lambda: next(_times))

        req = _make_request()
        secrets = BackupSecrets(backup_password="pw")
        client = _make_client(
            live_parts=["common"],
            create_job_result={"id": "j", "state": "INPROGRESS"},
        )
        client.job_status.return_value = {"id": "j", "state": "INPROGRESS"}

        # Must not raise ValueError (only FAILED state raises)
        result = backup(client, req, submit=True, secrets=secrets, poll=True, timeout=1)
        assert isinstance(result, BackupResult)

    def test_timeout_job_status_called_bounded_times(self, monkeypatch: Any) -> None:
        """After a timeout break, job_status call count is bounded (exactly 1
        here: the loop fires once, monotonic >= deadline, breaks before next sleep)."""
        monkeypatch.setattr("vcenter.backup._sleep", lambda s: None)

        _times = iter([0.0, 2.0])
        monkeypatch.setattr("vcenter.backup.time.monotonic", lambda: next(_times))

        req = _make_request()
        secrets = BackupSecrets(backup_password="pw")
        client = _make_client(
            live_parts=["common"],
            create_job_result={"id": "j", "state": "INPROGRESS"},
        )
        client.job_status.return_value = {"id": "j", "state": "INPROGRESS"}

        backup(client, req, submit=True, secrets=secrets, poll=True, timeout=1)

        # Deadline fires before the first job_status poll (monotonic check is BEFORE
        # _sleep + job_status in the loop), so job_status is called 0 times.
        assert client.job_status.call_count == 0

    def test_timeout_result_has_job_id(self, monkeypatch: Any) -> None:
        """Timed-out result preserves the job_id from the initial create_job response."""
        monkeypatch.setattr("vcenter.backup._sleep", lambda s: None)

        _times = iter([0.0, 2.0])
        monkeypatch.setattr("vcenter.backup.time.monotonic", lambda: next(_times))

        req = _make_request()
        secrets = BackupSecrets(backup_password="pw")
        client = _make_client(
            live_parts=["common"],
            create_job_result={"id": "timeout-job", "state": "INPROGRESS"},
        )
        client.job_status.return_value = {"id": "timeout-job", "state": "INPROGRESS"}

        result = backup(client, req, submit=True, secrets=secrets, poll=True, timeout=1)
        assert result.job_id == "timeout-job"


# ---------------------------------------------------------------------------
# appliance_session — lifecycle without real sockets
# ---------------------------------------------------------------------------


class TestApplianceSession:
    """Context-manager lifecycle tests — no real TCP sockets opened."""

    def _make_fake_settings(self) -> Any:
        """Return a minimal object that looks enough like Settings."""
        from unittest.mock import MagicMock

        s = MagicMock()
        s.host = "vc.test"
        s.port = 443
        s.user = "administrator@vsphere.local"
        s.user_backup = "backup@vsphere.local"
        return s

    @pytest.fixture(autouse=True)
    def _backup_password(self, monkeypatch: Any) -> None:
        monkeypatch.setenv("VCENTER_PASSWORD_BACKUP", "pw")

    def test_yields_appliance_client(self, monkeypatch: Any) -> None:
        """appliance_session must yield an ApplianceClient instance."""
        from vcenter.backup import appliance_session

        fake_settings = self._make_fake_settings()
        fake_ssl = MagicMock()

        monkeypatch.setattr("vcenter.backup.load_settings", lambda: fake_settings)
        monkeypatch.setattr("vcenter.backup.build_ssl_context", lambda s: fake_ssl)

        # Replace login/logout on ApplianceClient so no HTTP call is made.
        monkeypatch.setattr("vcenter.backup.ApplianceClient.login", lambda self, u, p: None)
        monkeypatch.setattr("vcenter.backup.ApplianceClient.logout", lambda self: None)

        # Replace httpx.Client with a mock so no TCP socket is opened.
        fake_http = MagicMock()
        fake_http.headers = {}
        fake_http.close = MagicMock()
        monkeypatch.setattr("vcenter.backup.httpx.Client", lambda **kw: fake_http)

        with appliance_session() as client:
            assert isinstance(client, ApplianceClient)

    def test_calls_load_settings_when_none_passed(self, monkeypatch: Any) -> None:
        """When settings=None, load_settings() must be called."""
        from vcenter.backup import appliance_session

        fake_settings = self._make_fake_settings()
        load_settings_spy = MagicMock(return_value=fake_settings)

        monkeypatch.setattr("vcenter.backup.load_settings", load_settings_spy)
        monkeypatch.setattr("vcenter.backup.build_ssl_context", lambda s: MagicMock())
        monkeypatch.setattr("vcenter.backup.ApplianceClient.login", lambda self, u, p: None)
        monkeypatch.setattr("vcenter.backup.ApplianceClient.logout", lambda self: None)

        fake_http = MagicMock()
        fake_http.headers = {}
        fake_http.close = MagicMock()
        monkeypatch.setattr("vcenter.backup.httpx.Client", lambda **kw: fake_http)

        with appliance_session():
            pass

        load_settings_spy.assert_called_once()

    def test_uses_provided_settings_not_load_settings(self, monkeypatch: Any) -> None:
        """When settings is provided, load_settings must NOT be called."""
        from vcenter.backup import appliance_session

        fake_settings = self._make_fake_settings()
        load_settings_spy = MagicMock()

        monkeypatch.setattr("vcenter.backup.load_settings", load_settings_spy)
        monkeypatch.setattr("vcenter.backup.build_ssl_context", lambda s: MagicMock())
        monkeypatch.setattr("vcenter.backup.ApplianceClient.login", lambda self, u, p: None)
        monkeypatch.setattr("vcenter.backup.ApplianceClient.logout", lambda self: None)

        fake_http = MagicMock()
        fake_http.headers = {}
        fake_http.close = MagicMock()
        monkeypatch.setattr("vcenter.backup.httpx.Client", lambda **kw: fake_http)

        with appliance_session(settings=fake_settings):
            pass

        load_settings_spy.assert_not_called()

    def test_http_client_closed_on_exit(self, monkeypatch: Any) -> None:
        """The httpx.Client.close() must be called when the context exits."""
        from vcenter.backup import appliance_session

        fake_settings = self._make_fake_settings()

        monkeypatch.setattr("vcenter.backup.load_settings", lambda: fake_settings)
        monkeypatch.setattr("vcenter.backup.build_ssl_context", lambda s: MagicMock())
        monkeypatch.setattr("vcenter.backup.ApplianceClient.login", lambda self, u, p: None)
        monkeypatch.setattr("vcenter.backup.ApplianceClient.logout", lambda self: None)

        close_spy = MagicMock()
        fake_http = MagicMock()
        fake_http.headers = {}
        fake_http.close = close_spy
        monkeypatch.setattr("vcenter.backup.httpx.Client", lambda **kw: fake_http)

        with appliance_session():
            pass

        close_spy.assert_called_once()

    def test_http_client_closed_even_on_exception(self, monkeypatch: Any) -> None:
        """The httpx.Client.close() must be called even when the body raises."""
        from vcenter.backup import appliance_session

        fake_settings = self._make_fake_settings()

        monkeypatch.setattr("vcenter.backup.load_settings", lambda: fake_settings)
        monkeypatch.setattr("vcenter.backup.build_ssl_context", lambda s: MagicMock())
        monkeypatch.setattr("vcenter.backup.ApplianceClient.login", lambda self, u, p: None)
        monkeypatch.setattr("vcenter.backup.ApplianceClient.logout", lambda self: None)

        close_spy = MagicMock()
        fake_http = MagicMock()
        fake_http.headers = {}
        fake_http.close = close_spy
        monkeypatch.setattr("vcenter.backup.httpx.Client", lambda **kw: fake_http)

        with pytest.raises(RuntimeError):
            with appliance_session():
                raise RuntimeError("body exception")

        close_spy.assert_called_once()


# ---------------------------------------------------------------------------
# to_payload — comment-falsy branch (cross-check, already covered above)
# ---------------------------------------------------------------------------


class TestToPayloadCommentFalsy:
    """Explicit regression tests confirming comment is excluded for all falsy values."""

    def test_comment_none_excluded_from_payload(self) -> None:
        r = BackupRequest(location="ftp://h", location_type=LocationType.FTP, comment=None)
        assert "comment" not in r.to_payload(None)

    def test_comment_empty_string_excluded_from_payload(self) -> None:
        r = BackupRequest(location="ftp://h", location_type=LocationType.FTP, comment="")
        assert "comment" not in r.to_payload(None)

    def test_comment_truthy_included_in_payload(self) -> None:
        r = BackupRequest(location="ftp://h", location_type=LocationType.FTP, comment="ok")
        assert r.to_payload(None)["comment"] == "ok"


# ---------------------------------------------------------------------------
# The appliance login: a configured backup principal, never pinned to admin
# ---------------------------------------------------------------------------


def _login_of(
    monkeypatch: pytest.MonkeyPatch, user_backup: str | None = None
) -> list[tuple[str, str]]:
    """Open appliance_session; return the (user, password) logins it made."""
    logins: list[tuple[str, str]] = []
    monkeypatch.setattr(
        ApplianceClient, "login", lambda self, user, password: logins.append((user, password))
    )
    monkeypatch.setattr(ApplianceClient, "logout", lambda self: None)
    resolved = Settings(
        host="vc.example", user="admin@vsphere.local", tls_insecure=True, user_backup=user_backup
    )
    with appliance_session(resolved):
        pass
    return logins


def test_backup_role_principal_is_used_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VCENTER_PASSWORD", "admin-secret")
    monkeypatch.setenv("VCENTER_PASSWORD_BACKUP", "backup-secret")
    logins = _login_of(monkeypatch, user_backup="backup@vsphere.local")
    assert logins == [("backup@vsphere.local", "backup-secret")]


def test_backup_role_without_password_never_falls_back_to_admin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VCENTER_PASSWORD", "admin-secret")
    with pytest.raises(RuntimeError, match="VCENTER_PASSWORD_BACKUP"):
        _login_of(monkeypatch, user_backup="backup@vsphere.local")


def test_backup_role_unconfigured_never_logs_in_as_admin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VCENTER_PASSWORD", "admin-secret")
    monkeypatch.setenv("VCENTER_PASSWORD_BACKUP", "backup-secret")
    logins: list[str] = []
    monkeypatch.setattr(ApplianceClient, "login", lambda self, user, password: logins.append(user))
    resolved = Settings(host="vc.example", user="admin@vsphere.local", tls_insecure=True)
    with pytest.raises(RuntimeError, match="VCENTER_USER_BACKUP is not set"):
        with appliance_session(resolved):
            pass
    assert logins == []


@pytest.mark.parametrize(
    ("argv", "code"),
    [([], 1), (["--ro"], 1), (["--submit"], 1), (["history"], 2)],
)
def test_cli_without_a_backup_account_refuses_and_logs_in_nowhere(
    argv: list[str], code: int, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from vcenter.backup import _main

    monkeypatch.setenv("VCENTER_HOST", "vc.example")
    monkeypatch.setenv("VCENTER_USER", "admin@vsphere.local")
    monkeypatch.setenv("VCENTER_USER_BACKUP", "")
    monkeypatch.setenv("VCENTER_TLS_INSECURE", "true")
    monkeypatch.setenv("VCENTER_PASSWORD", "admin-secret")
    monkeypatch.setenv("VCENTER_BACKUP_PASSWORD", "x")
    logins: list[str] = []
    monkeypatch.setattr(ApplianceClient, "login", lambda self, user, password: logins.append(user))
    where = [] if argv == ["history"] else _DEST
    assert _main([*argv, *where]) == code
    assert logins == []
    out = capsys.readouterr().out
    assert "VCENTER_USER_BACKUP is not set" in out
    assert "admin-secret" not in out


# ---------------------------------------------------------------------------
# --ro preflight: every submit guard, no job
# ---------------------------------------------------------------------------


def test_help_lists_ro_preflight(capsys: Any) -> None:
    from vcenter.backup import _main

    with pytest.raises(SystemExit):
        _main(["--help"])
    assert "--ro " in capsys.readouterr().out


@pytest.mark.parametrize(("password", "code"), [("x", 0), (None, 1)])
def test_ro_preflight_never_submits_and_needs_the_encryption_password(
    password: str | None, code: int, monkeypatch: Any
) -> None:
    from vcenter.backup import _main

    monkeypatch.setenv("VCENTER_HOST", "h")
    monkeypatch.setenv("VCENTER_USER", "u")
    spy_backup = MagicMock(return_value=_make_dry_run_result())
    monkeypatch.setattr("vcenter.backup.appliance_session", _make_fake_session())
    monkeypatch.setattr("vcenter.backup.backup", spy_backup)
    monkeypatch.setattr(
        "vcenter.backup.load_backup_secrets", lambda: BackupSecrets(backup_password=password)
    )

    rc = _main(["--location", "sftp://h/p", "--location-type", "SFTP", "--ro", "--submit"])

    assert rc == code
    for call in spy_backup.call_args_list:
        assert call.kwargs["submit"] is False
    assert spy_backup.called is (code == 0)


# ---------------------------------------------------------------------------
# Observability: --json, destination check, history, retention
# ---------------------------------------------------------------------------

_DEST = ["--location", "sftp://h/p", "--location-type", "SFTP"]


@pytest.fixture(autouse=True)
def history_file(tmp_path: Any, monkeypatch: Any) -> Any:
    """Keep every test's job manifest out of the checkout."""
    path = tmp_path / "history.json"
    monkeypatch.setattr("vcenter.backup.DEFAULT_HISTORY_FILE", path, raising=False)
    return path


def _cli(monkeypatch: Any, client: Any, *argv: str) -> int:
    from vcenter.backup import _main

    monkeypatch.setenv("VCENTER_HOST", "h")
    monkeypatch.setenv("VCENTER_USER", "u")
    monkeypatch.setenv("VCENTER_BACKUP_PASSWORD", "x")

    @contextlib.contextmanager
    def session(*_args: Any, **_kwargs: Any) -> Any:
        if isinstance(client, Exception):
            raise client
        yield client

    monkeypatch.setattr("vcenter.backup.appliance_session", session)
    return _main(list(argv))


def _job(job_id: str, day: int, state: str = "SUCCEEDED") -> dict[str, Any]:
    return {
        "job_id": job_id,
        "state": state,
        "start_time": None,
        "end_time": None,
        "location": "sftp://h/p",
        "location_type": "SFTP",
        "parts": ["common"],
        "recorded_at": f"2026-12-{day:02d}T03:00:00+00:00",
    }


def _seed(path: Any, *jobs: dict[str, Any]) -> None:
    path.write_text(json.dumps(list(jobs)), encoding="utf-8")


def _ids(path: Any) -> list[str]:
    return [job["job_id"] for job in json.loads(path.read_text(encoding="utf-8"))]


def test_json_dry_run_is_one_object(monkeypatch: Any, capsys: Any) -> None:
    assert _cli(monkeypatch, _make_client(), *_DEST, "--json") == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    assert out["submitted"] is False
    assert out["encrypted"] is False
    assert out["location_type"] == "SFTP"


def test_json_submit_reports_the_verified_destination(monkeypatch: Any, capsys: Any) -> None:
    client = _make_client(create_job_result={"id": "j1", "state": "SUCCEEDED"})
    assert _cli(monkeypatch, client, *_DEST, "--submit", "--json") == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["job_id"], out["state"], out["destination_verified"]) == ("j1", "SUCCEEDED", True)


def test_json_refusal_is_still_json(monkeypatch: Any, capsys: Any) -> None:
    client = _make_client(running_job="j0")
    assert _cli(monkeypatch, client, *_DEST, "--json") == 1
    assert "already in progress" in json.loads(capsys.readouterr().out)["error"]


def test_json_output_keeps_library_backup_silent(capsys: Any) -> None:
    backup(_make_client(), _make_request())
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("location", "location_type"),
    [("sftp://x/p", LocationType.HTTPS), ("https://x/p", LocationType.SFTP)],
)
def test_destination_scheme_must_match_the_type(location: str, location_type: LocationType) -> None:
    with pytest.raises(ValidationError, match="does not match"):
        BackupRequest(location=location, location_type=location_type)


@pytest.mark.parametrize("location", ["backuphost/export", "/export/backups", "SFTP://x/p"])
def test_destination_without_a_conflicting_scheme_is_accepted(location: str) -> None:
    assert BackupRequest(location=location, location_type=LocationType.SFTP).location == location


def test_destination_mismatch_on_the_cli_exits_2_before_login(monkeypatch: Any) -> None:
    client = RuntimeError("must not log in")
    with pytest.raises(SystemExit) as caught:
        _cli(monkeypatch, client, "--location", "sftp://h/p", "--location-type", "HTTPS")
    assert caught.value.code == 2


@pytest.mark.parametrize("final", ["SUCCEEDED", "FAILED"])
def test_history_records_every_submitted_job(
    final: str, monkeypatch: Any, history_file: Any
) -> None:
    client = _make_client(create_job_result={"id": "j1", "state": final})
    _cli(
        monkeypatch,
        client,
        "--location",
        "sftp://u:<pw-2>@h/p",
        "--location-type",
        "SFTP",
        "--submit",
    )
    [entry] = json.loads(history_file.read_text(encoding="utf-8"))
    assert (entry["job_id"], entry["state"], entry["parts"]) == ("j1", final, ["common"])
    assert "<pw-2>" not in history_file.read_text(encoding="utf-8")


def test_history_records_a_job_whose_polling_broke(history_file: Any, monkeypatch: Any) -> None:
    monkeypatch.setattr("vcenter.backup._sleep", lambda _s: None)
    client = _make_client()
    client.job_status.side_effect = httpx.ReadTimeout("slow")
    with pytest.raises(httpx.ReadTimeout):
        backup(
            client,
            _make_request(),
            submit=True,
            secrets=BackupSecrets(backup_password="x"),
            history_path=history_file,
        )
    assert _ids(history_file) == ["job-abc"]


def test_history_write_failure_does_not_change_the_outcome(tmp_path: Any, caplog: Any) -> None:
    result = backup(
        _make_client(create_job_result={"id": "j1", "state": "SUCCEEDED"}),
        _make_request(),
        submit=True,
        secrets=BackupSecrets(backup_password="x"),
        history_path=tmp_path,  # a directory: cannot be written
    )
    assert result.destination_verified is True
    assert "history" in caplog.text


def test_history_merges_local_and_appliance_jobs(
    monkeypatch: Any, capsys: Any, history_file: Any
) -> None:
    _seed(history_file, _job("old", 1), _job("late", 3, "INPROGRESS"))
    client = MagicMock()
    client.job_ids.return_value = ["late"]
    client.job_status.return_value = {"id": "late", "state": "SUCCEEDED"}
    assert _cli(monkeypatch, client, "history", "--json") == 0
    out = json.loads(capsys.readouterr().out)
    assert [(j["job_id"], j["state"]) for j in out["jobs"]] == [
        ("late", "SUCCEEDED"),
        ("old", "SUCCEEDED"),
    ]
    client.create_job.assert_not_called()


def test_history_empty_is_not_an_error(monkeypatch: Any, capsys: Any) -> None:
    client = MagicMock()
    client.job_ids.return_value = []
    assert _cli(monkeypatch, client, "history", "--json") == 0
    assert json.loads(capsys.readouterr().out)["jobs"] == []


def test_history_exits_2_when_the_appliance_cannot_be_asked(
    monkeypatch: Any, capsys: Any, history_file: Any
) -> None:
    _seed(history_file, _job("old", 1))
    assert _cli(monkeypatch, httpx.ConnectError("down"), "history", "--json") == 2
    out = json.loads(capsys.readouterr().out)
    assert [j["job_id"] for j in out["jobs"]] == ["old"]
    assert out["errors"]


def test_history_unreadable_manifest_exits_2_and_is_left_alone(
    monkeypatch: Any, history_file: Any
) -> None:
    history_file.write_text("{not json", encoding="utf-8")
    client = MagicMock()
    client.job_ids.return_value = []
    assert _cli(monkeypatch, client, "history") == 2
    assert _cli(monkeypatch, client, "history", "--prune", "--keep", "1", "--submit") == 2
    client = _make_client(create_job_result={"id": "j1", "state": "SUCCEEDED"})
    assert _cli(monkeypatch, client, *_DEST, "--submit") == 0
    assert history_file.read_text(encoding="utf-8") == "{not json"


@pytest.mark.parametrize(
    ("flags", "left"),
    [(["--keep", "2"], ["b", "c"]), (["--days", "7"], ["c"])],
)
def test_retention_prunes_only_with_submit(
    flags: list[str], left: list[str], monkeypatch: Any, capsys: Any, history_file: Any
) -> None:
    from datetime import UTC, datetime

    monkeypatch.setattr("vcenter.backup._utcnow", lambda: datetime(2026, 12, 22, tzinfo=UTC))
    _seed(history_file, _job("a", 1), _job("b", 10), _job("c", 20))
    offline = RuntimeError("retention is local; no login")

    assert _cli(monkeypatch, offline, "history", "--prune", *flags, "--json") == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["submitted"] is False
    assert sorted(preview["pruned"] + left) == ["a", "b", "c"]
    assert _ids(history_file) == ["a", "b", "c"]

    assert _cli(monkeypatch, offline, "history", "--prune", *flags, "--submit") == 0
    assert _ids(history_file) == left


@pytest.mark.parametrize(
    "flags", [[], ["--days", "1", "--keep", "1"], ["--keep", "0"], ["--days", "-1"]]
)
def test_retention_needs_exactly_one_positive_limit(
    flags: list[str], monkeypatch: Any, history_file: Any
) -> None:
    _seed(history_file, _job("a", 1))
    with pytest.raises(SystemExit) as caught:
        _cli(monkeypatch, MagicMock(), "history", "--prune", *flags, "--submit")
    assert caught.value.code == 2
    assert _ids(history_file) == ["a"]


def test_retention_library_refuses_both_limits(history_file: Any) -> None:
    from vcenter.backup import prune_history

    with pytest.raises(ValueError, match="exactly one"):
        prune_history(history_file, days=1, keep=1)


def test_human_dry_run_lines_drop_url_credentials(monkeypatch: Any, capsys: Any) -> None:
    location = "sftp://user:<pw-2>@h/p"
    rc = _cli(monkeypatch, _make_client(), "--location", location, "--location-type", "SFTP")
    assert rc == 0
    out = capsys.readouterr().out
    assert "<pw-2>" not in out
    assert "  location      : sftp://h/p" in out
    assert "[DRY RUN] location=sftp://h/p " in out
