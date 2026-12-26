"""test_creds.py — hermetic unit tests for vcenter.creds.

Credentials are resolved only via role-suffixed env vars, set by a secret manager before the
process starts. No real network or vault is contacted, and no live vCenter connection
is ever made.
"""

from __future__ import annotations

import pytest

from vcenter import creds
from vcenter.config import Settings

SETTINGS = Settings(
    host="vc.example",
    user="administrator@vsphere.local",
    user_ro="ro@vsphere.local",
    user_ops="ops@vsphere.local",
    user_rw="rw@vsphere.local",
)


def _fake_load_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(creds, "load_settings", lambda: SETTINGS)


# ---------------------------------------------------------------------------
# require_password: environment only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("role", "env_var"),
    [
        ("ro", "VCENTER_PASSWORD_RO"),
        ("ops", "VCENTER_PASSWORD_OPS"),
        ("rw", "VCENTER_PASSWORD_RW"),
        ("admin", "VCENTER_PASSWORD"),
    ],
)
def test_require_password_missing_names_the_variable_and_role(
    monkeypatch: pytest.MonkeyPatch, role: creds.Role, env_var: str
) -> None:
    monkeypatch.delenv(env_var, raising=False)
    with pytest.raises(RuntimeError) as exc_info:
        creds.require_password(SETTINGS, role=role)
    assert f"so that {env_var} is set only" in str(exc_info.value)
    assert f"--role {role}" in str(exc_info.value)


def test_require_password_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VCENTER_PASSWORD_RO", "s3cret")
    assert creds.require_password(SETTINGS, role="ro") == "s3cret"


def test_no_httpx_import_remains() -> None:
    # There is no direct-to-vault fallback (or httpx dependency) here -- this is a
    # static guard against one creeping in. It could be imported
    # inside a function (not at module scope), so check the source text directly.
    import inspect

    import vcenter.creds as creds_module

    assert "import httpx" not in inspect.getsource(creds_module)


# ---------------------------------------------------------------------------
# role-aware resolution (RO / RW / admin / ops)
# ---------------------------------------------------------------------------


def test_user_for_role_maps_each_role() -> None:
    assert SETTINGS.user_for_role("ro") == "ro@vsphere.local"
    assert SETTINGS.user_for_role("ops") == "ops@vsphere.local"
    assert SETTINGS.user_for_role("rw") == "rw@vsphere.local"
    assert SETTINGS.user_for_role("admin") == "administrator@vsphere.local"


def test_user_for_role_unset_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VCENTER_USER_RW", raising=False)
    monkeypatch.delenv("VCENTER_USER_OPS", raising=False)
    bare = Settings(host="vc.example", user="administrator@vsphere.local")
    with pytest.raises(ValueError, match="VCENTER_USER_RW"):
        bare.user_for_role("rw")
    with pytest.raises(ValueError, match="VCENTER_USER_OPS"):
        bare.user_for_role("ops")
    # admin always resolves (it is the required `user`).
    assert bare.user_for_role("admin") == "administrator@vsphere.local"


def test_require_password_rw_env_isolated_from_ro(monkeypatch: pytest.MonkeyPatch) -> None:
    """VCENTER_PASSWORD_RW satisfies rw and does NOT leak into ro."""
    monkeypatch.setenv("VCENTER_PASSWORD_RW", "rw-env")
    monkeypatch.delenv("VCENTER_PASSWORD_RO", raising=False)
    assert creds.require_password(SETTINGS, "rw") == "rw-env"
    with pytest.raises(RuntimeError, match="VCENTER_PASSWORD_RO"):
        creds.require_password(SETTINGS, "ro")


def test_require_password_ops_env_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    """VCENTER_PASSWORD_OPS satisfies ops and does NOT leak into ro or rw."""
    monkeypatch.setenv("VCENTER_PASSWORD_OPS", "ops-env")
    monkeypatch.delenv("VCENTER_PASSWORD_RW", raising=False)
    monkeypatch.delenv("VCENTER_PASSWORD_RO", raising=False)
    assert creds.require_password(SETTINGS, "ops") == "ops-env"
    with pytest.raises(RuntimeError, match="VCENTER_PASSWORD_RW"):
        creds.require_password(SETTINGS, "rw")
    with pytest.raises(RuntimeError, match="VCENTER_PASSWORD_RO"):
        creds.require_password(SETTINGS, "ro")


# ---------------------------------------------------------------------------
# _main(["status"])
# ---------------------------------------------------------------------------


def test_main_status_resolvable_via_env(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _fake_load_settings(monkeypatch)
    monkeypatch.setenv("VCENTER_PASSWORD", "env-pw")

    rc = creds._main(["status"])

    assert rc == 0
    out = capsys.readouterr().out
    assert "resolvable" in out
    assert "env-pw" not in out  # value never printed


def test_main_status_not_resolvable(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    _fake_load_settings(monkeypatch)
    monkeypatch.delenv("VCENTER_PASSWORD", raising=False)

    rc = creds._main(["status"])

    assert rc == 1
    err = capsys.readouterr().err
    assert "NOT resolvable" in err
