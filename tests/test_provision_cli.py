"""Hermetic tests for vcenter.provision.__main__ — arg parse + dispatch."""

from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from dotenv import load_dotenv

from vcenter.deploy import DeployResult
from vcenter.guest.inject import FinalizeResult
from vcenter.provision import __main__ as cli
from vcenter.provision.clone import CloneProvisionResult
from vcenter.provision.ovf import OvfResult


@pytest.fixture
def fake_session(monkeypatch: pytest.MonkeyPatch):
    si = MagicMock(name="si")

    @contextmanager
    def _session(**kwargs):
        yield si

    monkeypatch.setattr(cli, "vcenter_session", _session)
    return si


def _write(tmp_path: Path, body: str) -> str:
    # The CLI requires an OVF/OVA source file to exist; "/a.ovf" and "/a.ova" stand for
    # ones that do.
    for name in ("a.ovf", "a.ova"):
        stub = tmp_path / name
        stub.write_text("<Envelope/>", encoding="utf-8")
        body = body.replace(f'"/{name}"', f'"{stub}"')
    p = tmp_path / "vm.toml"
    p.write_text(body, encoding="utf-8")
    return str(p)


def test_clone_dispatch_dry_run(tmp_path, fake_session, monkeypatch):
    spy = MagicMock(name="provision_clone")
    monkeypatch.setattr(cli, "provision_clone", spy)

    def _fail_if_called():
        raise AssertionError("load_settings() must not be called when spec is fully explicit")

    monkeypatch.setattr(cli, "load_settings", _fail_if_called)
    spec_path = _write(
        tmp_path,
        'name = "v"\ndatastore = "ds1"\ncpu = 2\nmemory_mb = 2048\n'
        '[source]\nkind = "clone"\ntemplate = "ubuntu"\n',
    )
    rc = cli._main(["--spec", spec_path])
    assert rc == 0
    spy.assert_called_once()
    assert spy.call_args.kwargs["submit"] is False


def test_iso_dispatch_submit(tmp_path, fake_session, monkeypatch):
    spy = MagicMock(name="provision_iso")
    monkeypatch.setattr(cli, "provision_iso", spy)

    def _fail_if_called():
        raise AssertionError("load_settings() must not be called when spec is fully explicit")

    monkeypatch.setattr(cli, "load_settings", _fail_if_called)
    spec_path = _write(
        tmp_path,
        'name = "v"\ndatastore = "ds1"\nresource_pool = "rp1"\ncpu = 2\nmemory_mb = 2048\n'
        '[source]\nkind = "iso"\niso_path = "[ds1] u.iso"\n',
    )
    rc = cli._main(["--spec", spec_path, "--submit"])
    assert rc == 0
    spy.assert_called_once()
    assert spy.call_args.kwargs["submit"] is True


@pytest.mark.parametrize("kind", ["ovf", "ova"])
def test_ovf_ova_dispatch(tmp_path, fake_session, monkeypatch, kind):
    spy = MagicMock(name="provision_ovf")
    monkeypatch.setattr(cli, "provision_ovf", spy)

    def _fail_if_called():
        raise AssertionError("load_settings() must not be called when spec is fully explicit")

    monkeypatch.setattr(cli, "load_settings", _fail_if_called)
    spec_path = _write(
        tmp_path,
        f'name = "v"\ndatastore = "ds1"\nresource_pool = "rp1"\ncpu = 2\nmemory_mb = 2048\n'
        f'[source]\nkind = "{kind}"\npath = "/a.{kind}"\n'
        f'network_mapping = {{ "VM Network" = "VM Network" }}\n',
    )
    rc = cli._main(["--spec", spec_path])
    assert rc == 0
    spy.assert_called_once()


def test_missing_spec_arg_errors(tmp_path):
    with pytest.raises(SystemExit):
        cli._main([])


def test_nonexistent_spec_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        cli._main(["--spec", str(tmp_path / "nope.toml")])


# --- Datastore resolution (default datastore fallback) --------------------

_DATASTORE_KIND_PARAMS = [
    ("clone", "provision_clone"),
    ("iso", "provision_iso"),
    ("ovf", "provision_ovf"),
]


def _spec_body(kind: str, *, with_datastore: bool) -> str:
    # cpu/memory_mb are also fleet-defaultable now, so a "fully specified, zero
    # settings touch" case must supply them explicitly too, or `_apply_fleet_defaults`
    # legitimately calls load_settings() to fill the omitted fields.
    extra = 'datastore = "ds1"\ncpu = 2\nmemory_mb = 2048\n' if with_datastore else ""
    if kind == "clone":
        return f'name = "v"\n{extra}[source]\nkind = "clone"\ntemplate = "ubuntu"\n'
    if kind == "iso":
        return (
            f'name = "v"\n{extra}resource_pool = "rp1"\n'
            '[source]\nkind = "iso"\niso_path = "[ds1] u.iso"\n'
        )
    # ovf
    net_line = 'network_mapping = { "VM Network" = "VM Network" }\n' if with_datastore else ""
    return (
        f'name = "v"\n{extra}resource_pool = "rp1"\n'
        f'[source]\nkind = "ovf"\npath = "/a.ovf"\n{net_line}'
    )


@pytest.mark.parametrize("kind,spy_attr", _DATASTORE_KIND_PARAMS)
def test_explicit_datastore_passthrough_no_settings_touch(
    tmp_path, fake_session, monkeypatch, caplog, kind, spy_attr
):
    """Case 1: explicit `datastore` in TOML -> unchanged, zero warning, zero Settings touch."""
    spy = MagicMock(name=spy_attr)
    monkeypatch.setattr(cli, spy_attr, spy)

    def _fail_if_called():
        raise AssertionError("load_settings() must not be called when spec.datastore is set")

    monkeypatch.setattr(cli, "load_settings", _fail_if_called)

    spec_path = _write(tmp_path, _spec_body(kind, with_datastore=True))
    with caplog.at_level("WARNING", logger="vcenter.provision.__main__"):
        rc = cli._main(["--spec", spec_path])
    assert rc == 0
    spy.assert_called_once()
    called_spec = spy.call_args.args[1]
    assert called_spec.datastore == "ds1"
    assert caplog.records == []


@pytest.mark.parametrize("kind,spy_attr", _DATASTORE_KIND_PARAMS)
def test_missing_datastore_falls_back_with_warning(
    tmp_path, fake_session, monkeypatch, caplog, kind, spy_attr
):
    """Case 2: omitted `datastore` + VCENTER_DEFAULT_DATASTORE set -> fallback + warn.

    No code default exists
    (`config.py` defaults `default_datastore` to None), so the value below is only a
    fixture value for the mocked settings and pins no production default.
    """
    spy = MagicMock(name=spy_attr)
    monkeypatch.setattr(cli, spy_attr, spy)

    fake_settings = MagicMock(
        default_datastore="datastore-bulk",
        default_cpu=None,
        default_memory_mb=None,
        default_portgroup=None,
    )
    monkeypatch.setattr(cli, "load_settings", lambda: fake_settings)

    spec_path = _write(tmp_path, _spec_body(kind, with_datastore=False))
    with caplog.at_level("WARNING", logger="vcenter.provision.__main__"):
        rc = cli._main(["--spec", spec_path])
    assert rc == 0
    spy.assert_called_once()
    called_spec = spy.call_args.args[1]
    assert called_spec.datastore == "datastore-bulk"
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "datastore-bulk" in warnings[0].getMessage()


@pytest.mark.parametrize("kind,spy_attr", _DATASTORE_KIND_PARAMS)
def test_missing_datastore_fails_closed_before_session(
    tmp_path, fake_session, monkeypatch, kind, spy_attr
):
    """Case 3: omitted `datastore` + no default -> SystemExit, no dispatch, no session."""
    spy = MagicMock(name=spy_attr)
    monkeypatch.setattr(cli, spy_attr, spy)

    fake_settings = MagicMock(
        default_datastore=None, default_cpu=None, default_memory_mb=None, default_portgroup=None
    )
    monkeypatch.setattr(cli, "load_settings", lambda: fake_settings)

    spec_path = _write(tmp_path, _spec_body(kind, with_datastore=False))
    with pytest.raises(SystemExit) as exc_info:
        cli._main(["--spec", spec_path])
    message = str(exc_info.value)
    assert "datastore" in message
    assert "VCENTER_DEFAULT_DATASTORE" in message
    spy.assert_not_called()
    fake_session.RetrieveContent.assert_not_called()


# --- Fleet hardware defaults (cpu/memory_mb/network) --------------------------------


def _fleet_settings(**overrides) -> MagicMock:
    base = {
        "default_datastore": "datastore-bulk",
        "default_cpu": 4,
        "default_memory_mb": 16384,
        "default_portgroup": "VM Network",
    }
    base.update(overrides)
    return MagicMock(**base)


def test_omitted_cpu_memory_fall_back_to_fleet_defaults(tmp_path, fake_session, monkeypatch):
    spy = MagicMock(name="provision_iso")
    monkeypatch.setattr(cli, "provision_iso", spy)
    monkeypatch.setattr(cli, "load_settings", lambda: _fleet_settings())

    spec_path = _write(
        tmp_path,
        'name = "v"\ndatastore = "ds1"\nresource_pool = "rp1"\n'
        '[source]\nkind = "iso"\niso_path = "[ds1] u.iso"\n',
    )
    rc = cli._main(["--spec", spec_path])
    assert rc == 0
    called_spec = spy.call_args.args[1]
    assert called_spec.cpu == 4
    assert called_spec.memory_mb == 16384


def test_explicit_cpu_memory_not_overridden_by_fleet_defaults(tmp_path, fake_session, monkeypatch):
    spy = MagicMock(name="provision_iso")
    monkeypatch.setattr(cli, "provision_iso", spy)
    monkeypatch.setattr(cli, "load_settings", lambda: _fleet_settings())

    spec_path = _write(
        tmp_path,
        'name = "v"\ndatastore = "ds1"\nresource_pool = "rp1"\ncpu = 8\nmemory_mb = 32768\n'
        '[source]\nkind = "iso"\niso_path = "[ds1] u.iso"\n',
    )
    rc = cli._main(["--spec", spec_path])
    assert rc == 0
    called_spec = spy.call_args.args[1]
    assert called_spec.cpu == 8
    assert called_spec.memory_mb == 32768


def test_omitted_ovf_network_mapping_falls_back_to_default_portgroup(
    tmp_path, fake_session, monkeypatch
):
    spy = MagicMock(name="provision_ovf")
    monkeypatch.setattr(cli, "provision_ovf", spy)
    monkeypatch.setattr(cli, "load_settings", lambda: _fleet_settings())

    ovf_path = tmp_path / "app.ovf"
    ovf_path.write_text(
        '<?xml version="1.0"?>\n'
        '<Envelope xmlns="http://schemas.dmtf.org/ovf/envelope/1">\n'
        "  <NetworkSection>\n"
        '    <Network ovf:name="nat" xmlns:ovf="http://schemas.dmtf.org/ovf/envelope/1"/>\n'
        "  </NetworkSection>\n"
        "</Envelope>\n",
        encoding="utf-8",
    )
    spec_path = _write(
        tmp_path,
        f'name = "v"\ndatastore = "ds1"\nresource_pool = "rp1"\ncpu = 2\nmemory_mb = 2048\n'
        f'[source]\nkind = "ovf"\npath = "{ovf_path}"\n',
    )
    rc = cli._main(["--spec", spec_path])
    assert rc == 0
    called_spec = spy.call_args.args[1]
    assert called_spec.source.network_mapping == {"nat": "VM Network"}


def test_explicit_ovf_network_mapping_not_overridden(tmp_path, fake_session, monkeypatch):
    spy = MagicMock(name="provision_ovf")
    monkeypatch.setattr(cli, "provision_ovf", spy)

    def _fail_if_called():
        raise AssertionError("load_settings() must not be called when everything is explicit")

    monkeypatch.setattr(cli, "load_settings", _fail_if_called)

    spec_path = _write(
        tmp_path,
        'name = "v"\ndatastore = "ds1"\nresource_pool = "rp1"\ncpu = 2\nmemory_mb = 2048\n'
        '[source]\nkind = "ovf"\npath = "/a.ovf"\n'
        'network_mapping = { "nat" = "VM Network" }\n',
    )
    rc = cli._main(["--spec", spec_path])
    assert rc == 0
    called_spec = spy.call_args.args[1]
    assert called_spec.source.network_mapping == {"nat": "VM Network"}


# --- Regression: find_dotenv() trace-sensitive CWD-blindness ------------------------
# --- CWD isolation independent of coverage tracing ---------------------------------

_REAL_ENV_MARKER_VARS = ("VCENTER_HOST", "VCENTER_USER")


def _noop_trace(frame, event, arg):
    return _noop_trace


def _assert_bare_load_dotenv_is_hermetic(tmp_path: Path) -> None:
    """A bare ``load_dotenv()`` call, run from the (already chdir'd) ``tmp_path``,
    must never resolve to the real repo-root ``.env`` — regardless of whether a
    trace function is active. This is the invariant `clean_vcenter_env`'s
    `dotenv.main.find_dotenv` neutralization exists to guarantee.

    Booleans are computed before asserting (never `assert var not in os.environ`
    directly) so a failure's pytest introspection never dumps the full
    `os.environ` mapping — which would print real production
    VCENTER_HOST/VCENTER_USER/credential values into test output on failure.
    """
    assert os.getcwd() == str(tmp_path), "test must run from the autouse-fixture tmp_path"
    for var in _REAL_ENV_MARKER_VARS:
        pre_existing = var in os.environ
        assert not pre_existing, f"{var} must be stripped by clean_vcenter_env before this runs"

    load_dotenv(override=False)

    for var in _REAL_ENV_MARKER_VARS:
        leaked = var in os.environ
        assert not leaked, (
            f"{var} leaked into os.environ from a bare load_dotenv() call — "
            "find_dotenv()'s CWD-anchoring neutralization regressed"
        )


@pytest.mark.parametrize(
    "trace_fn",
    [
        pytest.param(None, id="no_trace_function"),
        pytest.param(_noop_trace, id="trace_function_active"),
    ],
)
def test_bare_load_dotenv_hermetic_regardless_of_trace_state(tmp_path, trace_fn):
    """Pin the invariant across BOTH `sys.gettrace()` states, forced explicitly
    rather than relying on ambient run-mode state (a plain `pytest -q` run has
    no tracer; `--cov=vcenter` keeps coverage.py's tracer installed for the
    whole session) — this test must pass identically under both `pytest -q`
    and `pytest -q --cov=vcenter`, which is the run-mode-parity proof itself.

    - `no_trace_function`: the failing case — find_dotenv() frame-walks
      up from dotenv/main.py's own file location, ignoring CWD, and would find
      the real repo-root .env if unneutralized.
    - `trace_function_active`: the case `--cov=vcenter` accidentally
      self-corrected by flipping find_dotenv()'s own `_is_debugger()` branch to
      os.getcwd()-anchored resolution. Proves the isolation holds independent
      of trace state, not just in the run mode where it happens to work.
    """
    previous_trace = sys.gettrace()
    sys.settrace(trace_fn)
    try:
        assert (sys.gettrace() is not None) == (trace_fn is not None)
        _assert_bare_load_dotenv_is_hermetic(tmp_path)
    finally:
        sys.settrace(previous_trace)


# --- Exit-code contract: a finalize failure is not silent ----------------------------
#
# _main() must not discard provision_clone/iso/ovf's return value: a live --submit that
# created the VM but failed to onboard SSH or store the break-glass password must not
# exit 0 with no visible signal.


def _clone_spec_path(tmp_path: Path) -> str:
    return _write(
        tmp_path,
        'name = "v"\ndatastore = "ds1"\ncpu = 2\nmemory_mb = 2048\n'
        '[source]\nkind = "clone"\ntemplate = "ubuntu"\n',
    )


def test_finalize_ssh_failure_on_clone_submit_returns_nonzero(tmp_path, fake_session, monkeypatch):
    result = CloneProvisionResult(
        dry_run=False,
        name="v",
        template="ubuntu",
        folder=None,
        pool=None,
        datastore="ds1",
        cpus=2,
        memory_mb=2048,
        powered_on=True,
        hostname="v",
        ip="192.0.2.5",
        finalize=FinalizeResult(ssh_ok=False, ssh_error="boom", store_ok=True, store_error=None),
    )
    monkeypatch.setattr(cli, "provision_clone", MagicMock(return_value=result))
    rc = cli._main(["--spec", _clone_spec_path(tmp_path), "--submit"])
    assert rc == 1


def test_finalize_store_failure_on_ovf_submit_returns_nonzero(tmp_path, fake_session, monkeypatch):
    result = OvfResult(
        dry_run=False,
        name="v",
        source_path="/a.ovf",
        is_ova=False,
        datastore="ds1",
        pool="rp1",
        folder=None,
        file_count=1,
        uploaded=1,
        powered_on=True,
        ip="192.0.2.5",
        finalize=FinalizeResult(
            ssh_ok=True, ssh_error=None, store_ok=False, store_error="vault down"
        ),
    )
    monkeypatch.setattr(cli, "provision_ovf", MagicMock(return_value=result))
    spec_path = _write(
        tmp_path,
        'name = "v"\ndatastore = "ds1"\nresource_pool = "rp1"\ncpu = 2\nmemory_mb = 2048\n'
        '[source]\nkind = "ovf"\npath = "/a.ovf"\n'
        'network_mapping = { "VM Network" = "VM Network" }\n',
    )
    rc = cli._main(["--spec", spec_path, "--submit"])
    assert rc == 1


def test_finalize_success_on_clone_submit_returns_zero(tmp_path, fake_session, monkeypatch):
    result = CloneProvisionResult(
        dry_run=False,
        name="v",
        template="ubuntu",
        folder=None,
        pool=None,
        datastore="ds1",
        cpus=2,
        memory_mb=2048,
        powered_on=True,
        hostname="v",
        ip="192.0.2.5",
        finalize=FinalizeResult(ssh_ok=True, ssh_error=None, store_ok=True, store_error=None),
    )
    monkeypatch.setattr(cli, "provision_clone", MagicMock(return_value=result))
    rc = cli._main(["--spec", _clone_spec_path(tmp_path), "--submit"])
    assert rc == 0


def test_create_failure_returns_nonzero_and_prints_error(
    tmp_path, fake_session, monkeypatch, capsys
):
    monkeypatch.setattr(
        cli, "provision_clone", MagicMock(side_effect=ValueError("template missing"))
    )
    rc = cli._main(["--spec", _clone_spec_path(tmp_path), "--submit"])
    assert rc == 1
    captured = capsys.readouterr()
    assert "template missing" in captured.err


def test_create_failure_as_json_emits_parseable_json(tmp_path, fake_session, monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "provision_clone", MagicMock(side_effect=ValueError("template missing"))
    )
    rc = cli._main(["--spec", _clone_spec_path(tmp_path), "--submit", "--json"])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["applied"] is False
    assert "template missing" in payload["error"]


def test_json_output_is_parseable_dry_run(tmp_path, fake_session, monkeypatch, capsys):
    result = DeployResult(
        dry_run=True,
        name="v",
        template="ubuntu",
        folder=None,
        pool=None,
        datastore="ds1",
        cpus=2,
        memory_mb=2048,
        powered_on=False,
        hostname="v",
    )
    monkeypatch.setattr(cli, "provision_clone", MagicMock(return_value=result))
    rc = cli._main(["--spec", _clone_spec_path(tmp_path), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["name"] == "v"
    assert payload["dry_run"] is True


def test_json_dry_run_suppresses_provision_functions_own_stdout_prints(
    tmp_path, fake_session, monkeypatch, capsys
):
    """provision_clone/iso/ovf (and deploy() underneath clone) print their own
    unconditional dry-run preview text with no as_json/quiet parameter to gate it.
    Under --json, that preview must never reach stdout -- only the single JSON
    line emit() prints. Mocking provision_clone wholesale would not do (the real print-emitting
    code would never run): a [DRY-RUN] preview line ahead of the JSON object makes
    json.loads() fail.
    """
    result = DeployResult(
        dry_run=True,
        name="v",
        template="ubuntu",
        folder=None,
        pool=None,
        datastore="ds1",
        cpus=2,
        memory_mb=2048,
        powered_on=False,
        hostname="v",
    )

    def _fake_provision_clone(si, spec, *, submit):
        print("[DRY-RUN] would clone VM 'v' from template ubuntu")
        return result

    monkeypatch.setattr(cli, "provision_clone", _fake_provision_clone)

    rc = cli._main(["--spec", _clone_spec_path(tmp_path), "--json"])

    assert rc == 0
    out = capsys.readouterr().out
    lines = out.strip().splitlines()
    assert len(lines) == 1, f"expected exactly one stdout line under --json, got: {lines!r}"
    payload = json.loads(lines[0])
    assert payload["name"] == "v"
    assert payload["dry_run"] is True


def test_non_json_dry_run_still_shows_provision_functions_own_stdout_prints(
    tmp_path, fake_session, monkeypatch, capsys
):
    """Negative case: the suppression above is --json-gated only -- a plain
    (non-JSON) dry-run must still show the real preview text unchanged."""
    result = DeployResult(
        dry_run=True,
        name="v",
        template="ubuntu",
        folder=None,
        pool=None,
        datastore="ds1",
        cpus=2,
        memory_mb=2048,
        powered_on=False,
        hostname="v",
    )

    def _fake_provision_clone(si, spec, *, submit):
        print("[DRY-RUN] would clone VM 'v' from template ubuntu")
        return result

    monkeypatch.setattr(cli, "provision_clone", _fake_provision_clone)

    rc = cli._main(["--spec", _clone_spec_path(tmp_path)])

    assert rc == 0
    out = capsys.readouterr().out
    assert "[DRY-RUN] would clone VM 'v' from template ubuntu" in out


def test_json_output_is_parseable_on_finalize_failure(tmp_path, fake_session, monkeypatch, capsys):
    result = CloneProvisionResult(
        dry_run=False,
        name="v",
        template="ubuntu",
        folder=None,
        pool=None,
        datastore="ds1",
        cpus=2,
        memory_mb=2048,
        powered_on=True,
        hostname="v",
        ip="192.0.2.5",
        finalize=FinalizeResult(ssh_ok=False, ssh_error="boom", store_ok=True, store_error=None),
    )
    monkeypatch.setattr(cli, "provision_clone", MagicMock(return_value=result))
    rc = cli._main(["--spec", _clone_spec_path(tmp_path), "--submit", "--json"])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["finalize"]["ssh_ok"] is False


def test_autostart_in_the_spec_is_warned_about_not_silently_ignored(
    tmp_path, fake_session, monkeypatch, caplog
):
    monkeypatch.setattr(cli, "provision_clone", MagicMock(name="provision_clone"))
    spec_path = _write(
        tmp_path,
        'name = "v"\ndatastore = "ds1"\ncpu = 2\nmemory_mb = 2048\nautostart = true\n'
        '[source]\nkind = "clone"\ntemplate = "ubuntu"\n',
    )
    with caplog.at_level("WARNING"):
        assert cli._main(["--spec", spec_path]) == 0
    assert any(
        "autostart" in r.getMessage() and "vcenter.onboard" in r.getMessage()
        for r in caplog.records
    )


def test_missing_source_no_mint_and_no_session(tmp_path, monkeypatch, capsys):
    """A stale OVF path fails before any vCenter session."""
    session = MagicMock(name="vcenter_session")
    monkeypatch.setattr(cli, "vcenter_session", session)
    spec_path = _write(
        tmp_path,
        'name = "v"\ndatastore = "ds1"\nresource_pool = "rp1"\ncpu = 2\nmemory_mb = 2048\n'
        f'[source]\nkind = "ovf"\npath = "{tmp_path / "gone.ovf"}"\n'
        'network_mapping = { "a" = "b" }\n',
    )
    rc = cli._main(["--spec", spec_path, "--submit"])
    assert rc == 1
    assert "source file not found" in capsys.readouterr().err
    session.assert_not_called()


def test_inject_skip_shown_in_human_line(tmp_path, fake_session, monkeypatch, capsys):
    result = OvfResult(
        dry_run=False,
        name="v",
        source_path="/a.ovf",
        is_ova=False,
        datastore="ds1",
        pool="rp1",
        folder=None,
        file_count=1,
        uploaded=1,
        powered_on=True,
        guest_inject_skipped="no guestinfo.userdata",
    )
    monkeypatch.setattr(cli, "provision_ovf", MagicMock(return_value=result))
    spec_path = _write(
        tmp_path,
        'name = "v"\ndatastore = "ds1"\nresource_pool = "rp1"\ncpu = 2\nmemory_mb = 2048\n'
        '[source]\nkind = "ovf"\npath = "/a.ovf"\nnetwork_mapping = { "a" = "b" }\n',
    )
    assert cli._main(["--spec", spec_path, "--submit"]) == 0
    assert "guest-inject SKIPPED: no guestinfo.userdata" in capsys.readouterr().out
