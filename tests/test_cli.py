"""Hermetic tests for vcenter.cli shared plumbing."""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import MagicMock

import pytest

from vcenter.cli import (
    _ROLE_CHOICES,
    add_output_flags,
    add_role_flags,
    configure_logging,
    emit,
    resolve_role,
)

# module -> (library function its _main calls, required arguments)
_TIMEOUT_CLIS = {
    "power": ("power", ["--name", "v", "--action", "off"]),
    "migrate": ("migrate", ["--name", "v", "--host", "h"]),
    "reconfigure": ("reconfigure", ["--name", "v", "--cpus", "2"]),
    "grow": ("grow", ["--name", "v", "--grow-disk", "Hard disk 1:300"]),
}


def _timeout_cli(monkeypatch: pytest.MonkeyPatch, module: str) -> MagicMock:
    mod = importlib.import_module(f"vcenter.{module}")

    @contextmanager
    def session(*a, **k):
        yield object()

    monkeypatch.setattr(mod, "vcenter_session", session)
    monkeypatch.setattr(mod, "run_safety_check", lambda *a, **k: None)
    called = MagicMock(side_effect=ValueError("stop after the call"))
    monkeypatch.setattr(mod, _TIMEOUT_CLIS[module][0], called)
    return called


@pytest.mark.parametrize("module", list(_TIMEOUT_CLIS))
@pytest.mark.parametrize("flag, expected", [(["--timeout", "12.5"], 12.5), ([], 600.0)])
def test_cli_timeout_flag_reaches_the_library_call(
    monkeypatch: pytest.MonkeyPatch, module: str, flag: list[str], expected: float
) -> None:
    called = _timeout_cli(monkeypatch, module)
    mod = importlib.import_module(f"vcenter.{module}")
    assert mod._main(_TIMEOUT_CLIS[module][1] + flag) == 1
    assert called.call_args.kwargs["timeout"] == expected


@pytest.mark.parametrize("module", list(_TIMEOUT_CLIS))
@pytest.mark.parametrize("bad", ["0", "-1", "nan", "inf", "soon"])
def test_cli_timeout_flag_refuses_values_that_do_not_bound(
    monkeypatch: pytest.MonkeyPatch, module: str, bad: str
) -> None:
    called = _timeout_cli(monkeypatch, module)
    mod = importlib.import_module(f"vcenter.{module}")
    with pytest.raises(SystemExit) as err:
        mod._main(_TIMEOUT_CLIS[module][1] + [f"--timeout={bad}"])
    assert err.value.code == 2
    called.assert_not_called()


@dataclass(frozen=True)
class _Result:
    name: str
    dry_run: bool
    count: int


class TestConfigureLogging:
    def test_sets_utc_converter(self) -> None:
        configure_logging()
        assert logging.Formatter.converter is time.gmtime

    def test_accepts_level(self) -> None:
        configure_logging(level=logging.DEBUG)
        assert logging.Formatter.converter is time.gmtime


class TestAddOutputFlags:
    def _parse(self, argv: list[str]) -> argparse.Namespace:
        parser = argparse.ArgumentParser()
        add_output_flags(parser)
        return parser.parse_args(argv)

    def test_defaults_false(self) -> None:
        ns = self._parse([])
        assert ns.submit is False
        assert ns.as_json is False

    def test_submit_flag(self) -> None:
        assert self._parse(["--submit"]).submit is True

    def test_json_flag_sets_as_json(self) -> None:
        assert self._parse(["--json"]).as_json is True


class TestEmit:
    def test_human_mode_prints_human_string(self, capsys: pytest.CaptureFixture[str]) -> None:
        emit({"name": "x"}, as_json=False, human="HELLO")
        out = capsys.readouterr().out
        assert out.strip() == "HELLO"

    def test_json_mode_serialises_dataclass(self, capsys: pytest.CaptureFixture[str]) -> None:
        emit(_Result(name="vm1", dry_run=True, count=3), as_json=True, human="ignored")
        out = capsys.readouterr().out
        payload = json.loads(out)
        assert payload == {"name": "vm1", "dry_run": True, "count": 3}

    def test_json_mode_serialises_dict(self, capsys: pytest.CaptureFixture[str]) -> None:
        emit({"b": 2, "a": 1}, as_json=True, human="ignored")
        payload = json.loads(capsys.readouterr().out)
        assert payload == {"a": 1, "b": 2}

    def test_json_keys_sorted(self, capsys: pytest.CaptureFixture[str]) -> None:
        emit({"z": 1, "a": 2}, as_json=True, human="")
        out = capsys.readouterr().out
        assert out.index('"a"') < out.index('"z"')

    def test_json_mode_ignores_human(self, capsys: pytest.CaptureFixture[str]) -> None:
        emit({"k": "v"}, as_json=True, human="SHOULD-NOT-APPEAR")
        assert "SHOULD-NOT-APPEAR" not in capsys.readouterr().out

    def test_non_serialisable_payload_raises_type_error(self) -> None:
        with pytest.raises(TypeError, match="dataclass or dict"):
            emit(["not", "allowed"], as_json=True, human="x")

    def test_default_str_coerces_unknown(self, capsys: pytest.CaptureFixture[str]) -> None:
        """default=str lets non-JSON values (e.g. objects) serialise without crashing."""
        emit({"obj": object()}, as_json=True, human="")
        # Should not raise; the object is stringified.
        assert capsys.readouterr().out.strip().startswith("{")


class TestRoleFlags:
    def _parse(self, argv: list[str], default_role: str = "rw") -> argparse.Namespace:
        p = argparse.ArgumentParser()
        add_role_flags(p, default_role=default_role)
        return p.parse_args(argv)

    def test_role_choices_include_ops(self) -> None:
        assert _ROLE_CHOICES == ("ro", "ops", "rw", "admin")

    def test_role_ops_parses_and_resolves(self) -> None:
        args = self._parse(["--role", "ops"])
        assert resolve_role(args, "rw") == "ops"

    def test_default_role_used_when_flag_absent(self) -> None:
        args = self._parse([])
        assert resolve_role(args, "rw") == "rw"

    def test_ro_preflight_overrides_explicit_ops(self) -> None:
        """--ro preflight must force ro even when --role ops is given."""
        args = self._parse(["--role", "ops", "--ro"])
        assert resolve_role(args, "rw") == "ro"

    def test_invalid_role_rejected(self) -> None:
        with pytest.raises(SystemExit):
            self._parse(["--role", "superuser"])
