"""Hermetic tests for vcenter.safety — no live vCenter required.

Coverage:
  - classify: each disposition (ALLOW/REQUIRE_APPROVAL/DENY)
  - classify: fnmatch patterns, including wildcards and non-matching
  - classify: precedence (validation-test before owned)
  - classify: fail-closed when _load_error is set
  - is_destructive: destructive and non-destructive op names
  - is_destructive: unknown op is treated as destructive (fail-closed)
  - guard: non-destructive always passes
  - guard: ALLOW passes
  - guard: REQUIRE_APPROVAL passes with approved=True, raises without
  - guard: DENY always raises OffLimitsError
  - guard: fail-closed config raises OffLimitsError with config error in message
  - load_safety_config: valid YAML parses correctly
  - load_safety_config: missing file → fail-closed SafetyConfig
  - load_safety_config: invalid YAML → fail-closed SafetyConfig
  - load_safety_config: bad schema (non-dict, wrong version, wrong types) → fail-closed
  - load_safety_config: path resolution (arg > env > default)
  - run_safety_check: dry-run prints disposition without raising
  - run_safety_check: submit enforces guard (raises for DENY)
  - run_safety_check: submit+approved passes for REQUIRE_APPROVAL
  - run_safety_check: --json mode routes dry-run to logger not stdout
  - CLI: exit 0 for ALLOW / non-destructive
  - CLI: exit 3 for REQUIRE_APPROVAL without --approved
  - CLI: exit 0 for REQUIRE_APPROVAL with --approved
  - CLI: exit 4 for DENY/off-limits
  - CLI: exit 4 for missing config (fail-closed)
  - CLI: --json outputs valid JSON with expected fields
  - CLI: missing --vm raises SystemExit
"""

from __future__ import annotations

import argparse
import importlib
import json
import pkgutil
import textwrap
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from vcenter.safety import (
    _DESTRUCTIVE_OPS,
    ApprovalRequiredError,
    Disposition,
    OffLimitsError,
    SafetyConfig,
    SafetyError,
    _main,
    _resolve_config_path,
    classify,
    guard,
    is_destructive,
    load_safety_config,
    run_safety_check,
)

# ---------------------------------------------------------------------------
# Fixtures — reusable configs
# ---------------------------------------------------------------------------


_FIXTURE_CFG = str(Path(__file__).resolve().parent / "data" / "vm-safety.example.yaml")
_SHIPPED_CFG = str(Path(__file__).resolve().parents[1] / "vm-safety.yaml")


def _make_cfg(
    patterns: tuple[str, ...] = (),
    owned: dict[str, tuple[str, ...]] | None = None,
    load_error: str | None = None,
) -> SafetyConfig:
    return SafetyConfig(
        validation_test_patterns=patterns,
        owned=owned or {},
        _load_error=load_error,
    )


def _full_cfg() -> SafetyConfig:
    """A realistic config with patterns and two projects."""
    return SafetyConfig(
        validation_test_patterns=("acme-test-*", "web-test-*", "ci-*"),
        owned={
            "acme": ("acme-talos-cp-01", "acme-talos-worker-01"),
            "webapp": ("web-prod-01",),
        },
        _load_error=None,
    )


def test_shipped_config_loads_and_denies_an_unlisted_vm() -> None:
    """Holds after a user edits the lists, so it asserts nothing about their contents."""
    cfg = load_safety_config(_SHIPPED_CFG)
    assert cfg._load_error is None
    assert classify("zz-unlisted-vm", cfg)[1] is Disposition.DENY


# ---------------------------------------------------------------------------
# classify — each disposition
# ---------------------------------------------------------------------------


class TestClassify:
    def test_validation_test_pattern_returns_allow(self) -> None:
        cfg = _full_cfg()
        label, disp = classify("acme-test-node1", cfg)
        assert disp is Disposition.ALLOW
        assert label == "validation-test"

    def test_web_test_pattern_returns_allow(self) -> None:
        cfg = _full_cfg()
        label, disp = classify("web-test-node2", cfg)
        assert disp is Disposition.ALLOW
        assert label == "validation-test"

    def test_wildcard_pattern_matches_prefix(self) -> None:
        cfg = _full_cfg()
        _, disp = classify("ci-runner-99", cfg)
        assert disp is Disposition.ALLOW

    def test_pattern_no_match_not_allow(self) -> None:
        cfg = _full_cfg()
        _, disp = classify("not-a-test-vm", cfg)
        assert disp is not Disposition.ALLOW

    def test_owned_acme_returns_require_approval(self) -> None:
        cfg = _full_cfg()
        label, disp = classify("acme-talos-cp-01", cfg)
        assert disp is Disposition.REQUIRE_APPROVAL
        assert label == "acme"

    def test_owned_webapp_returns_require_approval(self) -> None:
        cfg = _full_cfg()
        label, disp = classify("web-prod-01", cfg)
        assert disp is Disposition.REQUIRE_APPROVAL
        assert label == "webapp"

    def test_owned_worker_returns_require_approval(self) -> None:
        cfg = _full_cfg()
        label, disp = classify("acme-talos-worker-01", cfg)
        assert disp is Disposition.REQUIRE_APPROVAL

    def test_unclassified_returns_deny(self) -> None:
        cfg = _full_cfg()
        label, disp = classify("some-random-vm", cfg)
        assert disp is Disposition.DENY
        assert label == "off-limits"

    def test_empty_config_classifies_as_deny(self) -> None:
        cfg = _make_cfg()
        label, disp = classify("any-vm", cfg)
        assert disp is Disposition.DENY
        assert label == "off-limits"

    def test_fail_closed_on_load_error(self) -> None:
        cfg = _make_cfg(load_error="config not found")
        label, disp = classify("acme-test-anything", cfg)
        # Even a name that looks like a test VM is denied when config is broken.
        assert disp is Disposition.DENY
        assert label == "off-limits"

    def test_pattern_precedence_over_owned(self) -> None:
        """A name matching both a test pattern and an owned entry → ALLOW wins."""
        cfg = SafetyConfig(
            validation_test_patterns=("acme-test-*",),
            owned={"acme": ("acme-test-special",)},
            _load_error=None,
        )
        label, disp = classify("acme-test-special", cfg)
        assert disp is Disposition.ALLOW
        assert label == "validation-test"

    def test_exact_match_owned(self) -> None:
        """Owned list uses exact match, not fnmatch."""
        cfg = SafetyConfig(
            validation_test_patterns=(),
            owned={"acme": ("prod-vm",)},
            _load_error=None,
        )
        # partial name must NOT match
        _, disp = classify("prod-vm-extra", cfg)
        assert disp is Disposition.DENY

    def test_multiple_patterns_first_match_wins(self) -> None:
        cfg = SafetyConfig(
            validation_test_patterns=("abc-*", "xyz-*"),
            owned={},
            _load_error=None,
        )
        label, disp = classify("abc-node", cfg)
        assert disp is Disposition.ALLOW

    def test_pattern_no_partial_match(self) -> None:
        """'acme-test-*' must NOT match 'acme-test' (no trailing chars)."""
        cfg = _full_cfg()
        # fnmatch "acme-test-*" does NOT match "acme-test" (requires chars after -)
        label, disp = classify("acme-test", cfg)
        # This is off-limits — the pattern requires at least one char after the dash.
        assert disp is Disposition.DENY


# ---------------------------------------------------------------------------
# is_destructive
# ---------------------------------------------------------------------------


class TestIsDestructive:
    @pytest.mark.parametrize(
        "op",
        [
            "destroy",
            "poweroff",
            "power-off",
            "power_off",
            "off",
            "reset",
            "suspend",
            "shutdown",
            "reboot",
            "reconfigure",
            "migrate",
            "snapshot-delete",
            "snapshot_delete",
            # Case-insensitive
            "DESTROY",
            "Reset",
            "PowerOff",
        ],
    )
    def test_destructive_ops(self, op: str) -> None:
        assert is_destructive(op) is True

    @pytest.mark.parametrize(
        "op",
        [
            "on",
            "poweron",
            "power-on",
            "power_on",
            "report",
            "events",
            "get",
            "list",
            "ls",
            # Case-insensitive
            "ON",
            "List",
        ],
    )
    def test_non_destructive_ops(self, op: str) -> None:
        assert is_destructive(op) is False

    @pytest.mark.parametrize(
        "op", ["revert", "unregister", "rm-item", "rm-library", "maintenance-enter"]
    )
    def test_ops_the_toolkit_passes_are_listed(self, op: str) -> None:
        assert op in _DESTRUCTIVE_OPS

    def test_unknown_op_is_destructive(self) -> None:
        """Unknown op names are treated as destructive (fail-closed)."""
        assert is_destructive("frobnicate") is True

    def test_unknown_op_is_destructive_case_insensitive(self) -> None:
        assert is_destructive("UNKNOWNOP") is True

    def test_classify_op_is_in_destructive_ops_set(self) -> None:
        """White-box test: 'classify' must be explicitly listed in _DESTRUCTIVE_OPS."""
        assert "classify" in _DESTRUCTIVE_OPS

    def test_mark_template_is_explicitly_destructive_without_fallback(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """'mark-template' is listed, not caught by the unknown-op fallback (no warning)."""
        assert "mark-template" in _DESTRUCTIVE_OPS
        with caplog.at_level("WARNING", logger="vcenter.safety"):
            assert is_destructive("mark-template") is True
            assert is_destructive("Mark-Template") is True
        assert "Unknown op" not in caplog.text

    def test_classify_op_is_destructive(self) -> None:
        """Black-box test: is_destructive("classify") returns True."""
        assert is_destructive("classify") is True

    def test_classify_op_no_fail_closed_warning(self, caplog: Any) -> None:
        """Regression: 'classify' should NOT trigger fail-closed warning."""
        with caplog.at_level("WARNING"):
            result = is_destructive("classify")
        assert result is True
        # Verify no "fail-closed" warning was logged for "classify"
        fail_closed_warnings = [
            record
            for record in caplog.records
            if "fail-closed" in record.message and "classify" in record.message
        ]
        assert not fail_closed_warnings, (
            "is_destructive('classify') should not log a fail-closed warning; "
            "'classify' should be explicitly in _DESTRUCTIVE_OPS"
        )


# ---------------------------------------------------------------------------
# guard — enforcement
# ---------------------------------------------------------------------------


class TestGuard:
    def test_non_destructive_op_always_passes(self) -> None:
        """guard() must return without raising for non-destructive ops."""
        cfg = _make_cfg(load_error="broken config")  # even fail-closed config
        guard("any-vm", "on", cfg)  # must NOT raise

    def test_non_destructive_op_on_deny_vm_passes(self) -> None:
        cfg = _full_cfg()
        guard("off-limits-vm", "list", cfg)  # must NOT raise

    def test_allow_disposition_passes(self) -> None:
        cfg = _full_cfg()
        guard("acme-test-node", "destroy", cfg)  # must NOT raise

    def test_require_approval_with_approved_passes(self) -> None:
        cfg = _full_cfg()
        guard("acme-talos-cp-01", "destroy", cfg, approved=True)  # must NOT raise

    def test_require_approval_without_approved_raises(self) -> None:
        cfg = _full_cfg()
        with pytest.raises(ApprovalRequiredError):
            guard("acme-talos-cp-01", "destroy", cfg, approved=False)

    def test_require_approval_error_message_names_vm(self) -> None:
        cfg = _full_cfg()
        with pytest.raises(ApprovalRequiredError, match="acme-talos-cp-01"):
            guard("acme-talos-cp-01", "off", cfg)

    def test_require_approval_error_message_names_op(self) -> None:
        cfg = _full_cfg()
        with pytest.raises(ApprovalRequiredError, match="off"):
            guard("acme-talos-cp-01", "off", cfg)

    def test_require_approval_error_is_safety_error_subclass(self) -> None:
        cfg = _full_cfg()
        with pytest.raises(SafetyError):
            guard("acme-talos-cp-01", "destroy", cfg)

    def test_require_approval_error_is_not_value_error(self) -> None:
        cfg = _full_cfg()
        with pytest.raises(ApprovalRequiredError):
            guard("acme-talos-cp-01", "destroy", cfg)
        # Confirm it does NOT inherit ValueError
        assert not issubclass(ApprovalRequiredError, ValueError)

    def test_deny_raises_off_limits_error(self) -> None:
        cfg = _full_cfg()
        with pytest.raises(OffLimitsError):
            guard("random-vm", "destroy", cfg)

    def test_deny_error_message_names_vm(self) -> None:
        cfg = _full_cfg()
        with pytest.raises(OffLimitsError, match="random-vm"):
            guard("random-vm", "destroy", cfg)

    def test_deny_error_is_not_value_error(self) -> None:
        assert not issubclass(OffLimitsError, ValueError)

    def test_fail_closed_config_raises_off_limits_error(self) -> None:
        cfg = _make_cfg(load_error="file not found")
        with pytest.raises(OffLimitsError):
            guard("any-vm", "destroy", cfg)

    def test_fail_closed_config_error_message_contains_config_error(self) -> None:
        cfg = _make_cfg(load_error="file not found at /path/to/config.yaml")
        with pytest.raises(OffLimitsError, match="file not found"):
            guard("any-vm", "destroy", cfg)

    def test_fail_closed_config_raises_even_for_test_pattern_name(self) -> None:
        """If config is broken, even 'acme-test-*' names are denied."""
        cfg = _make_cfg(
            patterns=("acme-test-*",),
            load_error="bad yaml",
        )
        with pytest.raises(OffLimitsError):
            guard("acme-test-node", "destroy", cfg)

    @pytest.mark.parametrize(
        "op",
        ["off", "reset", "suspend", "shutdown", "reboot", "reconfigure", "migrate"],
    )
    def test_deny_on_various_destructive_ops(self, op: str) -> None:
        cfg = _full_cfg()
        with pytest.raises(OffLimitsError):
            guard("unclassified-vm", op, cfg)


# ---------------------------------------------------------------------------
# load_safety_config
# ---------------------------------------------------------------------------


class TestLoadSafetyConfig:
    def test_valid_yaml_parses_patterns(self, tmp_path: Any) -> None:
        cfg_file = tmp_path / "safety.yaml"
        cfg_file.write_text(
            textwrap.dedent("""\
                version: 1
                validation_test_patterns:
                  - "acme-test-*"
                  - "web-test-*"
                owned:
                  acme:
                    - acme-cp-01
            """)
        )
        cfg = load_safety_config(str(cfg_file))
        assert cfg._load_error is None
        assert "acme-test-*" in cfg.validation_test_patterns
        assert "web-test-*" in cfg.validation_test_patterns

    def test_valid_yaml_parses_owned(self, tmp_path: Any) -> None:
        cfg_file = tmp_path / "safety.yaml"
        cfg_file.write_text(
            textwrap.dedent("""\
                version: 1
                validation_test_patterns: []
                owned:
                  acme:
                    - acme-cp-01
                    - acme-worker-01
                  webapp:
                    - web-prod-01
            """)
        )
        cfg = load_safety_config(str(cfg_file))
        assert cfg._load_error is None
        assert "acme-cp-01" in cfg.owned["acme"]
        assert "acme-worker-01" in cfg.owned["acme"]
        assert "web-prod-01" in cfg.owned["webapp"]

    def test_missing_file_returns_fail_closed(self, tmp_path: Any) -> None:
        cfg = load_safety_config(str(tmp_path / "nonexistent.yaml"))
        assert cfg._load_error is not None
        assert cfg.validation_test_patterns == ()
        assert cfg.owned == {}

    def test_invalid_yaml_returns_fail_closed(self, tmp_path: Any) -> None:
        cfg_file = tmp_path / "bad.yaml"
        cfg_file.write_text("key: [unclosed bracket\n")
        cfg = load_safety_config(str(cfg_file))
        assert cfg._load_error is not None

    def test_non_dict_yaml_returns_fail_closed(self, tmp_path: Any) -> None:
        cfg_file = tmp_path / "list.yaml"
        cfg_file.write_text("- item1\n- item2\n")
        cfg = load_safety_config(str(cfg_file))
        assert cfg._load_error is not None

    def test_wrong_version_returns_fail_closed(self, tmp_path: Any) -> None:
        cfg_file = tmp_path / "v2.yaml"
        cfg_file.write_text("version: 2\nvalidation_test_patterns: []\nowned: {}\n")
        cfg = load_safety_config(str(cfg_file))
        assert cfg._load_error is not None

    def test_wrong_patterns_type_returns_fail_closed(self, tmp_path: Any) -> None:
        cfg_file = tmp_path / "bad_patterns.yaml"
        cfg_file.write_text("version: 1\nvalidation_test_patterns: not-a-list\nowned: {}\n")
        cfg = load_safety_config(str(cfg_file))
        assert cfg._load_error is not None

    def test_wrong_owned_type_returns_fail_closed(self, tmp_path: Any) -> None:
        cfg_file = tmp_path / "bad_owned.yaml"
        cfg_file.write_text("version: 1\nvalidation_test_patterns: []\nowned: not-a-dict\n")
        cfg = load_safety_config(str(cfg_file))
        assert cfg._load_error is not None

    def test_wrong_owned_project_type_returns_fail_closed(self, tmp_path: Any) -> None:
        cfg_file = tmp_path / "bad_proj.yaml"
        cfg_file.write_text(
            "version: 1\nvalidation_test_patterns: []\nowned:\n  acme: not-a-list\n"
        )
        cfg = load_safety_config(str(cfg_file))
        assert cfg._load_error is not None

    def test_load_error_never_raises(self, tmp_path: Any) -> None:
        """load_safety_config must never raise, even for broken files."""
        bad_path = str(tmp_path / "does-not-exist.yaml")
        cfg = load_safety_config(bad_path)  # must not raise
        assert cfg is not None

    def test_path_resolution_explicit_arg_wins(self, tmp_path: Any, monkeypatch: Any) -> None:
        """Explicit path arg takes priority over env var."""
        env_file = tmp_path / "env.yaml"
        env_file.write_text("version: 1\nvalidation_test_patterns: []\nowned: {}\n")
        arg_file = tmp_path / "arg.yaml"
        arg_file.write_text('version: 1\nvalidation_test_patterns: ["arg-test-*"]\nowned: {}\n')
        monkeypatch.setenv("VCENTER_SAFETY_CONFIG", str(env_file))
        cfg = load_safety_config(str(arg_file))
        assert cfg._load_error is None
        assert "arg-test-*" in cfg.validation_test_patterns

    def test_path_resolution_env_var_wins_over_default(
        self, tmp_path: Any, monkeypatch: Any
    ) -> None:
        """Env var is used when no explicit path is provided."""
        env_file = tmp_path / "env.yaml"
        env_file.write_text('version: 1\nvalidation_test_patterns: ["env-test-*"]\nowned: {}\n')
        monkeypatch.setenv("VCENTER_SAFETY_CONFIG", str(env_file))
        cfg = load_safety_config(None)
        assert cfg._load_error is None
        assert "env-test-*" in cfg.validation_test_patterns

    def test_empty_patterns_and_owned_are_valid(self, tmp_path: Any) -> None:
        """A config with no patterns and no owned is valid (all VMs → off-limits)."""
        cfg_file = tmp_path / "empty.yaml"
        cfg_file.write_text("version: 1\nvalidation_test_patterns: []\nowned: {}\n")
        cfg = load_safety_config(str(cfg_file))
        assert cfg._load_error is None
        assert cfg.validation_test_patterns == ()
        assert cfg.owned == {}

    def test_optional_patterns_key_defaults_to_empty(self, tmp_path: Any) -> None:
        """validation_test_patterns is optional."""
        cfg_file = tmp_path / "no_patterns.yaml"
        cfg_file.write_text("version: 1\nowned: {}\n")
        cfg = load_safety_config(str(cfg_file))
        assert cfg._load_error is None
        assert cfg.validation_test_patterns == ()

    def test_optional_owned_key_defaults_to_empty(self, tmp_path: Any) -> None:
        """owned is optional."""
        cfg_file = tmp_path / "no_owned.yaml"
        cfg_file.write_text("version: 1\nvalidation_test_patterns: []\n")
        cfg = load_safety_config(str(cfg_file))
        assert cfg._load_error is None
        assert cfg.owned == {}

    # ---- no default config path (avoids two drifting copies) ----

    def test_resolve_config_path_returns_none_with_no_arg_and_no_env(
        self, monkeypatch: Any
    ) -> None:
        """With no explicit path and no env var, resolution yields None — there is no
        default config path anymore."""
        monkeypatch.delenv("VCENTER_SAFETY_CONFIG", raising=False)
        assert _resolve_config_path(None) is None

    def test_no_config_path_fails_closed(self, monkeypatch: Any) -> None:
        """When neither --safety-config nor VCENTER_SAFETY_CONFIG is set, load fails
        closed (every VM → DENY) rather than raising or silently loading anything.
        This is the never-raises regression guard for the resolved-is-None branch."""
        monkeypatch.delenv("VCENTER_SAFETY_CONFIG", raising=False)
        cfg = load_safety_config(None)  # must not raise
        assert cfg._load_error is not None
        # fail-closed: any VM classifies off-limits/DENY
        _, disposition = classify("any-vm", cfg)
        assert disposition is Disposition.DENY


# ---------------------------------------------------------------------------
# run_safety_check — integration point used by module _main()
# ---------------------------------------------------------------------------


class TestRunSafetyCheck:
    def _write_cfg(self, tmp_path: Any, patterns: list[str], owned: dict[str, list[str]]) -> str:
        cfg_file = tmp_path / "safety.yaml"
        import yaml  # imported inline to avoid top-level yaml dependency in test

        cfg_file.write_text(
            yaml.safe_dump({"version": 1, "validation_test_patterns": patterns, "owned": owned})
        )
        return str(cfg_file)

    def test_dry_run_prints_safety_line(self, tmp_path: Any, capsys: Any) -> None:
        cfg_path = self._write_cfg(tmp_path, ["acme-test-*"], {})
        run_safety_check(
            "acme-test-01", "destroy", safety_config_path=cfg_path, approved=False, submit=False
        )
        out = capsys.readouterr().out
        assert "[SAFETY]" in out
        assert "acme-test-01" in out

    def test_dry_run_does_not_raise_for_deny(self, tmp_path: Any) -> None:
        cfg_path = self._write_cfg(tmp_path, [], {})
        # Off-limits VM, dry-run → must NOT raise
        run_safety_check(
            "off-limits-vm", "destroy", safety_config_path=cfg_path, approved=False, submit=False
        )

    def test_dry_run_does_not_raise_for_approval_required(self, tmp_path: Any) -> None:
        cfg_path = self._write_cfg(tmp_path, [], {"acme": ["prod-vm"]})
        run_safety_check(
            "prod-vm", "destroy", safety_config_path=cfg_path, approved=False, submit=False
        )  # must NOT raise

    def test_submit_enforces_deny(self, tmp_path: Any) -> None:
        cfg_path = self._write_cfg(tmp_path, [], {})
        with pytest.raises(OffLimitsError):
            run_safety_check(
                "off-limits-vm", "destroy", safety_config_path=cfg_path, approved=False, submit=True
            )

    def test_submit_enforces_approval_required_without_approval(self, tmp_path: Any) -> None:
        cfg_path = self._write_cfg(tmp_path, [], {"acme": ["prod-vm"]})
        with pytest.raises(ApprovalRequiredError):
            run_safety_check(
                "prod-vm", "destroy", safety_config_path=cfg_path, approved=False, submit=True
            )

    def test_submit_passes_for_approval_required_with_approved(self, tmp_path: Any) -> None:
        cfg_path = self._write_cfg(tmp_path, [], {"acme": ["prod-vm"]})
        run_safety_check(
            "prod-vm", "destroy", safety_config_path=cfg_path, approved=True, submit=True
        )  # must NOT raise

    def test_submit_passes_for_allow(self, tmp_path: Any) -> None:
        cfg_path = self._write_cfg(tmp_path, ["acme-test-*"], {})
        run_safety_check(
            "acme-test-01", "destroy", safety_config_path=cfg_path, approved=False, submit=True
        )  # must NOT raise

    def test_submit_passes_for_non_destructive_op(self, tmp_path: Any) -> None:
        cfg_path = self._write_cfg(tmp_path, [], {})
        run_safety_check(
            "off-limits-vm", "on", safety_config_path=cfg_path, approved=False, submit=True
        )  # non-destructive, must NOT raise

    def test_json_mode_dry_run_no_stdout(self, tmp_path: Any, capsys: Any) -> None:
        """In JSON mode, dry-run safety info goes to logger not stdout."""
        cfg_path = self._write_cfg(tmp_path, ["acme-test-*"], {})
        run_safety_check(
            "acme-test-01",
            "destroy",
            safety_config_path=cfg_path,
            approved=False,
            submit=False,
            as_json=True,
        )
        out = capsys.readouterr().out
        assert "[SAFETY]" not in out

    def test_fail_closed_on_missing_config_submit(self, tmp_path: Any) -> None:
        """Missing config file → fail-closed → OffLimitsError on submit."""
        bad_path = str(tmp_path / "nonexistent.yaml")
        with pytest.raises(OffLimitsError):
            run_safety_check(
                "any-vm", "destroy", safety_config_path=bad_path, approved=False, submit=True
            )


# ---------------------------------------------------------------------------
# Standalone CLI (_main) — exit codes + JSON
# ---------------------------------------------------------------------------


class TestCLI:
    def _write_cfg(self, tmp_path: Any) -> str:
        """Write a realistic config and return its path."""
        import yaml

        content = {
            "version": 1,
            "validation_test_patterns": ["acme-test-*", "web-test-*"],
            "owned": {
                "acme": ["acme-cp-01"],
                "webapp": ["web-prod-01"],
            },
        }
        cfg_file = tmp_path / "safety.yaml"
        cfg_file.write_text(yaml.safe_dump(content))
        return str(cfg_file)

    def test_exit_0_for_allow_vm(self, tmp_path: Any) -> None:
        cfg = self._write_cfg(tmp_path)
        rc = _main(["--vm", "acme-test-node", "--op", "destroy", "--safety-config", cfg])
        assert rc == 0

    def test_exit_0_for_non_destructive_op_on_deny_vm(self, tmp_path: Any) -> None:
        cfg = self._write_cfg(tmp_path)
        rc = _main(["--vm", "some-random-vm", "--op", "list", "--safety-config", cfg])
        assert rc == 0

    def test_exit_3_for_approval_required_without_approved(self, tmp_path: Any) -> None:
        cfg = self._write_cfg(tmp_path)
        rc = _main(["--vm", "acme-cp-01", "--op", "destroy", "--safety-config", cfg])
        assert rc == 3

    def test_exit_0_for_approval_required_with_approved(self, tmp_path: Any) -> None:
        cfg = self._write_cfg(tmp_path)
        rc = _main(
            [
                "--vm",
                "acme-cp-01",
                "--op",
                "destroy",
                "--safety-config",
                cfg,
                "--approved",
            ]
        )
        assert rc == 0

    def test_exit_4_for_off_limits_vm(self, tmp_path: Any) -> None:
        cfg = self._write_cfg(tmp_path)
        rc = _main(["--vm", "some-random-vm", "--op", "destroy", "--safety-config", cfg])
        assert rc == 4

    def test_exit_4_for_missing_config(self, tmp_path: Any) -> None:
        bad_path = str(tmp_path / "nonexistent.yaml")
        rc = _main(["--vm", "any-vm", "--op", "destroy", "--safety-config", bad_path])
        assert rc == 4

    def test_json_output_is_valid_json(self, tmp_path: Any, capsys: Any) -> None:
        cfg = self._write_cfg(tmp_path)
        _main(["--vm", "acme-test-node", "--op", "destroy", "--safety-config", cfg, "--json"])
        out = capsys.readouterr().out
        payload = json.loads(out)
        assert payload["vm"] == "acme-test-node"
        assert payload["op"] == "destroy"
        assert payload["label"] == "validation-test"
        assert payload["disposition"] == "ALLOW"
        assert payload["is_destructive"] is True
        assert "approved" in payload

    def test_json_output_for_deny_vm(self, tmp_path: Any, capsys: Any) -> None:
        cfg = self._write_cfg(tmp_path)
        _main(["--vm", "random-vm", "--op", "destroy", "--safety-config", cfg, "--json"])
        out = capsys.readouterr().out
        payload = json.loads(out)
        assert payload["label"] == "off-limits"
        assert payload["disposition"] == "DENY"

    def test_json_output_for_owned_vm(self, tmp_path: Any, capsys: Any) -> None:
        cfg = self._write_cfg(tmp_path)
        _main(["--vm", "acme-cp-01", "--op", "destroy", "--safety-config", cfg, "--json"])
        out = capsys.readouterr().out
        payload = json.loads(out)
        assert payload["label"] == "acme"
        assert payload["disposition"] == "REQUIRE_APPROVAL"

    def test_json_output_is_only_json_no_extra_lines(self, tmp_path: Any, capsys: Any) -> None:
        """JSON mode must emit exactly one line of JSON to stdout."""
        cfg = self._write_cfg(tmp_path)
        _main(["--vm", "acme-test-node", "--op", "destroy", "--safety-config", cfg, "--json"])
        out = capsys.readouterr().out.strip()
        # Must be parseable as a single JSON object
        payload = json.loads(out)
        assert isinstance(payload, dict)

    def test_missing_vm_raises_system_exit(self) -> None:
        with pytest.raises(SystemExit):
            _main(["--op", "destroy"])

    def test_missing_op_raises_system_exit(self) -> None:
        with pytest.raises(SystemExit):
            _main(["--vm", "vm1"])

    def test_human_output_contains_vm_name(self, tmp_path: Any, capsys: Any) -> None:
        cfg = self._write_cfg(tmp_path)
        _main(["--vm", "acme-test-node", "--op", "destroy", "--safety-config", cfg])
        out = capsys.readouterr().out
        assert "acme-test-node" in out

    def test_human_output_contains_disposition(self, tmp_path: Any, capsys: Any) -> None:
        cfg = self._write_cfg(tmp_path)
        _main(["--vm", "acme-test-node", "--op", "destroy", "--safety-config", cfg])
        out = capsys.readouterr().out
        assert "ALLOW" in out

    def test_web_test_vm_exit_0(self, tmp_path: Any) -> None:
        cfg = self._write_cfg(tmp_path)
        rc = _main(["--vm", "web-test-node42", "--op", "destroy", "--safety-config", cfg])
        assert rc == 0

    def test_webapp_vm_exit_3(self, tmp_path: Any) -> None:
        cfg = self._write_cfg(tmp_path)
        rc = _main(["--vm", "web-prod-01", "--op", "off", "--safety-config", cfg])
        assert rc == 3

    def test_owned_classify_against_fixture_config_exit_3(self, capsys: Any) -> None:
        """End-to-end consult contract against the fixture copy of vm-safety.yaml.

        Proves the `_DESTRUCTIVE_OPS` entry "classify" and the
        `owned.webapp` entry compose correctly through the CLI: a
        REQUIRE_APPROVAL VM with no --approved exits 3 and reports the
        label/disposition in --json output.
        """
        fixture_cfg = _FIXTURE_CFG
        rc = _main(
            [
                "--vm",
                "prod-web",
                "--op",
                "classify",
                "--safety-config",
                fixture_cfg,
                "--json",
            ]
        )
        assert rc == 3
        out = capsys.readouterr().out
        payload = json.loads(out)
        assert payload["label"] == "webapp"
        assert payload["disposition"] == "REQUIRE_APPROVAL"

    def test_unclassified_vm_classify_against_fixture_config_exit_4(self) -> None:
        """Same fixture config, unlisted VM name → fail-closed DENY → exit 4."""
        fixture_cfg = _FIXTURE_CFG
        rc = _main(
            [
                "--vm",
                "not-a-real-vm",
                "--op",
                "classify",
                "--safety-config",
                fixture_cfg,
                "--json",
            ]
        )
        assert rc == 4


# ---------------------------------------------------------------------------
# Guard reach — every destructive CLI must carry the guard
#
# This block is the mechanical form of the invariant "the safety guard is wired
# into every destructive command". The module list is DERIVED, not remembered:
# _submit_modules() walks vcenter.* and captures each _main()'s parser, so a new
# mutating CLI shows up here the moment it lands and must be classified.
# ---------------------------------------------------------------------------

# Destructive CLIs: they discard or sever existing VM/host/library state, so the
# guard MUST be wired into each _main() (add_safety_flags + run_safety_check).
_GUARD_REQUIRED: tuple[str, ...] = (
    "vcenter.destroy",
    "vcenter.grow",
    "vcenter.library",
    "vcenter.maintenance",
    "vcenter.migrate",
    "vcenter.power",
    "vcenter.reconfigure",
    "vcenter.snapshot",
    "vcenter.template",
    "vcenter.unregister",
)

# Mutating CLIs that are NOT destructive in the guard's sense — they create,
# import, or reconcile configuration rather than discarding VM/host state.
# Every entry carries its reason; an unlisted --submit module fails
# test_no_unclassified_submit_module below.
_GUARD_EXEMPT: dict[str, str] = {
    "vcenter.backup": "takes a VCSA appliance backup; creates, discards nothing",
    "vcenter.cluster": "own fail-closed refusals; does not read the safety file (see README)",
    "vcenter.deploy": "provisions a new VM; creates only",
    # ESXi-direct bypass for when vCenter is unavailable; --submit is the
    # gate, per the module docstring. `facts` adds the read-only wipe guards.
    "vcenter.esxi_host": (
        "ESXi-direct bypass for when vCenter is unavailable; --submit is the gate, "
        "per the module docstring"
    ),
    "vcenter.guest.firstlogon": (
        "installs a key and a sudoers drop-in by guest address; discards nothing, "
        "and there is no VM name to classify"
    ),
    "vcenter.guest.growdisk": (
        "grows a guest filesystem by address; discards nothing, and there is no VM name to classify"
    ),
    "vcenter.host": "host connection/config; reversible, no VM state discarded",
    "vcenter.networking": (
        "sets a static address in a guest, with a rollback file; discards nothing"
    ),
    "vcenter.onboard": "provisions and prepares a new VM; creates only",
    "vcenter.provision.__main__": "provisions a new VM; creates only",
    "vcenter.provision_baseline": "applies baseline hardware to a new VM; creates only",
    "vcenter.rbac": "role/permission reconciliation; no VM state",
    "vcenter.tls": "TLS trust material; no VM state",
    "vcenter.uplink_remediation": "host uplink/teaming config; reversible, no VM state",
}


class _ParserCaptured(Exception):  # noqa: N818 — control-flow carrier, not an error
    """Carries the ArgumentParser a module's ``_main()`` was about to use."""

    def __init__(self, parser: argparse.ArgumentParser) -> None:
        super().__init__("parser captured")
        self.parser = parser


def _option_strings(parser: argparse.ArgumentParser, found: set[str] | None = None) -> set[str]:
    """Every option string *parser* accepts, subparser actions included."""
    seen = found if found is not None else set()
    for action in parser._actions:
        seen.update(action.option_strings)
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                _option_strings(sub, seen)
    return seen


def _cli_options(module_name: str) -> set[str]:
    """Import *module_name* and return every option string its CLI accepts.

    ``parse_args`` is intercepted so the parser is captured exactly as ``_main()``
    built it — no subprocess, and no dependence on a module exposing its parser.
    """
    module = importlib.import_module(module_name)

    def _capture(self: argparse.ArgumentParser, *_a: Any, **_kw: Any) -> Any:
        raise _ParserCaptured(self)

    with mock.patch.object(argparse.ArgumentParser, "parse_args", _capture):
        try:
            module._main([])
        except _ParserCaptured as captured:
            return _option_strings(captured.parser)
    raise AssertionError(f"{module_name}._main() never called parse_args()")


def _submit_modules() -> set[str]:
    """Every vcenter CLI module whose parser exposes ``--submit`` (i.e. it mutates)."""
    import vcenter

    found: set[str] = set()
    for info in pkgutil.walk_packages(vcenter.__path__, "vcenter."):
        if info.name.startswith("vcenter.web"):
            continue  # read-only FastAPI UI, no argparse CLI
        module = importlib.import_module(info.name)
        if not hasattr(module, "_main"):
            continue
        if "--submit" in _cli_options(info.name):
            found.add(info.name)
    return found


class TestGuardReach:
    """The guard's reach over destructive CLIs — mechanical, not remembered."""

    @pytest.mark.parametrize("module_name", _GUARD_REQUIRED)
    def test_destructive_module_exposes_safety_flags(self, module_name: str) -> None:
        missing = sorted({"--safety-config", "--approve"} - _cli_options(module_name))
        assert not missing, (
            f"{module_name} is a destructive CLI but its parser is missing {missing}. "
            "Call safety.add_safety_flags(parser) in its _main()."
        )

    @pytest.mark.parametrize("module_name", _GUARD_REQUIRED)
    def test_destructive_module_imports_the_enforcer(self, module_name: str) -> None:
        """Flags without run_safety_check would be decorative."""
        module = importlib.import_module(module_name)
        assert hasattr(module, "run_safety_check"), (
            f"{module_name} must import vcenter.safety.run_safety_check and call it "
            "before opening a session; the flags alone enforce nothing."
        )

    def test_no_unclassified_submit_module(self) -> None:
        unclassified = sorted(_submit_modules() - set(_GUARD_REQUIRED) - set(_GUARD_EXEMPT))
        assert not unclassified, (
            f"New --submit CLI module(s) {unclassified} are classified neither as "
            "destructive (add to _GUARD_REQUIRED and wire the guard in) nor as exempt "
            "(add to _GUARD_EXEMPT with a one-line reason)."
        )

    def test_guard_required_list_has_no_stale_entries(self) -> None:
        stale = sorted(set(_GUARD_REQUIRED) - _submit_modules())
        assert not stale, f"_GUARD_REQUIRED names non-mutating module(s): {stale}"


# ---------------------------------------------------------------------------
# Over-broad validation_test_patterns — the allow-all hole
#
# validation_test_patterns is checked FIRST in classify(), ahead of both `owned`
# and the default-deny fallthrough. A glob with no literal character ('*', '**',
# '?*', '[a-z]*') therefore matches every VM name and silently turns the whole
# guard into allow-all. The loader must refuse such a pattern as a schema error
# so the config fails CLOSED instead.
# ---------------------------------------------------------------------------


class TestOverbroadValidationPatterns:
    def _write(self, tmp_path: Any, patterns: list[str]) -> str:
        import yaml

        cfg_file = tmp_path / "safety.yaml"
        cfg_file.write_text(
            yaml.safe_dump({"version": 1, "validation_test_patterns": patterns, "owned": {}})
        )
        return str(cfg_file)

    @pytest.mark.parametrize("pattern", ["*", "**", "?*", "*?*", "[a-z]*", "?", ""])
    def test_anchorless_pattern_fails_the_config_closed(self, tmp_path: Any, pattern: str) -> None:
        cfg = load_safety_config(self._write(tmp_path, [pattern]))
        assert cfg._load_error is not None
        assert "validation_test_patterns" in cfg._load_error
        _, disposition = classify("vcenter.example.com", cfg)
        assert disposition is Disposition.DENY

    def test_star_pattern_no_longer_allows_a_destructive_op(self, tmp_path: Any) -> None:
        """Regression: with '*' the guard must not ALLOW destroy on any VM."""
        cfg = load_safety_config(self._write(tmp_path, ["*"]))
        with pytest.raises(OffLimitsError):
            guard("vcenter.example.com", "destroy", cfg)

    def test_star_does_not_override_owned_approval(self, tmp_path: Any) -> None:
        """'*' must not demote REQUIRE_APPROVAL VMs to ALLOW."""
        import yaml

        cfg_file = tmp_path / "safety.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "version": 1,
                    "validation_test_patterns": ["*"],
                    "owned": {"lab": ["lab-dev"]},
                }
            )
        )
        cfg = load_safety_config(str(cfg_file))
        with pytest.raises(OffLimitsError):
            guard("lab-dev", "destroy", cfg)

    def test_anchored_patterns_still_load_and_allow(self, tmp_path: Any) -> None:
        cfg = load_safety_config(self._write(tmp_path, ["acme-test-*", "web-test-*", "ci-*"]))
        assert cfg._load_error is None
        _, disposition = classify("acme-test-01", cfg)
        assert disposition is Disposition.ALLOW

    def test_wildcard_inside_an_anchored_pattern_is_fine(self, tmp_path: Any) -> None:
        cfg = load_safety_config(self._write(tmp_path, ["*-test-??"]))
        assert cfg._load_error is None
        _, disposition = classify("acme-test-01", cfg)
        assert disposition is Disposition.ALLOW


def test_non_utf8_config_denies_with_exit_4(tmp_path: Path) -> None:
    """A stray non-UTF-8 byte is a denial, not a traceback."""
    cfg = tmp_path / "bad.yaml"
    cfg.write_bytes(b'version: 1\nowned:\n  x: ["a\xff"]\n')
    assert load_safety_config(str(cfg))._load_error is not None
    assert _main(["--vm", "x", "--op", "destroy", "--safety-config", str(cfg)]) == 4


# ---------------------------------------------------------------------------
# Library layer: destroy/power/reconfigure/migrate/grow refuse without _main
# ---------------------------------------------------------------------------


def _library_calls() -> dict[str, Any]:
    """One submit call per mutating library function, keyed by name."""
    from vcenter.destroy import destroy
    from vcenter.grow import grow
    from vcenter.migrate import migrate
    from vcenter.power import power
    from vcenter.reconfigure import reconfigure

    return {
        "destroy": lambda si, **kw: destroy(si, "vm-x", submit=True, force=True, **kw),
        "power-off": lambda si, **kw: power(si, "vm-x", "off", submit=True, **kw),
        "reconfigure": lambda si, **kw: reconfigure(si, "vm-x", cpus=2, submit=True, **kw),
        "migrate": lambda si, **kw: migrate(si, "vm-x", host="h", submit=True, **kw),
        "grow": lambda si, **kw: grow(si, "vm-x", "Hard disk 1", 10, submit=True, **kw),
    }


_LIBRARY_OPS = ("destroy", "power-off", "reconfigure", "migrate", "grow")


def _write_config(tmp_path: Path, content: dict[str, Any]) -> str:
    path = tmp_path / "library-safety.yaml"
    path.write_text(json.dumps(content), encoding="utf-8")  # JSON is valid YAML
    return str(path)


@pytest.mark.parametrize("name", _LIBRARY_OPS)
def test_library_layer_no_config_is_denied_before_vcenter(name: str) -> None:
    si = mock.MagicMock()
    with pytest.raises(OffLimitsError, match="No safety config"):
        _library_calls()[name](si)
    assert si.method_calls == []


@pytest.mark.parametrize("name", _LIBRARY_OPS)
def test_library_layer_owned_vm_needs_approval(name: str, tmp_path: Path) -> None:
    cfg = _write_config(tmp_path, {"version": 1, "owned": {"lab": ["vm-x"]}})
    si = mock.MagicMock()
    with pytest.raises(ApprovalRequiredError):
        _library_calls()[name](si, safety_config_path=cfg)
    assert si.method_calls == []


@pytest.mark.parametrize("name", _LIBRARY_OPS)
def test_library_layer_approved_owned_vm_passes_the_guard(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _write_config(tmp_path, {"version": 1, "owned": {"lab": ["vm-x"]}})
    for module in ("destroy", "grow", "migrate", "power", "reconfigure"):
        monkeypatch.setattr(f"vcenter.{module}.find_vm", lambda content, vm_name: None)
    si = mock.MagicMock()
    # Past the guard: the next thing each one does is look for the VM.
    expected = "not found"
    power_step = mock.MagicMock()
    if name == "grow":  # it steps through power/reconfigure, which get the approval
        monkeypatch.setattr("vcenter.grow.power", power_step)
        monkeypatch.setattr("vcenter.grow.reconfigure", mock.MagicMock())
        monkeypatch.setattr("vcenter.grow._wait_powered_off", lambda *a, **k: None)
        expected = "vanished"
    with pytest.raises(ValueError, match=expected):
        _library_calls()[name](si, safety_config_path=cfg, approved=True)
    for step in power_step.call_args_list:
        assert step.kwargs["safety_config_path"] == cfg
        assert step.kwargs["approved"] is True


def test_library_layer_power_on_needs_no_config(monkeypatch: pytest.MonkeyPatch) -> None:
    from vcenter.power import power

    monkeypatch.setattr("vcenter.power.find_vm", lambda content, vm_name: None)
    with pytest.raises(ValueError, match="not found"):
        power(mock.MagicMock(), "vm-x", "on", submit=True)


# ---------------------------------------------------------------------------
# Host, cluster and appliance changes are classifiable
# ---------------------------------------------------------------------------


def _infra_cfg(tmp_path: Path) -> SafetyConfig:
    return load_safety_config(
        _write_config(
            tmp_path,
            {
                "version": 1,
                "validation_test_patterns": ["test-*"],
                "owned": {"lab": ["web"]},
                "owned_hosts": {"lab": ["192.0.2.11"]},
                "owned_clusters": {"lab": ["lab-cluster"]},
                "owned_appliances": {"lab": ["vcenter"]},
            },
        )
    )


@pytest.mark.parametrize(
    ("kind", "target"),
    [("host", "192.0.2.11"), ("cluster", "lab-cluster"), ("appliance", "vcenter")],
)
def test_host_mutation_listed_target_needs_approval(kind: str, target: str, tmp_path: Path) -> None:
    cfg = _infra_cfg(tmp_path)
    assert classify(target, cfg, kind=kind) == ("lab", Disposition.REQUIRE_APPROVAL)
    with pytest.raises(ApprovalRequiredError, match=kind):
        guard(target, "evict", cfg, kind=kind)
    guard(target, "evict", cfg, kind=kind, approved=True)


@pytest.mark.parametrize(
    ("kind", "target"),
    [
        ("host", "192.0.2.14"),
        ("host", "web"),  # a VM entry classifies no host
        ("host", "test-host"),  # nor does a VM test glob
        ("cluster", "192.0.2.11"),
        ("switch", "192.0.2.11"),  # unknown kind
    ],
)
def test_host_mutation_unlisted_target_is_denied(kind: str, target: str, tmp_path: Path) -> None:
    cfg = _infra_cfg(tmp_path)
    assert classify(target, cfg, kind=kind) == ("off-limits", Disposition.DENY)
    with pytest.raises(OffLimitsError):
        guard(target, "evict", cfg, kind=kind, approved=True)


def test_host_mutation_vm_classification_is_unchanged(tmp_path: Path) -> None:
    cfg = _infra_cfg(tmp_path)
    assert classify("web", cfg) == ("lab", Disposition.REQUIRE_APPROVAL)
    assert classify("test-a", cfg) == ("validation-test", Disposition.ALLOW)
    assert classify("192.0.2.11", cfg) == ("off-limits", Disposition.DENY)


def test_host_mutation_malformed_section_fails_the_config_closed(tmp_path: Path) -> None:
    path = _write_config(tmp_path, {"version": 1, "owned_hosts": ["192.0.2.11"]})
    cfg = load_safety_config(path)
    assert "owned_hosts" in str(cfg._load_error)
    assert classify("192.0.2.11", cfg, kind="host")[1] is Disposition.DENY


def test_host_mutation_cli_classifies_a_host(tmp_path: Path) -> None:
    _infra_cfg(tmp_path)
    path = str(tmp_path / "library-safety.yaml")
    args = ["--target", "192.0.2.11", "--op", "evict", "--safety-config", path]
    assert _main([*args, "--kind", "host"]) == 3
    assert _main(args) == 4  # as a VM the same name is off-limits
