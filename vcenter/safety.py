"""VM operation safety guard for the vCenter toolkit.

Classifies VMs into three disposition tiers and enforces them before any
destructive operation reaches vCenter:

  ALLOW             — validation/test VMs (fnmatch globs); destructive OK.
  REQUIRE_APPROVAL  — project-owned production VMs; destructive needs --approve.
  DENY              — everything else (off-limits / unclassified); destructive blocked.

Fail-closed: a missing, unreadable, or schema-invalid config causes every
destructive op to be DENIED with a clear message telling the operator how to
create the config.

Config file (YAML):
  Path resolution order:
    1. --safety-config <PATH> CLI flag (passed by each module's _main)
    2. VCENTER_SAFETY_CONFIG env var

  Absence of both fails closed: every destructive op is DENIED with a clear
  error. There is no built-in default config path. The template to copy is
  vcenter/examples/vm-safety.example.yaml — it is documentation only, never
  loaded automatically.

  Schema:
    version: 1
    validation_test_patterns: ["acme-test-*", "web-test-*"]   # fnmatch globs
    owned:
      acme: ["vm-name-1", "vm-name-2"]
      webapp: ["vm-name-3"]
    owned_hosts: {lab: ["host-name"]}          # optional; also owned_clusters,
    owned_appliances: {lab: ["vcenter-name"]}  # owned_appliances

CLI (standalone checker):
  python -m vcenter.safety --vm <name> --op <op> [--safety-config PATH]
                            [--approved] [--json]

  Exit codes:
    0 — allowed (op non-destructive or VM classified ALLOW)
    3 — approval required (REQUIRE_APPROVAL + destructive + not approved)
    4 — denied (DENY or fail-closed)
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import sys
from enum import StrEnum
from fnmatch import fnmatch
from typing import Any

import yaml

from vcenter.cli import configure_logging, emit

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Example config path (relative to this file's package root)
# ---------------------------------------------------------------------------

# There is no default config path anymore — resolution is explicit-arg > env
# var > none. When neither is set, load_safety_config() fail-closes (every VM
# -> DENY) instead of silently loading a config that could drift from the
# operator's real inventory. The example file stays a documentation template
# only, surfaced in the "config not found" error message; it is never loaded
# automatically.
_EXAMPLE_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "examples", "vm-safety.example.yaml")

# ---------------------------------------------------------------------------
# Disposition enum
# ---------------------------------------------------------------------------


class Disposition(StrEnum):
    """Safety verdict for a VM."""

    ALLOW = "ALLOW"
    REQUIRE_APPROVAL = "REQUIRE_APPROVAL"
    DENY = "DENY"


# ---------------------------------------------------------------------------
# Custom exceptions — NOT ValueError; core modules catch ValueError everywhere
# ---------------------------------------------------------------------------


class SafetyError(RuntimeError):
    """Base class for safety guard errors; NOT a ValueError."""


class ApprovalRequiredError(SafetyError):
    """Raised when a destructive op on an approval-required VM is attempted
    without the operator passing approved=True."""


class OffLimitsError(SafetyError):
    """Raised when a destructive op targets an off-limits (DENY) VM, or when
    the safety config is missing/invalid (fail-closed)."""


# ---------------------------------------------------------------------------
# Safety config dataclass
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SafetyConfig:
    """Parsed and validated safety classification config.

    Attributes:
        validation_test_patterns: fnmatch globs; matching VMs get ALLOW.
        owned: mapping of project name to list of VM names needing approval.
        owned_hosts / owned_clusters / owned_appliances: the same mapping for
            non-VM targets; a listed target needs approval, any other is DENY.
        _load_error: internal; set when config could not be loaded/parsed.
            When set, every destructive op is DENIED regardless of VM name.
    """

    validation_test_patterns: tuple[str, ...]
    owned: dict[str, tuple[str, ...]]
    _load_error: str | None = dataclasses.field(default=None, compare=False)
    owned_hosts: dict[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    owned_clusters: dict[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    owned_appliances: dict[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)


#: Target kind -> the config section that lists its owned names.
TARGET_KINDS: dict[str, str] = {
    "vm": "owned",
    "host": "owned_hosts",
    "cluster": "owned_clusters",
    "appliance": "owned_appliances",
}


# ---------------------------------------------------------------------------
# Config loader — fail-closed
# ---------------------------------------------------------------------------


def _resolve_config_path(path: str | None) -> str | None:
    """Return the config path to use, in priority order, or None if unset."""
    if path:
        return path
    env = os.environ.get("VCENTER_SAFETY_CONFIG", "").strip()
    if env:
        return env
    return None


def _pattern_literals(pattern: str) -> str:
    """Return the literal characters of an fnmatch *pattern* — glob syntax stripped.

    ``'acme-test-*'`` → ``'acme-test-'``; ``'*'``, ``'?*'`` and ``'[a-z]*'`` →
    ``''``. An empty result means the pattern is anchorless: it matches names it
    was never written for, so ``load_safety_config`` refuses it.
    """
    literals: list[str] = []
    i = 0
    end = len(pattern)
    while i < end:
        char = pattern[i]
        if char in "*?":
            i += 1
            continue
        if char == "[":
            # fnmatch character class; '!' negates and a leading ']' is literal.
            scan = i + 1
            if scan < end and pattern[scan] == "!":
                scan += 1
            if scan < end and pattern[scan] == "]":
                scan += 1
            close = pattern.find("]", scan)
            if close == -1:
                literals.append(char)  # unterminated '[' — fnmatch takes it literally
                i += 1
                continue
            i = close + 1
            continue
        literals.append(char)
        i += 1
    return "".join(literals)


def load_safety_config(path: str | None = None) -> SafetyConfig:
    """Load the safety YAML config from *path* (or auto-resolved location).

    Fail-closed: any I/O error, YAML parse error, or schema mismatch returns a
    ``SafetyConfig`` with ``_load_error`` set.  Callers should pass this config
    to ``guard()``, which will DENY all destructive ops and surface the message.

    Never raises.
    """
    resolved = _resolve_config_path(path)
    if resolved is None:
        msg = (
            "No safety config found: neither --safety-config nor "
            "VCENTER_SAFETY_CONFIG is set. "
            f"Create a safety config (template: '{_EXAMPLE_CONFIG_PATH}') and point "
            "--safety-config / VCENTER_SAFETY_CONFIG at it."
        )
        logger.warning(msg)
        return SafetyConfig(
            validation_test_patterns=(),
            owned={},
            _load_error=msg,
        )
    try:
        with open(resolved, encoding="utf-8") as fh:
            raw: Any = yaml.safe_load(fh)
    except OSError as exc:
        msg = (
            f"Safety config not found or unreadable at '{resolved}': {exc}. "
            f"Create a safety config (template: '{_EXAMPLE_CONFIG_PATH}') and point "
            "--safety-config / VCENTER_SAFETY_CONFIG at it."
        )
        logger.warning(msg)
        return SafetyConfig(
            validation_test_patterns=(),
            owned={},
            _load_error=msg,
        )
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        msg = f"Safety config at '{resolved}' is not valid UTF-8 YAML: {exc}."
        logger.warning(msg)
        return SafetyConfig(
            validation_test_patterns=(),
            owned={},
            _load_error=msg,
        )

    # Schema validation
    if not isinstance(raw, dict):
        msg = f"Safety config at '{resolved}' must be a YAML mapping, got {type(raw).__name__}."
        logger.warning(msg)
        return SafetyConfig(
            validation_test_patterns=(),
            owned={},
            _load_error=msg,
        )

    version = raw.get("version")
    if version != 1:
        msg = (
            f"Safety config at '{resolved}' has unsupported version {version!r}. "
            "Expected version: 1."
        )
        logger.warning(msg)
        return SafetyConfig(
            validation_test_patterns=(),
            owned={},
            _load_error=msg,
        )

    # validation_test_patterns — optional, default empty
    raw_patterns = raw.get("validation_test_patterns") or []
    if not isinstance(raw_patterns, list):
        msg = (
            f"Safety config at '{resolved}': "
            f"'validation_test_patterns' must be a list, got {type(raw_patterns).__name__}."
        )
        logger.warning(msg)
        return SafetyConfig(
            validation_test_patterns=(),
            owned={},
            _load_error=msg,
        )
    patterns = tuple(str(p) for p in raw_patterns)

    # An anchorless glob defeats the whole guard: classify() checks these
    # patterns FIRST, so a pattern with no literal character ('*', '?*',
    # '[a-z]*') swallows every VM name, silently overriding both `owned` and
    # the default-deny fallthrough. Refuse it as a schema error so the config
    # fails CLOSED rather than turning into allow-all.
    anchorless = [p for p in patterns if not _pattern_literals(p)]
    if anchorless:
        msg = (
            f"Safety config at '{resolved}': "
            f"'validation_test_patterns' entries {anchorless} have no literal "
            "character, so they match every VM name and would turn default-deny "
            "into allow-all. Anchor each pattern on a name fragment, "
            "e.g. 'acme-test-*'."
        )
        logger.warning(msg)
        return SafetyConfig(
            validation_test_patterns=(),
            owned={},
            _load_error=msg,
        )

    # owned / owned_hosts / owned_clusters / owned_appliances — optional, default empty
    sections: dict[str, dict[str, tuple[str, ...]]] = {}
    for section in TARGET_KINDS.values():
        raw_section = raw.get(section) or {}
        if not isinstance(raw_section, dict):
            msg = (
                f"Safety config at '{resolved}': "
                f"'{section}' must be a mapping, got {type(raw_section).__name__}."
            )
            logger.warning(msg)
            return SafetyConfig(
                validation_test_patterns=(),
                owned={},
                _load_error=msg,
            )
        entries: dict[str, tuple[str, ...]] = {}
        for project, names in raw_section.items():
            if not isinstance(names, list):
                msg = (
                    f"Safety config at '{resolved}': "
                    f"'{section}.{project}' must be a list, got {type(names).__name__}."
                )
                logger.warning(msg)
                return SafetyConfig(
                    validation_test_patterns=(),
                    owned={},
                    _load_error=msg,
                )
            entries[str(project)] = tuple(str(n) for n in names)
        sections[section] = entries

    return SafetyConfig(
        validation_test_patterns=patterns,
        _load_error=None,
        **sections,
    )


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def classify(vm_name: str, cfg: SafetyConfig, *, kind: str = "vm") -> tuple[str, Disposition]:
    """Classify *vm_name* against *cfg*.

    *kind* is ``vm``, ``host``, ``cluster`` or ``appliance``. Only VMs match
    ``validation_test_patterns``; a non-VM target is approval-required when listed
    in its ``owned_<kind>s`` section and DENY otherwise. An unknown kind is DENY.

    Returns:
        (label, disposition) where label ∈ {validation-test,
        <project-name>, off-limits} and disposition ∈ Disposition.

    Precedence (first match wins):
        1. validation_test_patterns (fnmatch) → ALLOW / label='validation-test'
        2. owned[project] exact match → REQUIRE_APPROVAL / label=project
        3. no match → DENY / label='off-limits'

    Note: if cfg._load_error is set, every VM maps to DENY/off-limits so that
    the caller (guard) can raise OffLimitsError with the config error message.
    """
    # Fail-closed: if the config didn't load, everything is off-limits.
    # The caller handles surfacing the specific error message.
    section = TARGET_KINDS.get(kind)
    if cfg._load_error is not None or section is None:
        return ("off-limits", Disposition.DENY)

    # 1. Validation/test patterns (fnmatch globs) — checked first, VMs only: a
    #    VM glob must never authorise removing a host or an appliance.
    if kind == "vm":
        for pattern in cfg.validation_test_patterns:
            if fnmatch(vm_name, pattern):
                return ("validation-test", Disposition.ALLOW)

    # 2. Project-owned exact match
    owned: dict[str, tuple[str, ...]] = getattr(cfg, section)
    for project, names in owned.items():
        if vm_name in names:
            return (project, Disposition.REQUIRE_APPROVAL)

    # 3. Default-deny
    return ("off-limits", Disposition.DENY)


# ---------------------------------------------------------------------------
# Destructive-op predicate
# ---------------------------------------------------------------------------

# Destructive ops by name — includes power.py's vocabulary.
# Normalized to lowercase; both hyphen and underscore forms accepted.
_DESTRUCTIVE_OPS: frozenset[str] = frozenset(
    {
        "destroy",
        "poweroff",
        "power-off",
        "power_off",
        "off",  # power.py action name
        "reset",
        "suspend",
        "shutdown",  # graceful guest shutdown
        "reboot",  # graceful guest reboot
        "reconfigure",
        "migrate",
        "snapshot-delete",
        "snapshot_delete",
        "classify",
        "mark-template",  # template.py: irreversible VM -> template conversion
        "revert",  # snapshot.py: discards changes made since the snapshot
        "unregister",
        "rm-item",  # library.py
        "rm-library",  # library.py
        "maintenance-enter",
    }
)

# Non-destructive ops (for documentation / fast-path reference)
_SAFE_OPS: frozenset[str] = frozenset(
    {"report", "events", "poweron", "power-on", "power_on", "on", "get", "list", "ls"}
)


def is_destructive(op: str) -> bool:
    """Return True if *op* is a destructive VM operation.

    Case-insensitive.  Unknown ops not in the safe list are treated as
    destructive (fail-closed for unknown op names).
    """
    normalized = op.lower()
    if normalized in _DESTRUCTIVE_OPS:
        return True
    if normalized in _SAFE_OPS:
        return False
    # Unknown op: fail-closed — treat as destructive.
    logger.warning("Unknown op '%s' treated as destructive (fail-closed).", op)
    return True


# ---------------------------------------------------------------------------
# Guard — the enforcement point
# ---------------------------------------------------------------------------


def guard(
    vm_name: str,
    op: str,
    cfg: SafetyConfig,
    *,
    approved: bool = False,
    kind: str = "vm",
) -> None:
    """Enforce safety policy for *op* on the *kind* target *vm_name*.

    Non-destructive ops always pass (return without raising).

    Destructive ops:
        ALLOW             — return (permitted).
        REQUIRE_APPROVAL  — return if approved=True, else raise ApprovalRequiredError.
        DENY              — raise OffLimitsError unconditionally.

    Raises:
        ApprovalRequiredError: destructive op on an approval-required VM without approval.
        OffLimitsError:        destructive op on an off-limits/unclassified VM, or config
                               is missing/invalid (fail-closed with config error message).
    """
    if not is_destructive(op):
        return  # Non-destructive — always allowed

    label, disposition = classify(vm_name, cfg, kind=kind)
    noun = "VM" if kind == "vm" else kind

    logger.debug(
        "Safety guard | %s=%s op=%s label=%s disposition=%s approved=%s",
        noun,
        vm_name,
        op,
        label,
        disposition,
        approved,
    )

    if disposition is Disposition.ALLOW:
        return

    if disposition is Disposition.REQUIRE_APPROVAL:
        if approved:
            return
        raise ApprovalRequiredError(
            f"{noun} '{vm_name}' is a {label} production {noun}. "
            f"Destructive op '{op}' requires explicit operator approval. "
            "Pass --approve to confirm."
        )

    # DENY — includes both off-limits and fail-closed (load error)
    if cfg._load_error is not None:
        raise OffLimitsError(
            f"Safety config error — {cfg._load_error} "
            f"Destructive op '{op}' on {noun} '{vm_name}' is denied (fail-closed)."
        )
    where = (
        "'owned' or 'validation_test_patterns'"
        if kind == "vm"
        else f"'{TARGET_KINDS.get(kind, 'a supported kind')}'"
    )
    raise OffLimitsError(
        f"{noun} '{vm_name}' is not classified in the safety config (label=off-limits). "
        f"Destructive op '{op}' is denied. "
        f"Add the {noun} to {where} in the safety config if this is intentional."
    )


# ---------------------------------------------------------------------------
# Shared CLI helpers — used by destroy/power/reconfigure/migrate _main()
# ---------------------------------------------------------------------------


def add_safety_flags(parser: argparse.ArgumentParser) -> None:
    """Add ``--safety-config`` and ``--approve`` to *parser*.

    Called by the _main() of each destructive module to wire in the guard.
    """
    parser.add_argument(
        "--safety-config",
        default=None,
        dest="safety_config",
        metavar="PATH",
        help=(
            "Path to the VM safety classification YAML config. "
            "Overrides VCENTER_SAFETY_CONFIG env var. There is no built-in default; "
            "absence of both fails closed (DENY). "
            "See vcenter/examples/vm-safety.example.yaml for the schema."
        ),
    )
    parser.add_argument(
        "--approve",
        action="store_true",
        dest="approve",
        help=(
            "Explicitly approve a destructive op on a project-owned (REQUIRE_APPROVAL) VM. "
            "Has no effect on ALLOW (validation-test) or DENY (off-limits) VMs."
        ),
    )


def run_safety_check(
    vm_name: str,
    op: str,
    *,
    safety_config_path: str | None,
    approved: bool,
    submit: bool,
    as_json: bool = False,
    kind: str = "vm",
) -> None:
    """Load config, classify, and enforce (or preview) the safety disposition.

    *kind* is what *vm_name* names (``TARGET_KINDS``); see ``classify()``.

    Dry-run (submit=False): print the safety disposition as part of the preview
        but do NOT raise — let the user see what would happen.
    Submit (submit=True): call guard(); raise SafetyError if denied/approval-needed.

    Raises:
        ApprovalRequiredError: submit=True + REQUIRE_APPROVAL + not approved.
        OffLimitsError:        submit=True + DENY (including fail-closed).
    """
    cfg = load_safety_config(safety_config_path)
    label, disposition = classify(vm_name, cfg, kind=kind)

    # On dry-run, surface the safety disposition but do not enforce.
    if not submit:
        if not as_json:
            print(
                f"[SAFETY] {kind}='{vm_name}' op='{op}' "
                f"label={label} disposition={disposition.value} "
                f"(approved={approved})"
            )
        else:
            logger.info(
                "Safety disposition (dry-run) | %s=%s op=%s label=%s disposition=%s approved=%s",
                kind,
                vm_name,
                op,
                label,
                disposition.value,
                approved,
            )
        return

    # On submit, enforce.
    guard(vm_name, op, cfg, approved=approved, kind=kind)


# ---------------------------------------------------------------------------
# Standalone CLI: python -m vcenter.safety
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SafetyResult:
    """Result payload for the standalone CLI."""

    vm: str
    op: str
    label: str
    disposition: str
    is_destructive: bool
    approved: bool
    kind: str = "vm"


def _main(argv: list[str] | None = None) -> int:
    from vcenter.config import load_env_config

    load_env_config()
    configure_logging()

    parser = argparse.ArgumentParser(
        description=(
            "Check the safety classification for a target + op pair. "
            "Exit 0 = allowed, 3 = approval required, 4 = off-limits/denied."
        )
    )
    parser.add_argument(
        "--vm",
        "--target",
        dest="vm",
        required=True,
        help="Name of the VM (or other --kind target) to classify.",
    )
    parser.add_argument(
        "--kind",
        choices=list(TARGET_KINDS),
        default="vm",
        help="What the name refers to (default: vm).",
    )
    parser.add_argument(
        "--op",
        required=True,
        help="Operation name (e.g. destroy, off, reconfigure).",
    )
    parser.add_argument(
        "--safety-config",
        default=None,
        dest="safety_config",
        metavar="PATH",
        help=("Path to the safety YAML config. Overrides VCENTER_SAFETY_CONFIG env var."),
    )
    parser.add_argument(
        "--approved",
        action="store_true",
        help="Simulate operator approval (for REQUIRE_APPROVAL VMs).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit a machine-readable JSON object.",
    )
    args = parser.parse_args(argv)

    cfg = load_safety_config(args.safety_config)
    label, disposition = classify(args.vm, cfg, kind=args.kind)
    destructive = is_destructive(args.op)

    result = SafetyResult(
        vm=args.vm,
        op=args.op,
        label=label,
        disposition=disposition.value,
        is_destructive=destructive,
        approved=args.approved,
        kind=args.kind,
    )

    human = (
        f"{result.kind}='{result.vm}' op='{result.op}' "
        f"label={result.label} disposition={result.disposition} "
        f"is_destructive={result.is_destructive} approved={result.approved}"
    )
    emit(result, as_json=args.as_json, human=human)

    # Exit-code semantics are based on the enforcement outcome, not just disposition.
    if not destructive:
        return 0  # non-destructive always allowed

    try:
        guard(args.vm, args.op, cfg, approved=args.approved, kind=args.kind)
        return 0
    except ApprovalRequiredError:
        return 3
    except OffLimitsError:
        return 4


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
