"""Shared CLI plumbing for the management-suite modules.

Centralises the conventions every ``python -m vcenter.<module>`` entry point
repeats: UTC-stamped logging, the safe-by-default ``--submit`` gate, a ``--json``
machine-readable output mode, and a single ``emit`` helper that prints either a
JSON object (for programmatic orchestration) or a human line.

Pure stdlib; no vCenter import, so it stays trivially testable.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vcenter.config import Role

# Kept as a plain tuple so this module stays stdlib-only (no runtime vcenter import).
_ROLE_CHOICES = ("ro", "ops", "rw", "admin")


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging with UTC ISO-ish timestamps (the toolkit convention)."""
    logging.Formatter.converter = time.gmtime  # UTC, never local time
    logging.basicConfig(
        level=level,
        format="%(asctime)sZ %(levelname)s %(name)s: %(message)s",
    )


def add_output_flags(parser: argparse.ArgumentParser) -> None:
    """Add the shared ``--submit`` / ``--json`` flags to *parser*.

    ``--submit``  flips a module from its dry-run preview to the live mutation
                  (the explicit SUBMIT gate; STAGE -> PAUSE -> SUBMIT).
    ``--json``    emit a machine-readable JSON object instead of a human line,
                  for scripting/orchestration.
    """
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Execute the change (default: dry-run preview only).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit a machine-readable JSON object instead of a human-readable line.",
    )


def _positive_seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number of seconds: {text!r}") from None
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"must be a finite number above 0: {text!r}")
    return value


def add_timeout_flag(parser: argparse.ArgumentParser) -> None:
    """Add ``--timeout``: the client-side wait for each vCenter task (default 600 s)."""
    parser.add_argument(
        "--timeout",
        type=_positive_seconds,
        default=600.0,
        metavar="SECONDS",
        help="Longest wait for each vCenter task (default: 600). The task is not cancelled.",
    )


def add_role_flags(
    parser: argparse.ArgumentParser,
    *,
    default_role: str | None = "ro",
    include_preflight: bool = True,
) -> None:
    """Add the least-privilege ``--role`` / ``--ro`` flags to *parser*.

    ``--role {ro,ops,rw,admin}`` override the credential role. Defaults to *default_role*
                              (``ro`` for read modules, ``rw`` for destructive ones; ``ops``
                              is the optional day-2 power/snapshot account).
    ``--ro``                  PREFLIGHT: force the read-only account AND a validation-only
                              pass (implies no ``--submit``). Lets an operator prove
                              connectivity/visibility before re-running the real ``--role rw
                              --submit``. Added only for modules that mutate state
                              (``include_preflight=True``); pure-read modules omit it.
    """
    # default_role=None omits the argparse default so the module can compute a
    # per-subcommand default and pass it to resolve_role() (mixed read/write CLIs).
    parser.add_argument(
        "--role",
        choices=_ROLE_CHOICES,
        default=default_role,
        help=(
            "vCenter credential role: ro (read-only), ops (day-2 power/snapshot), "
            "rw (read-write), admin (break-glass). "
            f"Default: {default_role or 'per-operation'}."
        ),
    )
    if include_preflight:
        parser.add_argument(
            "--ro",
            action="store_true",
            dest="ro_preflight",
            help=(
                "Preflight: connect read-only and validate only (forces --role ro, "
                "disables --submit). Confirm reachability before the real RW run."
            ),
        )


def resolve_role(args: argparse.Namespace, default_role: str = "ro") -> Role:
    """Resolve the effective role from parsed *args*.

    ``--ro`` preflight wins (forces ``ro``); otherwise an explicit ``--role``; otherwise
    *default_role* (used when the flag is absent OR was added with ``default_role=None``,
    letting a mixed read/write module pick a per-operation default).
    """
    if getattr(args, "ro_preflight", False):
        return "ro"
    role = getattr(args, "role", None)
    return role or default_role  # type: ignore[return-value]


def is_ro_preflight(args: argparse.Namespace) -> bool:
    """True when ``--ro`` was given — caller must run validation-only (no mutation)."""
    return bool(getattr(args, "ro_preflight", False))


def _to_dict(payload: Any) -> dict[str, Any]:
    """Coerce a dataclass instance or mapping into a plain dict for JSON output."""
    if dataclasses.is_dataclass(payload) and not isinstance(payload, type):
        return dataclasses.asdict(payload)
    if isinstance(payload, dict):
        return payload
    raise TypeError(f"emit() needs a dataclass or dict, got {type(payload).__name__}")


def emit(payload: Any, *, as_json: bool, human: str) -> None:
    """Print *payload* as JSON (``as_json``) or the pre-rendered *human* string.

    *payload* is a result dataclass or a dict; for JSON mode it is serialised
    deterministically (sorted keys) so output diffs are stable.
    """
    if as_json:
        print(json.dumps(_to_dict(payload), sort_keys=True, default=str))
    else:
        print(human)
