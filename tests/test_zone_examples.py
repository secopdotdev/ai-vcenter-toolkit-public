"""The zone example specs warn that test-* names are destroyable without --approve."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

_ZONES = Path(__file__).resolve().parents[1] / "vcenter" / "examples" / "zones"
_SPECS = sorted(_ZONES.glob("*.toml"))


def test_the_example_specs_are_found() -> None:
    assert len(_SPECS) == 2


@pytest.mark.parametrize("spec", _SPECS, ids=lambda p: p.name)
def test_header_says_a_copied_spec_needs_a_non_test_name(spec: Path) -> None:
    text = spec.read_text(encoding="utf-8")
    header = text.split("\nname = ", 1)[0]
    flat = " ".join(line.lstrip("# ").strip() for line in header.splitlines())
    assert "test-*" in flat
    assert "non-test-* name" in flat
    assert "without --approve" in flat


@pytest.mark.parametrize("spec", _SPECS, ids=lambda p: p.name)
def test_the_example_still_parses_and_keeps_its_proof_name(spec: Path) -> None:
    assert tomllib.loads(spec.read_text(encoding="utf-8"))["name"].startswith("test-")
