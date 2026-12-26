"""Fail when any one file's coverage is under the floor, whatever the aggregate says.

Run after the pytest coverage gate, from the directory that holds its ``.coverage``:

  python -m scripts.coverage_floor

Prints JSON. Exit 0 every file meets the floor, 1 a file is under it, 2 could not check.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import coverage
from coverage.exceptions import CoverageException


def below_floor(report: dict[str, Any], floor: float) -> list[dict[str, Any]]:
    """The files of a coverage JSON *report* that are under *floor* percent (PURE)."""
    return [
        {"file": name, "percent": round(data["summary"]["percent_covered"], 2)}
        for name, data in sorted(report["files"].items())
        if data["summary"]["percent_covered"] < floor
    ]


def _report(data_file: str, rcfile: str | None) -> dict[str, Any]:
    cov = coverage.Coverage(data_file=data_file, config_file=rcfile or True)
    cov.load()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "coverage.json"
        cov.json_report(outfile=str(out))
        return json.loads(out.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.coverage_floor",
        description="Exit 1 if any file in the coverage data is under the floor.",
    )
    parser.add_argument("--data-file", default=".coverage", help="default: .coverage")
    parser.add_argument("--rcfile", default=None, help="coverage config (default: the project's)")
    parser.add_argument("--floor", type=float, default=90.0, help="percent (default: 90)")
    args = parser.parse_args(argv)

    try:
        report = _report(args.data_file, args.rcfile)
    except (CoverageException, OSError, ValueError) as exc:
        print(json.dumps({"error": f"could not read the coverage data: {exc}"}))
        return 2
    below = below_floor(report, args.floor)
    print(json.dumps({"floor": args.floor, "files": len(report["files"]), "below": below}))
    return 1 if below else 0


if __name__ == "__main__":
    sys.exit(main())
