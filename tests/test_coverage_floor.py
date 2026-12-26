"""scripts/coverage_floor.py: no file may sit under the floor behind a good aggregate."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import coverage_floor

_FULL = "a = 1\nb = 2\n"
_HALF = "def never():\n    x = 1\n    y = 2\n    return x + y\n\n\nimport full\n"


def _measure(tmp_path: Path, sources: dict[str, str], run: str) -> list[str]:
    """Write *sources*, run *run* under branch coverage, return the script's arguments."""
    for name, text in sources.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    rcfile = tmp_path / "rc"
    rcfile.write_text("[run]\nbranch = true\n", encoding="utf-8")
    data = tmp_path / "data"
    subprocess.run(  # noqa: S603 - this interpreter, a file the test just wrote
        [sys.executable, "-m", "coverage", "run", f"--rcfile={rcfile}", f"--data-file={data}", run],
        cwd=tmp_path,
        check=True,
        timeout=60,
    )
    return ["--data-file", str(data), "--rcfile", str(rcfile)]


def test_one_file_under_the_floor_exits_1_and_is_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = _measure(tmp_path, {"full.py": _FULL, "half.py": _HALF}, "half.py")
    assert coverage_floor.main(args) == 1
    result = json.loads(capsys.readouterr().out)
    assert [Path(row["file"]).name for row in result["below"]] == ["half.py"]
    assert result["below"][0]["percent"] < 90


def test_every_file_at_the_floor_exits_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = _measure(tmp_path, {"full.py": _FULL}, "full.py")
    assert coverage_floor.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["below"] == []
    assert result["files"] == 1


def test_missing_data_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert coverage_floor.main(["--data-file", str(tmp_path / "absent")]) == 2
    assert "error" in json.loads(capsys.readouterr().out)


def test_a_file_exactly_at_the_floor_passes() -> None:
    report = {"files": {"a.py": {"summary": {"percent_covered": 90.0}}}}
    assert coverage_floor.below_floor(report, 90.0) == []
