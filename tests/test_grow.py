# pyright: reportCallIssue=false
"""Tests for vcenter.grow — power off/grow-disk/power on/in-guest-grow orchestration.

Hermetic: vcenter.power/reconfigure/find_vm/guest.growdisk.grow_disk/deploy.wait_for_ip
are all monkeypatched at module level; no real vCenter/SSH calls.
"""

from __future__ import annotations

import json
import shlex
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

import vcenter.grow as grow_mod
from vcenter.grow import grow
from vcenter.guest.growdisk import GrowDiskError, GrowDiskResult

pytestmark = pytest.mark.usefixtures("library_safety_config")


@contextmanager
def _raising_ctx(exc: Exception):
    raise exc
    yield  # pragma: no cover


@contextmanager
def _fake_ctx(value: object):
    yield value


def _disk(size_gb: int) -> vim.vm.device.VirtualDisk:
    return vim.vm.device.VirtualDisk(
        deviceInfo=vim.Description(label="Hard disk 1", summary=""),
        capacityInKB=size_gb * 1024 * 1024,
    )


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch):
    si = MagicMock(name="si")
    content = MagicMock(name="content")
    si.RetrieveContent.return_value = content

    vm = MagicMock(name="vm")
    vm.runtime.powerState = "poweredOn"  # the running VM the full sequence starts from
    vm.config.hardware.device = [_disk(100)]

    power_spy = MagicMock(name="power")
    reconfigure_spy = MagicMock(name="reconfigure")
    find_vm_spy = MagicMock(name="find_vm", return_value=vm)
    wait_for_ip_spy = MagicMock(name="wait_for_ip", return_value="192.0.2.50")

    def fake_grow_disk(host, *, user="devops", port=22, key_path=None):
        return GrowDiskResult(
            host=host,
            device="/dev/sda",
            partition="1",
            fstype="ext4",
            grow_tool="resize2fs",
            already_full_size=False,
        )

    grow_disk_spy = MagicMock(name="grow_disk", side_effect=fake_grow_disk)

    monkeypatch.setattr(grow_mod, "power", power_spy)
    monkeypatch.setattr(grow_mod, "reconfigure", reconfigure_spy)
    monkeypatch.setattr(grow_mod, "find_vm", find_vm_spy)
    monkeypatch.setattr(grow_mod, "grow_disk", grow_disk_spy)
    monkeypatch.setattr("vcenter.deploy.wait_for_ip", wait_for_ip_spy)
    monkeypatch.setattr(grow_mod, "_wait_powered_off", lambda *a, **k: None)

    return {
        "si": si,
        "vm": vm,
        "power": power_spy,
        "reconfigure": reconfigure_spy,
        "find_vm": find_vm_spy,
        "grow_disk": grow_disk_spy,
        "wait_for_ip": wait_for_ip_spy,
    }


class TestDryRun:
    def test_dry_run_previews_only_no_mutation(self, env, tmp_path: Path) -> None:
        result = grow(env["si"], "v", "Hard disk 1", 300, ssh_key=tmp_path / "k")
        assert result.dry_run is True
        assert result.vsphere_applied is False
        assert result.guest_grown is False
        env["power"].assert_not_called()
        env["grow_disk"].assert_not_called()
        # reconfigure IS called dry-run (submit=False) to preview/validate the disk grow
        env["reconfigure"].assert_called_once()
        assert env["reconfigure"].call_args.kwargs["submit"] is False


class TestSubmit:
    def test_submit_runs_full_sequence_in_order(self, env, tmp_path: Path) -> None:
        result = grow(env["si"], "v", "Hard disk 1", 300, ssh_key=tmp_path / "k", submit=True)
        assert result.dry_run is False
        assert result.vsphere_applied is True
        assert result.guest_grown is True
        assert result.guest_ip == "192.0.2.50"

        power_calls = [c.args[2] for c in env["power"].call_args_list]
        assert power_calls == ["shutdown", "on"]
        env["reconfigure"].assert_called_once_with(
            env["si"],
            "v",
            grow_disk=("Hard disk 1", 300),
            submit=True,
            timeout=600.0,
            safety_config_path=None,
            approved=False,
        )
        env["grow_disk"].assert_called_once()

    def test_submit_timeout_reaches_every_vcenter_task(self, env, tmp_path: Path) -> None:
        grow(
            env["si"],
            "v",
            "Hard disk 1",
            300,
            ssh_key=tmp_path / "k",
            submit=True,
            timeout=12.5,
        )
        calls = [*env["power"].call_args_list, *env["reconfigure"].call_args_list]
        assert [c.kwargs["timeout"] for c in calls] == [12.5, 12.5, 12.5]

    @pytest.mark.parametrize(
        "exc", [ValueError("Reconfigure task for 'v' failed: boom"), TimeoutError("slow")]
    )
    def test_disk_task_failure_says_vm_is_off(self, exc, env, tmp_path: Path) -> None:
        env["reconfigure"].side_effect = exc
        with pytest.raises(ValueError, match="powered off.*may still finish"):
            grow(env["si"], "v", "Hard disk 1", 300, ssh_key=tmp_path / "k", submit=True)
        assert [c.args[2] for c in env["power"].call_args_list] == ["shutdown"]

    def test_vm_missing_after_poweron_raises(self, env, tmp_path: Path) -> None:
        env["find_vm"].return_value = None
        with pytest.raises(ValueError, match="vanished from inventory"):
            grow(env["si"], "v", "Hard disk 1", 300, ssh_key=tmp_path / "k", submit=True)
        env["grow_disk"].assert_not_called()

    def test_no_guest_ip_raises_after_vsphere_grow_applied(self, env, tmp_path: Path) -> None:
        env["wait_for_ip"].return_value = None
        with pytest.raises(ValueError, match="did not report a guest IP"):
            grow(env["si"], "v", "Hard disk 1", 300, ssh_key=tmp_path / "k", submit=True)
        # vSphere-side grow already ran before the IP wait
        env["reconfigure"].assert_called_once()
        env["grow_disk"].assert_not_called()

    def test_guest_grow_failure_propagates(self, env, tmp_path: Path) -> None:
        env["grow_disk"].side_effect = GrowDiskError("resize2fs failed")
        with pytest.raises(GrowDiskError, match="resize2fs failed"):
            grow(env["si"], "v", "Hard disk 1", 300, ssh_key=tmp_path / "k", submit=True)


class TestMain:
    def test_main_reports_error_on_value_error(self, monkeypatch, capsys, tmp_path: Path) -> None:
        monkeypatch.setattr(
            grow_mod, "vcenter_session", lambda **_kw: _raising_ctx(ValueError("boom"))
        )
        rc = grow_mod._main(["--name", "v", "--grow-disk", "Hard disk 1:300"])
        assert rc == 1
        assert "error: boom" in capsys.readouterr().out

    def test_ro_preflight_forces_no_submit(self, monkeypatch) -> None:
        """--ro preflight disables --submit: grow() must stage, never power-cycle."""
        grow_spy = MagicMock(name="grow")
        captured: dict[str, object] = {}

        def fake_session(**kwargs):  # noqa: ANN003, ANN202
            captured["role"] = kwargs.get("role")
            return _fake_ctx(MagicMock(name="si"))

        monkeypatch.setattr(grow_mod, "grow", grow_spy)
        monkeypatch.setattr(grow_mod, "vcenter_session", fake_session)

        rc = grow_mod._main(["--name", "v", "--grow-disk", "Hard disk 1:300", "--submit", "--ro"])

        assert rc == 0
        assert captured["role"] == "ro"
        assert grow_spy.call_args.kwargs["submit"] is False

    def test_submit_denied_by_safety_guard(self, monkeypatch, tmp_path: Path) -> None:
        """An unclassified VM with --submit must return exit 4; vCenter never contacted."""
        session_spy = MagicMock(name="vcenter_session")
        monkeypatch.setattr(grow_mod, "vcenter_session", session_spy)
        cfg = tmp_path / "safety.yaml"
        cfg.write_text("version: 1\nvalidation_test_patterns: []\nowned: {}\n")

        rc = grow_mod._main(
            [
                "--name",
                "v",
                "--grow-disk",
                "Hard disk 1:300",
                "--submit",
                "--safety-config",
                str(cfg),
            ]
        )

        assert rc == 4
        session_spy.assert_not_called()


class TestJsonContract:
    """stdout must be a single line of valid JSON, and nothing else."""

    def test_ro_preflight_json_stdout_is_single_json_line(self, env, monkeypatch, capsys) -> None:
        monkeypatch.setattr(grow_mod, "vcenter_session", lambda **_kw: _fake_ctx(env["si"]))
        rc = grow_mod._main(
            [
                "--name",
                "v",
                "--grow-disk",
                "Hard disk 1:300",
                "--json",
                "--ro",
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        lines = out.strip("\n").splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["dry_run"] is True

    def test_plain_dry_run_json_stdout_is_single_json_line(self, env, monkeypatch, capsys) -> None:
        monkeypatch.setattr(grow_mod, "vcenter_session", lambda **_kw: _fake_ctx(env["si"]))
        rc = grow_mod._main(["--name", "v", "--grow-disk", "Hard disk 1:300", "--json"])
        assert rc == 0
        out = capsys.readouterr().out
        lines = out.strip("\n").splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["dry_run"] is True

    def test_value_error_returns_1_json(self, monkeypatch, capsys) -> None:
        monkeypatch.setattr(
            grow_mod, "vcenter_session", lambda **_kw: _raising_ctx(ValueError("boom"))
        )
        rc = grow_mod._main(["--name", "v", "--grow-disk", "Hard disk 1:300", "--json"])
        assert rc == 1
        out = capsys.readouterr().out
        lines = out.strip("\n").splitlines()
        assert len(lines) == 1
        parsed = json.loads(lines[0])
        assert parsed["error"] == "boom"


# ---------------------------------------------------------------------------
# A submitted grow that stops part way says what ran, and re-running resumes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("failing", "completed", "powered_off"),
    [
        ("reconfigure", "shut down", True),
        ("power_on", "disk grown to 300 GiB", True),
        ("grow_disk", "powered on", False),
    ],
)
def test_partial_mutation_grow_names_completed_steps(
    env, tmp_path: Path, failing: str, completed: str, powered_off: bool
) -> None:
    def _power(si: object, name: str, action: str, **kwargs: object) -> None:
        if failing == "power_on" and action == "on":
            raise ValueError("boom")

    env["power"].side_effect = _power
    if failing == "reconfigure":
        env["reconfigure"].side_effect = ValueError("boom")
    if failing == "grow_disk":
        env["grow_disk"].side_effect = GrowDiskError("boom")

    with pytest.raises((ValueError, GrowDiskError)) as excinfo:
        grow(env["si"], "v", "Hard disk 1", 300, ssh_key=tmp_path / "k", submit=True)

    message = str(excinfo.value)
    assert "boom" in message
    assert completed in message
    assert ("VM is powered off" in message) is powered_off
    assert "python -m vcenter.grow --name v --grow-disk 'Hard disk 1:300' --submit" in message


@pytest.mark.parametrize(
    "options",
    [
        [],
        [
            "--ssh-user",
            "ubuntu",
            "--ssh-key",
            "/k/other key",
            "--safety-config",
            "s.yaml",
            "--approve",
            "--role",
            "admin",
            "--json",
        ],
    ],
    ids=["defaults", "all"],
)
def test_resume_command_repeats_every_option_used(
    env, monkeypatch: pytest.MonkeyPatch, capsys, options: list[str]
) -> None:
    env["grow_disk"].side_effect = GrowDiskError("ssh down")
    monkeypatch.setattr(grow_mod, "run_safety_check", MagicMock())
    monkeypatch.setattr(grow_mod, "vcenter_session", lambda **_kw: _fake_ctx(env["si"]))
    argv = ["--name", "v", "--grow-disk", "Hard disk 1:300", "--submit", *options]

    assert grow_mod._main(argv) == 1

    out = capsys.readouterr().out
    if "--json" in options:
        out = json.loads(out)["error"]
    command = out.split("Re-run to resume: ", 1)[1].strip()
    assert shlex.split(command)[:3] == ["python", "-m", "vcenter.grow"]
    assert sorted(shlex.split(command)[3:]) == sorted(argv)


def test_partial_mutation_grow_resumes_after_the_disk_was_grown(env, tmp_path: Path) -> None:
    env["vm"].config.hardware.device = [_disk(300)]
    env["vm"].runtime.powerState = "poweredOff"

    result = grow(env["si"], "v", "Hard disk 1", 300, ssh_key=tmp_path / "k", submit=True)

    env["reconfigure"].assert_not_called()
    assert [c.args[2] for c in env["power"].call_args_list] == ["on"]
    assert result.guest_grown is True
    assert result.vsphere_applied is False  # this run changed no disk


def test_partial_mutation_grow_skips_shutdown_of_a_powered_off_vm(env, tmp_path: Path) -> None:
    env["vm"].runtime.powerState = "poweredOff"
    grow(env["si"], "v", "Hard disk 1", 300, ssh_key=tmp_path / "k", submit=True)
    assert [c.args[2] for c in env["power"].call_args_list] == ["on"]
    env["reconfigure"].assert_called_once()


@pytest.mark.parametrize(
    ("label", "size", "match"),
    [("Hard disk 1", 50, "shrink"), ("Hard disk 9", 300, "not found")],
)
def test_partial_mutation_grow_refuses_before_touching_power(
    env, tmp_path: Path, label: str, size: int, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        grow(env["si"], "v", label, size, ssh_key=tmp_path / "k", submit=True)
    env["power"].assert_not_called()
    env["reconfigure"].assert_not_called()


@pytest.mark.parametrize("states", [["poweredOn", "poweredOff"], ["poweredOn"]])
def test_partial_mutation_wait_powered_off_is_bounded(monkeypatch, states: list[str]) -> None:
    clock = iter(range(0, 1000, 5))
    monkeypatch.setattr(grow_mod.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(grow_mod.time, "sleep", lambda _s: None)
    reads = iter(states)
    vm = MagicMock()

    def _find(content: object, name: str) -> MagicMock:
        vm.runtime.powerState = next(reads, states[-1])
        return vm

    monkeypatch.setattr(grow_mod, "find_vm", _find)
    if states[-1] == "poweredOff":
        grow_mod._wait_powered_off(MagicMock(), "v", 30)
    else:
        with pytest.raises(ValueError, match="did not report poweredOff within 30s"):
            grow_mod._wait_powered_off(MagicMock(), "v", 30)
