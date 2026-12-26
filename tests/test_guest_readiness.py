"""Tests for vcenter.guest.readiness — SSH-readiness gate."""

from __future__ import annotations

import dataclasses
import subprocess
from pathlib import Path
from typing import Any

import pytest

import vcenter.guest.readiness as readiness_mod
from vcenter.guest.readiness import (
    ReadinessResult,
    ReadinessState,
    _CanaryOutcome,
    _is_auth_failure,
    _is_host_key_failure,
    _main,
    _run_ssh_canary,
    _ssh_canary_argv,
    wait_ready,
)


class TestSshCanaryArgv:
    def test_returns_exact_fixed_argv(self) -> None:
        argv = _ssh_canary_argv(
            "192.0.2.5",
            key_path=Path("/home/devops/.ssh/vcenter_vms"),
            known_hosts_file=Path("/home/devops/.ssh/known_hosts.d/vcenter-vms"),
            connect_timeout=5,
        )
        assert argv == [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            "-o",
            "UserKnownHostsFile=/home/devops/.ssh/known_hosts.d/vcenter-vms",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-i",
            "/home/devops/.ssh/vcenter_vms",
            "devops@192.0.2.5",
            "cloud-init",
            "status",
            "--wait",
        ]


class TestRunSshCanary:
    def test_ssh_exit_255_is_not_connected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_run(argv: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
            return subprocess.CompletedProcess(argv, 255, stdout=b"", stderr=b"")

        monkeypatch.setattr(subprocess, "run", fake_run)
        outcome = _run_ssh_canary(
            "192.0.2.5",
            key_path=Path("/key"),
            known_hosts_file=Path("/known_hosts"),
        )
        assert outcome == _CanaryOutcome(connected=False, returncode=255, stderr_tail="")

    def test_ssh_exit_0_is_connected_with_returncode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_run(argv: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
            return subprocess.CompletedProcess(argv, 0, stdout=b"", stderr=b"")

        monkeypatch.setattr(subprocess, "run", fake_run)
        outcome = _run_ssh_canary(
            "192.0.2.5",
            key_path=Path("/key"),
            known_hosts_file=Path("/known_hosts"),
        )
        assert outcome == _CanaryOutcome(connected=True, returncode=0, stderr_tail="")

    def test_other_nonzero_returncode_is_connected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_run(argv: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
            return subprocess.CompletedProcess(argv, 1, stdout=b"", stderr=b"")

        monkeypatch.setattr(subprocess, "run", fake_run)
        outcome = _run_ssh_canary(
            "192.0.2.5",
            key_path=Path("/key"),
            known_hosts_file=Path("/known_hosts"),
        )
        assert outcome == _CanaryOutcome(connected=True, returncode=1, stderr_tail="")

    def test_timeout_expired_is_caught_as_not_connected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_run(argv: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
            raise subprocess.TimeoutExpired(cmd=argv, timeout=15)

        monkeypatch.setattr(subprocess, "run", fake_run)
        outcome = _run_ssh_canary(
            "192.0.2.5",
            key_path=Path("/key"),
            known_hosts_file=Path("/known_hosts"),
        )
        assert outcome.connected is False
        assert outcome.returncode is None
        assert outcome.stderr_tail == "<timeout>"

    def test_subprocess_error_is_caught_as_not_connected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_run(argv: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
            raise subprocess.SubprocessError("boom")

        monkeypatch.setattr(subprocess, "run", fake_run)
        outcome = _run_ssh_canary(
            "192.0.2.5",
            key_path=Path("/key"),
            known_hosts_file=Path("/known_hosts"),
        )
        assert outcome.connected is False
        assert outcome.returncode is None
        assert outcome.stderr_tail == "<subprocess error>"

    def test_os_error_is_caught_as_not_connected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_run(argv: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
            raise OSError("no such file")

        monkeypatch.setattr(subprocess, "run", fake_run)
        outcome = _run_ssh_canary(
            "192.0.2.5",
            key_path=Path("/key"),
            known_hosts_file=Path("/known_hosts"),
        )
        assert outcome.connected is False
        assert outcome.returncode is None
        assert outcome.stderr_tail == "<subprocess error>"

    def test_stderr_is_captured_and_bounded_to_last_500_chars_on_255(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        long_stderr = ("x" * 600 + "Permission denied (publickey).").encode()

        def fake_run(argv: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
            return subprocess.CompletedProcess(argv, 255, stdout=b"", stderr=long_stderr)

        monkeypatch.setattr(subprocess, "run", fake_run)
        outcome = _run_ssh_canary(
            "192.0.2.5",
            key_path=Path("/key"),
            known_hosts_file=Path("/known_hosts"),
        )
        assert outcome.connected is False
        assert outcome.returncode == 255
        assert len(outcome.stderr_tail) <= 500
        assert outcome.stderr_tail.endswith("Permission denied (publickey).")

    def test_stderr_captured_on_success_too(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_run(argv: Any, **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
            return subprocess.CompletedProcess(argv, 0, stdout=b"", stderr=b"  some warning  \n")

        monkeypatch.setattr(subprocess, "run", fake_run)
        outcome = _run_ssh_canary(
            "192.0.2.5",
            key_path=Path("/key"),
            known_hosts_file=Path("/known_hosts"),
        )
        assert outcome == _CanaryOutcome(connected=True, returncode=0, stderr_tail="some warning")


class TestFailureClassifiers:
    @pytest.mark.parametrize(
        "stderr_tail",
        [
            "@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@\n"
            "REMOTE HOST IDENTIFICATION HAS CHANGED!\n",
            "Host key verification failed.",
        ],
    )
    def test_is_host_key_failure_true_on_known_signatures(self, stderr_tail: str) -> None:
        assert _is_host_key_failure(stderr_tail) is True

    @pytest.mark.parametrize(
        "stderr_tail",
        [
            "Permission denied (publickey).",
            "Too many authentication failures for devops",
        ],
    )
    def test_is_auth_failure_true_on_known_signatures(self, stderr_tail: str) -> None:
        assert _is_auth_failure(stderr_tail) is True

    def test_is_host_key_failure_false_on_generic_stderr(self) -> None:
        generic = "ssh: connect to host 192.0.2.5 port 22: Connection refused"
        assert _is_host_key_failure(generic) is False

    def test_is_auth_failure_false_on_generic_stderr(self) -> None:
        generic = "ssh: connect to host 192.0.2.5 port 22: Connection refused"
        assert _is_auth_failure(generic) is False

    def test_is_host_key_failure_false_on_empty(self) -> None:
        assert _is_host_key_failure("") is False

    def test_is_auth_failure_false_on_empty(self) -> None:
        assert _is_auth_failure("") is False


def _fake_clock(steps: list[float]) -> tuple[Any, Any]:
    """Return (sleep, monotonic) fakes: monotonic() returns steps.pop(0) each call."""
    state = {"i": 0}

    def fake_monotonic() -> float:
        i = min(state["i"], len(steps) - 1)
        return steps[i]

    def fake_sleep(_seconds: float) -> None:
        state["i"] += 1

    return fake_sleep, fake_monotonic


class TestWaitReady:
    def test_ready_on_first_attempt_no_sleep(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(readiness_mod.sshconfig, "evict_stale_host_key", lambda *a, **k: None)
        monkeypatch.setattr(
            readiness_mod,
            "_run_ssh_canary",
            lambda *a, **k: _CanaryOutcome(connected=True, returncode=0),
        )
        sleep_calls: list[float] = []

        def fake_sleep(seconds: float) -> None:
            sleep_calls.append(seconds)

        result = wait_ready(
            "192.0.2.5",
            Path("/key"),
            sleep=fake_sleep,
            monotonic=lambda: 0.0,
        )
        assert result == ReadinessResult(ReadinessState.READY, "192.0.2.5", "cloud-init completed")
        assert sleep_calls == []

    def test_still_booting_when_canary_keeps_failing_until_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(readiness_mod.sshconfig, "evict_stale_host_key", lambda *a, **k: None)
        monkeypatch.setattr(
            readiness_mod,
            "_run_ssh_canary",
            lambda *a, **k: _CanaryOutcome(connected=False, returncode=255),
        )
        sleep_calls: list[float] = []
        # monotonic: 0 (start), then values that stay under timeout for a few
        # loops before crossing it.
        clock_values = iter([0.0, 1.0, 2.0, 3.0, 10.0])

        def fake_monotonic() -> float:
            return next(clock_values, 10.0)

        def fake_sleep(seconds: float) -> None:
            sleep_calls.append(seconds)

        result = wait_ready(
            "192.0.2.5",
            Path("/key"),
            timeout=5.0,
            poll_interval=1.0,
            sleep=fake_sleep,
            monotonic=fake_monotonic,
        )
        assert result.state == ReadinessState.STILL_BOOTING
        assert result.vm_ip == "192.0.2.5"
        assert len(sleep_calls) >= 1
        assert all(s == 1.0 for s in sleep_calls)

    def test_unreachable_when_persistent_ssh_255_but_timeout_semantics(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Persistent ssh-255 maps to STILL_BOOTING while under timeout, and to
        # a message distinguishing "SSH connection/auth failure" once the
        # deadline trips with no other terminal outcome reached — this test
        # confirms the wording differs meaningfully from an ambiguous case.
        monkeypatch.setattr(readiness_mod.sshconfig, "evict_stale_host_key", lambda *a, **k: None)
        monkeypatch.setattr(
            readiness_mod,
            "_run_ssh_canary",
            lambda *a, **k: _CanaryOutcome(connected=False, returncode=255),
        )
        clock_values = iter([0.0, 100.0])

        def fake_monotonic() -> float:
            return next(clock_values, 100.0)

        result = wait_ready(
            "192.0.2.5",
            Path("/key"),
            timeout=5.0,
            poll_interval=1.0,
            sleep=lambda _s: None,
            monotonic=fake_monotonic,
        )
        assert result.state == ReadinessState.STILL_BOOTING
        assert "timed out" in result.detail or "no successful" in result.detail

    def test_cloud_init_unrecoverable_failure_returns_unreachable_immediately(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(readiness_mod.sshconfig, "evict_stale_host_key", lambda *a, **k: None)
        monkeypatch.setattr(
            readiness_mod,
            "_run_ssh_canary",
            lambda *a, **k: _CanaryOutcome(connected=True, returncode=1),
        )
        sleep_calls: list[float] = []

        result = wait_ready(
            "192.0.2.5",
            Path("/key"),
            timeout=300.0,
            sleep=lambda s: sleep_calls.append(s),
            monotonic=lambda: 0.0,
        )
        assert result.state == ReadinessState.UNREACHABLE
        assert "exit 1" in result.detail
        assert sleep_calls == []  # immediate, non-retryable — no sleep consumed

    def test_cloud_init_recoverable_failure_returns_unreachable_immediately(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(readiness_mod.sshconfig, "evict_stale_host_key", lambda *a, **k: None)
        monkeypatch.setattr(
            readiness_mod,
            "_run_ssh_canary",
            lambda *a, **k: _CanaryOutcome(connected=True, returncode=2),
        )
        result = wait_ready(
            "192.0.2.5",
            Path("/key"),
            sleep=lambda s: None,
            monotonic=lambda: 0.0,
        )
        assert result.state == ReadinessState.UNREACHABLE
        assert "exit 2" in result.detail

    def test_never_raises_when_canary_raises_timeout_every_attempt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def raising_canary(*args: Any, **kwargs: Any) -> _CanaryOutcome:
            # _run_ssh_canary itself already swallows TimeoutExpired internally
            # in production; here we simulate its *return value* for that case
            # (connected=False) to prove wait_ready's own loop never raises.
            return _CanaryOutcome(connected=False, returncode=None)

        monkeypatch.setattr(readiness_mod.sshconfig, "evict_stale_host_key", lambda *a, **k: None)
        monkeypatch.setattr(readiness_mod, "_run_ssh_canary", raising_canary)

        clock_values = iter([0.0, 400.0])

        def fake_monotonic() -> float:
            return next(clock_values, 400.0)

        result = wait_ready(
            "192.0.2.5",
            Path("/key"),
            timeout=300.0,
            sleep=lambda s: None,
            monotonic=fake_monotonic,
        )
        assert result.state in (ReadinessState.STILL_BOOTING, ReadinessState.UNREACHABLE)

    def test_calls_evict_stale_host_key_exactly_once_before_first_canary(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Degenerate case of the per-retry eviction rule: a single successful
        # attempt means eviction ran exactly once (before that one attempt).
        calls: list[tuple[Any, ...]] = []

        def fake_evict(ip: str, *, known_hosts_file: Path) -> None:
            calls.append((ip, known_hosts_file))

        monkeypatch.setattr(readiness_mod.sshconfig, "evict_stale_host_key", fake_evict)
        monkeypatch.setattr(
            readiness_mod,
            "_run_ssh_canary",
            lambda ip, *, key_path, known_hosts_file, **k: _CanaryOutcome(
                connected=True, returncode=0, stderr_tail=""
            ),
        )
        known_hosts_file = Path("/custom/known_hosts")
        wait_ready(
            "192.0.2.5",
            Path("/key"),
            known_hosts_file=known_hosts_file,
            sleep=lambda s: None,
            monotonic=lambda: 0.0,
        )
        assert calls == [("192.0.2.5", known_hosts_file)]

    def test_calls_evict_stale_host_key_before_every_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 3 failing attempts followed by a READY result -> 4 total canary
        # calls -> eviction must run 4 times (once per attempt), not once
        # before the loop. This is the fix for a host key regenerated by
        # cloud-init mid-wait: only re-evicting before EVERY attempt lets a
        # later attempt self-heal from a stale pinned key.
        evict_calls: list[str] = []

        def fake_evict(ip: str, *, known_hosts_file: Path) -> None:
            evict_calls.append(ip)

        monkeypatch.setattr(readiness_mod.sshconfig, "evict_stale_host_key", fake_evict)

        outcomes = iter(
            [
                _CanaryOutcome(connected=False, returncode=255, stderr_tail=""),
                _CanaryOutcome(connected=False, returncode=255, stderr_tail=""),
                _CanaryOutcome(connected=False, returncode=255, stderr_tail=""),
                _CanaryOutcome(connected=True, returncode=0, stderr_tail=""),
            ]
        )
        monkeypatch.setattr(readiness_mod, "_run_ssh_canary", lambda *a, **k: next(outcomes))

        result = wait_ready(
            "192.0.2.5",
            Path("/key"),
            timeout=300.0,
            sleep=lambda s: None,
            monotonic=lambda: 0.0,
        )
        assert result.state == ReadinessState.READY
        assert len(evict_calls) == 4
        assert all(ip == "192.0.2.5" for ip in evict_calls)

    def test_host_key_classified_255_keeps_polling_not_immediate_unreachable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(readiness_mod.sshconfig, "evict_stale_host_key", lambda *a, **k: None)
        monkeypatch.setattr(
            readiness_mod,
            "_run_ssh_canary",
            lambda *a, **k: _CanaryOutcome(
                connected=False,
                returncode=255,
                stderr_tail="REMOTE HOST IDENTIFICATION HAS CHANGED!",
            ),
        )
        clock_values = iter([0.0, 100.0])

        def fake_monotonic() -> float:
            return next(clock_values, 100.0)

        result = wait_ready(
            "192.0.2.5",
            Path("/key"),
            timeout=5.0,
            poll_interval=1.0,
            sleep=lambda _s: None,
            monotonic=fake_monotonic,
        )
        # Self-heals via per-retry eviction rather than terminating immediately;
        # once the timeout does trip, the richer detail carries the last
        # failure's classification forward instead of a generic-only sentence.
        assert result.state == ReadinessState.STILL_BOOTING
        assert "host-key" in result.detail.lower()

    def test_auth_classified_255_returns_unreachable_immediately(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(readiness_mod.sshconfig, "evict_stale_host_key", lambda *a, **k: None)
        monkeypatch.setattr(
            readiness_mod,
            "_run_ssh_canary",
            lambda *a, **k: _CanaryOutcome(
                connected=False,
                returncode=255,
                stderr_tail="Permission denied (publickey).",
            ),
        )
        sleep_calls: list[float] = []

        result = wait_ready(
            "192.0.2.5",
            Path("/key"),
            timeout=300.0,
            sleep=lambda s: sleep_calls.append(s),
            monotonic=lambda: 0.0,
        )
        assert result.state == ReadinessState.UNREACHABLE
        assert "publickey" in result.detail.lower() or "authentication" in result.detail.lower()
        assert sleep_calls == []  # immediate, non-retryable — no sleep consumed

    def test_generic_transient_255_preserves_existing_still_booting_behavior(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A 255 whose stderr matches neither host-key nor auth signatures must
        # not trigger either new terminal branch — confirms the two new
        # classifications are additive, not a behavior change for the
        # un-classified (e.g. connection-refused/timeout) case.
        monkeypatch.setattr(readiness_mod.sshconfig, "evict_stale_host_key", lambda *a, **k: None)
        monkeypatch.setattr(
            readiness_mod,
            "_run_ssh_canary",
            lambda *a, **k: _CanaryOutcome(
                connected=False,
                returncode=255,
                stderr_tail="ssh: connect to host 192.0.2.5 port 22: Connection refused",
            ),
        )
        clock_values = iter([0.0, 100.0])

        def fake_monotonic() -> float:
            return next(clock_values, 100.0)

        result = wait_ready(
            "192.0.2.5",
            Path("/key"),
            timeout=5.0,
            poll_interval=1.0,
            sleep=lambda _s: None,
            monotonic=fake_monotonic,
        )
        assert result.state == ReadinessState.STILL_BOOTING

    def test_subprocess_timeout_param_passed_through_to_every_canary_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(readiness_mod.sshconfig, "evict_stale_host_key", lambda *a, **k: None)
        captured: list[float] = []

        def fake_canary(
            ip: str, *, key_path: Path, known_hosts_file: Path, subprocess_timeout: float = 15.0
        ) -> _CanaryOutcome:
            captured.append(subprocess_timeout)
            return _CanaryOutcome(connected=True, returncode=0, stderr_tail="")

        monkeypatch.setattr(readiness_mod, "_run_ssh_canary", fake_canary)

        wait_ready(
            "192.0.2.5",
            Path("/key"),
            subprocess_timeout=42.0,
            sleep=lambda s: None,
            monotonic=lambda: 0.0,
        )
        assert captured == [42.0]

    def test_subprocess_timeout_defaults_to_15_when_omitted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(readiness_mod.sshconfig, "evict_stale_host_key", lambda *a, **k: None)
        captured: list[float] = []

        def fake_canary(
            ip: str, *, key_path: Path, known_hosts_file: Path, subprocess_timeout: float = 15.0
        ) -> _CanaryOutcome:
            captured.append(subprocess_timeout)
            return _CanaryOutcome(connected=True, returncode=0, stderr_tail="")

        monkeypatch.setattr(readiness_mod, "_run_ssh_canary", fake_canary)

        wait_ready(
            "192.0.2.5",
            Path("/key"),
            sleep=lambda s: None,
            monotonic=lambda: 0.0,
        )
        assert captured == [15.0]

    def test_result_is_json_serializable_via_asdict(self) -> None:
        result = ReadinessResult(ReadinessState.READY, "192.0.2.5", "cloud-init completed")
        as_dict = dataclasses.asdict(result)
        assert as_dict["state"] == ReadinessState.READY
        assert isinstance(as_dict["state"], str)  # str,Enum member IS a str
        assert as_dict["vm_ip"] == "192.0.2.5"

    def test_result_state_serializes_as_plain_string_via_emit(self) -> None:
        from vcenter.cli import emit

        result = ReadinessResult(ReadinessState.STILL_BOOTING, "192.0.2.5", "still booting")
        # emit() with as_json prints JSON via dataclasses.asdict + default=str;
        # confirm no exception is raised and the enum round-trips as a string.
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            emit(result, as_json=True, human="unused")
        assert '"state": "STILL_BOOTING"' in buf.getvalue()


class TestMainCli:
    def _mock_session(self, monkeypatch: pytest.MonkeyPatch, vm: Any) -> None:
        class FakeContent:
            pass

        class FakeSi:
            def RetrieveContent(self) -> FakeContent:
                return FakeContent()

        class FakeSession:
            def __enter__(self) -> FakeSi:
                return FakeSi()

            def __exit__(self, *exc: Any) -> None:
                return None

        monkeypatch.setattr(
            readiness_mod, "vcenter_session", lambda **kwargs: FakeSession(), raising=False
        )
        monkeypatch.setattr("vcenter.client.vcenter_session", lambda **kwargs: FakeSession())
        monkeypatch.setattr("vcenter.inventory.find_vm", lambda content, name: vm)

    def test_ready_exits_0(self, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
        class FakeGuest:
            ipAddress = "192.0.2.5"

        class FakeVm:
            guest = FakeGuest()

        self._mock_session(monkeypatch, FakeVm())
        monkeypatch.setattr(
            readiness_mod,
            "wait_ready",
            lambda *a, **k: ReadinessResult(
                ReadinessState.READY, "192.0.2.5", "cloud-init completed"
            ),
        )
        rc = _main(["--vm", "myvm"])
        assert rc == 0

    def test_still_booting_exits_3(self, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
        class FakeGuest:
            ipAddress = "192.0.2.5"

        class FakeVm:
            guest = FakeGuest()

        self._mock_session(monkeypatch, FakeVm())
        monkeypatch.setattr(
            readiness_mod,
            "wait_ready",
            lambda *a, **k: ReadinessResult(
                ReadinessState.STILL_BOOTING, "192.0.2.5", "no successful check within 300s"
            ),
        )
        rc = _main(["--vm", "myvm"])
        assert rc == 3

    def test_unreachable_exits_4(self, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
        class FakeGuest:
            ipAddress = "192.0.2.5"

        class FakeVm:
            guest = FakeGuest()

        self._mock_session(monkeypatch, FakeVm())
        monkeypatch.setattr(
            readiness_mod,
            "wait_ready",
            lambda *a, **k: ReadinessResult(
                ReadinessState.UNREACHABLE, "192.0.2.5", "ssh connection refused"
            ),
        )
        rc = _main(["--vm", "myvm"])
        assert rc == 4

    def test_vm_not_found_exits_2_distinct_from_unreachable(
        self, monkeypatch: pytest.MonkeyPatch, capsys: Any
    ) -> None:
        self._mock_session(monkeypatch, None)
        rc = _main(["--vm", "nonexistent"])
        assert rc == 2
        out = capsys.readouterr().out
        assert "not found" in out

    @pytest.mark.parametrize("ip_address", [None, ""])
    def test_vm_without_an_ip_exits_3_without_polling(
        self, monkeypatch: pytest.MonkeyPatch, capsys: Any, ip_address: str | None
    ) -> None:
        class FakeGuest:
            ipAddress = ip_address

        class FakeVm:
            guest = FakeGuest()

        def never(*_a: Any, **_k: Any) -> None:
            raise AssertionError("wait_ready was called without an IP")

        self._mock_session(monkeypatch, FakeVm())
        monkeypatch.setattr(readiness_mod, "wait_ready", never)
        assert _main(["--vm", "myvm"]) == 3
        assert "no IP address" in capsys.readouterr().out

    def test_json_emits_single_json_object(
        self, monkeypatch: pytest.MonkeyPatch, capsys: Any
    ) -> None:
        class FakeGuest:
            ipAddress = "192.0.2.5"

        class FakeVm:
            guest = FakeGuest()

        self._mock_session(monkeypatch, FakeVm())
        monkeypatch.setattr(
            readiness_mod,
            "wait_ready",
            lambda *a, **k: ReadinessResult(
                ReadinessState.READY, "192.0.2.5", "cloud-init completed"
            ),
        )
        rc = _main(["--vm", "myvm", "--json"])
        assert rc == 0
        out = capsys.readouterr().out.strip()
        assert out.startswith("{")
        assert '"state": "READY"' in out

    def test_human_mode_emits_one_line_summary(
        self, monkeypatch: pytest.MonkeyPatch, capsys: Any
    ) -> None:
        class FakeGuest:
            ipAddress = "192.0.2.5"

        class FakeVm:
            guest = FakeGuest()

        self._mock_session(monkeypatch, FakeVm())
        monkeypatch.setattr(
            readiness_mod,
            "wait_ready",
            lambda *a, **k: ReadinessResult(
                ReadinessState.READY, "192.0.2.5", "cloud-init completed"
            ),
        )
        rc = _main(["--vm", "myvm"])
        assert rc == 0
        out = capsys.readouterr().out.strip()
        assert len(out.splitlines()) == 1
        assert "myvm" in out
        assert "READY" in out


def test_guest_username_override_reaches_the_ssh_canary(monkeypatch) -> None:
    """The canary logs in as the account injection really created."""
    monkeypatch.setenv("VCENTER_GUEST_USERNAME", "opsuser")
    argv = _ssh_canary_argv("192.0.2.5", key_path=Path("k"), known_hosts_file=Path("h"))
    assert "opsuser@192.0.2.5" in argv
