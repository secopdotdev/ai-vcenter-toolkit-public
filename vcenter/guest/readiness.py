"""SSH-readiness gate for freshly provisioned VMs.

``wait_for_ip()`` (in :mod:`vcenter.deploy`) only proves VMware Tools is running —
that is satisfied even when cloud-init never finished, or finished badly. This
module adds the actual usability signal an autonomous agent (or an operator)
needs before trusting a VM enough to SSH in and run commands: a real SSH
connection as the ``devops`` account, followed by ``cloud-init status --wait``
on the guest, which blocks until cloud-init reaches a terminal state.

Before the first connection attempt, :func:`wait_ready` evicts any stale
host-key entry for the target IP from a dedicated ``known_hosts.d/vcenter-vms``
file (see :mod:`vcenter.guest.sshconfig`) — this is the fix for a VM reusing a
previously-destroyed VM's DHCP-leased IP, which would otherwise hard-fail SSH
with a host-key mismatch that looks like a boot failure.

``wait_ready()`` never raises: every subprocess/timeout failure mode is caught
and folded into one of three terminal states.

Exit-code semantics for the standalone CLI (``python -m vcenter.guest.readiness``),
a deliberate reinterpretation of :mod:`vcenter.safety`'s 3/4 convention for a
different domain (readiness, not destructive-op authorization):

    0 = READY          — cloud-init completed cleanly.
    2 = usage error    — the named VM does not exist (a distinct failure class
                          from "exists but unreachable" — never silently folded
                          into UNREACHABLE).
    3 = STILL_BOOTING  — no successful canary within the timeout (retryable).
    4 = UNREACHABLE    — persistent SSH failure, or cloud-init itself reported
                          an unrecoverable/recoverable-with-errors failure
                          (hard-stop; retrying will not help).
"""

from __future__ import annotations

import argparse
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple

from vcenter.guest import sshconfig
from vcenter.guest.keys import default_key_path, guest_username


class ReadinessState(StrEnum):
    """Terminal outcome of a :func:`wait_ready` poll (fixed 3-state enum)."""

    READY = "READY"
    STILL_BOOTING = "STILL_BOOTING"
    UNREACHABLE = "UNREACHABLE"


@dataclass(frozen=True)
class ReadinessResult:
    """Outcome of a :func:`wait_ready` call.

    ``detail`` is a free-text reason (e.g. "cloud-init completed" / "ssh
    connection refused" / "cloud-init reported unrecoverable failure (exit 1)"
    / "timed out after Ns waiting for cloud-init") so a case the fixed 3-state
    enum has no dedicated slot for — SSH connected fine but cloud-init itself
    failed — is still distinguishable in the CLI's human/JSON output without
    expanding the enum.
    """

    state: ReadinessState
    vm_ip: str
    detail: str


class _CanaryOutcome(NamedTuple):
    """Result of a single SSH canary attempt.

    ``connected`` distinguishes an SSH-level failure (exit 255, or the
    subprocess call itself failing/timing out) from a successful SSH
    connection whose remote command (``cloud-init status --wait``) returned
    some exit code — the state machine needs this distinction, so it is never
    collapsed into a bool the way ``netscan.py::_ping_once`` collapses ping
    success/failure.

    ``stderr_tail`` preserves a bounded (~500 char) tail of the SSH client's
    own captured stderr for every code path, so a 255 exit's actual cause
    (host-key mismatch vs auth rejection vs generic/transient) can be diagnosed
    instead of collapsing into one undiagnosable generic outcome. The exception
    branches (timeout / subprocess error) have no real captured output, so
    they use a fixed sentinel string instead of an empty string, to keep
    them distinguishable from a successful run with genuinely empty stderr.
    """

    connected: bool
    returncode: int | None
    stderr_tail: str = ""


def _is_host_key_failure(stderr_tail: str) -> bool:
    """Classify a 255 SSH exit's stderr as a host-key mismatch (PURE).

    Matches OpenSSH client's own diagnostic message fragments for a stale
    pinned host key — the failure mode that a mid-wait cloud-init host-key
    regeneration produces, and which a per-retry ``evict_stale_host_key()``
    call is designed to self-heal from.
    """
    return (
        "REMOTE HOST IDENTIFICATION HAS CHANGED" in stderr_tail
        or "Host key verification failed" in stderr_tail
    )


def _is_auth_failure(stderr_tail: str) -> bool:
    """Classify a 255 SSH exit's stderr as an authentication rejection (PURE).

    Matches OpenSSH client's own diagnostic message fragments for a
    non-retryable auth failure (wrong/missing key, too many auth attempts) —
    distinct from a host-key mismatch (retryable/self-healing) or a
    generic/transient connection failure (also retryable).
    """
    return "Permission denied" in stderr_tail or "Too many authentication failures" in stderr_tail


def _ssh_canary_argv(
    ip: str,
    *,
    key_path: Path,
    known_hosts_file: Path,
    connect_timeout: int = 5,
) -> list[str]:
    """Build the fixed argv for the SSH readiness canary (PURE)."""
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={connect_timeout}",
        "-o",
        f"UserKnownHostsFile={known_hosts_file}",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-i",
        str(key_path),
        f"{guest_username()}@{ip}",
        "cloud-init",
        "status",
        "--wait",
    ]


_STDERR_TAIL_MAX_CHARS = 500


def _run_ssh_canary(
    ip: str,
    *,
    key_path: Path,
    known_hosts_file: Path,
    connect_timeout: int = 5,
    subprocess_timeout: float = 15.0,
) -> _CanaryOutcome:
    """Run one SSH canary attempt against *ip*; never raises.

    Returns ``connected=False`` when SSH itself could not connect/authenticate
    (exit 255) or when the subprocess call raised (timeout, OS error) — both
    are transient, retry-worthy conditions. Returns ``connected=True`` with the
    remote command's own returncode for any other outcome (SSH connected fine
    and ran ``cloud-init status --wait``, which then reported its own exit
    code: 0 = done, 1 = unrecoverable, 2 = recoverable-with-errors).

    Every non-raise return path carries a bounded ``stderr_tail`` (last ~500
    chars of the SSH client's own captured stderr) so the caller can classify
    *why* a 255 happened instead of the evidence being discarded. The
    exception branches have no real captured output, so they use a fixed
    sentinel string rather than an empty string.
    """
    argv = _ssh_canary_argv(
        ip,
        key_path=key_path,
        known_hosts_file=known_hosts_file,
        connect_timeout=connect_timeout,
    )
    try:
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell, ip caller-controlled
            argv,
            capture_output=True,
            timeout=subprocess_timeout,
        )
    except subprocess.TimeoutExpired:
        return _CanaryOutcome(connected=False, returncode=None, stderr_tail="<timeout>")
    except (subprocess.SubprocessError, OSError):
        return _CanaryOutcome(connected=False, returncode=None, stderr_tail="<subprocess error>")

    stderr_tail = (result.stderr or b"").decode(errors="replace").strip()[-_STDERR_TAIL_MAX_CHARS:]

    if result.returncode == 255:
        return _CanaryOutcome(connected=False, returncode=255, stderr_tail=stderr_tail)
    return _CanaryOutcome(connected=True, returncode=result.returncode, stderr_tail=stderr_tail)


def wait_ready(
    ip: str,
    key_path: Path,
    *,
    known_hosts_file: Path | None = None,
    timeout: float = 300.0,
    poll_interval: float = 5.0,
    subprocess_timeout: float = 15.0,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> ReadinessResult:
    """Poll *ip* via SSH until cloud-init reports done, or *timeout* elapses.

    Never raises: every failure mode (SSH connection failure, subprocess
    timeout, cloud-init reporting an unrecoverable error) is folded into a
    terminal :class:`ReadinessResult`.

    Evicts any stale host-key entry for *ip* from the dedicated known_hosts
    file before **every** canary attempt (not just once before the loop) —
    this is what lets a reused DHCP IP (from a previously-destroyed VM), or a
    host key that cloud-init itself regenerates mid-wait during first boot,
    self-heal instead of pinning a stale key for the rest of the timeout
    window.

    A 255 SSH exit is further classified by the canary's captured stderr:
    a host-key-mismatch signature keeps polling (self-heals via the
    per-retry eviction above); an auth-rejection signature returns
    UNREACHABLE immediately (non-retryable, mirroring the existing
    cloud-init-exit-1/2 early return); anything else preserves today's
    generic "still booting" behavior. The last non-terminal outcome's
    classification/stderr tail is carried forward into the eventual
    STILL_BOOTING ``detail`` so a future occurrence names its own cause
    instead of requiring a manual repro.

    The poll loop mirrors :func:`vcenter.tasks.run_task`'s injectable-clock
    convention literally (``sleep``/``monotonic`` callables, ``poll_interval``
    naming) rather than ``clock=``/``interval=``, to stay consistent with
    the rest of this codebase.
    """
    resolved_known_hosts = (
        known_hosts_file if known_hosts_file is not None else sshconfig.known_hosts_path()
    )

    start = monotonic()
    last_detail = "connection refused/timeout"
    while True:
        sshconfig.evict_stale_host_key(ip, known_hosts_file=resolved_known_hosts)
        outcome = _run_ssh_canary(
            ip,
            key_path=key_path,
            known_hosts_file=resolved_known_hosts,
            subprocess_timeout=subprocess_timeout,
        )

        if outcome.connected and outcome.returncode == 0:
            return ReadinessResult(ReadinessState.READY, ip, "cloud-init completed")

        if outcome.connected and outcome.returncode in (1, 2):
            # Non-retryable: cloud-init itself reported a failure. Retrying an
            # already-broken cloud-init run never helps, so surface it loudly
            # and immediately rather than consuming the full timeout budget.
            return ReadinessResult(
                ReadinessState.UNREACHABLE,
                ip,
                f"cloud-init reported a failure (exit {outcome.returncode})",
            )

        if not outcome.connected and outcome.returncode == 255:
            if _is_auth_failure(outcome.stderr_tail):
                # Non-retryable: an auth rejection will not resolve itself by
                # waiting, unlike a host-key mismatch or a transient refusal.
                return ReadinessResult(
                    ReadinessState.UNREACHABLE,
                    ip,
                    f"SSH authentication failed: {outcome.stderr_tail}",
                )
            if _is_host_key_failure(outcome.stderr_tail):
                last_detail = f"host-key mismatch: {outcome.stderr_tail}"
            else:
                last_detail = f"SSH connection failure: {outcome.stderr_tail or 'no output'}"

        # Not connected (ssh exit 255 other than an auth rejection, or the
        # subprocess call itself failed/timed out) — treat as still-transient
        # and keep polling.
        if monotonic() - start >= timeout:
            return ReadinessResult(
                ReadinessState.STILL_BOOTING,
                ip,
                f"no successful SSH+cloud-init check within {timeout:g}s "
                f"(last failure: {last_detail})",
            )
        sleep(poll_interval)


def _main(argv: list[str] | None = None) -> int:
    from vcenter.cli import add_role_flags, configure_logging, emit, resolve_role
    from vcenter.client import vcenter_session
    from vcenter.config import load_env_config
    from vcenter.inventory import find_vm

    # Honor VCENTER_GUEST_SSH_KEY (default IdentityFile) from .env.
    load_env_config()
    configure_logging()

    parser = argparse.ArgumentParser(
        description=(
            "Check whether a provisioned VM is SSH-ready (cloud-init finished). "
            "Exit 0 = READY, 2 = VM not found, 3 = STILL_BOOTING, 4 = UNREACHABLE."
        ),
    )
    parser.add_argument("--vm", required=True, help="VM name to check.")
    parser.add_argument(
        "--timeout", type=float, default=300.0, help="Overall poll timeout in seconds."
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=5.0,
        dest="poll_interval",
        help="Seconds to sleep between canary attempts.",
    )
    parser.add_argument(
        "--key",
        default=None,
        help="SSH private key path (default: vcenter.guest.keys.default_key_path()).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit a machine-readable JSON object instead of a human-readable line.",
    )
    add_role_flags(parser, default_role="ro", include_preflight=False)
    args = parser.parse_args(argv)

    key_path = Path(args.key).expanduser() if args.key else default_key_path()
    role = resolve_role(args, "ro")

    with vcenter_session(role=role) as si:
        vm = find_vm(si.RetrieveContent(), args.vm)  # type: ignore[attr-defined]
        if vm is None:
            print(f"VM '{args.vm}' not found.")
            return 2
        ip = vm.guest.ipAddress  # type: ignore[attr-defined]

    if not ip:
        print(f"VM '{args.vm}' has no IP address reported yet.")
        return 3

    result = wait_ready(
        ip,
        key_path,
        timeout=args.timeout,
        poll_interval=args.poll_interval,
    )

    human = f"vm='{args.vm}' ip={result.vm_ip} state={result.state.value} detail='{result.detail}'"
    emit(result, as_json=args.as_json, human=human)

    if result.state is ReadinessState.READY:
        return 0
    if result.state is ReadinessState.STILL_BOOTING:
        return 3
    return 4  # UNREACHABLE


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
