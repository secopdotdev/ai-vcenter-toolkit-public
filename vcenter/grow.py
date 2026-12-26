"""`python -m vcenter.grow --name NAME --grow-disk 'Hard disk 1:300' [--submit]`.

Orchestrates a full disk-grow across both layers a vSphere disk expand touches:
  1. vSphere-side: power off -> vcenter.reconfigure --grow-disk -> power on
     (CPU/memory hot-add aren't universal, and a disk grow doesn't need the VM
     running -- power-cycling is the simplest correct sequence).
  2. Guest-side: wait for the VM to report an IP, then SSH in and run
     vcenter.guest.growdisk (OS-detected growpart + resize2fs/xfs_growfs/btrfs).

STAGE -> PAUSE -> SUBMIT: dry-run by default (previews every step, mutates
nothing); --submit runs the full sequence live. Composition only -- no new
vSphere or SSH logic here, this module sequences vcenter.power/reconfigure/
guest.growdisk.
"""

from __future__ import annotations

import argparse
import json
import logging
import shlex
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vcenter.cli import (
    add_output_flags,
    add_role_flags,
    add_timeout_flag,
    configure_logging,
    emit,
    is_ro_preflight,
    resolve_role,
)
from vcenter.client import vcenter_session
from vcenter.guest.growdisk import GrowDiskError, grow_disk
from vcenter.guest.keys import default_key_path
from vcenter.inventory import find_vm
from vcenter.power import power
from vcenter.reconfigure import (
    _parse_grow_disk,
    build_disk_grow_change,
    disk_capacity_kb,
    reconfigure,
)
from vcenter.safety import ApprovalRequiredError, OffLimitsError, add_safety_flags, run_safety_check

logger = logging.getLogger(__name__)

_POWER_OFF_POLL_S = 5
_POWER_OFF_TIMEOUT_S = 120
_GUEST_IP_TIMEOUT_S = 300


@dataclass(frozen=True)
class GrowResult:
    """Outcome of a full vSphere-disk + in-guest-filesystem grow."""

    dry_run: bool
    name: str
    grow_disk_spec: tuple[str, int]
    vsphere_applied: bool
    guest_grown: bool
    guest_ip: str | None


class GrowPartialError(ValueError):
    """A submitted grow stopped part way; the message names what had completed."""


def _wait_powered_off(si: object, name: str, timeout: float) -> None:
    content = si.RetrieveContent()  # type: ignore[attr-defined]
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        vm = find_vm(content, name)
        if vm is not None and vm.runtime.powerState == "poweredOff":  # type: ignore[attr-defined]
            return
        time.sleep(_POWER_OFF_POLL_S)
    raise ValueError(f"VM '{name}' did not report poweredOff within {timeout:g}s.")


def grow(
    si: object,
    name: str,
    disk_label: str,
    new_size_gb: int,
    *,
    ssh_user: str = "devops",
    ssh_key: Path | None = None,
    submit: bool = False,
    timeout: float = 600.0,
    as_json: bool = False,
    resume_flags: Sequence[str] = (),
    safety_config_path: str | None = None,
    approved: bool = False,
) -> GrowResult:
    """Power off -> grow the vSphere disk -> power on -> grow the guest filesystem.

    submit=False (default): preview every step (power off/on, reconfigure,
        in-guest grow); no mutation, no SSH connection attempted.
    submit=True: execute the full sequence live.

    Re-running is the resume: a disk already at the requested size is left alone
    (no shutdown, no reconfigure), and a powered-off VM is not shut down again.

    Args:
        as_json: True suppresses the ``[DRY-RUN]`` preview prints so a
            ``--json`` caller's stdout stays a single JSON line.
        resume_flags: the caller's other CLI options, repeated in the resume command.

    Raises:
        ValueError: VM not found, disk label not found or shrink attempted (both
            refused before any power change).
        GrowPartialError: a later step failed; names the completed steps.
        GrowDiskError: the in-guest SSH grow failed; names the completed steps.
        SafetyError: submit=True and the safety config does not allow this VM.
    """
    # Refuse before anything, including the resume path that only touches the guest.
    if submit:
        run_safety_check(
            name,
            "reconfigure",
            safety_config_path=safety_config_path,
            approved=approved,
            submit=True,
        )
    guard_args: dict[str, Any] = {"safety_config_path": safety_config_path, "approved": approved}
    vm = find_vm(si.RetrieveContent(), name)  # type: ignore[attr-defined]
    resume = False
    powered_off = False
    if vm is not None:  # a missing VM is reported by power()/reconfigure() below
        resume = disk_capacity_kb(vm, disk_label) == new_size_gb * 1024 * 1024
        powered_off = vm.runtime.powerState == "poweredOff"  # type: ignore[attr-defined]
        if not resume:
            # The reconfigure guards, run while the VM is still up.
            build_disk_grow_change(vm, name, disk_label, new_size_gb, mutate=False)

    if not submit:
        if resume:
            if not as_json:
                print(
                    f"[DRY-RUN] disk '{disk_label}' is already {new_size_gb} GiB; would "
                    f"power on '{name}' if needed and grow the in-guest filesystem"
                )
        elif not as_json:
            print(f"[DRY-RUN] would power off '{name}'")
            print(f"[DRY-RUN] would grow disk '{disk_label}' to {new_size_gb} GiB")
            print(f"[DRY-RUN] would power on '{name}' and wait for a guest IP")
            print(f"[DRY-RUN] would SSH as '{ssh_user}' and grow the in-guest filesystem")
        if not resume:
            reconfigure(
                si, name, grow_disk=(disk_label, new_size_gb), submit=False, as_json=as_json
            )
        return GrowResult(
            dry_run=True,
            name=name,
            grow_disk_spec=(disk_label, new_size_gb),
            vsphere_applied=False,
            guest_grown=False,
            guest_ip=None,
        )

    done: list[str] = []
    off = powered_off
    try:
        if not resume:
            if not powered_off:
                power(si, name, "shutdown", submit=True, timeout=timeout, **guard_args)
                _wait_powered_off(si, name, _POWER_OFF_TIMEOUT_S)
                done.append("shut down")
                off = True
            reconfigure(
                si,
                name,
                grow_disk=(disk_label, new_size_gb),
                submit=True,
                timeout=timeout,
                **guard_args,
            )
            done.append(f"disk grown to {new_size_gb} GiB")

        power(si, name, "on", submit=True, timeout=timeout, **guard_args)
        done.append("powered on")
        off = False
        content = si.RetrieveContent()  # type: ignore[attr-defined]
        vm = find_vm(content, name)
        if vm is None:
            raise ValueError(f"VM '{name}' vanished from inventory after power-on.")
        from vcenter.deploy import wait_for_ip

        ip = wait_for_ip(vm, timeout=_GUEST_IP_TIMEOUT_S)
        if ip is None:
            raise ValueError(
                f"VM '{name}' did not report a guest IP within {_GUEST_IP_TIMEOUT_S}s."
            )

        grow_disk(ip, user=ssh_user, key_path=ssh_key or default_key_path())
    except Exception as exc:
        command = shlex.join(
            [
                "python",
                "-m",
                "vcenter.grow",
                "--name",
                name,
                "--grow-disk",
                f"{disk_label}:{new_size_gb}",
                "--submit",
                *(["--ssh-user", ssh_user] if ssh_user != "devops" else []),
                *(["--ssh-key", str(ssh_key)] if ssh_key else []),
                *(["--timeout", f"{timeout:g}"] if timeout != 600.0 else []),
                *resume_flags,
            ]
        )
        message = (
            f"grow of '{name}' stopped: {exc} Completed: {', '.join(done) or 'nothing'}."
            f"{' The VM is powered off and the disk task may still finish.' if off else ''} "
            f"Re-run to resume: {command}"
        )
        if isinstance(exc, GrowDiskError):
            raise GrowDiskError(message) from exc
        raise GrowPartialError(message) from exc

    return GrowResult(
        dry_run=False,
        name=name,
        grow_disk_spec=(disk_label, new_size_gb),
        vsphere_applied=not resume,
        guest_grown=True,
        guest_ip=ip,
    )


def _main(argv: list[str] | None = None) -> int:
    from vcenter.config import load_env_config

    load_env_config()
    configure_logging()
    parser = argparse.ArgumentParser(
        prog="python -m vcenter.grow",
        description="Power off -> grow a vSphere disk -> power on -> grow the in-guest "
        "filesystem, in one STAGE -> PAUSE -> SUBMIT sequence.",
    )
    parser.add_argument("--name", required=True, help="Name of the VM to grow.")
    parser.add_argument(
        "--grow-disk",
        type=_parse_grow_disk,
        required=True,
        metavar="LABEL:SIZE_GB",
        help="Disk label (e.g. 'Hard disk 1') and target size in GiB.",
    )
    parser.add_argument("--ssh-user", default="devops", help="In-guest SSH user (default: devops).")
    parser.add_argument(
        "--ssh-key", default=None, help="Private key path (default ~/.ssh/vcenter_vms)."
    )
    add_output_flags(parser)
    add_safety_flags(parser)
    add_timeout_flag(parser)
    add_role_flags(parser, default_role="rw")
    args = parser.parse_args(argv)

    role = resolve_role(args, "rw")
    submit = bool(getattr(args, "submit", False)) and not is_ro_preflight(args)
    if is_ro_preflight(args) and not args.as_json:
        print("[PREFLIGHT] read-only validation (role=ro, no mutation)")
    disk_label, new_size_gb = args.grow_disk
    ssh_key = Path(args.ssh_key).expanduser() if args.ssh_key else None

    # Safety guard — preview disposition on dry-run; enforce on --submit.
    # grow() always ends in a disk-grow vSphere reconfigure (plus a power
    # cycle), so it is guarded here under the same op name reconfigure.py
    # uses, before a session opens. grow(), power() and reconfigure() check
    # again, so an importer is refused too.
    try:
        run_safety_check(
            args.name,
            "reconfigure",
            safety_config_path=args.safety_config,
            approved=args.approve,
            submit=submit,
            as_json=args.as_json,
        )
    except ApprovalRequiredError as exc:
        print(f"[SAFETY DENIED] {exc}", file=sys.stderr)
        return 3
    except OffLimitsError as exc:
        print(f"[SAFETY DENIED] {exc}", file=sys.stderr)
        return 4

    resume_flags = [
        *(["--safety-config", args.safety_config] if args.safety_config else []),
        *(["--approve"] if args.approve else []),
        *(["--role", args.role] if args.role != "rw" else []),
        *(["--json"] if args.as_json else []),
    ]
    try:
        with vcenter_session(role=role) as si:
            result = grow(
                si,
                args.name,
                disk_label,
                new_size_gb,
                ssh_user=args.ssh_user,
                ssh_key=ssh_key,
                submit=submit,
                timeout=args.timeout,
                as_json=args.as_json,
                resume_flags=resume_flags,
                safety_config_path=args.safety_config,
                approved=args.approve,
            )
    except (ValueError, GrowDiskError) as exc:
        if args.as_json:
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"error: {exc}")
        return 1

    state = "[DRY RUN]" if result.dry_run else "[DONE]"
    human = (
        f"{state} {result.name} "
        f"grow_disk={result.grow_disk_spec} "
        f"vsphere_applied={result.vsphere_applied} "
        f"guest_grown={result.guest_grown} "
        f"guest_ip={result.guest_ip}"
    )
    emit(result, as_json=args.as_json, human=human)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
