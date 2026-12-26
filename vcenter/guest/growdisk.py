"""In-guest filesystem grow after a vSphere-side disk expand.

Standalone tool — NOT wired into `vcenter.provision` or `vcenter.reconfigure`.
`vcenter.reconfigure --grow-disk` only expands the *virtual disk* (vSphere-side);
the guest OS's partition table and filesystem still need to be grown to actually
use the new space. This module does that half, over SSH, OS-detected so it
works across the Linux variants this toolkit deploys (Ubuntu/Debian ext4 is the
common case; RHEL/Rocky xfs and btrfs are also handled).

Detection sequence per run:
  1. Resolve the root filesystem's block device + partition number via `findmnt`.
  2. `growpart DEVICE PARTNUM` to extend the partition into the disk's new space
     (no-op, exit 0, if the partition is already at full size -- growpart's own
     idempotency, not reimplemented here).
  3. Detect the filesystem type on that partition (`findmnt -no FSTYPE /`) and
     run the matching online-grow tool: `resize2fs` (ext2/3/4), `xfs_growfs`
     (xfs, mountpoint-based not device-based), `btrfs filesystem resize` (btrfs).

Idempotent: growpart and every resize tool are no-ops when already at full size;
safe to re-run against a VM that was already grown.

Value-safe: reuses the same pubkey auth this toolkit already installs via
`vcenter.guest.firstlogon` / clone-time cloud-init -- no password handling here.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import paramiko

from vcenter.cli import add_output_flags, configure_logging, emit
from vcenter.guest.keys import default_key_path
from vcenter.guest.sshconfig import (
    KnownHostsError,
    changed_host_key_message,
    load_known_hosts,
)
from vcenter.guest.sshexec import exec_command, exit_status

logger = logging.getLogger(__name__)

_CONNECT_TIMEOUT_S = 15
_COMMAND_TIMEOUT_S = 120  # resize2fs/xfs_growfs on a large disk can take a while
_COMMAND_WAIT_S = 600.0


class GrowDiskError(RuntimeError):
    """Raised when SSH connect, detection, or a grow command fails."""


@dataclass(frozen=True)
class GrowDiskResult:
    """Outcome of an in-guest filesystem grow."""

    host: str
    device: str
    partition: str
    fstype: str
    grow_tool: str
    already_full_size: bool
    dry_run: bool = False


def _connect(host: str, user: str, key_path: Path, port: int) -> paramiko.SSHClient:
    client = paramiko.SSHClient()
    # Trust on first use: a new address is recorded, a changed key is refused.
    try:
        load_known_hosts(client)
    except KnownHostsError as exc:
        raise GrowDiskError(str(exc)) from exc
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())  # noqa: S507
    try:
        client.connect(
            hostname=host,
            port=port,
            username=user,
            key_filename=str(key_path),
            timeout=_CONNECT_TIMEOUT_S,
            allow_agent=False,
            look_for_keys=False,
        )
    except paramiko.BadHostKeyException as exc:
        raise GrowDiskError(changed_host_key_message(host, port)) from exc
    except paramiko.AuthenticationException as exc:
        raise GrowDiskError(
            f"Key authentication to {user}@{host} failed. Run vcenter.guest.firstlogon "
            "or vcenter.guest.sshconfig first if this VM hasn't been onboarded."
        ) from exc
    except (paramiko.SSHException, OSError) as exc:
        raise GrowDiskError(f"Could not connect to {user}@{host}:{port}: {exc}") from exc
    return client


def _run(client: paramiko.SSHClient, command: str, *, sudo: bool = False) -> tuple[int, str, str]:
    """Run *command* over *client*; return (exit_status, stdout_text, stderr_text)."""
    full = f"sudo {command}" if sudo else command
    try:
        channel_tuple = exec_command(client, full, timeout=_COMMAND_TIMEOUT_S)
        stdout, stderr = channel_tuple[1], channel_tuple[2]
        return (
            exit_status(stdout.channel, _COMMAND_WAIT_S),
            stdout.read().decode("utf-8", "replace"),
            stderr.read().decode("utf-8", "replace"),
        )
    except (paramiko.SSHException, OSError) as exc:
        raise GrowDiskError(
            f"'{full}' did not finish ({str(exc) or type(exc).__name__}); its outcome is unknown."
        ) from exc


def _root_device_and_partition(client: paramiko.SSHClient) -> tuple[str, str]:
    """Return (whole_disk_device, partition_number) for the root filesystem.

    e.g. root on /dev/sda1 -> ("/dev/sda", "1"); NVMe /dev/nvme0n1p1 ->
    ("/dev/nvme0n1", "1") -- the 'p' separator before the partition number on
    NVMe/MMC devices is stripped so growpart's DEVICE argument is the disk, not
    the partition device.
    """
    status, out, err = _run(client, "findmnt -no SOURCE /")
    if status != 0 or not out.strip():
        raise GrowDiskError(f"Could not resolve root filesystem device: {err.strip()}")
    part_device = out.strip()  # e.g. /dev/sda1 or /dev/nvme0n1p1

    status, out, err = _run(client, f"lsblk -no PKNAME {part_device}")
    if status != 0 or not out.strip():
        raise GrowDiskError(f"Could not resolve parent disk for '{part_device}': {err.strip()}")
    disk_name = out.strip().splitlines()[0]  # e.g. sda or nvme0n1
    whole_disk = f"/dev/{disk_name}"

    partition_suffix = part_device[len(whole_disk) :] if part_device.startswith(whole_disk) else ""
    if not partition_suffix and disk_name in part_device:
        # NVMe/MMC naming: nvme0n1p1 -- partition device name doesn't start with
        # the bare disk path, strip the disk name + optional 'p' separator instead.
        partition_suffix = part_device.split(disk_name, 1)[1]
    partition_number = partition_suffix.lstrip("p")
    if not partition_number.isdigit():
        raise GrowDiskError(
            f"Could not parse partition number from device '{part_device}' (disk '{whole_disk}')."
        )
    return whole_disk, partition_number


def _grow_partition(client: paramiko.SSHClient, whole_disk: str, partition_number: str) -> bool:
    """Run growpart; return True if it reported 'NOCHANGE' (already full size)."""
    status, out, err = _run(client, f"growpart {whole_disk} {partition_number}", sudo=True)
    combined = f"{out}\n{err}"
    if "NOCHANGE" in combined:
        return True
    if status != 0:
        raise GrowDiskError(f"growpart {whole_disk} {partition_number} failed: {err.strip()}")
    return False


def _grow_filesystem(client: paramiko.SSHClient) -> tuple[str, str]:
    """Detect the root filesystem type and run its online-grow tool.

    Returns (fstype, grow_tool_used).
    """
    status, out, err = _run(client, "findmnt -no FSTYPE /")
    if status != 0 or not out.strip():
        raise GrowDiskError(f"Could not detect root filesystem type: {err.strip()}")
    fstype = out.strip()

    if fstype in ("ext2", "ext3", "ext4"):
        status, _out, err = _run(client, "resize2fs $(findmnt -no SOURCE /)", sudo=True)
        if status != 0:
            raise GrowDiskError(f"resize2fs failed: {err.strip()}")
        return fstype, "resize2fs"
    if fstype == "xfs":
        status, _out, err = _run(client, "xfs_growfs /", sudo=True)
        if status != 0:
            raise GrowDiskError(f"xfs_growfs failed: {err.strip()}")
        return fstype, "xfs_growfs"
    if fstype == "btrfs":
        status, _out, err = _run(client, "btrfs filesystem resize max /", sudo=True)
        if status != 0:
            raise GrowDiskError(f"btrfs filesystem resize failed: {err.strip()}")
        return fstype, "btrfs filesystem resize"
    raise GrowDiskError(
        f"Unsupported root filesystem type '{fstype}' -- no online-grow tool wired "
        "for this fstype. Supported: ext2/ext3/ext4, xfs, btrfs."
    )


def grow_disk(
    host: str,
    *,
    user: str = "devops",
    port: int = 22,
    key_path: Path | None = None,
) -> GrowDiskResult:
    """Grow the root filesystem to fill the underlying virtual disk's current size.

    Idempotent -- growpart and every resize tool are no-ops when the partition/
    filesystem is already at full size.

    Raises:
        GrowDiskError: SSH connect failure, or any detection/grow command fails.
    """
    resolved_key_path = key_path or default_key_path()
    client = _connect(host, user, resolved_key_path, port)
    try:
        whole_disk, partition_number = _root_device_and_partition(client)
        already_full = _grow_partition(client, whole_disk, partition_number)
        fstype, grow_tool = _grow_filesystem(client)
    finally:
        client.close()

    return GrowDiskResult(
        host=host,
        device=whole_disk,
        partition=partition_number,
        fstype=fstype,
        grow_tool=grow_tool,
        already_full_size=already_full,
    )


def _main(argv: list[str] | None = None) -> int:
    from vcenter.config import load_env_config

    load_env_config()
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Grow the in-guest root filesystem to fill the underlying virtual "
        "disk's current size, after 'vcenter.reconfigure --grow-disk' has already "
        "expanded the vSphere-side disk. OS-detected: ext4 (growpart+resize2fs), "
        "xfs (growpart+xfs_growfs), btrfs (growpart+btrfs resize).",
    )
    parser.add_argument("--host", required=True, help="VM IP or hostname.")
    parser.add_argument("--user", default="devops", help="SSH login username (default: devops).")
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument(
        "--key",
        default=None,
        help="Private key path (default ~/.ssh/vcenter_vms).",
    )
    add_output_flags(parser)
    args = parser.parse_args(argv)
    key_path = Path(args.key).expanduser() if args.key else None

    if not args.submit:
        emit(
            {"dry_run": True, "host": args.host, "user": args.user},
            as_json=args.as_json,
            human=(
                f"[DRY-RUN] would SSH to {args.user}@{args.host}:{args.port}, then:\n"
                "  1. detect the root filesystem's device, partition and type\n"
                "  2. growpart the partition\n"
                "  3. grow the filesystem online\n"
                "Pass --submit to execute."
            ),
        )
        return 0
    try:
        result = grow_disk(args.host, user=args.user, port=args.port, key_path=key_path)
    except GrowDiskError as exc:
        print(json.dumps({"error": str(exc)}) if args.as_json else f"error: {exc}")
        return 1

    emit(
        result,
        as_json=args.as_json,
        human=(
            f"device={result.device} partition={result.partition} fstype={result.fstype} "
            f"grow_tool={result.grow_tool} already_full_size={result.already_full_size}"
        ),
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(_main())
