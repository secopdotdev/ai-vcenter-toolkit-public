"""`python -m vcenter.networking --name VM --gateway IP --dns IP [--submit]`.

Orchestrates the piece the base `vcenter.onboard` chain (provision -> readiness ->
creds -> sshconfig) does not cover: promoting an already-onboarded VM's DHCP lease
to a permanent static reservation in NetBox (the source of truth for addressing)
and applying it as a static netplan config in the guest.

Sequence (composition only -- no new vSphere/NetBox/SSH logic, mirrors vcenter.grow):
  1. Read the VM's primary NIC MAC + current DHCP IP from vCenter guest info
     (vm.guest.net[]) -- requires vcenter.onboard (or an equivalent) to have
     already run so VMware Tools is up and reporting.
  2. Reserve that IP for that MAC in NetBox via vcenter.netbox
     -- stages the intent only; does not touch a DHCP or DNS server.
  3. SSH in (key auth, mirrors vcenter.guest.growdisk), save the guest's current
     /etc/netplan/*.yaml to a local rollback JSON, then write a static netplan config
     (address, gateway, nameservers) for that IP/MAC and apply it.

This module only records the NetBox-side reservation (see vcenter/netbox.py) and flips the
guest to static; it does not reach into the DHCP or DNS layer. Keeping the DHCP pool in step
is up to the operator: nothing shipped here does it.

STAGE -> PAUSE -> SUBMIT: dry-run by default; --submit runs the full sequence live.
"""

from __future__ import annotations

import argparse
import base64
import ipaddress
import json
import logging
import os
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from vcenter import netbox
from vcenter.cli import add_role_flags, configure_logging, is_ro_preflight, resolve_role
from vcenter.client import vcenter_session
from vcenter.guest.keys import default_key_path
from vcenter.guest.sshconfig import (
    KnownHostsError,
    changed_host_key_message,
    load_known_hosts,
)
from vcenter.guest.sshexec import exec_command, exit_status
from vcenter.inventory import find_vm

if TYPE_CHECKING:
    import paramiko

logger = logging.getLogger(__name__)

_NETPLAN_PATH = "/etc/netplan/90-vcenter-static.yaml"
_MAC_RE = re.compile(r"[0-9a-fA-F]{2}(?::[0-9a-fA-F]{2}){5}")
_APPLY_TIMEOUT_S = 60.0  # write + generate + apply; netplan itself takes seconds

# One "path" line then one base64 line per file; any read error fails the whole capture.
_CAPTURE_SCRIPT = (
    "sudo sh -c 'test -d /etc/netplan || exit 1; for f in /etc/netplan/*.yaml; do "
    '[ -e "$f" ] || continue; echo "$f"; base64 -w0 "$f" || exit 1; echo; done\''
)


class NetworkingError(RuntimeError):
    """Raised when MAC/IP discovery, the NetBox reservation, or the guest netplan
    apply fails."""


@dataclass(frozen=True)
class NetworkingResult:
    """Outcome of a full static-IP promotion (NetBox reservation + guest apply)."""

    dry_run: bool
    vm: str
    ip: str
    mac: str
    prefix_len: int
    gateway: str
    netbox_applied: bool
    guest_applied: bool
    nameservers: tuple[str, ...] = ()
    rollback_path: str | None = None


def _discover_mac_ip(si: object, name: str) -> tuple[str, str]:
    """Return (mac, ip) for the VM's primary NIC from live vCenter guest info.

    Requires VMware Tools already reporting (i.e. onboard's readiness step already
    succeeded) -- raises NetworkingError if no NIC has both a MAC and an IPv4
    address yet.
    """
    content = si.RetrieveContent()  # type: ignore[attr-defined]
    vm = find_vm(content, name)
    if vm is None:
        raise NetworkingError(f"VM '{name}' not found in inventory.")
    nics = vm.guest.net or []  # type: ignore[attr-defined]
    for nic in nics:
        mac = getattr(nic, "macAddress", None)
        addresses = getattr(nic, "ipAddress", None) or []
        if not mac:
            continue
        for addr in addresses:
            try:
                if ipaddress.ip_address(addr).version == 4:
                    return str(mac), str(addr)
            except ValueError:
                continue
    raise NetworkingError(
        f"VM '{name}' reports no NIC with both a MAC and an IPv4 address "
        "(VMware Tools may not be running yet -- run vcenter.onboard first)."
    )


def _validate_network(
    mac: str, ip: str, prefix_len: int, gateway: str, nameservers: Sequence[str]
) -> tuple[str, tuple[str, ...]]:
    """Return the gateway and nameservers to write, or raise NetworkingError (PURE).

    Every value lands in the guest's netplan YAML; a wrong one cuts the guest off.
    """
    if not _MAC_RE.fullmatch(mac):
        raise NetworkingError(f"The guest reports {mac!r}, which is not a MAC address.")
    if not 1 <= prefix_len <= 30:
        raise NetworkingError(f"The prefix length must be 1-30, not {prefix_len}.")
    own = ipaddress.IPv4Address(ip)
    subnet = ipaddress.IPv4Network(f"{ip}/{prefix_len}", strict=False)
    try:
        router = ipaddress.IPv4Address(gateway)
    except ValueError as exc:
        raise NetworkingError(f"The gateway {gateway!r} is not an IPv4 address.") from exc
    reserved = (own, subnet.network_address, subnet.broadcast_address)
    if router not in subnet or router in reserved:
        raise NetworkingError(
            f"The gateway {router} is not another host's address inside {subnet} (the VM is {ip})."
        )
    if not nameservers:
        raise NetworkingError("At least one DNS server is required (--dns).")
    servers: list[str] = []
    for value in nameservers:
        try:
            server = ipaddress.IPv4Address(value)
        except ValueError as exc:
            raise NetworkingError(f"The DNS server {value!r} is not an IPv4 address.") from exc
        if server.is_loopback or server.is_unspecified or server.is_multicast:
            raise NetworkingError(f"The DNS server {server} is not a reachable server address.")
        servers.append(str(server))
    return str(router), tuple(servers)


def _capture_netplan(client: paramiko.SSHClient) -> dict[str, str]:
    """Read the guest's current netplan files as ``{path: content}``.

    Raises:
        ValueError: the read failed or its output is not the expected shape.
    """
    _, stdout, _ = exec_command(client, _CAPTURE_SCRIPT, timeout=20)
    text = stdout.read().decode("utf-8")
    if exit_status(stdout.channel, 20) != 0:
        raise ValueError("reading /etc/netplan failed")
    lines = text.split("\n")
    if lines.pop() != "" or len(lines) % 2:
        raise ValueError("reading /etc/netplan returned truncated output")
    return {
        path: base64.b64decode(blob, validate=True).decode("utf-8")
        for path, blob in zip(lines[::2], lines[1::2], strict=True)
    }


def _write_rollback(directory: Path, vm: str, payload: dict[str, object]) -> Path:
    """Atomically write the rollback JSON, mode 0600 (netplan files can hold secrets)."""
    directory.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", vm)
    path = directory / f"netplan-rollback-{safe}-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}.json"
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")  # created 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)  # already renamed away on success
    return path


def _apply_script(netplan_yaml: str, previous: str | None) -> str:
    """The guest script: write, check and apply the static netplan (PURE).

    Any failure puts :data:`_NETPLAN_PATH` back to *previous* (None: removes it), so a
    rejected config is not left for the next boot. Exits 0 applied, 1 failed and put
    back, 2 failed and not put back.
    """
    if previous is None:
        restore = f"sudo rm -f {_NETPLAN_PATH}"
    else:
        blob = base64.b64encode(previous.encode("utf-8")).decode("ascii")
        restore = f"echo '{blob}' | base64 -d | sudo tee {_NETPLAN_PATH} > /dev/null"
    return (
        f"cat <<'EOF' | sudo tee {_NETPLAN_PATH} > /dev/null && "
        f"sudo chmod 600 {_NETPLAN_PATH} && sudo netplan generate && sudo netplan apply && exit 0\n"
        f"{netplan_yaml}EOF\n"
        f"{restore} && exit 1\n"
        "exit 2"
    )


def _apply_static_netplan(
    host: str,
    mac: str,
    ip: str,
    prefix_len: int,
    gateway: str,
    *,
    nameservers: Sequence[str],
    ssh_user: str,
    key_path: Path,
    vm: str,
    rollback_dir: Path,
) -> Path:
    """SSH in, save the current netplan, then write and apply a static one.

    Returns the rollback artifact's path. Nothing changes in the guest unless that
    artifact was written first.
    """
    import paramiko

    client = paramiko.SSHClient()
    # Trust on first use: a new address is recorded, a changed key is refused. Key-auth
    # only -- no password ever traverses this session.
    try:
        load_known_hosts(client)
    except KnownHostsError as exc:
        raise NetworkingError(str(exc)) from exc
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())  # noqa: S507
    try:
        client.connect(
            hostname=host,
            username=ssh_user,
            key_filename=str(key_path),
            timeout=15,
            allow_agent=False,
            look_for_keys=False,
        )
    except paramiko.BadHostKeyException as exc:
        raise NetworkingError(changed_host_key_message(host)) from exc
    except (paramiko.SSHException, OSError) as exc:
        raise NetworkingError(f"Could not connect to {ssh_user}@{host}: {exc}") from exc

    netplan_yaml = (
        "network:\n"
        "  version: 2\n"
        "  ethernets:\n"
        "    eth-static:\n"
        f"      match:\n        macaddress: {mac}\n"
        f"      addresses: [{ip}/{prefix_len}]\n"
        f"      routes:\n        - to: default\n          via: {gateway}\n"
        f"      nameservers:\n        addresses: [{', '.join(nameservers)}]\n"
    )

    try:
        try:
            files = _capture_netplan(client)
            payload = {
                "vm": vm,
                "host": host,
                "mac": mac,
                "captured_utc": datetime.now(UTC).isoformat(),
                "added_file": _NETPLAN_PATH,
                "files": files,
            }
            rollback = _write_rollback(rollback_dir, vm, payload)
        except (paramiko.SSHException, OSError, ValueError) as exc:
            raise NetworkingError(
                f"Could not save the current netplan of {host} ({exc}); nothing was changed "
                "in the guest."
            ) from exc
        script = _apply_script(netplan_yaml, files.get(_NETPLAN_PATH))
        # Before the apply: a lost link must not take the path with it.
        logger.info("Previous netplan files of %s saved to %s; applying.", host, rollback)
        try:
            _, stdout, stderr = exec_command(client, script, timeout=20)
            status = exit_status(stdout.channel, _APPLY_TIMEOUT_S)
            if status == -1:
                raise paramiko.SSHException("the session ended without an exit status")
            error = stderr.read().decode("utf-8", "replace") if status != 0 else ""
        except (paramiko.SSHException, OSError) as exc:
            raise NetworkingError(
                f"netplan apply on {host} did not finish ({str(exc) or type(exc).__name__}); "
                "the guest may have the new or the previous config. The previous netplan files "
                f"are in {rollback}"
            ) from exc
        if status != 0:
            outcome = (
                f"{_NETPLAN_PATH} was put back as it was"
                if status == 1
                else f"{_NETPLAN_PATH} could NOT be put back; check it before the guest reboots"
            )
            raise NetworkingError(
                f"netplan apply on {host} failed: {error}; "
                f"{outcome}. The previous netplan files are in {rollback}"
            )
    finally:
        client.close()
    return rollback


def apply_static_ip(
    si: object,
    name: str,
    *,
    prefix_len: int,
    gateway: str,
    nameservers: Sequence[str],
    ssh_user: str = "devops",
    ssh_key: Path | None = None,
    submit: bool = False,
    rollback_dir: Path = Path("."),
) -> NetworkingResult:
    """Discover MAC/IP -> reserve in NetBox -> apply static netplan in the guest.

    submit=False (default): discovers the current MAC/IP and previews the NetBox
        reservation + netplan content; makes no NetBox request and no SSH connection.
    submit=True: reserves the IP in NetBox, then SSHes in, saves the current netplan
        files under *rollback_dir* and applies the static one.

    Raises:
        NetworkingError: MAC/IP discovery or input validation fails, or (submit only)
            the NetBox reservation, the rollback capture or the netplan apply fails.
    """
    mac, ip = _discover_mac_ip(si, name)
    gateway, servers = _validate_network(mac, ip, prefix_len, gateway, nameservers)

    if not submit:
        print(f"[DRY-RUN] discovered mac={mac} ip={ip} for '{name}'")
        print(f"[DRY-RUN] would reserve ip={ip} mac={mac} in NetBox")
        print(
            f"[DRY-RUN] would apply static netplan: {ip}/{prefix_len} via {gateway}, "
            f"DNS {', '.join(servers)}"
        )
        print(f"[DRY-RUN] would first save the current netplan under {rollback_dir}")
        return NetworkingResult(
            dry_run=True,
            vm=name,
            ip=ip,
            mac=mac,
            prefix_len=prefix_len,
            gateway=gateway,
            netbox_applied=False,
            guest_applied=False,
            nameservers=servers,
        )

    try:
        netbox.reserve(ip, mac, description=f"vcenter-toolkit: {name}")
    except netbox.NetboxError as exc:
        message = f"NetBox reservation for '{name}' ({ip}/{mac}) failed: {exc}"
        raise NetworkingError(message) from exc

    resolved_key = ssh_key or default_key_path()
    rollback = _apply_static_netplan(
        ip,
        mac,
        ip,
        prefix_len,
        gateway,
        nameservers=servers,
        ssh_user=ssh_user,
        key_path=resolved_key,
        vm=name,
        rollback_dir=rollback_dir,
    )

    return NetworkingResult(
        dry_run=False,
        vm=name,
        ip=ip,
        mac=mac,
        prefix_len=prefix_len,
        gateway=gateway,
        netbox_applied=True,
        guest_applied=True,
        nameservers=servers,
        rollback_path=str(rollback),
    )


def _main(argv: list[str] | None = None) -> int:
    from vcenter.config import load_env_config

    load_env_config()
    configure_logging()
    parser = argparse.ArgumentParser(
        prog="python -m vcenter.networking",
        description="Promote a VM's DHCP lease to a static NetBox reservation + guest "
        "static netplan, in one STAGE -> PAUSE -> SUBMIT sequence.",
    )
    parser.add_argument("--name", required=True, help="Name of the already-onboarded VM.")
    parser.add_argument("--prefix-len", type=int, default=24, help="Netmask prefix (default 24).")
    parser.add_argument("--gateway", required=True, help="Default gateway, e.g. 192.0.2.1")
    parser.add_argument(
        "--dns",
        action="append",
        required=True,
        metavar="IP",
        help="DNS server for the static config (repeat for more than one).",
    )
    parser.add_argument(
        "--rollback-dir",
        default=".",
        help="Where --submit saves the guest's previous netplan files (default: .).",
    )
    parser.add_argument("--ssh-user", default="devops")
    parser.add_argument("--ssh-key", default=None)
    parser.add_argument("--submit", action="store_true")
    add_role_flags(parser, default_role="ro")
    args = parser.parse_args(argv)

    role = resolve_role(args, "ro")
    submit = bool(getattr(args, "submit", False)) and not is_ro_preflight(args)
    if is_ro_preflight(args):
        print("[PREFLIGHT] read-only validation (role=ro, no mutation)")
    ssh_key = Path(args.ssh_key).expanduser() if args.ssh_key else None

    try:
        with vcenter_session(role=role) as si:
            result = apply_static_ip(
                si,
                args.name,
                prefix_len=args.prefix_len,
                gateway=args.gateway,
                nameservers=args.dns,
                ssh_user=args.ssh_user,
                ssh_key=ssh_key,
                submit=submit,
                rollback_dir=Path(args.rollback_dir).expanduser(),
            )
    except NetworkingError as exc:
        print(f"error: {exc}")
        return 1

    if not result.dry_run:
        print(f"Previous netplan files saved to {result.rollback_path}")
    print(
        "This toolkit does not update DHCP: if your DHCP server does not learn reservations "
        "from NetBox, keep this address out of its pool."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
