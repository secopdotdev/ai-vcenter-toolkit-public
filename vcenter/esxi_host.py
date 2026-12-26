# pyright: reportAttributeAccessIssue=false
# (pyVmomi 9.1 ships partial stubs: Datastore.Summary and friends are untyped.)
"""vcenter/esxi_host.py — ESXi-direct VM management (vCenter-bypass mode).

Use this module when vCenter (192.0.2.12) is unreachable. It authenticates
directly to the ESXi host (port 443) and operates on guest VMs via the
pyVmomi SOAP API without any vCenter SSO dependency.

Invocation
----------
Run each command under a secret manager that sets ESXI_PASSWORD (see Credentials).
Name the host with ``ESXI_HOST`` or ``--esxi-host``; there is no default:

  python -m vcenter.esxi_host list-vms
  python -m vcenter.esxi_host power --vm "vcenter-appliance" --action reset
  python -m vcenter.esxi_host power --vm "vcenter-appliance" --action reset --submit
  python -m vcenter.esxi_host screenshot \
      --vm "vcenter-appliance" --out /tmp/console.png --submit

Subcommands
-----------
  list-vms               List all VMs with name and power state.
  power                  Change a VM's power state (dry-run by default).
  screenshot             Capture a VM console screenshot to a local file (dry-run by default:
                         with --submit the host writes a PNG to the VM's datastore folder,
                         which is deleted after the download). --out must not exist yet.
  facts                  Read-only host facts as one JSON object, with optional
                         wipe guards (--require-all-off-on, --require-license-valid).
                         Exit 0 no guard unmet, 1 a guard unmet, 2 could not read.
  devices                SCSI LUNs and VMFS extents. --rescan is a host
                         change: it acts only with --submit; a dry run prints the plan.
  shutdown               Stop the guests, then shut the host down; suitable as the
                         shutdown command of a UPS monitor such as NUT (see
                         "Shutdown for NUT" below).

Credentials
-----------
Read from the environment only: ``ESXI_PASSWORD`` (``ESXI_USERNAME`` defaults to
``root``). Without it the run exits before any connection.
``ESXI_TLS_CA_FILE`` (see Shutdown for NUT for its form) is honoured by EVERY subcommand: set,
the host is verified against that one pinned certificate and a missing or unusable pin file
exits 2 before any connection. Unset, the run is refused (exit 2) unless
``ESXI_TLS_INSECURE=true`` opts out: the connection is then unverified and a warning says so.
``shutdown`` requires the pin; the opt-out does not apply to it.
One login attempt is made per process; a rejected login exits 2 with
``login rejected: stop, do not retry`` (ESXi locks after 5 failures for 900 s).

Shutdown for NUT
----------------
  python -m vcenter.esxi_host shutdown [--submit | --ro] [--vm-timeout SECONDS]
      [--overall-deadline SECONDS] [--stuck-vms {poweroff,abort}] [--json]

Dry-run by default (``--ro`` is the same explicit read-only preflight, mutually exclusive
with ``--submit``); JSON is always printed on stdout. ``--vm-timeout`` (default 25) is the
guest grace, finite and > 0; ``--overall-deadline`` (default vm-timeout + 45) is a hard
wall-clock limit for the whole run, finite and at least 40: a SIGALRM raises
``DeadlineExceeded`` (a BaseException), the session is closed and the outcome is
``unconfirmed``. The 120 s time budget and its defaults are the constants above
``shutdown_host``. Environment (the only credentials; no ``.env``):

  ESXI_USERNAME     a named non-root account (the ``shutdown-svc`` role: Host.Config.Maintenance
                    and VirtualMachine.Interact.PowerOff)
  ESXI_PASSWORD     its password
  ESXI_TLS_CA_FILE  a PEM file with exactly ONE certificate: the host's OWN leaf
                    certificate, captured from the host as it runs now; capture it again
                    after a reinstall or rename.
                    Do NOT pin the VMCA root or any CA: the pin is the sole trust anchor, and
                    a pinned CA is accepted AND trusts every certificate it ever issued.

Exit codes: 0 the dry-run plan has no blocker, or the shutdown was requested and the host
was seen going silent; 1 blocked, refused, aborted, unconfirmed or the hard deadline hit;
2 could not check (bad argument, missing or root username, no password, unusable pin file,
cannot connect, certificate not the pinned one, unreadable host); 3 login rejected (stop,
never retry: ESXi locks after 5 failures). ``requested`` means the host was seen going
silent (three probes of TCP 443), nothing less.

Safety note
-----------
No vcenter.safety guard is applied — this module exists specifically for the
failure mode in which the vCenter SSO infrastructure is unavailable. The
``--submit`` flag is the explicit operator approval gate for mutating operations.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import functools
import http.client
import json
import logging
import math
import os
import re
import signal
import socket
import ssl
import sys
import time
from collections import Counter
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, NoReturn, cast

import httpx
from pyVim.connect import Disconnect, SmartConnect
from pyVmomi import vim, vmodl

from vcenter.cli import configure_logging, emit
from vcenter.tasks import TaskError, TaskTimeout, run_task

logger = logging.getLogger(__name__)

_VALID_ACTIONS = ("on", "off", "reset", "shutdown", "reboot")
_DS_RE = re.compile(r"^\[(.+?)\]\s+(.+)$")


# ---------------------------------------------------------------------------
# Settings and credentials
# ---------------------------------------------------------------------------


# Budget for every socket operation of the session (see "Time budget" below).
SESSION_TIMEOUT: float = 5.0

_PIN_MAX_BYTES = 16 * 1024
_PIN_BLOCK_RE = re.compile(
    r"-----BEGIN CERTIFICATE-----\r?\n[A-Za-z0-9+/=\r\n]+?-----END CERTIFICATE-----\r?\n?"
)


@dataclass(frozen=True)
class EsxiSettings:
    host: str = ""
    port: int = 443
    tls_insecure: bool = False
    tls_ca_file: str | None = None
    connect_timeout: float | None = None


class LoginRejected(Exception):  # noqa: N818 — a stop signal, not a generic error
    """ESXi rejected the login. Never retry: ESXi locks after 5 failures."""


class CredentialMissing(ValueError):
    """No credential is available from the environment."""


class TlsRejected(ValueError):
    """The host certificate did not match the pinned certificate. Never retry."""


class PinFileInvalid(ValueError):
    """The pin file is missing, unreadable, or does not hold exactly one certificate."""


class TlsNotConfigured(PinFileInvalid):
    """No pin and no explicit opt-out: nothing may connect."""


def read_pin_pem(path: str) -> str:
    """Return the single certificate block of the pin file at ``path``.

    Raises ``PinFileInvalid`` unless the file (at most 16 KiB) holds exactly one
    ``-----BEGIN CERTIFICATE-----`` block and only whitespace outside it. A CA
    bundle, a certificate plus a key, or trailing junk is refused.
    """
    try:
        with open(path, "rb") as fh:
            raw = fh.read(_PIN_MAX_BYTES + 1)
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        raise PinFileInvalid(f"cannot read pin file: {reason}") from None
    if len(raw) > _PIN_MAX_BYTES:
        raise PinFileInvalid("pin file is larger than 16 KiB")
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        raise PinFileInvalid("pin file is not ASCII PEM") from None
    blocks = _PIN_BLOCK_RE.findall(text)
    if len(blocks) != 1:
        raise PinFileInvalid(f"pin file must hold exactly one certificate, found {len(blocks)}")
    if _PIN_BLOCK_RE.sub("", text).strip():
        raise PinFileInvalid("pin file holds something other than the one certificate")
    return blocks[0]


def _pinned_context(ca_file: str) -> ssl.SSLContext:
    """Verifying context whose only trust anchor is the single certificate in ``ca_file``."""
    pem = read_pin_pem(ca_file)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False  # the host is reached by IP; the pin is the identity
    ctx.verify_mode = ssl.CERT_REQUIRED
    # Partial chain lets the host's own leaf be the trust anchor; exactly one
    # certificate is the only safe anchor set.
    ctx.verify_flags |= ssl.VERIFY_X509_PARTIAL_CHAIN
    ctx.verify_flags &= ~ssl.VERIFY_X509_STRICT
    ctx.load_verify_locations(cadata=pem)
    return ctx


_PIN_MESSAGE = "ESXI_TLS_CA_FILE must name a readable file holding exactly one certificate"


def pinned_settings(
    base: EsxiSettings, env: Mapping[str, str], *, required: bool = False
) -> EsxiSettings:
    """``base`` with the TLS choice taken from ``env``.

    The one place that reads ``ESXI_TLS_CA_FILE`` (the pin) and ``ESXI_TLS_INSECURE`` (the
    opt-out), used by every subcommand (``shutdown`` passes ``required=True``, which the opt-out
    does not satisfy). With neither, ``base`` is unchanged and ``esxi_session`` refuses to
    connect. A pin that is set but unusable (missing, unreadable, not exactly one certificate)
    raises ``PinFileInvalid`` before any connection: verification fails closed. The path is
    never put in the message.
    """
    if env.get("ESXI_TLS_INSECURE", "").strip().lower() in ("1", "true", "yes", "on"):
        base = dataclasses.replace(base, tls_insecure=True)
    ca_file = env.get("ESXI_TLS_CA_FILE")
    if not ca_file:
        if required:
            raise PinFileInvalid(_PIN_MESSAGE)
        return base
    try:
        read_pin_pem(ca_file)
    except PinFileInvalid:
        raise PinFileInvalid(_PIN_MESSAGE) from None
    return dataclasses.replace(base, tls_ca_file=ca_file)


def _load_esxi_creds() -> tuple[str, str]:
    """Return the ESXi ``(username, password)`` from the environment.

    ``ESXI_USERNAME`` defaults to ``root``; without ``ESXI_PASSWORD`` raise
    ``CredentialMissing``. Never prints or logs either value.
    """
    env_password = os.environ.get("ESXI_PASSWORD")
    if not env_password:
        raise CredentialMissing(
            "no ESXI_PASSWORD in the environment: run under "
            "<secret-run with ESXI_PASSWORD> -- <command>"
        )
    return os.environ.get("ESXI_USERNAME") or "root", env_password


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------


@contextmanager
def esxi_session(settings: EsxiSettings | None = None) -> Generator[vim.ServiceInstance]:
    """Open a pyVmomi session to the ESXi host (not vCenter) and close it on exit.

    Without ``settings`` the host is ``ESXI_HOST``; an empty host raises ``ValueError``.
    With ``settings.tls_ca_file`` the connection verifies the host against that one
    pinned certificate; without it, ``settings.tls_insecure`` must opt out explicitly or
    ``TlsNotConfigured`` is raised. With ``settings.connect_timeout`` every socket operation of
    the session, including the first request, is bounded (the process-wide default
    timeout is set for the session and restored afterwards).
    """
    if settings is None:
        host = os.environ.get("ESXI_HOST", "")
        settings = pinned_settings(EsxiSettings(host=host), os.environ)
    if not settings.host.strip():
        raise ValueError("no ESXi host is set: set ESXI_HOST or name the host in the settings")
    if settings.tls_ca_file is None and not settings.tls_insecure:
        raise TlsNotConfigured(
            "no TLS pin is configured for the ESXi host: set ESXI_TLS_CA_FILE to the host's "
            "own certificate, or set ESXI_TLS_INSECURE=true to send the login without "
            "verifying the host"
        )
    username, password = _load_esxi_creds()
    if settings.tls_ca_file is not None:
        ctx = _pinned_context(settings.tls_ca_file)
    else:
        logger.warning(
            "TLS verification DISABLED (ESXI_TLS_INSECURE): the ESXi host certificate is NOT "
            "verified and the login is sent to whatever answers. Set ESXI_TLS_CA_FILE."
        )
        ctx = ssl._create_unverified_context()  # noqa: S323 — ESXi self-signed cert, explicit opt-in
    kwargs: dict[str, Any] = {}
    previous_timeout = socket.getdefaulttimeout()
    try:
        if settings.connect_timeout is not None:
            socket.setdefaulttimeout(settings.connect_timeout)
            kwargs["httpConnectionTimeout"] = settings.connect_timeout
        try:
            si = SmartConnect(
                host=settings.host,
                user=username,
                pwd=password,
                port=settings.port,
                sslContext=ctx,
                **kwargs,
            )
        except vim.fault.InvalidLogin:
            raise LoginRejected("login rejected: stop, do not retry") from None
        except ssl.SSLError:
            raise TlsRejected(
                "host certificate does not match ESXI_TLS_CA_FILE: no login was sent, do not retry"
            ) from None
        try:
            yield si
        finally:
            try:
                Disconnect(si)
            except Exception:  # noqa: BLE001 - a host that is shutting down cannot log out
                logger.debug("Disconnect failed", exc_info=True)
    finally:
        if settings.connect_timeout is not None:
            socket.setdefaulttimeout(previous_timeout)


# ---------------------------------------------------------------------------
# Data objects
# ---------------------------------------------------------------------------


@dataclass
class VmInfo:
    name: str
    power_state: str
    moref_id: str


@dataclass
class PowerResult:
    dry_run: bool
    name: str
    action: str
    previous_state: str
    changed: bool


@dataclass
class ScreenshotResult:
    dry_run: bool
    name: str
    datastore_path: str | None
    local_path: str
    datastore_file_deleted: bool | None


# ---------------------------------------------------------------------------
# Library functions (no print() — all output goes through _main)
# ---------------------------------------------------------------------------


def _find_vm(content: vim.ServiceInstanceContent, name: str) -> vim.VirtualMachine:
    """The VM named *name* on the ESXi host; ``ValueError`` if absent or not unique."""
    cv = content.viewManager.CreateContainerView(  # type: ignore[union-attr]
        content.rootFolder, [vim.VirtualMachine], True
    )
    try:
        matches = [vm for vm in cv.view if vm.name == name]
    finally:
        cv.Destroy()
    if not matches:
        raise ValueError(f"VM '{name}' not found on ESXi host")
    if len(matches) > 1:
        raise ValueError(
            f"{len(matches)} VMs are named '{name}' on the ESXi host; rename all but one."
        )
    return matches[0]  # type: ignore[return-value]


def list_vms(si: vim.ServiceInstance) -> list[VmInfo]:
    """Return all VMs on the ESXi host with their current power state."""
    content = si.RetrieveContent()
    cv = content.viewManager.CreateContainerView(  # type: ignore[union-attr]
        content.rootFolder, [vim.VirtualMachine], True
    )
    result: list[VmInfo] = []
    try:
        for vm in cv.view:
            try:
                runtime = vm.runtime
            except Exception:  # noqa: BLE001, S112 - skip an unreadable VM
                continue
            if runtime is None:
                continue
            vm_name: str = vm.name  # type: ignore[assignment]
            result.append(
                VmInfo(
                    name=vm_name,
                    power_state=str(runtime.powerState),
                    moref_id=vm._moId,  # type: ignore[attr-defined]
                )
            )
    finally:
        cv.Destroy()
    return result


def power(
    si: vim.ServiceInstance,
    name: str,
    action: str,
    *,
    submit: bool = False,
) -> PowerResult:
    """Change the power state of a VM on the ESXi host.

    Hard tasks (on, off, reset) go through pyVmomi tasks; soft guest operations
    (shutdown, reboot) call the guest API directly and require VMware Tools.
    Raises ``ValueError`` for an unknown VM, an invalid action, or a guest
    operation when VMware Tools is not running.
    """
    if action not in _VALID_ACTIONS:
        raise ValueError(f"invalid action '{action}' — valid: {', '.join(_VALID_ACTIONS)}")

    content = si.RetrieveContent()
    vm = _find_vm(content, name)
    prev = str(vm.runtime.powerState)

    # Idempotency: already in desired end state
    already_on = prev == "poweredOn"
    already_off = prev == "poweredOff"
    if (action == "on" and already_on) or (action == "off" and already_off):
        return PowerResult(
            dry_run=False,
            name=name,
            action=action,
            previous_state=prev,
            changed=False,
        )

    if not submit:
        return PowerResult(
            dry_run=True,
            name=name,
            action=action,
            previous_state=prev,
            changed=False,
        )

    # --- submit path ---
    try:
        if action == "on":
            run_task(vm.PowerOnVM_Task())  # type: ignore[attr-defined]
        elif action == "off":
            run_task(vm.PowerOffVM_Task())  # type: ignore[attr-defined]
        elif action == "reset":
            run_task(vm.ResetVM_Task())  # type: ignore[attr-defined]
        elif action == "shutdown":
            vm.ShutdownGuest()
        elif action == "reboot":
            vm.RebootGuest()
    except vim.fault.ToolsUnavailable:
        raise ValueError("VMware Tools not running — cannot perform guest operation") from None

    return PowerResult(
        dry_run=False,
        name=name,
        action=action,
        previous_state=prev,
        changed=True,
    )


def _download_datastore_file(settings: EsxiSettings, ds_path: str) -> bytes:
    """The bytes of ``[datastore] path`` from the ESXi datastore browser."""
    m = _DS_RE.match(ds_path)
    if not m:
        raise ValueError(f"unexpected datastore path format: {ds_path!r}")
    ds_name, file_path = m.group(1), m.group(2)

    url = f"https://{settings.host}/folder/{file_path}?dcPath=ha-datacenter&dsName={ds_name}"
    username, password = _load_esxi_creds()
    verify: ssl.SSLContext | bool = (
        _pinned_context(settings.tls_ca_file)
        if settings.tls_ca_file is not None
        else not settings.tls_insecure
    )
    with httpx.Client(verify=verify) as client:  # noqa: S501 — unverified only on the opt-out
        resp = client.get(url, auth=(username, password))
        resp.raise_for_status()
    return resp.content


def _delete_datastore_file(content: vim.ServiceInstanceContent, ds_path: str) -> bool:
    """Delete *ds_path* from its datastore; False (and a warning naming it) if it stays."""
    try:
        run_task(content.fileManager.DeleteDatastoreFile_Task(name=ds_path))  # type: ignore[union-attr]
    except Exception as exc:  # noqa: BLE001 - reported; must not hide a download error
        logger.warning("could not delete %s, remove it by hand: %s", ds_path, exc)
        return False
    return True


def screenshot(
    si: vim.ServiceInstance,
    settings: EsxiSettings,
    name: str,
    out_path: str,
    *,
    submit: bool = False,
) -> ScreenshotResult:
    """Capture the VM's console screenshot and save it to the new file *out_path*.

    Dry run unless ``submit``: the host writes the PNG into the VM's datastore folder. That
    file is deleted after the download, also when the download fails. Fetches ESXi
    credentials internally for the HTTP download. Raises ``ValueError`` if *out_path*
    exists (it is never overwritten) or the VM is unknown.
    """
    exists = f"{out_path} already exists; name a new --out file"
    if os.path.lexists(out_path):
        raise ValueError(exists)
    content = si.RetrieveContent()
    vm = _find_vm(content, name)
    if not submit:
        return ScreenshotResult(
            dry_run=True,
            name=name,
            datastore_path=None,
            local_path=out_path,
            datastore_file_deleted=None,
        )

    ds_path = str(run_task(vm.CreateScreenshot_Task()))  # type: ignore[attr-defined]
    try:
        image = _download_datastore_file(settings, ds_path)
    finally:
        deleted = _delete_datastore_file(content, ds_path)

    try:
        with open(out_path, "xb") as f:
            f.write(image)
    except FileExistsError:
        raise ValueError(exists) from None

    return ScreenshotResult(
        dry_run=False,
        name=name,
        datastore_path=ds_path,
        local_path=out_path,
        datastore_file_deleted=deleted,
    )


# ---------------------------------------------------------------------------
# facts (read-only)
# ---------------------------------------------------------------------------

# SCG advanced-option keys read back by ``facts``.
_SCG_OPTION_KEYS = (
    "Security.AccountLockFailures",
    "Security.AccountUnlockTime",
    "UserVars.ESXiShellTimeOut",
    "UserVars.ESXiShellInteractiveTimeOut",
    "UserVars.DcuiTimeOut",
    "Config.HostAgent.plugins.solo.enableMob",
    "DCUI.Access",
    "UserVars.ESXiVPsDisabledProtocols",
    "Security.PasswordQualityControl",
)
_EVAL_LICENSE_KEY = "00000-00000-00000-00000-00000"


def _is_eval(info: vim.LicenseManager.LicenseInfo) -> bool:
    return (
        info.licenseKey == _EVAL_LICENSE_KEY
        or str(info.editionKey).lower() == "eval"
        or "evaluation" in str(info.name).lower()
    )


def _one_license(info: vim.LicenseManager.LicenseInfo) -> dict[str, object]:
    """One licence row. ``expiry`` is the earliest ``expirationDate``, else ``None``.

    ``is_free`` is a conservative name/edition match (a Hypervisor or free
    edition), unverified against a live host: a false positive blocks, never passes.
    """
    label = f"{info.editionKey} {info.name}".lower()
    dates = [
        p.value
        for p in info.properties or []
        if p.key == "expirationDate" and isinstance(p.value, datetime.datetime)
    ]
    return {
        "name": str(info.name),
        "expiry": min(dates).isoformat() if dates else None,
        "is_evaluation": _is_eval(info),
        "is_free": "free" in label or "hypervisor" in label,
    }


def _license_rows(content: vim.ServiceInstanceContent) -> list[dict[str, object]]:
    """Every licence the host lists (empty when none is readable)."""
    return [_one_license(i) for i in content.licenseManager.licenses or []]  # type: ignore[union-attr]


def _shown_license(rows: list[dict[str, object]]) -> dict[str, object] | None:
    """The row reported as ``license``: the first non-evaluation one, else the first."""
    return next((r for r in rows if not r["is_evaluation"]), rows[0]) if rows else None


def _datastore_facts(ds: vim.Datastore) -> dict[str, object]:
    summary = ds.summary
    ds_type = str(summary.type)
    uuid: str | None = None
    vmfs = getattr(ds.info, "vmfs", None)
    if vmfs is not None:
        uuid = str(vmfs.uuid) if vmfs.uuid else None
        if vmfs.majorVersion:
            ds_type = f"VMFS-{vmfs.majorVersion}"
    return {
        "name": str(summary.name),
        "type": ds_type,
        "capacity": summary.capacity,
        "free": summary.freeSpace,
        "accessible": bool(summary.accessible),
        "uuid": uuid,
    }


_KNOWN_POWER_STATES = ("poweredOn", "poweredOff", "suspended")


def _vm_facts(vm: vim.VirtualMachine) -> dict[str, object]:
    """VM summary row. Anything unreadable is recorded, never dropped.

    ``power_state`` is ``"unknown"`` and ``datastores`` is ``None`` (``name`` is
    ``"unknown"``) when the property vanished or is unrecognised, so a guard can
    refuse to judge the VM.
    """

    def read(fn: Callable[[], Any], default: Any) -> Any:
        try:
            return fn()
        except vmodl.fault.ManagedObjectNotFound:
            return default

    state = read(lambda: str(vm.runtime.powerState), "unknown")
    raw_ds = read(lambda: vm.datastore, None)
    return {
        "name": read(lambda: str(vm.name), "unknown"),
        "vmid": str(vm._moId),
        "power_state": state if state in _KNOWN_POWER_STATES else "unknown",
        "datastores": (
            None if raw_ds is None else read(lambda: [str(d.name) for d in raw_ds], None)
        ),
    }


def _read_option(host: Any, key: str) -> object:
    try:
        values = host.configManager.advancedOption.QueryOptions(key)
    except vim.fault.InvalidName:
        return None
    return values[0].value if values else None


def _single_host(content: vim.ServiceInstanceContent) -> vim.HostSystem:
    """The one ``HostSystem`` of a standalone ESXi; ``ValueError`` unless there is exactly one."""
    cv = content.viewManager.CreateContainerView(  # type: ignore[union-attr]
        content.rootFolder, [vim.HostSystem], True
    )
    try:
        hosts = list(cv.view)
    finally:
        cv.Destroy()
    if len(hosts) != 1:
        raise ValueError(f"expected exactly one HostSystem, found {len(hosts)}")
    return cast("vim.HostSystem", hosts[0])


def facts(
    si: vim.ServiceInstance,
    *,
    require_all_off_on: str | None = None,
    require_license_valid: bool = False,
    now: datetime.datetime | None = None,
) -> dict[str, object]:
    """Read-only host facts plus the requested wipe guards (``unmet``).

    Raises ``ValueError`` when the host cannot be read. Unknown is never a pass:
    a guard that cannot prove its condition lists it in ``unmet``.
    """
    content = si.RetrieveContent()
    host: Any = _single_host(content)
    config = host.config
    if config is None:
        raise ValueError("host config is not readable")
    network = config.network
    access = host.configManager.hostAccessManager

    if host.datastore is None or host.vm is None:
        raise ValueError("host inventory (datastores/vms) is not readable")
    datastores = [_datastore_facts(d) for d in host.datastore]
    vms = [_vm_facts(v) for v in host.vm]
    license_rows = _license_rows(content)
    license_info = _shown_license(license_rows)

    unmet: list[str] = []
    if require_all_off_on is not None:
        if not any(d["name"] == require_all_off_on for d in datastores):
            unmet.append(f"datastore {require_all_off_on} not found")
        unknown = [
            f"{vm['name']} ({vm['vmid']})"
            for vm in vms
            if vm["power_state"] == "unknown" or vm["datastores"] is None
        ]
        if unknown:
            raise ValueError("cannot determine power state or datastores of: " + ", ".join(unknown))
        for vm in vms:
            names = cast("list[str]", vm["datastores"])
            on_it = require_all_off_on in names or not names
            if on_it and vm["power_state"] != "poweredOff":
                where = "" if names else " (datastores unknown)"
                unmet.append(
                    f"vm {vm['name']} is {vm['power_state']} on {require_all_off_on}{where}"
                )
    if require_license_valid:
        unmet.extend(_license_unmet(license_rows, now or datetime.datetime.now(datetime.UTC)))

    return {
        "build": str(content.about.build),
        "license": license_info,
        "licenses": license_rows,
        "datastores": datastores,
        "vms": vms,
        "pnics": [
            {
                "device": str(n.device),
                "mac": str(n.mac),
                "driver": str(n.driver),
                "speed_mb": n.linkSpeed.speedMb if n.linkSpeed else None,
            }
            for n in network.pnic or []
        ],
        "portgroups": [
            {"name": str(g.spec.name), "vlan": g.spec.vlanId} for g in network.portgroup or []
        ],
        "services": [
            {
                "key": str(s.key),
                "label": str(s.label),
                "running": bool(s.running),
                "policy": str(s.policy),
            }
            for s in (config.service.service if config.service else []) or []
        ],
        "ntp_servers": list(
            config.dateTimeInfo.ntpConfig.server or []
            if config.dateTimeInfo and config.dateTimeInfo.ntpConfig
            else []
        ),
        "dns_servers": list(network.dnsConfig.address or [] if network.dnsConfig else []),
        "lockdown_mode": str(access.lockdownMode),
        "exception_users": list(access.QueryLockdownExceptions() or []),
        "options": {k: _read_option(host, k) for k in _SCG_OPTION_KEYS},
        "unmet": unmet,
    }


def _license_unmet(rows: list[dict[str, object]], now: datetime.datetime) -> list[str]:
    """Reasons the licence guard fails (empty when valid).

    An ESXi host cannot say which listed key is assigned, so EVERY listed licence
    is judged: a valid second key never masks an expired evaluation or a free key.
    A non-evaluation key without an ``expirationDate`` is perpetual and valid; an
    evaluation needs a known, future expiry.
    """
    if not rows:
        return ["no license readable"]
    reasons: list[str] = []
    for lic in rows:
        name = lic["name"]
        if lic["is_free"]:
            reasons.append(f"free license ({name}): host API is read-only")
        expiry = lic["expiry"]
        if not isinstance(expiry, str):
            if lic["is_evaluation"]:
                reasons.append(f"evaluation expiry unknown ({name})")
            continue
        when = datetime.datetime.fromisoformat(expiry)
        if when.tzinfo is None:
            when = when.replace(tzinfo=datetime.UTC)
        if when <= now:
            kind = "evaluation" if lic["is_evaluation"] else "license"
            reasons.append(f"{kind} expired {expiry} ({name})")
    return reasons


# ---------------------------------------------------------------------------
# Storage: devices and datastore
# ---------------------------------------------------------------------------


def _volumes(storage: Any) -> list[tuple[Any, bool]]:
    """``(HostVmfsVolume, mounted)`` for every VMFS volume the host knows."""
    info = storage.fileSystemVolumeInfo
    if info is None:
        raise ValueError("host filesystem volume info is not readable")
    out: list[tuple[Any, bool]] = []
    for mount in info.mountInfo or []:
        vol = mount.volume
        if isinstance(vol, vim.host.VmfsVolume):
            mounted = bool(mount.mountInfo.mounted) if mount.mountInfo else True
            out.append((vol, mounted))
    return out


_RESCAN_CALLS = ("RescanAllHba", "RefreshStorageSystem")


def devices(si: vim.ServiceInstance, *, rescan: bool = False) -> dict[str, Any]:
    """SCSI LUNs and VMFS extents. ``rescan`` is the one side effect (the CLI gates it by
    ``--submit``)."""
    host: Any = _single_host(si.RetrieveContent())
    storage = host.configManager.storageSystem
    if rescan:
        storage.RescanAllHba()
        storage.RefreshStorageSystem()
    info = storage.storageDeviceInfo
    if info is None:
        raise ValueError("host storage device info is not readable")
    extents: dict[str, list[str]] = {}
    for vol, _mounted in _volumes(storage):
        extents[str(vol.name)] = [str(e.diskName) for e in vol.extent or []]
    in_vmfs = {n for names in extents.values() for n in names}
    luns: list[dict[str, Any]] = []
    for lun in info.scsiLun or []:
        if not isinstance(lun, vim.host.ScsiDisk):
            continue
        cap = lun.capacity
        luns.append(
            {
                "canonical_name": str(lun.canonicalName),
                "capacity_bytes": int(cap.block) * int(cap.blockSize),
                "vendor": str(lun.vendor).strip(),
                "model": str(lun.model).strip(),
                "in_use_by_vmfs": str(lun.canonicalName) in in_vmfs,
            }
        )
    datastore_names = sorted(str(v.name) for v, _m in _volumes(storage) if v.type == "VMFS")
    return {"luns": luns, "extents": extents, "datastore_names": datastore_names}


# ---------------------------------------------------------------------------
# Shutdown guards (pure: no pyVmomi types in or out)
# ---------------------------------------------------------------------------

HOST_PRIVILEGE = "Host.Config.Maintenance"
VM_PRIVILEGE = "VirtualMachine.Interact.PowerOff"
SHUTDOWN_PRIVILEGES: tuple[str, str] = (HOST_PRIVILEGE, VM_PRIVILEGE)

# Time budget (120 s). ASSUMED_UPS_RUNTIME is an example: measure your UPS under load and
# adjust. A default raised past the table fails
# ``test_default_budget_fits_the_assumed_ups_runtime``.
ASSUMED_UPS_RUNTIME: float = 120.0
TRIGGER_LATENCY: float = 15.0
HOST_POWEROFF_ALLOWANCE: float = 25.0
LOGIN_ALLOWANCE: float = 8.0
POWEROFF_PASS: float = 7.0
HOST_CALL_TIMEOUT: float = 5.0
CONFIRM_TIMEOUT: float = 15.0
RESERVE_PAD: float = 3.0
PYTHON_SLACK: float = 7.0
HOST_RESERVE: float = POWEROFF_PASS + HOST_CALL_TIMEOUT + CONFIRM_TIMEOUT + RESERVE_PAD
DEADLINE_SLACK: float = LOGIN_ALLOWANCE + HOST_RESERVE + PYTHON_SLACK
MIN_DEADLINE: float = LOGIN_ALLOWANCE + HOST_RESERVE + 2
DEFAULT_VM_TIMEOUT: float = 25.0

_BAD_CONNECTION_STATES = ("disconnected", "notResponding")
_KNOWN_VM_POWER_STATES = ("poweredOn", "poweredOff", "suspended")
_SHUTDOWN_OK_OUTCOMES = ("planned", "requested")


def shutdown_account_ok(username: str | None) -> bool:
    """True only for a named, non-root account (the unattended caller must not be root)."""
    if username is None:
        return False
    name = username.strip().lower()
    return bool(name) and name != "root"


def missing_privileges(granted: set[str] | None, needed: Sequence[str]) -> list[str]:
    """The ``needed`` privileges not in ``granted``; ``None`` (unreadable) means all are missing."""
    if granted is None:
        return list(needed)
    return [p for p in needed if p not in granted]


def shutdown_blockers(
    *,
    submit: bool,
    supported: bool | None,
    connection_state: str | None,
    missing: Sequence[str],
    vms: Sequence[Mapping[str, object]],
    stuck_vms: str,
) -> tuple[list[str], list[str]]:
    """Return ``(blockers, warnings)`` for a shutdown plan.

    Dry-run (``submit=False``): every unknown or missing condition is a blocker, so a drifted
    host is noticed (fail-safe). ``submit=True`` is the emergency direction (the UPS
    already decided): unknown or missing conditions keep their text but become warnings, and
    the host shutdown is still attempted. The only hard stops under ``submit`` are a host
    known not to be connected and the operator's own ``abort`` policy for a VM without Tools.
    Order: host-level, privileges, then VMs in input order.
    """
    blockers: list[str] = []
    warnings: list[str] = []
    soft = warnings if submit else blockers

    if supported is not True:
        soft.append("host shutdown not supported or unknown (capability.shutdownSupported)")
    if connection_state in _BAD_CONNECTION_STATES:
        blockers.append(f"host connection state is {connection_state}")
    elif connection_state is None:
        soft.append("host connection state is unknown")
    elif connection_state != "connected":
        soft.append(f"host connection state is {connection_state}")
    for label in missing:
        soft.append(f"missing privilege {label}")
    for vm in vms:
        name = vm.get("name")
        state = vm.get("power_state")
        if state not in _KNOWN_VM_POWER_STATES:
            soft.append(f"vm {name} power state unknown")
        elif state == "poweredOn" and vm.get("tools") != "running":
            no_tools = f"vm {name} has no running VMware Tools"
            if stuck_vms == "poweroff":
                warnings.append(f"{no_tools}: it will be powered off hard")
            elif stuck_vms == "abort":
                blockers.append(f"{no_tools} and stuck_vms is abort")
            else:
                # An unrecognised policy is not the operator's explicit "abort": it blocks in
                # dry-run and only warns under submit (the emergency direction).
                soft.append(f"{no_tools} and stuck_vms is unrecognised ({stuck_vms!r})")
    return blockers, warnings


def shutdown_exit_code(outcome: str) -> int:
    """0 only for ``planned`` and ``requested``; any other string, known or not, is 1."""
    return 0 if outcome in _SHUTDOWN_OK_OUTCOMES else 1


def confirm_host_down(
    host_answers: Callable[[], bool],
    *,
    timeout: float,
    interval: float = 2.0,
    consecutive: int = 3,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> bool:
    """True once ``host_answers()`` is False ``consecutive`` times in a row, within ``timeout``.

    The host going silent is the only proof a shutdown worked. A probe that raises counts as
    "still answers" (never a false confirm) and resets the run. ``BaseException`` (the hard
    deadline) is not caught. Only an explicit ``False`` is silence: any other return value
    (``None`` from a probe that forgot to return) counts as "still answers". A non-finite or
    negative ``timeout`` or ``interval`` raises ``ValueError`` before any probe (a NaN or
    infinite timeout would never end while the host answers).
    """
    if not (math.isfinite(timeout) and timeout >= 0 and math.isfinite(interval) and interval >= 0):
        raise ValueError(f"timeout and interval must be finite and >= 0, got {timeout}, {interval}")
    start = monotonic()
    silent = 0
    while True:
        try:
            answering = host_answers() is not False
        except Exception:  # noqa: BLE001 - a failed probe is not proof of silence
            answering = True
        if answering:
            silent = 0
        else:
            silent += 1
            if silent >= consecutive:
                return True
        if monotonic() - start >= timeout:
            return False
        sleep(interval)


# ---------------------------------------------------------------------------
# shutdown_host orchestration
# ---------------------------------------------------------------------------

# A link error: the connection to hostd is gone or slow, so further VM work is pointless. A
# BaseException (the hard deadline) is never in this tuple and is never caught below.
_LINK_ERRORS = (
    OSError,
    http.client.HTTPException,
    vmodl.fault.HostCommunication,
    vmodl.fault.HostNotConnected,
)
# hostd answered authoritatively that it will not shut down: never retried.
_REFUSALS = (vim.fault.InvalidState, vim.fault.NoPermission, vmodl.fault.NotSupported)
_TOOLS_RUNNING = ("guestToolsRunning", "guestToolsExecutingScripts")
_STOPPED_STATES = ("poweredOff", "suspended")
_CONFIRM_INTERVAL = 2.0
# The longest one ``host_answers`` probe may block. It is the default of ``tcp_answers``;
# keep the two equal. ``confirm_host_down`` can run ``timeout + interval + this``.
_PROBE_TIMEOUT = 3.0
_LOOK_CAP = 2.0  # the one look at the powered-off VMs, inside POWEROFF_PASS
_SLOW_READ = 1.0  # a failed read this slow is a hung connection, not a transient fault
_UNREADABLE_VM_LIST = "<VM list unreadable>"


def _tools_state(vm: vim.VirtualMachine) -> str:
    """``running`` (Tools running or executing scripts), ``not-running`` or ``unknown``."""
    try:
        status = str(vm.guest.toolsRunningStatus)  # type: ignore[attr-defined]
    except vmodl.fault.ManagedObjectNotFound:
        return "unknown"
    if status in _TOOLS_RUNNING:
        return "running"
    if status == "guestToolsNotRunning":
        return "not-running"
    return "unknown"


def granted_privileges(content: vim.ServiceInstanceContent, entity: Any) -> set[str] | None:
    """Union of the privileges of the session's ``effectiveRole`` ids on ``entity``.

    ``None`` means unknown: no or empty ``effectiveRole``, a role id the ``roleList`` does not
    know, or an unreadable property. A link error (``OSError``, ``HTTPException``, hostd
    communication faults) propagates: the connection is gone, which is not "no privilege".
    """
    try:
        ids = list(entity.effectiveRole or [])
        if not ids:
            return None
        roles = {role.roleId: role for role in content.authorizationManager.roleList}  # type: ignore[union-attr]
        granted: set[str] = set()
        for role_id in ids:
            role = roles.get(role_id)
            if role is None:
                return None
            granted.update(str(p) for p in role.privilege or [])
        return granted
    except _LINK_ERRORS:
        raise
    except Exception:  # noqa: BLE001 - unreadable privileges are None, which blocks
        return None


class _Reads:
    """Reads that fall back to a default.

    A link error that took ``_SLOW_READ`` seconds or more (a socket timeout: hostd is hung) or
    the third in a row stops all further reads, so a hung hostd costs one socket timeout. A fast
    link error followed by a good read (a transient fault on one property) does not.
    """

    def __init__(self, monotonic: Callable[[], float]) -> None:
        self.monotonic = monotonic
        self.link_down = False
        self.fast_failures = 0

    def __call__(self, fn: Callable[[], Any], default: Any) -> Any:
        if self.link_down:
            return default
        began = self.monotonic()
        try:
            value = fn()
        except _LINK_ERRORS:
            self.fast_failures += 1
            if self.monotonic() - began >= _SLOW_READ or self.fast_failures >= 3:
                self.link_down = True
            return default
        except Exception:  # noqa: BLE001 - any other read fault yields the default
            return default
        self.fast_failures = 0
        return value


def _read_vm_objects(host: Any) -> list[Any] | None:
    """``host.vm`` as a list, or ``None`` when it cannot be read or is not a list of VMs.

    ``None`` is NOT an empty list: an empty list says "no VMs", ``None`` says "unknown".
    """
    try:
        raw = host.vm
        if raw is None or isinstance(raw, str | bytes | Mapping):
            return None
        return list(raw)
    except Exception:  # noqa: BLE001 - an unreadable VM list is None, which blocks
        return None


def _vm_row(vm: Any, reads: _Reads) -> dict[str, object]:
    facts = reads(lambda: _vm_facts(vm), None)
    if facts is None:
        # One bad property (a datastore, a transient fault) must not blank the name and state.
        state = reads(lambda: str(vm.runtime.powerState), "unknown")
        facts = {
            "name": reads(lambda: str(vm.name), "unknown"),
            "vmid": reads(lambda: str(vm._moId), "unknown"),
            "power_state": state if state in _KNOWN_POWER_STATES else "unknown",
            "datastores": None,
        }
    return {**facts, "tools": reads(lambda: _tools_state(vm), "unknown")}


def _exc_name(exc: BaseException) -> str:
    """Class name without the module path (pyVmomi faults are named ``vim.fault.X``)."""
    return type(exc).__name__.rsplit(".", 1)[-1]


def _fault_text(exc: BaseException) -> str:
    detail = getattr(exc, "msg", None) or str(exc)
    return f"{_exc_name(exc)}: {detail}"[:200]


@dataclass
class _Entry:
    name: str
    vm: Any
    tools: str
    tried_off: bool = False


class _VmWork:
    """Guest shutdowns, the bounded wait and the hard power-off pass for the powered-on VMs.

    Every VM call has its own ``try``: one VM faulting never stops the others. A link error
    stops all VM work (``link_lost``). ``live`` holds the VMs believed still on. Nothing here
    starts a call or a read after ``wait_end`` (issuing and polling) or ``end`` (the power-off
    pass and its look): ``end`` is ``deadline_at - HOST_RESERVE``, so the host request starts
    with at least ``HOST_RESERVE`` left, save for one call in flight.
    """

    def __init__(
        self,
        entries: list[_Entry],
        *,
        abort: bool,
        wait_end: float,
        end: float,
        sleep: Callable[[float], None],
        monotonic: Callable[[], float],
    ) -> None:
        self.live = list(entries)
        self.abort = abort
        self.wait_end = wait_end
        self.end = end
        self.sleep = sleep
        self.monotonic = monotonic
        self.stopped_guest: list[str] = []
        self.powered_off: list[str] = []
        self.errors: dict[str, str] = {}
        self.warnings: list[str] = []
        self.link_lost = False
        self.awaiting: list[_Entry] = []
        self.rest: list[_Entry] = []

    def _gone(self, entry: _Entry) -> None:
        self.errors[entry.name] = "ManagedObjectNotFound"
        if entry in self.live:
            self.live.remove(entry)

    def _fail(self, entry: _Entry, exc: Exception) -> None:
        self.errors[entry.name] = _exc_name(exc)

    def hard_off(self, entry: _Entry) -> None:
        """Issue ``PowerOffVM_Task`` and do not wait for it."""
        entry.tried_off = True
        try:
            entry.vm.PowerOffVM_Task()
        except vmodl.fault.ManagedObjectNotFound:
            self._gone(entry)
        except _LINK_ERRORS:
            self.link_lost = True
        except Exception as exc:  # noqa: BLE001 - one VM must not stop the host shutdown
            self._fail(entry, exc)
        else:
            self.powered_off.append(entry.name)

    def start(self) -> None:
        for entry in list(self.live):
            if self.link_lost or self.monotonic() >= self.wait_end:
                self.rest.append(entry)  # no call: judged (and maybe skipped) in the pass
                continue
            # "unknown" Tools (an unreadable property) still gets the clean attempt: a failed read
            # must never turn a guest shutdown into a hard power-off. ToolsUnavailable and
            # InvalidState fall through to the no-Tools path below.
            if entry.tools in ("running", "unknown"):
                try:
                    entry.vm.ShutdownGuest()
                except (vim.fault.ToolsUnavailable, vim.fault.InvalidState):
                    pass  # handled as without Tools, below
                except vim.fault.TaskInProgress:
                    self.stopped_guest.append(entry.name)
                    self.awaiting.append(entry)
                    continue
                except vmodl.fault.ManagedObjectNotFound:
                    self._gone(entry)
                    continue
                except _LINK_ERRORS:
                    self.link_lost = True
                    self.rest.append(entry)
                    continue
                except Exception as exc:  # noqa: BLE001 - one VM must not stop the rest
                    self._fail(entry, exc)
                    self.rest.append(entry)
                    continue
                else:
                    self.stopped_guest.append(entry.name)
                    self.awaiting.append(entry)
                    continue
            # Without Tools. ``abort`` never powers off: the VM is judged after the wait.
            if self.abort:
                self.rest.append(entry)
            else:
                self.hard_off(entry)

    def is_on(self, entry: _Entry) -> bool:
        """Read one VM's power state and update ``live``; unreadable counts as still on."""
        if self.link_lost:
            return True
        try:
            state = str(entry.vm.runtime.powerState)
        except vmodl.fault.ManagedObjectNotFound:
            self._gone(entry)
            return False
        except _LINK_ERRORS:
            self.link_lost = True
            return True
        except Exception:  # noqa: BLE001 - unreadable state counts as still running
            return True
        if state in _STOPPED_STATES:
            if entry in self.live:
                self.live.remove(entry)
            return False
        return True

    def poll(self, entries: list[_Entry], limit: float, *, at_edge: bool = False) -> list[_Entry]:
        """Entries still on; reads stop at ``limit`` and the unread ones count as still on.

        ``at_edge`` lets a read start exactly at ``limit`` (the last poll of the wait, which
        starts at ``wait_end`` after its sleep).
        """
        out: list[_Entry] = []
        for index, entry in enumerate(entries):
            now = self.monotonic()
            if now > limit or (now == limit and not at_edge):
                out.extend(entries[index:])
                break
            if self.is_on(entry):
                out.append(entry)
        return out

    def wait(self, poll_interval: float) -> None:
        while self.awaiting and not self.link_lost:
            remaining = self.wait_end - self.monotonic()
            if remaining <= 0:
                break
            self.sleep(min(poll_interval, remaining))
            self.awaiting = self.poll(self.awaiting, self.wait_end, at_edge=True)

    def stragglers(self) -> list[_Entry]:
        """VMs still on. The ``awaiting`` ones were read by the last poll; ``rest`` is read now."""
        waited = [e for e in self.awaiting if e in self.live and not e.tried_off]
        unread = [e for e in self.rest if e in self.live and not e.tried_off]
        return waited + self.poll(unread, self.end)

    def power_off_pass(self, stragglers: list[_Entry]) -> None:
        """Hard power-off of the rest, none awaited; capped by ``POWEROFF_PASS`` and ``end``."""
        start = self.monotonic()
        cap_end = min(start + POWEROFF_PASS - _LOOK_CAP, self.end - _LOOK_CAP)
        over_budget: list[str] = []
        link_lost: list[str] = []
        for entry in stragglers:
            if self.link_lost:
                link_lost.append(entry.name)
            elif self.monotonic() >= cap_end:
                over_budget.append(entry.name)
            else:
                self.hard_off(entry)
        tail = " (the forced host shutdown stops them)"
        if over_budget:
            self.warnings.append(
                "power-off pass budget reached: skipped " + ", ".join(over_budget) + tail
            )
        if link_lost:
            self.warnings.append(
                "link to the host lost: not powered off: " + ", ".join(link_lost) + tail
            )

    def look(self) -> None:
        """One look at the VMs that were powered off, at most ``_LOOK_CAP`` seconds."""
        limit = min(self.monotonic() + _LOOK_CAP, self.end)
        self.poll([e for e in self.live if e.tried_off], limit)


def _call_host_shutdown(
    host: Any,
    *,
    task_timeout: float,
    sleep: Callable[[float], None],
    monotonic: Callable[[], float],
) -> tuple[str, str]:
    """One ``ShutdownHost_Task(force=True)``: ``("refused", text)`` or ``("maybe", note)``.

    ``maybe`` means the request may have reached hostd (a reset or a timeout does not say
    whether it was sent): the caller watches the host. Nothing here is a success claim.
    """
    try:
        task = host.ShutdownHost_Task(force=True)
    except _REFUSALS as exc:
        return "refused", _fault_text(exc)
    except Exception as exc:  # noqa: BLE001 - unknown outcome: the caller watches the host
        return "maybe", f"ShutdownHost_Task ended with {_exc_name(exc)}"
    try:
        run_task(task, timeout=task_timeout, poll_interval=1.0, sleep=sleep, monotonic=monotonic)
    except TaskError as exc:  # before the link tuple: it is a RuntimeError, not a link error
        return "refused", _fault_text(exc)
    except TaskTimeout:  # before the link tuple: TaskTimeout is an OSError
        return "maybe", "the shutdown task was still running at its timeout"
    except _REFUSALS as exc:
        return "refused", _fault_text(exc)
    except Exception as exc:  # noqa: BLE001 - the link tuple, or anything unknown
        return "maybe", f"the shutdown task wait ended with {_exc_name(exc)}"
    return "maybe", ""


def _finite(name: str, value: float, *, positive: bool = False) -> None:
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be finite and {'> 0' if positive else '>= 0'}, got {value}")


def shutdown_host(
    si: vim.ServiceInstance,
    *,
    submit: bool,
    host_answers: Callable[[], bool],
    vm_timeout: float = DEFAULT_VM_TIMEOUT,
    deadline_at: float | None = None,
    poll_interval: float = 2.0,
    stuck_vms: str = "poweroff",
    confirm_timeout: float = CONFIRM_TIMEOUT,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
) -> dict[str, object]:
    """Stop the guests, then ask the ESXi host to power off, inside the time budget.

    Dry-run (``submit=False``) reads and plans; every unknown or missing condition is a blocker.
    ``submit=True`` is the emergency direction: unknown preconditions are warnings and the host
    shutdown is still attempted; only a host known not to be connected and the operator's own
    ``abort`` policy stop it. ``requested`` is claimed only after ``confirm_host_down`` saw the
    host go silent. ``deadline_at`` is an absolute ``monotonic()`` value (``None`` means
    ``monotonic() + vm_timeout + DEADLINE_SLACK``). A non-finite or negative budget raises
    ``ValueError`` before any call. A ``BaseException`` (the hard deadline) is never caught.
    Only ``stuck_vms == "abort"`` stops a stuck VM from being powered off; any other value
    (``poweroff``, or one the guard reported as unrecognised) powers it off.
    """
    start = monotonic()
    _finite("vm_timeout", vm_timeout)
    _finite("poll_interval", poll_interval, positive=True)
    _finite("confirm_timeout", confirm_timeout)
    if deadline_at is None:
        deadline_at = start + vm_timeout + DEADLINE_SLACK
    elif not math.isfinite(deadline_at):
        raise ValueError(f"deadline_at must be finite, got {deadline_at}")

    content = si.RetrieveContent()
    host: Any = _single_host(content)
    reads = _Reads(monotonic)

    supported_raw = reads(lambda: host.capability.shutdownSupported, None)
    supported = supported_raw if isinstance(supported_raw, bool) else None
    state_raw = reads(lambda: host.runtime.connectionState, None)
    connection_state = None if state_raw is None else str(state_raw)
    maint_raw = reads(lambda: host.runtime.inMaintenanceMode, None)
    in_maintenance = maint_raw if isinstance(maint_raw, bool) else None

    missing: list[str] = []
    host_granted = reads(lambda: granted_privileges(content, host), None)
    missing.extend(f"{p} on host" for p in missing_privileges(host_granted, [HOST_PRIVILEGE]))

    vm_objects = reads(lambda: _read_vm_objects(host), None)
    rows: list[dict[str, object]] = []
    entries: list[_Entry] = []
    if vm_objects is None:
        # An unreadable VM list is "unknown", never an empty list: the guards see one VM whose
        # state is unknown, which blocks a dry-run and only warns under submit.
        rows.append({"name": _UNREADABLE_VM_LIST, "power_state": "unknown", "tools": "unknown"})
    else:
        rows = [_vm_row(vm, reads) for vm in vm_objects]
        seen = Counter(str(row["name"]) for row in rows)
        for vm, row in zip(vm_objects, rows, strict=True):
            state = row["power_state"]
            # Two VMs may share a name (every unreadable one is "unknown"): the moid keeps the
            # per-VM keys of the result apart.
            name = str(row["name"])
            label = name if seen[name] == 1 and name != "unknown" else f"{name} ({row['vmid']})"
            if state == "poweredOn":
                vm_granted = reads(lambda vm=vm: granted_privileges(content, vm), None)
                lacking = missing_privileges(vm_granted, [VM_PRIVILEGE])
                missing.extend(f"{p} on vm {label}" for p in lacking)
            if state in ("poweredOn", "unknown"):
                entries.append(_Entry(label, vm, str(row["tools"])))

    blockers, warnings = shutdown_blockers(
        submit=submit,
        supported=supported,
        connection_state=connection_state,
        missing=missing,
        vms=rows,
        stuck_vms=stuck_vms,
    )

    result: dict[str, object] = {
        "dry_run": not submit,
        "outcome": "planned",
        "shutdown_supported": supported,
        "connection_state": connection_state,
        "in_maintenance_mode": in_maintenance,
        "missing_privileges": missing,
        "vms": rows,
        "blocked": blockers,
        "warnings": warnings,
        "stopped_guest": [],
        "powered_off": [],
        "still_on": [],
        "errors": {},
        "host_attempts": 0,
        "host_confirmed_down": False,
        "elapsed": 0.0,
    }

    def finish(outcome: str) -> dict[str, object]:
        result["outcome"] = outcome
        result["elapsed"] = monotonic() - start
        return result

    if not submit:
        return finish("blocked" if blockers else "planned")
    if blockers:
        return finish("blocked")

    # ---- submit: guests first ----
    guest_end = deadline_at - HOST_RESERVE
    wait_end = min(monotonic() + vm_timeout, guest_end)
    work = _VmWork(
        entries,
        abort=stuck_vms == "abort",
        wait_end=wait_end,
        end=guest_end,
        sleep=sleep,
        monotonic=monotonic,
    )
    if entries and wait_end <= monotonic():
        warnings.append("no time left for guest shutdowns: the forced host shutdown stops them")
    elif entries:
        work.start()
        work.wait(poll_interval)
        stragglers = work.stragglers()
        if stragglers and work.abort:
            result["still_on"] = [e.name for e in work.live]
            result["stopped_guest"] = work.stopped_guest
            result["errors"] = work.errors
            warnings.extend(work.warnings)
            warnings.append("stuck_vms is abort: a VM is still on, the host was not touched")
            return finish("aborted")
        if stragglers:
            work.power_off_pass(stragglers)
        work.look()
    result["stopped_guest"] = work.stopped_guest
    result["powered_off"] = work.powered_off
    result["still_on"] = [e.name for e in work.live]
    result["errors"] = work.errors
    warnings.extend(work.warnings)

    # ---- then the host ----
    attempts = 0
    confirmed = False
    outcome = "unconfirmed"
    while True:
        attempts += 1
        left = deadline_at - monotonic()
        kind, note = _call_host_shutdown(
            host,
            task_timeout=max(0.0, min(HOST_CALL_TIMEOUT, left - 1.0)),
            sleep=sleep,
            monotonic=monotonic,
        )
        result["host_attempts"] = attempts
        if kind == "refused":
            blockers.append(f"host refused the shutdown request: {note}")
            outcome = "refused"
            break
        if note:
            warnings.append(note)
        # confirm_host_down can run timeout + interval + one probe: that must fit in the time left.
        budget = deadline_at - monotonic() - _CONFIRM_INTERVAL - _PROBE_TIMEOUT
        if budget < 0:
            warnings.append("no time left to observe the host go down: not claimed as requested")
        elif confirm_host_down(
            host_answers,
            timeout=min(confirm_timeout, budget),
            interval=_CONFIRM_INTERVAL,
            sleep=sleep,
            monotonic=monotonic,
        ):
            confirmed = True
            outcome = "requested"
            break
        if attempts >= 2 or deadline_at - monotonic() < HOST_CALL_TIMEOUT + 6:
            warnings.append(
                f"the host kept answering after {attempts} shutdown request(s) or no time is left "
                "to retry: not claimed as requested"
            )
            break
    result["host_confirmed_down"] = confirmed
    return finish(outcome)


# ---------------------------------------------------------------------------
# shutdown subcommand: hard deadline, host probe, settings
# ---------------------------------------------------------------------------


class DeadlineExceeded(BaseException):  # noqa: N818 — a BaseException so no ``except Exception`` can swallow it
    """The overall wall-clock deadline of the shutdown run was reached."""


def with_hard_deadline[T](seconds: float, fn: Callable[[], T]) -> T:
    """Run ``fn()`` with a hard wall-clock deadline of ``seconds`` (main thread, Unix only).

    Arms ``signal.setitimer(ITIMER_REAL, seconds)`` with a ``SIGALRM`` handler that raises
    ``DeadlineExceeded``: it interrupts a blocked socket read that has no timeout of its
    own. The timer is disarmed and the previous handler restored in a ``finally``, so
    nothing is left armed. ``seconds`` must be finite and > 0 (``setitimer(0)`` would
    DISARM, i.e. no deadline) and small enough to arm; otherwise ``ValueError`` is raised
    before ``fn`` runs.
    """
    if not (math.isfinite(seconds) and seconds > 0):
        raise ValueError(f"deadline must be finite and > 0 seconds, got {seconds}")

    def on_alarm(_signum: int, _frame: object) -> None:
        raise DeadlineExceeded(f"deadline of {seconds:g} s reached")

    previous = signal.signal(signal.SIGALRM, on_alarm)
    try:
        try:
            signal.setitimer(signal.ITIMER_REAL, seconds)
        except OverflowError:
            raise ValueError(f"deadline of {seconds:g} s is too large to arm") from None
        return fn()
    finally:
        # Disarm first, so a stray alarm can never reach the restored (default) handler.
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous if previous is not None else signal.SIG_DFL)


def tcp_answers(host: str, port: int, timeout: float = _PROBE_TIMEOUT) -> bool:
    """True iff a TCP connection to ``host:port`` succeeds within ``timeout``; ``OSError`` is False.

    The default equals ``_PROBE_TIMEOUT``: ``shutdown_host`` budgets one probe at that long.
    """
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def shutdown_settings(base: EsxiSettings, env: Mapping[str, str]) -> EsxiSettings:
    """Settings for the unattended ``shutdown`` command, from ``env`` (callers pass ``os.environ``).

    Needs a named non-root ``ESXI_USERNAME``, an ``ESXI_PASSWORD`` and an ``ESXI_TLS_CA_FILE``
    naming a readable file with exactly one certificate (the host's own leaf). Raises
    ``ValueError`` otherwise, before any connection. The result bounds
    every socket operation by ``SESSION_TIMEOUT``. No value from ``env`` is put in a message.
    """
    if not shutdown_account_ok(env.get("ESXI_USERNAME")):
        raise ValueError("ESXI_USERNAME must be set to a non-root account for shutdown")
    if not env.get("ESXI_PASSWORD"):
        raise ValueError("ESXI_PASSWORD is not set")
    pinned = pinned_settings(base, env, required=True)
    return dataclasses.replace(pinned, connect_timeout=SESSION_TIMEOUT)


def _run_shutdown(
    settings: EsxiSettings, *, submit: bool, vm_timeout: float, deadline: float, stuck_vms: str
) -> dict[str, object]:
    """Session plus ``shutdown_host`` inside the hard deadline; the result, or ``unconfirmed``.

    ``DeadlineExceeded`` is caught OUTSIDE the session, so ``Disconnect`` has already run.
    Any ``OSError`` that escapes is reported as a ``ValueError`` (exit 2, could not check).
    """
    deadline_at = time.monotonic() + deadline
    obtained: list[dict[str, object]] = []

    def body() -> dict[str, object]:
        with esxi_session(settings) as si:
            obtained.append(
                shutdown_host(
                    si,
                    submit=submit,
                    host_answers=functools.partial(tcp_answers, settings.host, settings.port),
                    vm_timeout=vm_timeout,
                    deadline_at=deadline_at,
                    stuck_vms=stuck_vms,
                )
            )
        return obtained[0]

    try:
        return with_hard_deadline(deadline, body)
    except DeadlineExceeded:
        if obtained:
            # The alarm fired in Disconnect, after shutdown_host had returned: keep its result.
            return obtained[0]
        return {
            "outcome": "unconfirmed",
            "error": (
                f"overall deadline of {deadline:g} s reached before the host was seen going down"
            ),
        }
    except OSError as exc:
        raise ValueError(f"cannot reach the host: {type(exc).__name__}: {exc}") from None


def _selects_shutdown(argv: Sequence[str]) -> bool:
    """True when the first word of ``argv`` that is not an option (or a top-level option's value)
    is ``shutdown``: the subcommand the top-level parser would pick."""
    skip = False
    for word in argv:
        if skip:
            skip = False
        elif word in ("--esxi-host", "--esxi-port"):
            skip = True
        elif not word.startswith("-"):
            return word == "shutdown"
    return False


def _vm_timeout_arg(text: str) -> float:
    value = _float_arg(text, "--vm-timeout")
    if value <= 0:
        raise argparse.ArgumentTypeError(f"--vm-timeout must be finite and > 0, got {text!r}")
    return value


def _overall_deadline_arg(text: str) -> float:
    value = _float_arg(text, "--overall-deadline")
    if value < MIN_DEADLINE:
        raise argparse.ArgumentTypeError(
            f"--overall-deadline must be finite and >= {MIN_DEADLINE:g}, got {text!r}"
        )
    return value


def _float_arg(text: str, flag: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{flag} must be a number, got {text!r}") from None
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"{flag} must be finite, got {text!r}")
    return value


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main(argv: list[str] | None = None) -> int:
    configure_logging()

    parser = argparse.ArgumentParser(
        description=(
            "ESXi-direct VM management — use when vCenter is unreachable. "
            "Run under your secret manager so that ESXI_PASSWORD is set for this process."
        )
    )
    env_host = os.environ.get("ESXI_HOST")
    parser.add_argument(
        "--esxi-host",
        default=env_host,
        required=not env_host,
        help="ESXi host address (default: $ESXI_HOST; required when that is unset).",
    )
    parser.add_argument("--esxi-port", type=int, default=443, help="ESXi API port.")

    sub = parser.add_subparsers(dest="subcommand", required=True)

    # list-vms
    lp = sub.add_parser("list-vms", help="List all VMs with power state.")
    lp.add_argument("--json", dest="as_json", action="store_true", help="JSON output.")

    # power
    pp = sub.add_parser("power", help="Change a VM's power state (dry-run by default).")
    pp.add_argument("--vm", required=True, dest="vm_name", help="VM name.")
    pp.add_argument(
        "--action",
        required=True,
        choices=list(_VALID_ACTIONS),
        help="Power action: on, off, reset, shutdown (guest), reboot (guest).",
    )
    pp.add_argument("--submit", action="store_true", help="Execute (default: dry-run).")
    pp.add_argument("--json", dest="as_json", action="store_true", help="JSON output.")

    # screenshot
    sp = sub.add_parser("screenshot", help="Capture VM console screenshot (dry-run by default).")
    sp.add_argument("--vm", required=True, dest="vm_name", help="VM name.")
    sp.add_argument("--out", required=True, help="Local path for the PNG; must not exist yet.")
    sp.add_argument(
        "--submit",
        action="store_true",
        help="Capture: the host writes a PNG to the VM's datastore folder, deleted after the "
        "download (default: dry-run).",
    )
    sp.add_argument("--json", dest="as_json", action="store_true", help="JSON output.")

    # facts (read-only)
    fp = sub.add_parser("facts", help="Read-only host facts as JSON, with optional wipe guards.")
    fp.add_argument(
        "--require-all-off-on",
        metavar="DATASTORE",
        help="Exit 1 unless every VM on DATASTORE is powered off.",
    )
    fp.add_argument(
        "--require-license-valid",
        action="store_true",
        help="Exit 1 unless the host licence is present, not free and not expired.",
    )

    # devices (read-only; --rescan is the one side effect)
    dp = sub.add_parser("devices", help="SCSI LUNs and VMFS extents as JSON.")
    dp.add_argument(
        "--rescan",
        action="store_true",
        help="Rescan all HBAs first (a host change: only acts with --submit; a dry run prints "
        "the plan).",
    )
    dp.add_argument("--submit", action="store_true", help="Let --rescan act (default: dry-run).")

    # shutdown (NUT target: dry-run by default; JSON on stdout always)
    shp = sub.add_parser(
        "shutdown",
        help="Stop the guests and shut the host down inside a time budget (dry-run by default).",
    )

    def json_error(message: str) -> NoReturn:
        # A bad shutdown argument is "could not check": exit 2 with a JSON error.
        shp.print_usage(sys.stderr)
        print(json.dumps({"error": message}))
        raise SystemExit(2)

    shp.error = json_error
    plain_error = parser.error
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    def top_error(message: str) -> NoReturn:
        # Errors the top-level parser reports (unknown flag, extra word, bad --esxi-port) on a
        # shutdown call are JSON too; every other subcommand keeps argparse's plain text.
        if _selects_shutdown(raw_argv):
            json_error(message)
        plain_error(message)

    parser.error = top_error
    mode = shp.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true", help="Shut down (default: dry-run).")
    mode.add_argument(
        "--ro", action="store_true", help="Read-only preflight (same as the default dry-run)."
    )
    shp.add_argument(
        "--vm-timeout",
        type=_vm_timeout_arg,
        default=DEFAULT_VM_TIMEOUT,
        metavar="SECONDS",
        help=f"Grace for guests to stop before a hard power-off (finite, > 0; "
        f"default {DEFAULT_VM_TIMEOUT:g}).",
    )
    shp.add_argument(
        "--overall-deadline",
        type=_overall_deadline_arg,
        default=None,
        metavar="SECONDS",
        help=f"Hard wall-clock limit of the whole run (finite, >= {MIN_DEADLINE:g}; "
        f"default --vm-timeout + {DEADLINE_SLACK:g}).",
    )
    shp.add_argument(
        "--stuck-vms",
        choices=["poweroff", "abort"],
        default="poweroff",
        help="A VM still on after --vm-timeout: power it off (default) or abort.",
    )
    shp.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Accepted for symmetry; JSON is always printed.",
    )

    args = parser.parse_args(argv)
    if not args.esxi_host.strip():
        parser.error("--esxi-host (or ESXI_HOST) must not be empty")
    if args.subcommand == "devices" and args.submit and not args.rescan:
        parser.error("devices: --submit only applies with --rescan")
    settings = EsxiSettings(host=args.esxi_host, port=args.esxi_port)
    as_json = getattr(args, "as_json", False)
    facts_cmd = args.subcommand == "facts"
    shutdown_cmd = args.subcommand == "shutdown"
    json_errors = as_json or facts_cmd or shutdown_cmd
    # facts, devices and shutdown exit 2 for "could not check"; the older subcommands
    # keep exit 1. a rejected pin is 2 everywhere.
    fail_code = 2 if args.subcommand in ("facts", "devices", "shutdown") else 1

    try:
        if shutdown_cmd:
            # Settings first: a missing or unusable credential or pin exits 2 before any connection.
            settings = shutdown_settings(settings, os.environ)
            deadline: float = (
                args.overall_deadline
                if args.overall_deadline is not None
                else args.vm_timeout + DEADLINE_SLACK
            )
            payload = _run_shutdown(
                settings,
                submit=args.submit,
                vm_timeout=args.vm_timeout,
                deadline=deadline,
                stuck_vms=args.stuck_vms,
            )
            print(json.dumps(payload))
            return shutdown_exit_code(str(payload["outcome"]))

        # Every subcommand honours ESXI_TLS_CA_FILE; a set but unusable pin exits 2 before any
        # connection. Unset needs ESXI_TLS_INSECURE=true (esxi_session refuses otherwise, exit 2).
        settings = pinned_settings(settings, os.environ)
        with esxi_session(settings) as si:
            if args.subcommand == "list-vms":
                vms = list_vms(si)
                if as_json:
                    print(
                        json.dumps(
                            [
                                {
                                    "name": v.name,
                                    "power_state": v.power_state,
                                    "moref_id": v.moref_id,
                                }
                                for v in vms
                            ]
                        )
                    )
                else:
                    for v in vms:
                        print(f"{v.power_state:<12} {v.name}")
                return 0

            elif args.subcommand == "power":
                result = power(si, args.vm_name, args.action, submit=args.submit)
                if result.dry_run:
                    state_tag = "[DRY RUN]"
                elif not result.changed:
                    state_tag = "[NO-OP]"
                else:
                    state_tag = "[DONE]"
                human = (
                    f"{state_tag} {result.name} "
                    f"action={result.action} "
                    f"previous={result.previous_state} "
                    f"changed={result.changed}"
                )
                emit(result, as_json=as_json, human=human)
                return 0

            elif args.subcommand == "facts":
                result_facts = facts(
                    si,
                    require_all_off_on=args.require_all_off_on,
                    require_license_valid=args.require_license_valid,
                )
                print(json.dumps(result_facts))
                return 1 if result_facts["unmet"] else 0

            elif args.subcommand == "devices":
                # --rescan is a host change (RescanAllHba, RefreshStorageSystem): it acts only
                # under --submit; otherwise the output says what would run.
                plan: dict[str, Any] = {}
                if args.rescan and not args.submit:
                    plan = {"dry_run": True, "rescan_planned": list(_RESCAN_CALLS)}
                snap = devices(si, rescan=args.rescan and args.submit)
                print(json.dumps({**snap, **plan}))
                return 0

            else:  # screenshot
                result_ss = screenshot(si, settings, args.vm_name, args.out, submit=args.submit)
                if result_ss.dry_run:
                    human = (
                        f"[DRY RUN] would capture {result_ss.name} to {result_ss.local_path}: "
                        "a temporary PNG in the VM's datastore folder. Pass --submit."
                    )
                else:
                    kept = "deleted" if result_ss.datastore_file_deleted else "NOT deleted"
                    human = (
                        f"[DONE] screenshot saved: {result_ss.local_path}"
                        f"  (datastore copy {result_ss.datastore_path} {kept})"
                    )
                emit(result_ss, as_json=as_json, human=human)
                return 1 if result_ss.datastore_file_deleted is False else 0

    except LoginRejected as exc:
        # Never retried: ESXi locks after 5 failures. 3 (the operator must act) for shutdown,
        # 2 for every other subcommand.
        if json_errors:
            print(json.dumps({"error": str(exc)}))
        print(f"error: {exc}", file=sys.stderr)
        return 3 if shutdown_cmd else 2
    except (TlsRejected, PinFileInvalid) as exc:
        # The pin is unusable or the host is not the pinned one: nothing was sent. Always 2.
        if json_errors:
            print(json.dumps({"error": str(exc)}))
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (ValueError, TaskError, TaskTimeout) as exc:
        if json_errors:
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return fail_code
    except Exception as exc:  # noqa: BLE001
        logger.exception("unexpected error")
        if json_errors:
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return fail_code


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
