# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportCallIssue=false
# Why: pyVmomi's partial stubs misreport managed-object attributes, optionals and constructor calls.
"""Host reconnect — STAGE → PAUSE → SUBMIT.

Reconnects a host that vCenter cannot verify because its SSL thumbprint changed
("Cannot verify the SSL trust").

Actions
-------
reconnect — HostSystem.ReconnectHost_Task(cnxSpec=vim.host.ConnectSpec(
            sslThumbprint=<live SHA-1 fingerprint>, force=True))

STAGE → PAUSE → SUBMIT
  submit=False (default): resolve everything, print a [DRY RUN] preview,
      return ReconnectResult(dry_run=True, changed=False). NO mutation.
  submit=True:  execute the task via run_task.

Idempotency (no task, changed=False)
  Already-connected host is always a no-op -- checked BEFORE any thumbprint
  fetch, in both dry-run and submit modes.

Role gate
  This is an admin-only, host-inventory mutation (Host.Config.Connection is
  out of `rw` by design: `rw` raises
  vim.fault.NoPermission). `--role admin` is required and is rejected before
  any vCenter session is opened, so a lower-privilege attempt never reaches
  pyVmomi.

Thumbprint resolution
  Self-fetched by default from the target host's own live TLS certificate
  via vcenter.tls.fetch_server_chain (no subprocess, no openssl shell-out).
  An explicit --thumbprint override exists as an escape hatch and is always
  logged as a bypass (MITM-risk callout).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass, replace

from pyVmomi import vim, vmodl

from vcenter.cli import (
    add_output_flags,
    add_role_flags,
    configure_logging,
    emit,
    is_ro_preflight,
    resolve_role,
)
from vcenter.client import vcenter_session
from vcenter.inventory import find_host, find_vms
from vcenter.tasks import run_task
from vcenter.tls import fetch_server_chain

logger = logging.getLogger(__name__)

_CONNECTED = vim.HostSystem.ConnectionState.connected


# ---------------------------------------------------------------------------
# Pure helpers (no I/O)
# ---------------------------------------------------------------------------


def _sha1_thumbprint(der: bytes) -> str:
    """Return the uppercase, colon-separated SHA-1 hex thumbprint of *der*.

    SHA-1 (not SHA-256) because ``vim.host.ConnectSpec.sslThumbprint`` is a
    SHA-1 fingerprint per the vSphere API contract -- this is not used for
    any security-sensitive comparison, only to satisfy that API's required
    format.
    """
    import hashlib

    digest_hex = hashlib.sha1(der).hexdigest().upper()  # noqa: S324 -- required by ConnectSpec.sslThumbprint format, not a security comparison
    return ":".join(digest_hex[i : i + 2] for i in range(0, len(digest_hex), 2))


# ---------------------------------------------------------------------------
# I/O helper
# ---------------------------------------------------------------------------


def fetch_live_thumbprint(host: str, port: int = 443, timeout: float = 10.0) -> str:
    """Fetch *host*'s own live TLS certificate and return its SHA-1 thumbprint.

    Reuses ``vcenter.tls.fetch_server_chain`` (the existing unverified-TLS
    fetch already vetted for this exact purpose) -- no subprocess, no
    ``openssl`` shell-out, no duplicate socket/ssl handshake code.
    """
    chain = fetch_server_chain(host, port, timeout)
    return _sha1_thumbprint(chain[0])


# ---------------------------------------------------------------------------
# ReconnectResult
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReconnectResult:
    """Outcome of a reconnect() call, returned whether dry-run, no-op, or live."""

    dry_run: bool
    host: str
    previous_connection_state: str
    thumbprint: str | None
    thumbprint_source: str  # "fetched" | "override" | "n/a"
    changed: bool


# ---------------------------------------------------------------------------
# reconnect — STAGE → PAUSE → SUBMIT
# ---------------------------------------------------------------------------


def reconnect(
    si: object,
    host: str,
    *,
    submit: bool = False,
    thumbprint_override: str | None = None,
    timeout: float = 600.0,
    as_json: bool = False,
) -> ReconnectResult:
    """Reconnect a disconnected/notResponding ESXi host to vCenter.

    submit=False (default): resolve everything, print a preview of the
        planned reconnect, return ReconnectResult(dry_run=True). NO mutation.
    submit=True: fetch/resolve the SSL thumbprint and execute
        ReconnectHost_Task; map any fault to ValueError.

    Args:
        si:                   pyVmomi ServiceInstance (from vcenter_session,
                               role="admin").
        host:                 Host name or IP as known in vCenter inventory.
        submit:                False = preview only (safe default). True = execute.
        thumbprint_override:  Bypass self-fetch and use this SHA-1 thumbprint
                               verbatim. Escape hatch only -- always logged.
        timeout:              Maximum seconds to wait for ReconnectHost_Task.
        as_json:              True suppresses the ``[DRY RUN]`` preview print so
                               a ``--json`` caller's stdout stays a single JSON line.

    Raises:
        ValueError: host not found; ReconnectHost_Task fault (including
                    vim.fault.NoPermission).
    """
    # ---- STAGE 1: locate host -------------------------------------------------
    content = si.RetrieveContent()
    host_mo = find_host(content, host)
    if host_mo is None:
        raise ValueError(
            f"Host '{host}' not found in vCenter inventory. "
            "Verify the host name/IP and inventory visibility."
        )

    prev_enum = host_mo.runtime.connectionState
    previous = str(prev_enum)

    # ---- STAGE 2: idempotency (fires in BOTH dry-run and submit modes, before
    # any thumbprint fetch) ------------------------------------------------------
    if prev_enum == _CONNECTED:
        logger.info("Reconnect no-op | host=%s already connected", host)
        return ReconnectResult(
            dry_run=False,
            host=host,
            previous_connection_state=previous,
            thumbprint=None,
            thumbprint_source="n/a",
            changed=False,
        )

    # ---- STAGE 3: thumbprint resolution (only reached when not connected) -----
    if thumbprint_override is not None:
        logger.warning(
            "Reconnect for host '%s' is bypassing self-verified thumbprint fetch "
            "via --thumbprint override -- this skips the self-verification step "
            "and is vulnerable to MITM if the supplied value is wrong.",
            host,
        )
        thumbprint = thumbprint_override
        thumbprint_source = "override"
    else:
        thumbprint = fetch_live_thumbprint(host_mo.name)
        thumbprint_source = "fetched"

    logger.info(
        "Reconnect preview | host=%s previous=%s thumbprint_source=%s submit=%s",
        host,
        previous,
        thumbprint_source,
        submit,
    )

    # ---- PAUSE: dry-run preview -------------------------------------------------
    if not submit:
        if not as_json:
            print(
                f"[DRY RUN] reconnect '{host}'\n"
                f"  previous_connection_state : {previous}\n"
                f"  thumbprint                : {thumbprint}\n"
                f"  thumbprint_source         : {thumbprint_source}\n"
                "Pass --submit to execute."
            )
        return ReconnectResult(
            dry_run=True,
            host=host,
            previous_connection_state=previous,
            thumbprint=thumbprint,
            thumbprint_source=thumbprint_source,
            changed=False,
        )

    # ---- SUBMIT: execute the reconnect task --------------------------------------
    try:
        spec = vim.host.ConnectSpec()
        spec.sslThumbprint = thumbprint
        spec.force = True
        task = host_mo.ReconnectHost_Task(cnxSpec=spec)
        run_task(task, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - actionable re-raise; covers TaskError/TaskTimeout/vim.fault.*/generic
        raise ValueError(
            f"Reconnect failed for host '{host}': {exc}. If this is "
            "vim.fault.NoPermission, confirm --role admin (host-inventory ops "
            "are out of rw by design)."
        ) from exc

    logger.info("Reconnect completed for host '%s'.", host)
    return ReconnectResult(
        dry_run=False,
        host=host,
        previous_connection_state=previous,
        thumbprint=thumbprint,
        thumbprint_source=thumbprint_source,
        changed=True,
    )


# ---------------------------------------------------------------------------
# autostart — STAGE -> PAUSE -> SUBMIT
# ---------------------------------------------------------------------------
# HostAutoStartManager.ReconfigureAutostart(spec: vim.host.AutoStartManager.Config)
# is SYNCHRONOUS (no task), privilege Host.Config.AutoStart (held by rw). The spec
# is a delta: only the listed powerInfo entries change, so sending just the new
# entry never reorders or removes the existing ones. Shapes verified against the
# installed pyVmomi 9.1 type metadata. ESXi rejects
# a startOrder with no order-1 entry, so the new entry takes
# max(order >= 1 over every entry, any action)+1, never below 1.

_AUTO = vim.host.AutoStartManager
_HB = _AUTO.AutoPowerInfo.WaitHeartbeatSetting


@dataclass(frozen=True)
class AutostartResult:
    """Outcome of ensure_autostart(); ``status`` maps to the toolkit exit codes."""

    status: str  # "pass" | "planned" | "done" (exit 0), "failed" (1), "blocked" (2)
    dry_run: bool
    changed: bool
    vm: str
    host: str | None
    plan: list[str]
    reason: str | None = None
    start_order: int | None = None
    enable_defaults: bool = False
    readback: dict[str, object] | None = None


class _Blocked(Exception):
    """State could not be read or parsed; never treated as a pass."""


def _moid(obj: object) -> str:
    moid = getattr(obj, "_moId", None)
    if not isinstance(moid, str) or not moid:
        raise _Blocked(f"cannot identify a VM reference in the autostart config: {obj!r}")
    return moid


def _read_config(host_mo: object) -> tuple[object, list[object]]:
    try:
        cfg = host_mo.configManager.autoStartManager.config
    except Exception as exc:  # noqa: BLE001 - unreadable state is blocked, whatever the cause
        raise _Blocked(f"cannot read autoStartManager.config: {exc}") from exc
    if cfg is None or cfg.defaults is None or not isinstance(cfg.defaults.enabled, bool):
        raise _Blocked("autoStartManager.config has no parseable defaults")
    return cfg.defaults, list(cfg.powerInfo or [])


def _evaluate(
    host_mo: object, vm_moid: str, wait_for_heartbeat: bool
) -> tuple[bool, int | None, list[object]]:
    """Return (enable_defaults, order for a new/updated entry or None, powerInfo)."""
    defaults, entries = _read_config(host_mo)
    want_hb = _HB.yes if wait_for_heartbeat else _HB.no
    orders: list[int] = []
    mine: object | None = None
    for e in entries:
        key = _moid(e.key)
        if not isinstance(e.startOrder, int):
            raise _Blocked(f"unparseable startOrder on {key}: {e.startOrder!r}")
        # ESXi shifts an entry down on a startOrder collision, whatever its
        # startAction, and rejects 0 or below (-1 is the "any order" group), so
        # every other ordered entry counts toward the next free slot.
        if e.startOrder >= 1 and key != vm_moid:
            orders.append(e.startOrder)
        if key == vm_moid and e.startAction == "powerOn":
            mine = e
    enable = not defaults.enabled
    if mine is None:
        return enable, max(orders, default=0) + 1, entries
    if mine.waitForHeartbeat != want_hb:
        return enable, mine.startOrder, entries
    return enable, None, entries


def _locate(si_or_host: object, vm_name: str, vm: object | None = None) -> tuple[object, object]:
    """Return (vm, host_mo) for *vm_name*; raise _Blocked when either is unknown or ambiguous.

    A caller that already resolved and vetted the VM passes it as *vm*; it is used as is and
    the name is not looked up again. Otherwise the name must match exactly one VM.
    """
    if isinstance(si_or_host, vim.HostSystem):
        host_mo = si_or_host
        found = [v for v in host_mo.vm if v.name == vm_name] if vm is None else [vm]
        if not found:
            raise _Blocked(f"VM '{vm_name}' is not on host '{host_mo.name}'")
        if len(found) > 1:
            raise _Blocked(f"{len(found)} VMs named '{vm_name}' are on host '{host_mo.name}'")
        return found[0], host_mo
    if vm is None:
        found = list(find_vms(si_or_host.RetrieveContent(), vm_name))
        if len(found) > 1:
            raise _Blocked(
                f"{len(found)} VMs are named '{vm_name}' in the inventory; refusing to guess "
                "which one to change"
            )
        vm = found[0] if found else None
    if vm is None:
        raise _Blocked(f"VM '{vm_name}' not found in vCenter inventory")
    host_mo = vm.runtime.host
    if host_mo is None:
        raise _Blocked(f"VM '{vm_name}' has no host (not registered to a host)")
    return vm, host_mo


def ensure_autostart(
    si_or_host: object,
    vm_name: str,
    *,
    start_delay: int = 120,
    wait_for_heartbeat: bool = True,
    submit: bool = False,
    vm: object | None = None,
) -> AutostartResult:
    """Make *vm_name* power on with its host, keeping every existing entry as is.

    Enables the host autostart defaults when off (existing stop action and delays
    kept) and appends a powerOn entry for the VM at the next startOrder. An
    already-correct config is a no-op (no task). submit=False returns the plan;
    submit=True calls ReconfigureAutostart then reads the config back, and a
    read-back that still differs is ``failed``. Unknown or unparseable state is
    ``blocked``. *si_or_host* is a ServiceInstance (VM -> its host) or a HostSystem. *vm* is the
    VM object the caller already resolved; it is used instead of a lookup by name, and without
    it a name shared by several VMs is ``blocked``.
    """
    host_name: str | None = None

    def blocked(reason: str) -> AutostartResult:
        return AutostartResult(
            status="blocked",
            dry_run=not submit,
            changed=False,
            vm=vm_name,
            host=host_name,
            plan=[],
            reason=reason,
        )

    try:
        vm, host_mo = _locate(si_or_host, vm_name, vm)
        host_name = getattr(host_mo, "name", None)
        vm_moid = _moid(vm)
        enable, order, _entries = _evaluate(host_mo, vm_moid, wait_for_heartbeat)
    except _Blocked as exc:
        return blocked(str(exc))

    plan: list[str] = []
    if enable:
        plan.append("enable host autostart defaults (existing stop action and delays kept)")
    if order is not None:
        plan.append(
            f"powerOn '{vm_name}' at startOrder {order}, startDelay {start_delay}s, "
            f"waitForHeartbeat {'yes' if wait_for_heartbeat else 'no'}"
        )
    if not plan:
        return AutostartResult(
            status="pass",
            dry_run=not submit,
            changed=False,
            vm=vm_name,
            host=host_name,
            plan=[],
            reason="already configured",
            readback=_readback(host_mo),
        )
    if not submit:
        return AutostartResult(
            status="planned",
            dry_run=True,
            changed=False,
            vm=vm_name,
            host=host_name,
            plan=plan,
            start_order=order,
            enable_defaults=enable,
            readback=_readback(host_mo),
        )

    spec = _AUTO.Config()
    if enable:
        d = host_mo.configManager.autoStartManager.config.defaults
        spec.defaults = _AUTO.SystemDefaults(
            enabled=True,
            startDelay=d.startDelay,
            stopDelay=d.stopDelay,
            waitForHeartbeat=d.waitForHeartbeat,
            stopAction=d.stopAction,
        )
    if order is not None:
        spec.powerInfo = [
            _AUTO.AutoPowerInfo(
                key=vm,
                startOrder=order,
                startDelay=start_delay,
                waitForHeartbeat=_HB.yes if wait_for_heartbeat else _HB.no,
                startAction="powerOn",
                stopAction="systemDefault",
                stopDelay=-1,
            )
        ]
    try:
        host_mo.configManager.autoStartManager.ReconfigureAutostart(spec)
    except Exception as exc:  # noqa: BLE001 - any fault means the change did not land
        return AutostartResult(
            status="failed",
            dry_run=False,
            changed=False,
            vm=vm_name,
            host=host_name,
            plan=plan,
            reason=f"ReconfigureAutostart failed: {exc}",
            start_order=order,
            enable_defaults=enable,
        )
    try:
        again_enable, again_order, _ = _evaluate(host_mo, vm_moid, wait_for_heartbeat)
    except _Blocked as exc:
        return AutostartResult(
            status="failed",
            dry_run=False,
            changed=False,
            vm=vm_name,
            host=host_name,
            plan=plan,
            reason=f"read-back unreadable: {exc}",
            start_order=order,
            enable_defaults=enable,
        )
    if again_enable or again_order is not None:
        return AutostartResult(
            status="failed",
            dry_run=False,
            changed=False,
            vm=vm_name,
            host=host_name,
            plan=plan,
            reason="read-back does not match the requested autostart config",
            start_order=order,
            enable_defaults=enable,
            readback=_readback(host_mo),
        )
    return AutostartResult(
        status="done",
        dry_run=False,
        changed=True,
        vm=vm_name,
        host=host_name,
        plan=plan,
        start_order=order,
        enable_defaults=enable,
        readback=_readback(host_mo),
    )


def _readback(host_mo: object) -> dict[str, object]:
    cfg = host_mo.configManager.autoStartManager.config
    return {
        "enabled": cfg.defaults.enabled,
        "entries": [
            {
                "vm": getattr(e.key, "_moId", None),
                "startOrder": e.startOrder,
                "startAction": e.startAction,
                "startDelay": e.startDelay,
                "waitForHeartbeat": str(e.waitForHeartbeat),
            }
            for e in (cfg.powerInfo or [])
        ],
    }


# ---------------------------------------------------------------------------
# licence — STAGE -> PAUSE -> SUBMIT
# ---------------------------------------------------------------------------
# LicenseManager.AddLicense(licenseKey) / DecodeLicense(licenseKey) -> LicenseInfo and
# LicenseAssignmentManager.QueryAssignedLicenses(entityId) / UpdateAssignedLicense(entity,
# licenseKey) verified against the installed pyVmomi 9.1 type metadata. A licence key is a
# secret: it is never logged, returned in a result, or put in an error message (a rejected
# key is reported by fault type only).

_EVAL_KEY_PREFIX = "00000-00000-00000-00000-00000"
_LICENCE_ENV = {"vcenter": "VSPHERE_LICENCE_VCENTER", "esxi": "VSPHERE_LICENCE_ESXI"}
_PER_SERVER_UNITS = ("server", "host")


@dataclass(frozen=True)
class LicenceResult:
    """Outcome of read_licences()/ensure_licences(); ``status`` maps to the exit codes."""

    status: str  # "pass" | "planned" | "done" (exit 0), "failed" (1), "blocked" (2)
    dry_run: bool
    changed: bool
    entities: list[dict[str, object]]
    reason: str | None = None


def is_evaluation_licence(info: object) -> bool:
    """True when *info* (a LicenseInfo) is the evaluation licence."""
    key = str(getattr(info, "licenseKey", "") or "")
    edition = str(getattr(info, "editionKey", "") or "")
    name = str(getattr(info, "name", "") or "")
    return (
        key.startswith(_EVAL_KEY_PREFIX)
        or edition.lower() == "eval"
        or "evaluation" in name.lower()
    )


def _licence_targets(si: object, host_name: str) -> tuple[object, object, dict[str, str]]:
    """Return (assignment manager, host, {entity: entity_id}); raise _Blocked when unknown."""
    try:
        content = si.RetrieveContent()
        host_mo = find_host(content, host_name)
        if host_mo is None:
            raise _Blocked(f"Host '{host_name}' not found in vCenter inventory")
        vc_id = content.about.instanceUuid
        host_id = host_mo._moId
        lam = content.licenseManager.licenseAssignmentManager
    except _Blocked:
        raise
    except Exception as exc:  # noqa: BLE001 - unreadable state is blocked, whatever the cause
        raise _Blocked(f"cannot resolve the licence targets ({type(exc).__name__})") from exc
    if not isinstance(vc_id, str) or not vc_id or not isinstance(host_id, str) or not host_id:
        raise _Blocked("cannot identify the vCenter or host licence entity")
    return lam, host_mo, {"vcenter": vc_id, "esxi": host_id}


def _assigned(lam: object, entity: str, entity_id: str) -> object:
    try:
        rows = list(lam.QueryAssignedLicenses(entityId=entity_id) or [])
    except Exception as exc:  # noqa: BLE001 - unreadable state is blocked
        raise _Blocked(
            f"cannot read the {entity} licence assignment ({type(exc).__name__})"
        ) from exc
    info = rows[0].assignedLicense if rows else None
    if info is None:
        raise _Blocked(f"the {entity} ({entity_id}) has no licence assignment to read")
    return info


def _licence_blocked(reason: str, *, dry_run: bool) -> LicenceResult:
    return LicenceResult(
        status="blocked", dry_run=dry_run, changed=False, entities=[], reason=reason
    )


def read_licences(si: object, host_name: str) -> LicenceResult:
    """Read the licence currently assigned to the vCenter and to *host_name* (no keys, no write)."""
    try:
        lam, _host_mo, targets = _licence_targets(si, host_name)
        rows: list[dict[str, object]] = []
        for entity, entity_id in targets.items():
            info = _assigned(lam, entity, entity_id)
            rows.append(
                {
                    "entity": entity,
                    "entity_id": entity_id,
                    "action": "read",
                    "evaluation": is_evaluation_licence(info),
                    "licence": getattr(info, "name", None),
                    "edition": getattr(info, "editionKey", None),
                }
            )
    except _Blocked as exc:
        return _licence_blocked(str(exc), dry_run=True)
    return LicenceResult(status="pass", dry_run=True, changed=False, entities=rows)


def _capacity(entity: str, info: object, host_mo: object) -> bool:
    """Whether the decoded key's free capacity (total - used) covers the entity.

    Per-core need is packages x max(16, ceil(cores / packages)): vSphere charges at least
    16 cores per CPU package. Raise _Blocked on an unknown unit or unreadable CPU info.
    """
    unit = getattr(info, "costUnit", None)
    total = getattr(info, "total", None)
    used = getattr(info, "used", None) or 0
    if not isinstance(total, int) or isinstance(total, bool):
        raise _Blocked(f"the {entity} licence has an unreadable capacity")
    if not isinstance(used, int) or isinstance(used, bool) or used < 0:
        raise _Blocked(f"the {entity} licence has an unreadable used count")
    free = total - used
    if unit in _PER_SERVER_UNITS:
        return free >= 1
    if entity == "esxi" and unit in ("cpuPackage", "cpuCore"):
        try:
            cpu = host_mo.hardware.cpuInfo
            packages = cpu.numCpuPackages
            cores = cpu.numCpuCores
        except Exception as exc:  # noqa: BLE001 - unreadable state is blocked
            raise _Blocked(f"cannot read the host CPU info ({type(exc).__name__})") from exc
        if not isinstance(packages, int) or isinstance(packages, bool) or packages < 1:
            raise _Blocked("the host CPU package count is unreadable")
        if unit == "cpuPackage":
            return free >= packages
        if not isinstance(cores, int) or isinstance(cores, bool) or cores < 1:
            raise _Blocked("the host CPU core count is unreadable")
        return free >= packages * max(16, -(-cores // packages))
    raise _Blocked(f"unrecognised licence cost unit for the {entity} key: {unit!r}")


def ensure_licences(
    si: object,
    host_name: str,
    keys: dict[str, str],
    *,
    submit: bool = False,
) -> LicenceResult:
    """Assign the vCenter and ESXi keys, skipping an entity that already holds its key.

    ``keys`` is ``{"vcenter": key, "esxi": key}``. The capacity of each key is decoded
    first (nothing is added to the inventory for that); one shortfall means no write at
    all. submit=True adds then assigns each pending key and reads the assignment back.
    """
    dry = not submit
    try:
        if any(not keys.get(e) for e in _LICENCE_ENV):
            raise _Blocked("both a vcenter and an esxi licence key are required")
        lam, host_mo, targets = _licence_targets(si, host_name)
        lm = si.RetrieveContent().licenseManager
        rows: list[dict[str, object]] = []
        pending: list[dict[str, object]] = []
        for entity, entity_id in targets.items():
            info = _assigned(lam, entity, entity_id)
            row: dict[str, object] = {
                "entity": entity,
                "entity_id": entity_id,
                "evaluation": is_evaluation_licence(info),
            }
            rows.append(row)
            if getattr(info, "licenseKey", None) == keys[entity]:
                row["action"] = "unchanged"
                continue
            try:
                decoded = lm.DecodeLicense(licenseKey=keys[entity])
            except Exception as exc:  # noqa: BLE001 - a rejected key is reported by type only
                raise _Blocked(f"cannot decode the {entity} key ({type(exc).__name__})") from exc
            row["capacity_ok"] = _capacity(entity, decoded, host_mo)
            row["licence"] = getattr(decoded, "name", None)
            row["action"] = "planned"
            pending.append(row)
    except _Blocked as exc:
        return _licence_blocked(str(exc), dry_run=dry)

    short = [r["entity"] for r in pending if r["capacity_ok"] is False]
    if short:
        for r in pending:
            r["action"] = "insufficient" if r["capacity_ok"] is False else "planned"
        return LicenceResult(
            status="failed",
            dry_run=dry,
            changed=False,
            entities=rows,
            reason=f"licence capacity too small for: {', '.join(map(str, short))}",
        )
    if not pending:
        return LicenceResult(status="pass", dry_run=dry, changed=False, entities=rows)
    if not submit:
        return LicenceResult(status="planned", dry_run=True, changed=False, entities=rows)

    changed = False
    for row in pending:
        entity = str(row["entity"])
        entity_id = str(row["entity_id"])
        try:
            lm.AddLicense(licenseKey=keys[entity])
            lam.UpdateAssignedLicense(entity=entity_id, licenseKey=keys[entity])
        except Exception as exc:  # noqa: BLE001 - any fault means the change did not land; type only
            row["action"] = "failed"
            return LicenceResult(
                status="failed",
                dry_run=False,
                changed=changed,
                entities=rows,
                reason=f"{entity} licence assignment failed ({type(exc).__name__})",
            )
        try:
            after = _assigned(lam, entity, entity_id)
        except _Blocked as exc:
            row["action"] = "failed"
            return LicenceResult(
                status="failed",
                dry_run=False,
                changed=changed,
                entities=rows,
                reason=f"read-back unreadable: {exc}",
            )
        if getattr(after, "licenseKey", None) != keys[entity]:
            row["action"] = "failed"
            return LicenceResult(
                status="failed",
                dry_run=False,
                changed=changed,
                entities=rows,
                reason=f"read-back does not show the {entity} key assigned",
            )
        row["action"] = "assigned"
        row["evaluation"] = is_evaluation_licence(after)
        changed = True
        logger.info("Licence assigned | entity=%s id=%s", entity, entity_id)
    return LicenceResult(status="done", dry_run=False, changed=changed, entities=rows)


# ---------------------------------------------------------------------------
# power-policy -- STAGE -> PAUSE -> SUBMIT
# ---------------------------------------------------------------------------
# HostPowerSystem.ConfigurePolicy(key: int) is SYNCHRONOUS (no task), privilege
# Host.Config.Power (not held by rw). The current policy is
# config.powerSystemInfo.currentPolicy and the offered ones are
# config.powerSystemCapability.availablePolicy (installed pyVmomi 9.1 type metadata).
# Policies are matched by shortName; the key is whatever the host reports.

_POWER_POLICIES = ("static", "dynamic", "low", "custom")


@dataclass(frozen=True)
class PowerPolicyResult:
    """Outcome of ensure_power_policy(); ``status`` maps to the toolkit exit codes."""

    status: str  # "pass" | "planned" | "done" (exit 0), "failed" (1), "blocked" (2)
    dry_run: bool
    changed: bool
    host: str
    policy: str
    previous: str | None = None  # shortName before this run; re-apply it to undo
    current: str | None = None  # shortName last read; None when it could not be re-read
    available: list[str] | None = None
    reason: str | None = None


def _read_power(host_mo: object) -> tuple[str, dict[str, int]]:
    """Return (current shortName, {shortName: key}); raise _Blocked when unreadable."""
    try:
        cfg = host_mo.config
        current = cfg.powerSystemInfo.currentPolicy.shortName
        offered = [(p.shortName, p.key) for p in cfg.powerSystemCapability.availablePolicy]
    except Exception as exc:  # noqa: BLE001 - unreadable state is blocked, whatever the cause
        raise _Blocked(f"cannot read the host power policy ({type(exc).__name__})") from exc
    keys = dict(offered)
    if not current or not keys or len(keys) != len(offered) or not all(keys):
        raise _Blocked("the host power policy data is incomplete or ambiguous")
    return current, keys


def ensure_power_policy(
    si: object, host_name: str, policy: str, *, submit: bool = False
) -> PowerPolicyResult:
    """Set *host_name*'s power policy to the one whose shortName is *policy*.

    Already set is a no-op. submit=False returns the plan; submit=True calls
    ConfigurePolicy then re-reads, and a read-back that does not show *policy* is
    ``failed``. Unknown or unreadable state is ``blocked``.
    """
    result = PowerPolicyResult(
        status="blocked", dry_run=not submit, changed=False, host=host_name, policy=policy
    )
    try:
        try:
            host_mo = find_host(si.RetrieveContent(), host_name)
        except Exception as exc:  # noqa: BLE001 - unreadable inventory is blocked
            raise _Blocked(f"cannot read the inventory ({type(exc).__name__})") from exc
        if host_mo is None:
            raise _Blocked(f"Host '{host_name}' not found in vCenter inventory")
        current, keys = _read_power(host_mo)
    except _Blocked as exc:
        return replace(result, reason=str(exc))

    result = replace(result, previous=current, current=current, available=list(keys))
    if policy not in keys:
        return replace(result, status="failed", reason=f"the host does not offer '{policy}'")
    if current == policy:
        return replace(result, status="pass", reason="already set")
    if not submit:
        return replace(result, status="planned")

    fault: str | None = None
    try:
        host_mo.configManager.powerSystem.ConfigurePolicy(key=keys[policy])
    except Exception as exc:  # noqa: BLE001 - a lost reply can follow a landed write: read back
        fault = type(exc).__name__
    try:
        after, _keys = _read_power(host_mo)
    except _Blocked as exc:
        return replace(
            result,
            current=None,
            reason=f"read-back unreadable, the host may have changed (check with --ro): {exc}",
        )
    if after != policy:
        reason = f"ConfigurePolicy failed ({fault})" if fault else "read-back differs"
        return replace(
            result, status="failed", current=after, reason=f"{reason}: '{after}' still set"
        )
    logger.info("Power policy set | host=%s previous=%s now=%s", host_name, current, after)
    return replace(result, status="done", changed=True, current=after)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LockdownAudit:
    """Read-only lockdown state: "pass", "fail" (not locked down) or "blocked"."""

    host: str
    status: str
    lockdown_mode: str | None
    exception_users: tuple[str, ...] | None  # None = could not be read
    findings: tuple[str, ...]
    ssh_policy: str | None = None  # TSM-SSH "on" | "automatic" | "off"; None = unknown
    ssh_running: bool | None = None  # None = unknown


def _read_ssh_service(host_mo: object) -> tuple[str, bool]:
    """Return the TSM-SSH (policy, running); raise _Blocked when unknown or unreadable."""
    try:
        services = host_mo.configManager.serviceSystem.serviceInfo.service
        found = [(s.policy, s.running) for s in services if s.key == "TSM-SSH"]
    except Exception as exc:  # noqa: BLE001 - unreadable state is blocked, whatever the cause
        raise _Blocked(f"cannot read the SSH service ({type(exc).__name__})") from exc
    if len(found) != 1:
        raise _Blocked(f"the host lists {len(found)} SSH (TSM-SSH) services, expected 1")
    policy, running = found[0]
    if policy not in ("on", "automatic", "off") or not isinstance(running, bool):
        raise _Blocked("the SSH service policy or running state is unknown")
    return str(policy), bool(running)


def audit_lockdown(si: object, host_name: str) -> LockdownAudit:
    """Report a host's lockdown mode, exception users and SSH service; changes nothing.

    Exception users bypass lockdown, so a locked-down host whose list cannot be
    read (it needs Global.Settings) is "blocked", not "pass". The SSH service is
    reported, not judged: only an unknown or unreadable one blocks a "pass".
    """
    try:
        host_mo = find_host(si.RetrieveContent(), host_name)
        if host_mo is None:
            return LockdownAudit(
                host_name, "blocked", None, None, (f"host '{host_name}' not found",)
            )
        state = host_mo.runtime.connectionState
        if state != _CONNECTED:
            # vCenter serves last-known values for a host it cannot reach.
            return LockdownAudit(
                host_name, "blocked", None, None, (f"host is not connected ({state})",)
            )
        access = host_mo.configManager.hostAccessManager
        mode = str(access.lockdownMode)
    except Exception as exc:  # noqa: BLE001
        return LockdownAudit(
            host_name, "blocked", None, None, (f"cannot read lockdown mode: {exc}",)
        )

    findings: list[str] = []
    exceptions: tuple[str, ...] | None = None
    try:
        exceptions = tuple(str(u) for u in access.QueryLockdownExceptions() or [])
    except Exception as exc:  # noqa: BLE001
        findings.append(f"cannot read exception users (re-run with --role admin): {exc}")

    modes = vim.host.HostAccessManager.LockdownMode
    if mode == modes.lockdownDisabled:
        findings.append("lockdown mode is disabled")
        status = "fail"
    elif mode in (modes.lockdownNormal, modes.lockdownStrict):
        status = "blocked" if exceptions is None else "pass"
    else:
        findings.append(f"unknown lockdown mode '{mode}'")
        status = "blocked"

    ssh_policy: str | None = None
    ssh_running: bool | None = None
    try:
        ssh_policy, ssh_running = _read_ssh_service(host_mo)
    except _Blocked as exc:
        findings.append(str(exc))
        status = "blocked" if status == "pass" else status
    return LockdownAudit(
        host_name, status, mode, exceptions, tuple(findings), ssh_policy, ssh_running
    )


def _lockdown_audit_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vcenter.host lockdown-audit",
        description="Read-only: report a host's lockdown mode, exception users and SSH service.",
    )
    parser.add_argument("--host", required=True, help="Host name or IP in vCenter.")
    add_output_flags(parser)
    add_role_flags(parser, default_role="ro", include_preflight=False)
    args = parser.parse_args(argv)

    with vcenter_session(role=resolve_role(args, "ro")) as si:
        audit = audit_lockdown(si, args.host)
    head = (
        f"[{audit.status.upper()}] {audit.host}: lockdown={audit.lockdown_mode} "
        f"exceptions={list(audit.exception_users or [])} "
        f"ssh_policy={audit.ssh_policy} ssh_running={audit.ssh_running}"
    )
    emit(audit, as_json=args.as_json, human="\n  - ".join((head, *audit.findings)))
    return {"fail": 1, "blocked": 2}.get(audit.status, 0)


def _session_blocked(exc: Exception) -> str:
    """The stderr line for a session failure; type name only, the text may carry a secret."""
    if isinstance(exc, vim.fault.InvalidLogin):
        return (
            "[BLOCKED] vCenter rejected the login (InvalidLogin): stop, do not retry; "
            "check the credential before another attempt."
        )
    return f"[BLOCKED] could not open or use the vCenter session ({type(exc).__name__})."


def _power_policy_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vcenter.host power-policy",
        description="Set a host's power policy (dry-run by default; --ro only reads).",
    )
    parser.add_argument("--host", required=True, help="Host name or IP in vCenter.")
    parser.add_argument(
        "--policy", required=True, choices=_POWER_POLICIES, help="Policy shortName to set."
    )
    add_output_flags(parser)
    add_role_flags(parser, default_role="admin")
    args = parser.parse_args(argv)

    role = resolve_role(args, "admin")
    read_only = is_ro_preflight(args)
    if role != "admin" and not read_only:
        print(
            "[ROLE DENIED] host power policy needs Host.Config.Power: use --role admin "
            "(or --ro for a read-only check).",
            file=sys.stderr,
        )
        return 2
    try:
        with vcenter_session(role=role) as si:
            result = ensure_power_policy(
                si, args.host, args.policy, submit=bool(args.submit) and not read_only
            )
    except (vmodl.MethodFault, OSError, ValueError) as exc:
        print(_session_blocked(exc), file=sys.stderr)
        return 2
    human = (
        f"[{result.status.upper()}] {result.host}: policy={result.policy} "
        f"previous={result.previous} changed={result.changed}"
    )
    if result.reason:
        human += f" ({result.reason})"
    emit(result, as_json=args.as_json, human=human)
    return {"failed": 1, "blocked": 2}.get(result.status, 0)


def _licence_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vcenter.host licence",
        description=(
            "Assign the vCenter and ESXi licences from VSPHERE_LICENCE_VCENTER / "
            "VSPHERE_LICENCE_ESXI (dry-run by default; --ro only reads)."
        ),
    )
    parser.add_argument("--host", required=True, help="Host name or IP in vCenter.")
    add_output_flags(parser)
    add_role_flags(parser, default_role="admin")
    args = parser.parse_args(argv)

    role = resolve_role(args, "admin")
    read_only = is_ro_preflight(args)
    if role != "admin" and not read_only:
        print(
            "[ROLE DENIED] host licence assignment needs --role admin "
            "(or --ro for a read-only check).",
            file=sys.stderr,
        )
        return 2
    keys: dict[str, str] = {}
    if not read_only:
        keys = {e: os.environ.get(var, "").strip() for e, var in _LICENCE_ENV.items()}
        missing = [var for e, var in _LICENCE_ENV.items() if not keys[e]]
        if missing:
            print(
                f"[BLOCKED] missing licence key variable(s): {', '.join(missing)}",
                file=sys.stderr,
            )
            return 2
    try:
        with vcenter_session(role="ro" if read_only else "admin") as si:
            result = (
                read_licences(si, args.host)
                if read_only
                else ensure_licences(si, args.host, keys, submit=bool(args.submit))
            )
    except (vmodl.MethodFault, OSError, ValueError) as exc:
        print(_session_blocked(exc), file=sys.stderr)
        return 2
    detail = "; ".join(f"{r['entity']}={r['action']}" for r in result.entities)
    human = f"[{result.status.upper()}] {args.host}: " + (
        detail or result.reason or "nothing to do"
    )
    if result.reason and detail:
        human += f" ({result.reason})"
    emit(result, as_json=args.as_json, human=human)
    return {"failed": 1, "blocked": 2}.get(result.status, 0)


def _autostart_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vcenter.host autostart",
        description="Ensure a VM powers on with its host (dry-run by default).",
    )
    parser.add_argument("--vm", required=True, help="VM name.")
    parser.add_argument("--start-delay", type=int, default=120, help="powerOn delay, seconds.")
    parser.add_argument(
        "--no-heartbeat", action="store_true", help="Do not wait for the guest heartbeat."
    )
    add_output_flags(parser)
    add_role_flags(parser, default_role="rw")
    args = parser.parse_args(argv)

    role = resolve_role(args, "rw")
    if role not in ("ro", "rw", "admin"):
        print(
            "[ROLE DENIED] host autostart needs Host.Config.AutoStart: use --role rw "
            "(or admin), or --ro for the preflight.",
            file=sys.stderr,
        )
        return 2
    submit = bool(args.submit) and not is_ro_preflight(args)
    with vcenter_session(role=role) as si:
        result = ensure_autostart(
            si,
            args.vm,
            start_delay=args.start_delay,
            wait_for_heartbeat=not args.no_heartbeat,
            submit=submit,
        )
    human = f"[{result.status.upper()}] {result.vm}: " + (
        "; ".join(result.plan) or result.reason or "nothing to do"
    )
    emit(result, as_json=args.as_json, human=human)
    return {"failed": 1, "blocked": 2}.get(result.status, 0)


def _main(argv: list[str] | None = None) -> int:
    configure_logging()
    if argv and argv[0] == "autostart":
        return _autostart_main(argv[1:])
    if argv and argv[0] == "licence":
        return _licence_main(argv[1:])
    if argv and argv[0] == "power-policy":
        return _power_policy_main(argv[1:])
    if argv and argv[0] == "lockdown-audit":
        return _lockdown_audit_main(argv[1:])

    parser = argparse.ArgumentParser(
        description="Reconnect a disconnected ESXi host to vCenter (dry-run by default).",
        epilog="Other commands: autostart, licence, power-policy, lockdown-audit (read-only).",
    )
    parser.add_argument("--host", required=True, help="Host name or IP in vCenter.")
    parser.add_argument(
        "--thumbprint",
        dest="thumbprint_override",
        default=None,
        help=(
            "Bypass self-fetch and use this SHA-1 thumbprint verbatim. Escape "
            "hatch only -- every use is logged as a bypass of self-verification."
        ),
    )
    add_output_flags(parser)
    add_role_flags(parser, default_role="admin")
    args = parser.parse_args(argv)

    role = resolve_role(args, "admin")
    if role != "admin" and not is_ro_preflight(args):
        print(
            "[ROLE DENIED] host reconnect is an admin-only, host-inventory "
            "mutation. Re-run with --role admin.",
            file=sys.stderr,
        )
        return 2

    submit = bool(getattr(args, "submit", False)) and not is_ro_preflight(args)

    try:
        with vcenter_session(role=role) as si:
            result = reconnect(
                si,
                args.host,
                submit=submit,
                thumbprint_override=args.thumbprint_override,
                as_json=args.as_json,
            )
    except ValueError as exc:
        if args.as_json:
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"error: {exc}")
        return 1

    state_tag = "[DRY RUN]" if result.dry_run else "[DONE]"
    if not result.changed and not result.dry_run:
        state_tag = "[NO-OP]"

    human = (
        f"{state_tag} {result.host} "
        f"previous={result.previous_connection_state} "
        f"changed={result.changed}"
    )
    emit(result, as_json=args.as_json, human=human)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
