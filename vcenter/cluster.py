# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false
# Why: pyVmomi's partial stubs misreport managed-object attributes and optional members.
"""Cluster lifecycle — evict a dead host + disable an unused vSAN service.

Two INDEPENDENT STAGE -> PAUSE -> SUBMIT operations, never one atomic action, so a
failure in one never strands the other:

    evict-host    Remove a dead/notResponding, VM-free host from inventory
                  (HostSystem.Destroy_Task). Catastrophic-failure-guarded:
                  fail-closed, force-independent refusal unless the host is
                  notResponding AND has zero VMs AND is not the VCSA's host AND
                  (if --expect-moref given) its MoRef matches. There is no
                  --force that bypasses these — destroying a live host or the
                  VCSA's own host is never permitted. The VCSA is recognised by
                  name only: a VM whose name contains ``vcenter`` or ``vcsa``.
                  The host of every such VM counts as the VCSA's. If none is found
                  on any host in the inventory, the VCSA's host cannot be ruled out
                  and eviction is refused.

    disable-vsan  Turn off the cluster vSAN service via
                  ReconfigureComputeResource_Task. Read-modify-write of the live
                  vim.vsan.cluster.ConfigInfo (only `.enabled` flips False;
                  defaultConfig / vsanEsaEnabled / vsanCyberRecoveryEnabled are
                  preserved) and ONLY vsanConfig is set on the ConfigSpecEx so
                  modify=True does not touch HA (dasConfig) or DRS (drsConfig).
                  Refuses if any VM has storage on a vSAN datastore.

Operator-gated: the cluster/host privileges (Host.Inventory.EditCluster,
Host.Inventory.RemoveHostFromCluster) are NOT in toolkit-rw by design; run with
break-glass `--role admin`. Dry-run (the STAGE) is read-only and works as any
role.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field

from pyVmomi import vim

from vcenter.cli import (
    add_output_flags,
    add_role_flags,
    configure_logging,
    emit,
    is_ro_preflight,
    resolve_role,
)
from vcenter.client import vcenter_session
from vcenter.inventory import all_of, find_cluster, find_host
from vcenter.tasks import run_task

_VALID_ACTIONS = ("evict-host", "disable-vsan")


# ---------------------------------------------------------------------------
# Result dataclasses (frozen)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvictHostResult:
    dry_run: bool
    host: str
    moref: str
    connection_state: str
    vm_count: int
    is_vcsa_host: bool
    refused: bool
    refusals: tuple[str, ...]
    applied: bool
    stuck_vcls: tuple[str, ...] = ()  # disconnected vCLS system VMs cleared with the host
    blocking_vms: tuple[str, ...] = ()  # non-vCLS / connected VMs that block eviction


@dataclass(frozen=True)
class DisableVsanResult:
    dry_run: bool
    cluster: str
    currently_enabled: bool
    already_disabled: bool
    vsan_datastore_vms: tuple[str, ...]  # VMs with storage on a vSAN datastore (must be empty)
    host_vsan: dict[str, bool] = field(default_factory=dict)  # per-host vSAN-enabled (STAGE info)
    refused: bool = False
    refusals: tuple[str, ...] = ()
    applied: bool = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _vcsa_host_moids(content: object) -> set[str]:
    """MoRef ids of every host running a VM that may be the vCenter Server appliance.

    Best-effort by VM name (vcenter/vcsa). Used as a hard guard so evict-host can
    never target the host running the management plane. All matches count: the name
    alone cannot tell the appliance from another VM named like it.
    """
    moids: set[str] = set()
    for vm in all_of(content, vim.VirtualMachine):
        name = (vm.name or "").lower()
        if "vcenter" in name or "vcsa" in name:
            host = vm.runtime.host
            if host is not None:
                moids.add(str(host._moId))
    return moids


def _classify_host_vms(host: object) -> tuple[list[str], list[str]]:
    """Split a host's registered VMs into (stuck_vcls, blocking).

    A *stuck vCLS* is a system vCLS VM (name starts with ``vCLS``) that is NOT
    ``connected`` — it is debris on a dead host that is removed atomically when the
    host is removed from inventory (vSphere-8 CRX vCLS live in host-local
    ``/var/run/crx`` with no datastore, so nothing is stranded). Everything else —
    any non-vCLS VM, or a still-``connected`` vCLS — is *blocking*: it must never be
    silently evicted.
    """
    stuck_vcls: list[str] = []
    blocking: list[str] = []
    for vm in host.vm or []:
        try:
            name = str(vm.name or "")
            conn = str(vm.runtime.connectionState)
        except Exception:  # noqa: BLE001 — a faulting VM is treated as blocking (fail-closed)
            blocking.append("<unreadable VM>")
            continue
        if name.startswith("vCLS") and conn != "connected":
            stuck_vcls.append(name)
        else:
            blocking.append(name)
    return stuck_vcls, blocking


def _host_vsan_enabled(host: object) -> bool:
    """Best-effort: is vSAN enabled on *host* (disk groups / vSAN system)?"""
    try:
        vsan_sys = host.configManager.vsanSystem
        cfg = vsan_sys.config if vsan_sys is not None else None
        return bool(cfg.enabled) if cfg is not None else False
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# Operation 1 — evict a dead host
# ---------------------------------------------------------------------------


def evict_host(
    si: object,
    host_name: str,
    *,
    expect_moref: str | None = None,
    allow_stuck_vcls: bool = False,
    submit: bool = False,
    timeout: float = 600.0,
) -> EvictHostResult:
    """Remove a dead, VM-free host from inventory. Fail-closed + force-independent.

    Hard refusals (fire in BOTH dry-run and submit, no --force bypass):
    connectionState != notResponding, the host runs the VCSA, no VM recognisable as
    vCenter (name contains ``vcenter`` or ``vcsa``) is found on any host, (when
    *expect_moref* is given) the resolved MoRef does not match, or the host has any
    registered VMs.

    *allow_stuck_vcls* is a NARROW opt-in: when the ONLY registered VMs are
    disconnected vCLS system VMs (debris on the dead host, removed atomically with
    it), it permits eviction. It does NOT relax any other guard — any non-vCLS VM or
    any still-``connected`` VM still refuses, with or without the flag.
    """
    content = si.RetrieveContent()
    host = find_host(content, host_name)
    if host is None:
        raise ValueError(f"Host '{host_name}' not found in vCenter inventory.")

    moref = str(host._moId)
    conn = str(host.runtime.connectionState)
    vm_count = len(host.vm or [])
    stuck_vcls, blocking = _classify_host_vms(host)
    vcsa_moids = _vcsa_host_moids(content)
    is_vcsa_host = moref in vcsa_moids

    refusals: list[str] = []
    if expect_moref is not None and moref != expect_moref:
        refusals.append(f"MoRef {moref} != expected {expect_moref}")
    if conn != "notResponding":
        refusals.append(f"connectionState={conn} (expected notResponding)")
    if blocking:
        refusals.append(f"host has {len(blocking)} blocking VM(s): {blocking}")
    elif stuck_vcls and not allow_stuck_vcls:
        refusals.append(
            f"host has {len(stuck_vcls)} stuck vCLS VM(s): {stuck_vcls} "
            "(pass --allow-stuck-vcls to evict; they are removed with the host)"
        )
    if not vcsa_moids:
        refusals.append(
            "no vCenter VM found on any host (no VM name contains 'vcenter' or 'vcsa'), "
            "so this cannot be ruled out as the VCSA's host; name the vCenter Server VM "
            "with 'vcenter' or 'vcsa' and keep it in this inventory"
        )
    elif is_vcsa_host:
        refusals.append("host runs the VCSA")

    base = {
        "host": host_name,
        "moref": moref,
        "connection_state": conn,
        "vm_count": vm_count,
        "is_vcsa_host": is_vcsa_host,
        "stuck_vcls": tuple(stuck_vcls),
        "blocking_vms": tuple(blocking),
    }

    if refusals:
        if submit:
            raise ValueError(f"evict-host REFUSED for '{host_name}': " + "; ".join(refusals))
        return EvictHostResult(
            dry_run=True, refused=True, refusals=tuple(refusals), applied=False, **base
        )

    if not submit:
        return EvictHostResult(dry_run=True, refused=False, refusals=(), applied=False, **base)

    try:
        task = host.Destroy_Task()
        run_task(task, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Destroy_Task for host '{host_name}' failed: {exc}") from exc

    return EvictHostResult(dry_run=False, refused=False, refusals=(), applied=True, **base)


# ---------------------------------------------------------------------------
# Operation 2 — disable the vSAN service
# ---------------------------------------------------------------------------


def disable_vsan(
    si: object,
    cluster_name: str,
    *,
    submit: bool = False,
    timeout: float = 600.0,
) -> DisableVsanResult:
    """Disable the cluster vSAN service (read-modify-write; HA/DRS untouched).

    Refuses (force-independent) if any VM has storage on a vSAN datastore. Idempotent:
    a no-op (already_disabled) when vSAN is already off.
    """
    content = si.RetrieveContent()
    cl = find_cluster(content, cluster_name)
    if cl is None:
        raise ValueError(f"Cluster '{cluster_name}' not found in vCenter inventory.")

    cfg = cl.configurationEx
    vsan = getattr(cfg, "vsanConfigInfo", None)
    currently_enabled = bool(vsan.enabled) if vsan is not None else False

    # SAFETY STAGE: any VM with storage on a vSAN datastore?
    vsan_vms: list[str] = []
    for ds in cl.datastore or []:
        if str(ds.summary.type).lower() == "vsan":
            vsan_vms.extend(str(v.name) for v in (ds.vm or []))
    host_vsan = {str(h.name): _host_vsan_enabled(h) for h in (cl.host or [])}

    if not currently_enabled:
        return DisableVsanResult(
            dry_run=not submit,
            cluster=cluster_name,
            currently_enabled=False,
            already_disabled=True,
            vsan_datastore_vms=tuple(vsan_vms),
            host_vsan=host_vsan,
            applied=False,
        )

    refusals: list[str] = []
    if vsan_vms:
        refusals.append(f"VM(s) have storage on a vSAN datastore: {vsan_vms}")
    if refusals:
        if submit:
            raise ValueError(f"disable-vsan REFUSED for '{cluster_name}': " + "; ".join(refusals))
        return DisableVsanResult(
            dry_run=True,
            cluster=cluster_name,
            currently_enabled=True,
            already_disabled=False,
            vsan_datastore_vms=tuple(vsan_vms),
            host_vsan=host_vsan,
            refused=True,
            refusals=tuple(refusals),
            applied=False,
        )

    if not submit:
        return DisableVsanResult(
            dry_run=True,
            cluster=cluster_name,
            currently_enabled=True,
            already_disabled=False,
            vsan_datastore_vms=(),
            host_vsan=host_vsan,
            applied=False,
        )

    # SUBMIT — read-modify-write: flip only .enabled on the LIVE config object,
    # set ONLY vsanConfig on the spec so HA (dasConfig) / DRS (drsConfig) are untouched.
    vsan.enabled = False
    spec = vim.cluster.ConfigSpecEx()
    spec.vsanConfig = vsan
    try:
        task = cl.ReconfigureComputeResource_Task(spec, modify=True)
        run_task(task, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            f"ReconfigureComputeResource_Task for '{cluster_name}' failed: {exc}"
        ) from exc

    return DisableVsanResult(
        dry_run=False,
        cluster=cluster_name,
        currently_enabled=True,
        already_disabled=False,
        vsan_datastore_vms=(),
        host_vsan=host_vsan,
        applied=True,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(
        description=(
            "Cluster cleanup — evict a dead host / disable unused vSAN "
            "(dry-run by default; run --submit with --role admin)."
        )
    )
    sub = parser.add_subparsers(dest="action", required=True)

    p_evict = sub.add_parser("evict-host", help="Remove a dead, VM-free host from inventory.")
    p_evict.add_argument("--host", required=True, help="Host name/IP to evict (e.g. 192.0.2.14).")
    p_evict.add_argument(
        "--expect-moref",
        default=None,
        help="Optional MoRef guard (e.g. host-42); refuse if resolved host differs.",
    )
    p_evict.add_argument(
        "--allow-stuck-vcls",
        action="store_true",
        help=(
            "Narrow opt-in: permit eviction when the ONLY VMs on the dead host are "
            "disconnected vCLS system VMs (removed atomically with the host). Does NOT "
            "relax any other guard."
        ),
    )
    p_evict.add_argument("--timeout", type=float, default=600.0)
    add_output_flags(p_evict)
    add_role_flags(p_evict, default_role="admin")

    p_vsan = sub.add_parser("disable-vsan", help="Disable the cluster vSAN service.")
    p_vsan.add_argument("--cluster", required=True, help="Cluster name (e.g. lab-cluster).")
    p_vsan.add_argument("--timeout", type=float, default=600.0)
    add_output_flags(p_vsan)
    add_role_flags(p_vsan, default_role="admin")

    args = parser.parse_args(argv)

    role = resolve_role(args, "admin")
    submit = bool(getattr(args, "submit", False)) and not is_ro_preflight(args)
    if is_ro_preflight(args) and not args.as_json:
        print("[PREFLIGHT] read-only validation (role=ro, no mutation)")
    # Host.Inventory.EditCluster is in no toolkit role, so only admin can do either.
    if submit and role != "admin":
        print(
            f"[ROLE DENIED] {args.action} is admin-only; re-run with --role admin.",
            file=sys.stderr,
        )
        return 2

    try:
        with vcenter_session(role=role) as si:
            if args.action == "evict-host":
                r = evict_host(
                    si,
                    args.host,
                    expect_moref=args.expect_moref,
                    allow_stuck_vcls=args.allow_stuck_vcls,
                    submit=submit,
                    timeout=args.timeout,
                )
                tag = "[DONE]" if r.applied else ("[REFUSED]" if r.refused else "[DRY RUN]")
                human = (
                    f"{tag} evict-host {r.host} (MoRef {r.moref}) conn={r.connection_state} "
                    f"vms={r.vm_count} vcsa_host={r.is_vcsa_host} applied={r.applied}"
                )
                if r.stuck_vcls:
                    human += f"\n  stuck vCLS (cleared with host): {list(r.stuck_vcls)}"
                if r.refused:
                    human += "\n  REFUSALS: " + "; ".join(r.refusals)
                elif not r.applied:
                    human += "\n  Guards pass. Pass --submit --role admin to remove."
                emit(r, as_json=args.as_json, human=human)
                return 0

            # disable-vsan
            r2 = disable_vsan(si, args.cluster, submit=submit, timeout=args.timeout)
            if r2.already_disabled:
                tag = "[NO-OP]"
            elif r2.applied:
                tag = "[DONE]"
            elif r2.refused:
                tag = "[REFUSED]"
            else:
                tag = "[DRY RUN]"
            human = (
                f"{tag} disable-vsan {r2.cluster} currently_enabled={r2.currently_enabled} "
                f"applied={r2.applied}\n  vSAN-datastore VMs (must be empty): "
                f"{list(r2.vsan_datastore_vms) or 'none'}\n  per-host vSAN enabled: {r2.host_vsan}"
            )
            if r2.refused:
                human += "\n  REFUSALS: " + "; ".join(r2.refusals)
            elif not r2.applied and not r2.already_disabled:
                human += "\n  Safe to disable. Pass --submit --role admin."
            emit(r2, as_json=args.as_json, human=human)
            return 0
    except ValueError as exc:
        if args.as_json:
            print(json.dumps({"error": str(exc)}))
        else:
            print(f"error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
