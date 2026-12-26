# pyright: reportAttributeAccessIssue=false, reportCallIssue=false
# ^ pyVmomi ships only partial stubs; attribute access on its DataObjects and
#   constructing them by keyword (BondBridge(nicDevice=...), NicTeamingPolicy(...))
#   trip reportAttributeAccessIssue / reportCallIssue despite being correct at
#   runtime. Suppress for this vim-dense module only.
"""Supervised physical-uplink (vmnic) assignment + NIC-teaming remediation.

The write-side counterpart to the read-only ``vcenter.uplinks`` audit. Assigns a
physical NIC (vmnic) to a **standard** vSwitch as an active or standby uplink,
giving an under-provisioned switch redundancy (or finishing an unfinished uplink)
via ``HostNetworkSystem.UpdateVirtualSwitch``. STAGE -> PAUSE -> SUBMIT, dry-run
default, full rollback capture, force-independent hard refusals.

TYPICAL USE: ``assign vmnic1 -> vSwitch0 as
STANDBY`` to give a single-uplink switch redundancy. vmnic0 stays the sole ACTIVE
uplink so live traffic never moves off the known-good NIC; vmnic1 only carries
traffic if vmnic0 fails.

HONESTY BOUNDARY — read before use:
  * vCenter config CANNOT prove what a physical cable is plugged into. CDP/LLDP is
    the only automated discriminator and may be silent. Whether the new uplink's
    switch port is on the right VLAN/segment is the OPERATOR's assertion, not a
    verified fact. A wrong segment gives a dead standby or joins networks that
    must stay apart. The tool never auto-discovers a target — the switch and pnic
    are named explicitly.
  * Two ports of one physical card give cable/port/SFP redundancy, NOT card/PCI
    redundancy. The tool reports the same-card relationship; it does not pretend
    it is full hardware redundancy.

STAGE -> PAUSE -> SUBMIT:
  * submit=False (default): locate + hard-safety-gate + capture rollback + return
    the before/after preview. NO mutation. (``--ro`` runs this with ro creds.)
  * submit=True (requires force=True): read-modify-write the FULL switch spec
    (preserving numPorts/mtu/security/existing uplinks), then UpdateVirtualSwitch.

Hard safety refusals (raised regardless of --force): host not found / not
connected; switch not found on host; pnic not present on host; pnic already an
uplink on a DIFFERENT standard vSwitch or a DVS proxy switch (unless
--allow-move). Adding to the SAME switch is an idempotent no-op, except that
--reconcile-overrides still updates portgroups whose override excludes the pnic.

An --allow-move records the source switch in the rollback file. --rollback puts the
NIC (and the source portgroups' overrides) back on a standard vSwitch; it refuses,
changing nothing, when the NIC was moved off a DVS.

Usage::

    python -m vcenter.uplink_remediation --host 192.0.2.11 \\
        --switch vSwitch0 --pnic vmnic1 --mode standby            # dry-run preview
    python -m vcenter.uplink_remediation --host 192.0.2.11 \\
        --switch vSwitch0 --pnic vmnic1 --mode standby --ro       # ro preflight
    python -m vcenter.uplink_remediation --host 192.0.2.11 \\
        --switch vSwitch0 --pnic vmnic1 --mode standby --role rw --submit --force   # ACT

    python -m vcenter.uplink_remediation --rollback FILE                        # preview undo
    python -m vcenter.uplink_remediation --rollback FILE --role rw --submit --force  # undo

The preview connects with the read-only account; ``--submit`` names its write role.

Exit codes: 0 = success (incl. dry-run), 1 = host not found / refusal / fault,
2 = ``--submit`` without ``--role``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from pyVmomi import vim

from vcenter.cli import add_role_flags, configure_logging, emit, is_ro_preflight, resolve_role
from vcenter.client import vcenter_session
from vcenter.inventory import find_by_name
from vcenter.uplinks import _attr, _bridge_nics, _explicit_nic_order, _pnic_switch_map

logger = logging.getLogger(__name__)

_VALID_MODES = ("active", "standby")


# ---------------------------------------------------------------------------
# Pure spec read-modify-write helpers
# ---------------------------------------------------------------------------


def _find_switch(host: Any, switch_name: str) -> Any:
    """Return the ``vim.host.VirtualSwitch`` named *switch_name*, or None."""
    for sw in _attr(host, "config", "network", "vswitch", default=[]) or []:
        if _attr(sw, "name") == switch_name:
            return sw
    return None


def _pnic_devices(host: Any) -> set[str]:
    """Return the set of physical-NIC device names present on *host*."""
    return {
        _attr(p, "device")
        for p in (_attr(host, "config", "network", "pnic", default=[]) or [])
        if _attr(p, "device")
    }


def _teaming_order(spec: Any) -> tuple[str | None, tuple[str, ...], tuple[str, ...]]:
    """Return (policy, activeNic, standbyNic) from a switch spec, defaulting empty."""
    teaming = _attr(spec, "policy", "nicTeaming")
    order = _attr(teaming, "nicOrder")
    return (
        _attr(teaming, "policy"),
        tuple(_attr(order, "activeNic", default=[]) or []),
        tuple(_attr(order, "standbyNic", default=[]) or []),
    )


@dataclass(frozen=True)
class _PgOverride:
    """A portgroup whose EXPLICIT teaming override excludes the new uplink."""

    pg: Any  # live vim.host.PortGroup (its .spec is read-modify-written on submit)
    name: str
    before_active: tuple[str, ...]
    before_standby: tuple[str, ...]


def _overriding_portgroups(host: Any, switch_name: str, pnic: str) -> list[_PgOverride]:
    """Portgroups on *switch_name* with a TRUE teaming override that excludes *pnic*.

    A per-portgroup ``nicTeaming.nicOrder`` override beats the vSwitch policy. Only
    an *explicit* override counts: ``nicOrder is None`` means the portgroup inherits
    the vSwitch policy, so the new uplink already applies to it (on a default ESXi
    install 'VM Network' inherits and 'Management Network' overrides). A portgroup that pins an
    explicit order NOT including *pnic* will never use the new uplink until its
    override is also updated (UpdatePortGroup).
    """
    out: list[_PgOverride] = []
    for pg in _attr(host, "config", "network", "portgroup", default=[]) or []:
        if _attr(pg, "spec", "vswitchName") != switch_name:
            continue
        explicit = _explicit_nic_order(pg)
        if explicit is None:
            continue  # inherits the vSwitch policy — the new uplink applies
        active, standby = explicit
        if pnic not in (*active, *standby):
            out.append(
                _PgOverride(
                    pg=pg,
                    name=_attr(pg, "spec", "name", default="?"),
                    before_active=active,
                    before_standby=standby,
                )
            )
    return out


def _apply_portgroup_uplink(pg_spec: Any, pnic: str, mode: str) -> None:
    """Mutate ONLY the portgroup's nicOrder slot for *pnic*; preserve everything else.

    Read-modify-write on the LIVE ``HostPortGroupSpec`` — name, vswitchName, **vlanId**
    and the rest of the policy are left untouched (dropping vlanId here would isolate
    the portgroup, worse than the SPOF). Caller guarantees an explicit override exists
    (``_overriding_portgroups``), so ``policy.nicTeaming.nicOrder`` is present.
    """
    order = pg_spec.policy.nicTeaming.nicOrder
    active = [n for n in (order.activeNic or []) if n != pnic]
    standby = [n for n in (order.standbyNic or []) if n != pnic]
    if mode == "active":
        active.append(pnic)
    else:
        standby.append(pnic)
    order.activeNic = active
    order.standbyNic = standby


def _apply_uplink(spec: Any, pnic: str, mode: str) -> None:
    """Mutate a ``HostVirtualSwitchSpec`` in place: add *pnic* as an uplink + team slot.

    Read-modify-write: preserves every field not being changed (numPorts, mtu,
    security policy, existing uplinks/order). Branches on the live bridge
    type: an existing ``BondBridge`` is extended (keeping beacon/LDP
    config); a ``None``/``SimpleBridge`` is replaced by a fresh ``BondBridge``
    carrying the merged uplink list.
    """
    bridge = _attr(spec, "bridge")
    if isinstance(bridge, vim.host.VirtualSwitch.BondBridge):
        existing = list(bridge.nicDevice or [])
        if pnic not in existing:
            bridge.nicDevice = [*existing, pnic]
    else:
        existing = list(_bridge_nics(bridge))  # scalar-safe (SimpleBridge / None)
        merged = existing if pnic in existing else [*existing, pnic]
        spec.bridge = vim.host.VirtualSwitch.BondBridge(nicDevice=merged)

    policy = _attr(spec, "policy")
    if policy is None:
        policy = vim.host.NetworkPolicy()
        spec.policy = policy
    teaming = _attr(policy, "nicTeaming")
    if teaming is None:
        teaming = vim.host.NetworkPolicy.NicTeamingPolicy()
        policy.nicTeaming = teaming
    order = _attr(teaming, "nicOrder")
    if order is None:
        order = vim.host.NetworkPolicy.NicOrderPolicy()
        teaming.nicOrder = order

    # Idempotent slot placement: drop pnic from both lists, then add to the target.
    active = [n for n in (order.activeNic or []) if n != pnic]
    standby = [n for n in (order.standbyNic or []) if n != pnic]
    if mode == "active":
        active.append(pnic)
    else:
        standby.append(pnic)
    order.activeNic = active
    order.standbyNic = standby


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UplinkResult:
    """Outcome of an assign_uplink() call (dry-run or live)."""

    dry_run: bool
    applied: bool
    already_present: bool
    host: str
    switch: str
    pnic: str
    mode: str
    before_uplinks: tuple[str, ...]
    after_uplinks: tuple[str, ...]
    before_active: tuple[str, ...]
    before_standby: tuple[str, ...]
    after_active: tuple[str, ...]
    after_standby: tuple[str, ...]
    carries_mgmt_vmk: bool
    same_card_as: tuple[str, ...]  # other uplinks already on this switch sharing pnic's card
    # Portgroups whose explicit teaming override excludes pnic (the new uplink won't
    # serve them until reconciled). reconciled_portgroups = those actually updated.
    overriding_portgroups: tuple[str, ...]
    reconciled_portgroups: tuple[str, ...]
    rollback_path: str | None
    warnings: tuple[str, ...]


# ---------------------------------------------------------------------------
# Rollback
# ---------------------------------------------------------------------------


def _write_rollback(path: str, payload: Any) -> None:
    """Atomically write the rollback JSON (temp + os.replace; crash-safe)."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=str)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _moved_from(host: Any, owner: tuple[str, str], pnic: str) -> dict[str, Any]:
    """The source side of an --allow-move, as it is before the move."""
    name, kind = owner
    if kind != "standard":
        return {"switch": name, "kind": kind}
    spec = _attr(_find_switch(host, name), "spec")
    _, active, standby = _teaming_order(spec)
    pinned = []
    for pg in _attr(host, "config", "network", "portgroup", default=[]) or []:
        order = _explicit_nic_order(pg)
        if _attr(pg, "spec", "vswitchName") != name or order is None:
            continue
        if pnic in (*order[0], *order[1]):
            pinned.append(
                {
                    "name": _attr(pg, "spec", "name"),
                    "vlanId": _attr(pg, "spec", "vlanId"),
                    "activeNic": list(order[0]),
                    "standbyNic": list(order[1]),
                }
            )
    return {
        "switch": name,
        "kind": kind,
        "bridge_nicDevice": list(_bridge_nics(_attr(spec, "bridge"))),
        "activeNic": list(active),
        "standbyNic": list(standby),
        "portgroup_overrides": pinned,
    }


# ---------------------------------------------------------------------------
# STAGE -> PAUSE -> SUBMIT
# ---------------------------------------------------------------------------


def assign_uplink(
    si: object,
    host_name: str,
    switch_name: str,
    pnic: str,
    *,
    mode: str = "standby",
    submit: bool = False,
    force: bool = False,
    allow_move: bool = False,
    reconcile_overrides: bool = False,
    rollback_dir: str = ".",
) -> UplinkResult:
    """Assign *pnic* to standard vSwitch *switch_name* as an uplink (STAGE->PAUSE->SUBMIT).

    Args:
        si:                  pyVmomi ServiceInstance (from vcenter_session).
        host_name:           Host name as it appears in inventory (e.g. "192.0.2.11").
        switch_name:         Standard vSwitch to add the uplink to (e.g. "vSwitch0").
        pnic:                Physical NIC device to assign (e.g. "vmnic1"), named explicitly.
        mode:                "standby" (default, safest for a mgmt switch) or "active".
        submit:              False (default) = dry-run; True = execute (requires force).
        force:               Required for submit — gates mutating prod only, never the
                             hard safety refusals.
        allow_move:          Permit stealing *pnic* from another switch (default refuse).
        reconcile_overrides: Also update any portgroup whose EXPLICIT teaming override
                             excludes *pnic* (e.g. a pinned mgmt portgroup), adding it in
                             the same slot — preserving vlanId and every other field. Without
                             this, such portgroups keep their old failover order and the new
                             uplink does NOT serve them (a vSwitch-only "fix" that silently
                             does not protect the mgmt vmk). vSwitch is updated first, then
                             each portgroup (mgmt traffic never moves off the active NIC).
        rollback_dir:        Where to write the rollback JSON (gitignored).

    Raises:
        ValueError: host/switch/pnic not found; host not connected; pnic owned by
            another switch without --allow-move; invalid mode; submit without force;
            a task/API fault.
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}.")

    content = si.RetrieveContent()

    # ---- STAGE: locate host -------------------------------------------------
    host = find_by_name(content, vim.HostSystem, host_name)
    if host is None:
        raise ValueError(
            f"Host '{host_name}' not found in inventory. Verify the name "
            "(hosts are typically named by IP) and the connected account's visibility."
        )
    state = _attr(host, "runtime", "connectionState", default="?")
    if state != "connected":
        raise ValueError(f"Host '{host_name}' is not 'connected' (state={state}); refusing to act.")

    # ---- STAGE: locate switch + pnic (hard refusals, force-independent) ------
    switch = _find_switch(host, switch_name)
    if switch is None:
        raise ValueError(
            f"Standard vSwitch '{switch_name}' not found on host '{host_name}'. "
            "(DVS uplinks cannot be changed from the host — out of scope.)"
        )
    if pnic not in _pnic_devices(host):
        raise ValueError(f"Physical NIC '{pnic}' not present on host '{host_name}'.")

    pnic_owner = _pnic_switch_map(host).get(pnic)  # (switch_name, kind) or None
    already_present = pnic_owner is not None and pnic_owner[0] == switch_name
    if pnic_owner is not None and not already_present and not allow_move:
        owner_name, owner_kind = pnic_owner
        raise ValueError(
            f"Refusing to assign '{pnic}': it is already an uplink on {owner_kind} "
            f"switch '{owner_name}'. Assigning a bound pnic silently steals it "
            f"(DVS-bound pnics raise ResourceInUse). Pass --allow-move to override. "
            f"(Hard safety refusal — not bypassed by --force.)"
        )

    spec = _attr(switch, "spec")
    before_uplinks = _bridge_nics(_attr(spec, "bridge"))
    policy_name, before_active, before_standby = _teaming_order(spec)

    # Same-card detection: other uplinks already on this switch sharing pnic's card.
    pnics_by_dev = {
        _attr(p, "device"): p for p in (_attr(host, "config", "network", "pnic", default=[]) or [])
    }

    def _card(dev: str) -> str | None:
        # PCI funcs of one card share domain:bus:device, differing only in the
        # trailing ".function" (e.g. 0000:3b:00.0 and 0000:3b:00.1). Strip it so
        # both ports of a dual-port NIC group together.
        pci = _attr(pnics_by_dev.get(dev), "pci")
        return pci.rsplit(".", 1)[0] if pci else None

    pnic_card = _card(pnic)
    same_card = tuple(
        u for u in before_uplinks if u != pnic and pnic_card is not None and _card(u) == pnic_card
    )

    # ---- STAGE: compute the after-state (pure; no mutation yet) --------------
    if already_present:
        after_uplinks, after_active, after_standby = (
            before_uplinks,
            before_active,
            before_standby,
        )
    else:
        after_uplinks = (*before_uplinks, pnic)
        active = [n for n in before_active if n != pnic]
        standby = [n for n in before_standby if n != pnic]
        if mode == "active":
            active.append(pnic)
        else:
            standby.append(pnic)
        after_active, after_standby = tuple(active), tuple(standby)

    from vcenter.uplinks import _management_switch_names

    carries_mgmt = switch_name in _management_switch_names(host)
    # Also for an already-present pnic: an earlier run may have left an override behind.
    overrides = _overriding_portgroups(host, switch_name, pnic)
    override_names = tuple(o.name for o in overrides)
    reconciled_names = override_names if (overrides and reconcile_overrides) else ()
    no_op = already_present and not reconciled_names

    moved_from = (
        _moved_from(host, pnic_owner, pnic)
        if pnic_owner is not None and not already_present
        else None
    )

    warnings: list[str] = []
    if moved_from is not None:
        undo = (
            "--rollback puts it back"
            if moved_from["kind"] == "standard"
            else "--rollback cannot restore a DVS uplink"
        )
        warnings.append(f"{pnic} moves off '{moved_from['switch']}'; {undo}")
    for o in overrides:
        pinned = [*o.before_active, *o.before_standby]
        if reconcile_overrides:
            warnings.append(
                f"portgroup '{o.name}' has a teaming override ({pinned}) excluding {pnic} -- "
                f"it WILL ALSO be updated to add {pnic} as {mode} (preserving vlanId)"
            )
        else:
            warnings.append(
                f"portgroup '{o.name}' has a teaming override ({pinned}) excluding {pnic} -- "
                f"it will NOT use the new uplink until reconciled; pass --reconcile-overrides "
                f"to also update it (else this is a vSwitch-only change that does NOT protect "
                f"a vmk pinned to that portgroup)"
            )
    if same_card:
        warnings.append(
            f"{pnic} shares a physical card (pci={pnic_card}) with {list(same_card)} -- "
            f"this is cable/port/SFP redundancy, NOT card/PCI-failure redundancy"
        )

    # ---- STAGE: capture rollback BEFORE any mutation (incl. dry-run) ---------
    rollback_path: str | None = None
    if not no_op:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        safe_host = host_name.replace("/", "_").replace(":", "_")
        rollback_path = os.path.join(
            rollback_dir, f"uplink-rollback-{safe_host}-{switch_name}-{stamp}.json"
        )
        _write_rollback(
            rollback_path,
            {
                "host": host_name,
                "switch": switch_name,
                "captured_utc": stamp,
                "added_pnic": pnic,
                "moved_from": moved_from,
                "reconcile_overrides": reconcile_overrides,
                "original": {
                    "numPorts": _attr(switch, "numPorts"),
                    "mtu": _attr(switch, "mtu"),
                    "bridge_nicDevice": list(before_uplinks),
                    "teaming_policy": policy_name,
                    "activeNic": list(before_active),
                    "standbyNic": list(before_standby),
                },
                "portgroup_overrides": [
                    {
                        "name": o.name,
                        "vlanId": _attr(o.pg, "spec", "vlanId"),
                        "activeNic": list(o.before_active),
                        "standbyNic": list(o.before_standby),
                    }
                    for o in overrides
                ],
                "restore_hint": (
                    "Rebuild a HostVirtualSwitchSpec from 'original' and call "
                    "HostNetworkSystem.UpdateVirtualSwitch(switch, spec); a single-uplink "
                    "bridge restores as BondBridge(nicDevice=[<the one nic>]) or removes the "
                    "bridge if it was empty. For each portgroup_overrides entry, restore via "
                    "UpdatePortGroup(name, spec) resetting nicOrder to its activeNic/standbyNic "
                    "and KEEPING vlanId. CAVEAT: upstream physical-switch/cabling state is NOT "
                    "captured here and cannot be rolled back from vCenter. "
                    "Apply with: python -m vcenter.uplink_remediation --rollback <this file>."
                ),
            },
        )

    logger.info(
        "Uplink STAGE | host=%s switch=%s add=%s mode=%s before=%s after=%s mgmt=%s rollback=%s",
        host_name,
        switch_name,
        pnic,
        mode,
        list(before_uplinks),
        list(after_uplinks),
        carries_mgmt,
        rollback_path,
    )

    def _result(*, dry_run: bool, applied: bool, reconciled: tuple[str, ...]) -> UplinkResult:
        return UplinkResult(
            dry_run=dry_run,
            applied=applied,
            already_present=already_present,
            host=host_name,
            switch=switch_name,
            pnic=pnic,
            mode=mode,
            before_uplinks=before_uplinks,
            after_uplinks=after_uplinks,
            before_active=before_active,
            before_standby=before_standby,
            after_active=after_active,
            after_standby=after_standby,
            carries_mgmt_vmk=carries_mgmt,
            same_card_as=same_card,
            overriding_portgroups=override_names,
            reconciled_portgroups=reconciled,
            rollback_path=rollback_path,
            warnings=tuple(warnings),
        )

    # ---- PAUSE: dry-run / preflight / idempotent no-op -----------------------
    if no_op:
        logger.info("'%s' is already an uplink on '%s' — no change.", pnic, switch_name)
        return _result(dry_run=not submit, applied=False, reconciled=())
    if not submit:
        return _result(dry_run=True, applied=False, reconciled=reconciled_names)

    # ---- SUBMIT: execute (requires force) -----------------------------------
    if not force:
        raise ValueError(
            "Refusing to mutate prod without --force. Re-run with --submit --force "
            "once you have confirmed the uplink's switch-port segment and the rollback file."
        )

    network_system = _attr(host, "configManager", "networkSystem")
    if network_system is None:
        raise ValueError(f"Host '{host_name}' exposes no networkSystem; cannot update switch.")

    # Step 1: vSwitch first — vmnic1 becomes an uplink, but mgmt traffic does NOT
    # move yet (the portgroup override still pins the active NIC). This ordering
    # also guarantees the uplink exists on the switch before any portgroup
    # references it as a failover NIC.
    # An already-present pnic needs no switch write, only step 2.
    if not already_present:
        _apply_uplink(spec, pnic, mode)
        logger.info(
            "UpdateVirtualSwitch | host=%s switch=%s spec.bridge.nicDevice=%s",
            host_name,
            switch_name,
            list(after_uplinks),
        )
        try:
            network_system.UpdateVirtualSwitch(vswitchName=switch_name, spec=spec)
        except TimeoutError as exc:
            raise ValueError(
                f"UpdateVirtualSwitch timed out for '{switch_name}' on '{host_name}': {exc}. "
                f"The outcome is unknown: re-read the switch before retrying; "
                f"rollback: {rollback_path}."
            ) from exc
        except Exception as exc:
            raise ValueError(
                f"UpdateVirtualSwitch failed for '{switch_name}' on '{host_name}': {exc}. "
                f"No partial state expected (single atomic call); rollback: {rollback_path}."
            ) from exc
        logger.info("Assigned '%s' to '%s' as %s uplink.", pnic, switch_name, mode)

    # Step 2: reconcile portgroup overrides (mgmt vmk gains failover). Read-modify-
    # write each pg.spec mutating ONLY nicOrder (vlanId et al. preserved). On a
    # failure here the vSwitch add stands as a harmless unused standby — we do NOT
    # auto-unwind it (it is inert for mgmt on its own); we report and stop.
    reconciled: list[str] = []
    if reconcile_overrides:
        for o in overrides:
            _apply_portgroup_uplink(o.pg.spec, pnic, mode)
            logger.info(
                "UpdatePortGroup | pg='%s' nicOrder.standby+=%s (vlanId preserved)", o.name, pnic
            )
            try:
                network_system.UpdatePortGroup(pgName=o.name, portgrp=o.pg.spec)
            except TimeoutError as exc:
                raise ValueError(
                    f"UpdatePortGroup timed out for '{o.name}' on '{host_name}': {exc}. "
                    f"The vSwitch uplink add SUCCEEDED. The portgroup's outcome is unknown: "
                    f"re-read '{o.name}' before retrying; rollback: {rollback_path}."
                ) from exc
            except Exception as exc:
                switch_state = (
                    f"'{pnic}' was already an uplink on '{switch_name}' (switch unchanged)."
                    if already_present
                    else f"The vSwitch uplink add SUCCEEDED — {pnic} is now an inert unused "
                    f"standby on '{switch_name}' (no mgmt impact)."
                )
                raise ValueError(
                    f"UpdatePortGroup failed for '{o.name}' on '{host_name}': {exc}. "
                    f"{switch_state} Portgroup '{o.name}' was NOT updated, so its pinned vmk "
                    f"still lacks failover. rollback: {rollback_path}."
                ) from exc
            reconciled.append(o.name)

    return _result(dry_run=False, applied=True, reconciled=tuple(reconciled))


# ---------------------------------------------------------------------------
# Apply a rollback file
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RollbackResult:
    """Outcome of a rollback_uplink() call (dry-run or live)."""

    dry_run: bool
    applied: bool
    host: str
    switch: str
    pnic: str
    before_uplinks: tuple[str, ...]
    after_uplinks: tuple[str, ...]
    before_active: tuple[str, ...]
    before_standby: tuple[str, ...]
    after_active: tuple[str, ...]
    after_standby: tuple[str, ...]
    restored_portgroups: tuple[str, ...]
    rollback_path: str
    restored_source: str | None = None  # the switch an --allow-move NIC goes back to


@dataclass(frozen=True)
class _SavedPortgroup:
    name: str
    active: tuple[str, ...]
    standby: tuple[str, ...]


@dataclass(frozen=True)
class _SavedSource:
    """Where an --allow-move took the NIC from. Only a standard switch is restorable."""

    switch: str
    kind: str
    uplinks: tuple[str, ...] = ()
    active: tuple[str, ...] = ()
    standby: tuple[str, ...] = ()
    portgroups: tuple[_SavedPortgroup, ...] = ()


@dataclass(frozen=True)
class _SavedState:
    host: str
    switch: str
    added_pnic: str
    uplinks: tuple[str, ...]
    active: tuple[str, ...]
    standby: tuple[str, ...]
    portgroups: tuple[_SavedPortgroup, ...]
    source: _SavedSource | None


def _names(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise TypeError(f"expected a list of names, got {value!r}")
    return tuple(value)


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise TypeError(f"expected a name, got {value!r}")
    return value


def _saved_portgroups(value: Any) -> tuple[_SavedPortgroup, ...]:
    return tuple(
        _SavedPortgroup(_text(pg["name"]), _names(pg["activeNic"]), _names(pg["standbyNic"]))
        for pg in value
    )


def _saved_source(value: Any) -> _SavedSource | None:
    if value is None:
        return None
    switch, kind = _text(value["switch"]), _text(value["kind"])
    if kind != "standard":
        return _SavedSource(switch, kind)
    return _SavedSource(
        switch,
        kind,
        _names(value["bridge_nicDevice"]),
        _names(value["activeNic"]),
        _names(value["standbyNic"]),
        _saved_portgroups(value["portgroup_overrides"]),
    )


def _read_rollback(path: str) -> _SavedState:
    """Parse a rollback file strictly; anything unexpected is a refusal."""
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        original = data["original"]
        return _SavedState(
            host=_text(data["host"]),
            switch=_text(data["switch"]),
            added_pnic=_text(data["added_pnic"]),
            uplinks=_names(original["bridge_nicDevice"]),
            active=_names(original["activeNic"]),
            standby=_names(original["standbyNic"]),
            portgroups=_saved_portgroups(data["portgroup_overrides"]),
            source=_saved_source(data.get("moved_from")),
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Cannot use rollback file '{path}': {exc!r}") from exc


def _is_ours(
    current: tuple[tuple[str, ...], tuple[str, ...]],
    saved: tuple[tuple[str, ...], tuple[str, ...]],
    added: str,
) -> bool:
    """True when *current* is the saved order, at most with the added pnic slotted in."""

    def without(order: tuple[tuple[str, ...], tuple[str, ...]]) -> list[list[str]]:
        return [[n for n in slot if n != added] for slot in order]

    return current == saved or without(current) == without(saved)


def _portgroups_on(host: Any, switch_name: str) -> dict[str, Any]:
    return {
        _attr(pg, "spec", "name"): pg
        for pg in _attr(host, "config", "network", "portgroup", default=[]) or []
        if _attr(pg, "spec", "vswitchName") == switch_name
    }


def _to_restore(
    on_switch: dict[str, Any],
    saved: tuple[_SavedPortgroup, ...],
    switch_name: str,
    added: str,
) -> list[tuple[_SavedPortgroup, Any]]:
    """The saved portgroups that differ now; refuses one that changed some other way."""
    restore: list[tuple[_SavedPortgroup, Any]] = []
    for want in saved:
        pg = on_switch.get(want.name)
        if pg is None:
            raise ValueError(f"Portgroup '{want.name}' is not on switch '{switch_name}'.")
        current = _explicit_nic_order(pg)
        if current is None or not _is_ours(current, (want.active, want.standby), added):
            raise ValueError(
                f"Portgroup '{want.name}' changed since the rollback file was written "
                f"(override={current}); refusing."
            )
        if current != (want.active, want.standby):
            restore.append((want, pg))
    return restore


def _restore_switch_spec(
    spec: Any,
    uplinks: tuple[str, ...],
    active: tuple[str, ...],
    standby: tuple[str, ...],
) -> None:
    """Put a saved uplink list and teaming order back into a live switch spec."""
    if not uplinks:
        spec.bridge = None
    elif isinstance(_attr(spec, "bridge"), vim.host.VirtualSwitch.BondBridge):
        spec.bridge.nicDevice = list(uplinks)
    else:
        spec.bridge = vim.host.VirtualSwitch.BondBridge(nicDevice=list(uplinks))
    teaming = _attr(spec, "policy", "nicTeaming")
    if teaming is not None:
        teaming.nicOrder = (
            vim.host.NetworkPolicy.NicOrderPolicy(activeNic=list(active), standbyNic=list(standby))
            if active or standby
            else None
        )


def _plan_source(
    host: Any, source: _SavedSource, added: str, target: str
) -> tuple[Any, list[tuple[_SavedPortgroup, Any]]]:
    """Return (switch spec to rewrite or None, portgroups to restore) for a moved NIC."""
    owner = _pnic_switch_map(host).get(added)
    if source.kind != "standard":
        if owner == (source.switch, source.kind):
            return None, []
        raise ValueError(
            f"'{added}' was moved off {source.kind} switch '{source.switch}', which this "
            "command cannot restore; return it in vCenter. Nothing changed."
        )
    if owner is not None and owner[0] not in (source.switch, target):
        raise ValueError(f"'{added}' is now an uplink on '{owner[0]}'; refusing.")
    switch = _find_switch(host, source.switch)
    if switch is None:
        raise ValueError(f"Source vSwitch '{source.switch}' is gone; refusing.")
    spec = _attr(switch, "spec")
    uplinks = _bridge_nics(_attr(spec, "bridge"))
    _, active, standby = _teaming_order(spec)
    others = sorted(n for n in uplinks if n != added)
    if others != sorted(n for n in source.uplinks if n != added) or not _is_ours(
        (active, standby), (source.active, source.standby), added
    ):
        raise ValueError(
            f"vSwitch '{source.switch}' changed since the rollback file was written "
            f"(uplinks={list(uplinks)} active={list(active)} standby={list(standby)}); refusing."
        )
    differs = sorted(uplinks) != sorted(source.uplinks) or (active, standby) != (
        source.active,
        source.standby,
    )
    on_switch = _portgroups_on(host, source.switch)
    return (spec if differs else None), _to_restore(
        on_switch, source.portgroups, source.switch, added
    )


def rollback_uplink(
    si: object, rollback_path: str, *, submit: bool = False, force: bool = False
) -> RollbackResult:
    """Restore the switch and portgroup teaming saved in *rollback_path*.

    A NIC taken from another standard switch by --allow-move goes back there too.

    Refuses when the host no longer looks like "saved state plus this tool's change",
    so a later manual change is never overwritten. Portgroups are restored before the
    switch: a portgroup must not name a NIC that has left the switch. The source side
    of a move follows, switch first.

    Raises:
        ValueError: unreadable file; host/switch/portgroup missing; drift; a restore
            that would leave a management switch with no linked uplink; submit
            without force; an API fault.
    """
    saved = _read_rollback(rollback_path)
    content = si.RetrieveContent()
    host = find_by_name(content, vim.HostSystem, saved.host)
    if host is None:
        raise ValueError(f"Host '{saved.host}' not found in inventory.")
    state = _attr(host, "runtime", "connectionState", default="?")
    if state != "connected":
        raise ValueError(f"Host '{saved.host}' is not 'connected' (state={state}); refusing.")
    switch = _find_switch(host, saved.switch)
    if switch is None:
        raise ValueError(f"Standard vSwitch '{saved.switch}' not found on host '{saved.host}'.")

    spec = _attr(switch, "spec")
    uplinks = _bridge_nics(_attr(spec, "bridge"))
    _, active, standby = _teaming_order(spec)
    added = saved.added_pnic
    others = sorted(n for n in uplinks if n != added)
    if (
        others != sorted(n for n in saved.uplinks if n != added)
        or (added in saved.uplinks and added not in uplinks)
        or not _is_ours((active, standby), (saved.active, saved.standby), added)
    ):
        raise ValueError(
            f"vSwitch '{saved.switch}' changed since the rollback file was written "
            f"(uplinks={list(uplinks)} active={list(active)} standby={list(standby)}); refusing."
        )
    removing = added in uplinks and added not in saved.uplinks

    on_switch = _portgroups_on(host, saved.switch)
    restore = _to_restore(on_switch, saved.portgroups, saved.switch, added)
    source = saved.source
    source_spec, source_restore = (
        _plan_source(host, source, added, saved.switch) if source else (None, [])
    )
    returning = source.switch if source and (source_spec or source_restore) else None
    if removing:
        listed = {want.name for want in saved.portgroups}
        for name, pg in on_switch.items():
            order = _explicit_nic_order(pg)
            if name not in listed and order is not None and added in (*order[0], *order[1]):
                raise ValueError(
                    f"Portgroup '{name}' pins '{added}' and is not in the rollback file; refusing."
                )

    switch_differs = removing or (active, standby) != (saved.active, saved.standby)
    if switch_differs:
        from vcenter.uplinks import _management_switch_names

        linked = {
            _attr(p, "device")
            for p in _attr(host, "config", "network", "pnic", default=[]) or []
            if _attr(p, "linkSpeed") is not None
        }
        if saved.switch in _management_switch_names(host) and not linked & set(saved.uplinks):
            raise ValueError(
                f"Restoring '{saved.switch}' would leave management with no link on "
                f"{list(saved.uplinks)}; refusing."
            )

    def _result(*, dry_run: bool, applied: bool) -> RollbackResult:
        return RollbackResult(
            dry_run=dry_run,
            applied=applied,
            host=saved.host,
            switch=saved.switch,
            pnic=added,
            before_uplinks=uplinks,
            after_uplinks=saved.uplinks,
            before_active=active,
            before_standby=standby,
            after_active=saved.active,
            after_standby=saved.standby,
            restored_portgroups=tuple(want.name for want, _ in [*restore, *source_restore]),
            rollback_path=rollback_path,
            restored_source=returning,
        )

    if not submit:
        return _result(dry_run=True, applied=False)
    if not (restore or switch_differs or returning):
        return _result(dry_run=False, applied=False)
    if not force:
        raise ValueError("Refusing to mutate prod without --force.")
    network_system = _attr(host, "configManager", "networkSystem")
    if network_system is None:
        raise ValueError(f"Host '{saved.host}' exposes no networkSystem; cannot restore.")

    def _restore_portgroups(items: list[tuple[_SavedPortgroup, Any]], state: str) -> None:
        for want, pg in items:
            order = pg.spec.policy.nicTeaming.nicOrder
            order.activeNic = list(want.active)
            order.standbyNic = list(want.standby)
            logger.info("UpdatePortGroup | pg='%s' restore nicOrder", want.name)
            try:
                network_system.UpdatePortGroup(pgName=want.name, portgrp=pg.spec)
            except Exception as exc:
                raise ValueError(
                    f"UpdatePortGroup failed for '{want.name}': {exc}. {state}; "
                    f"re-run --rollback {rollback_path} after re-reading the host."
                ) from exc

    def _write_switch(name: str, switch_spec: Any) -> None:
        try:
            network_system.UpdateVirtualSwitch(vswitchName=name, spec=switch_spec)
        except Exception as exc:
            raise ValueError(
                f"UpdateVirtualSwitch failed for '{name}': {exc}. Re-read the switch "
                f"before re-running --rollback {rollback_path}."
            ) from exc

    _restore_portgroups(restore, "The switch is unchanged")
    if switch_differs:
        _restore_switch_spec(spec, saved.uplinks, saved.active, saved.standby)
        logger.info(
            "UpdateVirtualSwitch | switch=%s restore uplinks=%s", saved.switch, list(saved.uplinks)
        )
        _write_switch(saved.switch, spec)
    # The NIC is off the target now, so the source switch can take it back.
    if source and source_spec is not None:
        _restore_switch_spec(source_spec, source.uplinks, source.active, source.standby)
        logger.info(
            "UpdateVirtualSwitch | switch=%s restore uplinks=%s",
            source.switch,
            list(source.uplinks),
        )
        _write_switch(source.switch, source_spec)
    _restore_portgroups(source_restore, "The source switch is restored")

    return _result(dry_run=False, applied=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _render_rollback(result: RollbackResult) -> str:
    changes = (
        result.restored_source
        or result.restored_portgroups
        or (
            (result.before_uplinks, result.before_active, result.before_standby)
            != (result.after_uplinks, result.after_active, result.after_standby)
        )
    )
    verb = "[SUBMITTED]" if result.applied else "[DRY RUN]" if result.dry_run else "[NO-OP]"
    lines = [
        f"{verb} rollback of '{result.pnic}' on '{result.switch}' (host {result.host})"
        + ("" if changes else ": already in the saved state, nothing to change."),
        f"  vSwitch uplinks : {list(result.before_uplinks)}  ->  {list(result.after_uplinks)}",
        f"  vSwitch active  : {list(result.before_active)}  ->  {list(result.after_active)}",
        f"  vSwitch standby : {list(result.before_standby)}  ->  {list(result.after_standby)}",
    ]
    if result.restored_source:
        lines.append(f"  '{result.pnic}' goes back to vSwitch '{result.restored_source}'")
    if result.restored_portgroups:
        lines.append(f"  portgroup overrides restored: {list(result.restored_portgroups)}")
    return "\n".join(lines)


def _render_human(result: UplinkResult) -> str:
    if result.already_present:
        already = f"'{result.pnic}' is already an uplink on '{result.switch}' (host {result.host})."
        if not result.reconciled_portgroups:
            head = f"[NO-OP] {already} Nothing to change."
        elif result.applied:
            head = f"[SUBMITTED] {already} Portgroup overrides reconciled."
        else:
            head = f"[DRY RUN] {already} Would reconcile the portgroup overrides."
    elif result.applied:
        head = f"[SUBMITTED] assigned '{result.pnic}' to '{result.switch}' as {result.mode} uplink."
    else:
        head = (
            f"[DRY RUN] would assign '{result.pnic}' to '{result.switch}' "
            f"as a {result.mode} uplink (host {result.host})."
        )
    lines = [
        head,
        f"  switch carries mgmt vmk : {result.carries_mgmt_vmk}",
        f"  vSwitch uplinks : {list(result.before_uplinks)}  ->  {list(result.after_uplinks)}",
        f"  vSwitch active  : {list(result.before_active)}  ->  {list(result.after_active)}",
        f"  vSwitch standby : {list(result.before_standby)}  ->  {list(result.after_standby)}",
    ]
    if result.overriding_portgroups:
        if not result.reconciled_portgroups:
            verb = "NOT reconciled (pass --reconcile-overrides)"
        elif result.applied:
            verb = "RECONCILED"
        else:
            verb = "will reconcile"
        lines.append(
            f"  portgroup overrides excluding {result.pnic}: {list(result.overriding_portgroups)} "
            f"-> {verb}"
        )
    lines.append(f"  rollback : {result.rollback_path or '(none — no change)'}")
    for w in result.warnings:
        lines.append(f"  WARN: {w}")
    if not result.applied and not result.already_present:
        lines.append("  NOTE: CDP/LLDP cannot prove the new uplink's switch-port VLAN/segment —")
        lines.append("        confirm it physically before --submit. Pass --submit --force to act.")
    return "\n".join(lines)


def _main(argv: list[str] | None = None) -> int:
    configure_logging()

    from vcenter.config import load_env_config

    # Non-secret settings only; the password comes from the process (secret manager).
    load_env_config()

    parser = argparse.ArgumentParser(
        description="Supervised physical-uplink (vmnic) assignment + teaming (dry-run by default).",
    )
    parser.add_argument("--host", help="Host name as in inventory (e.g. 192.0.2.11)")
    parser.add_argument("--switch", help="Standard vSwitch name (e.g. vSwitch0)")
    parser.add_argument("--pnic", help="Physical NIC to assign (e.g. vmnic1)")
    parser.add_argument(
        "--rollback",
        metavar="FILE",
        help=(
            "Rollback action: restore the switch and portgroup teaming saved in FILE "
            "(takes no --host/--switch/--pnic; same --submit --force --role rw gate)."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=_VALID_MODES,
        help="Teaming slot for the new uplink (default: standby — safest for a mgmt switch).",
    )
    parser.add_argument(
        "--allow-move",
        action="store_true",
        help="Permit reassigning a pnic already bound to another switch (default: refuse).",
    )
    parser.add_argument(
        "--reconcile-overrides",
        action="store_true",
        help=(
            "Also update any portgroup whose explicit teaming override excludes the new "
            "uplink (e.g. a pinned management portgroup), adding it in the same slot and "
            "preserving vlanId. Without this, such a vmk keeps its old single-NIC failover."
        ),
    )
    parser.add_argument(
        "--rollback-dir", default=".", help="Directory for the rollback JSON (gitignored)"
    )
    parser.add_argument("--submit", action="store_true", help="Execute (default: dry-run preview)")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Required with --submit to mutate prod (never overrides hard safety refusals)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit a machine-readable JSON object instead of a human-readable report.",
    )
    add_role_flags(parser, default_role=None)
    args = parser.parse_args(argv)

    targets = (args.host, args.switch, args.pnic)
    if args.rollback:
        if any(targets) or args.mode or args.allow_move or args.reconcile_overrides:
            parser.error("--rollback takes its targets from the file")
    elif not all(targets):
        parser.error("--host, --switch and --pnic are required (or use --rollback FILE)")

    role = resolve_role(args, "ro")
    submit = bool(getattr(args, "submit", False)) and not is_ro_preflight(args)
    if is_ro_preflight(args) and not args.as_json:
        print("[PREFLIGHT] read-only validation (role=ro, no mutation)")
    if submit and args.role is None:
        print("[ROLE DENIED] --submit changes host networking; pass --role rw.", file=sys.stderr)
        return 2

    result: UplinkResult | RollbackResult
    with vcenter_session(role=role) as si:
        try:
            if args.rollback:
                result = rollback_uplink(si, args.rollback, submit=submit, force=args.force)
            else:
                result = assign_uplink(
                    si,
                    args.host,
                    args.switch,
                    args.pnic,
                    mode=args.mode or "standby",
                    submit=submit,
                    force=args.force,
                    allow_move=args.allow_move,
                    reconcile_overrides=args.reconcile_overrides,
                    rollback_dir=args.rollback_dir,
                )
        except ValueError as exc:
            # stderr so a --json consumer's stdout stays empty/parseable.
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    human = (
        _render_rollback(result) if isinstance(result, RollbackResult) else _render_human(result)
    )
    emit(result, as_json=args.as_json, human=human)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
