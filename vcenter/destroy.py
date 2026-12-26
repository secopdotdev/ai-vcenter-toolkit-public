"""VM teardown via pyVmomi — safe destroy with STAGE → PAUSE → SUBMIT pattern.

STAGE → PAUSE → SUBMIT:
  - submit=False (default): inspect power state, print preview. NO mutation.
  - submit=True:            power off (if needed + force), then Destroy.

Safety rules
  - Running VM without ``force=True`` is always refused — in both dry-run and submit
    modes.  This means an operator who runs a plain dry-run on a running VM is told
    up-front that they will need ``--force`` before any action can proceed.  This is
    intentional: the refuse-by-default check fires before the dry-run/submit split so
    there is no "preview says OK, submit then raises" surprise.
"""

from __future__ import annotations

import argparse
import ipaddress
import logging
import shlex
import sys
import time
from dataclasses import dataclass

from pyVmomi import vim

from vcenter.cli import add_role_flags, is_ro_preflight, resolve_role
from vcenter.client import vcenter_session
from vcenter.guest import sshconfig
from vcenter.guest.creds import default_creds_paths
from vcenter.guest.vault import GuestVaultError, guest_vault, item_name
from vcenter.inventory import find_vm, find_vms
from vcenter.safety import ApprovalRequiredError, OffLimitsError, add_safety_flags, run_safety_check
from vcenter.tasks import run_task

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DestroyResult
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DestroyResult:
    """Outcome of a destroy() call, returned whether dry-run or live."""

    dry_run: bool
    name: str
    was_powered_on: bool
    powered_off: bool  # True only when we actually issued a PowerOffVM_Task
    destroyed: bool  # True only when Destroy_Task completed
    guest_ips: tuple[str, ...] = ()  # read before power-off; their host keys are evicted
    name_shared: bool = False  # another VM has this name, so name-keyed traces stay


class DestroyError(ValueError):
    """Destroy_Task failed; ``result`` says what had already happened to the VM."""

    def __init__(self, message: str, result: DestroyResult) -> None:
        super().__init__(message)
        self.result = result


class VMNotFoundError(ValueError):
    """No VM of that name is visible to the connected account."""


def _guest_ips(vm: object) -> tuple[str, ...]:
    """The addresses VMware Tools reports for *vm*. Guest-controlled, so parsed."""
    guest = getattr(vm, "guest", None)
    reported = [getattr(guest, "ipAddress", None)]
    for nic in getattr(guest, "net", None) or []:
        reported.extend(getattr(nic, "ipAddress", None) or [])
    found: list[str] = []
    for value in reported:
        if not isinstance(value, str):
            continue
        try:
            address = ipaddress.ip_address(value)
        except ValueError:
            continue
        if not (address.is_loopback or address.is_link_local):
            found.append(str(address))
    return tuple(dict.fromkeys(found))


# ---------------------------------------------------------------------------
# destroy — STAGE → PAUSE → SUBMIT
# ---------------------------------------------------------------------------


def destroy(
    si: object,
    name: str,
    *,
    submit: bool = False,
    force: bool = False,
    timeout: int = 300,
    safety_config_path: str | None = None,
    approved: bool = False,
) -> DestroyResult:
    """Destroy (delete) a VM from vCenter inventory.

    submit=False (default): inspect power state, print a preview of planned
        actions, return DestroyResult(dry_run=True).  NO vCenter mutation.
    submit=True: power off if running (requires force=True), then destroy.

    Safety:
        A powered-on VM is refused — raising ValueError — regardless of whether
        submit is True or False, UNLESS force=True.  This is intentional: running
        a dry-run on a live VM without ``force`` tells the operator what they need
        to do before the destroy can proceed, rather than issuing a misleading
        "preview OK" that would then raise on submit.

    Args:
        si:      pyVmomi ServiceInstance (from vcenter_session).
        name:    Name of the VM to destroy.
        submit:  If False (default), preview only.  If True, execute destruction.
        force:   Required to destroy a powered-on VM; power-off is issued first.
        timeout: Maximum seconds to wait for power-off and destroy tasks.
                 Defaults to 300 s.

    Raises:
        VMNotFoundError: no VM of that name (a ValueError).
        ValueError: powered-on without force; power-off fault.
        DestroyError: the destroy task failed, possibly after the power-off.
        SafetyError: submit=True and the safety config does not allow this VM.
    """
    # Enforced here as well as in _main(), so an importer cannot skip it.
    if submit:
        run_safety_check(
            name,
            "destroy",
            safety_config_path=safety_config_path,
            approved=approved,
            submit=True,
        )
    content = si.RetrieveContent()  # type: ignore[attr-defined]

    # ---- STAGE: locate VM ----------------------------------------------------
    vm = find_vm(content, name)
    if vm is None:
        raise VMNotFoundError(
            f"VM '{name}' not found in vCenter inventory. "
            "Verify the VM name and that it is visible to the connected account."
        )

    power_state = vm.runtime.powerState  # type: ignore[attr-defined]
    powered_on = power_state != vim.VirtualMachinePowerState.poweredOff  # type: ignore[attr-defined]

    # ---- STAGE: refuse-by-default safety (fires in BOTH modes) ---------------
    # Covers powered-on AND suspended — anything not explicitly poweredOff is unsafe.
    if powered_on and not force:
        raise ValueError(
            f"VM '{name}' is currently powered on. "
            "Power it off first, or pass --force to power it off automatically "
            "before destroying."
        )

    name_shared = len(find_vms(content, name)) > 1  # counted while this VM still exists

    # ---- PAUSE: dry-run preview -----------------------------------------------
    power_action = "would power off, then" if powered_on else "would"
    logger.info(
        "Destroy preview | name=%s powered_on=%s force=%s action='%s destroy'",
        name,
        powered_on,
        force,
        power_action,
    )

    if not submit:
        print(
            f"[DRY RUN] destroy '{name}'\n"
            f"  powered_on : {powered_on}\n"
            f"  force      : {force}\n"
            f"  actions    : {power_action} destroy\n"
            "Pass --submit to execute."
        )
        return DestroyResult(
            dry_run=True,
            name=name,
            was_powered_on=powered_on,
            powered_off=False,
            destroyed=False,
            name_shared=name_shared,
        )

    guest_ips = _guest_ips(vm)  # gone once the VM is powered off

    # ---- SUBMIT: execute power-off (if needed) + destroy ---------------------
    powered_off = False

    if powered_on:
        # force must be True here — the guard above would have raised otherwise
        logger.info("Powering off VM '%s' ...", name)
        try:
            task = vm.PowerOffVM_Task()  # type: ignore[attr-defined]
            run_task(task, timeout=float(timeout))
        except vim.fault.InvalidPowerState as exc:
            raise ValueError(
                f"Power-off failed for '{name}': VM power state is invalid — {exc}"
            ) from exc
        except vim.fault.InvalidState as exc:
            raise ValueError(f"Power-off failed for '{name}': invalid VM state — {exc}") from exc
        except Exception as exc:
            raise ValueError(f"Power-off task for '{name}' failed: {exc}") from exc
        powered_off = True
        logger.info("VM '%s' powered off.", name)

    logger.info("Destroying VM '%s' ...", name)
    try:
        task = vm.Destroy_Task()  # type: ignore[attr-defined]
        run_task(task, timeout=float(timeout))
    except Exception as exc:
        reason = (
            f"Destroy failed for '{name}': invalid VM state — {exc}"
            if isinstance(exc, vim.fault.InvalidState)
            else f"Destroy task for '{name}' failed: {exc}"
        )
        if powered_off:
            reason += (
                " The VM was powered off and is left off; re-run this destroy, or power it "
                "back on with vcenter.power."
            )
        if isinstance(exc, TimeoutError):
            reason += (
                " The task may still finish. Then re-run this destroy, which lists what is left "
                "on this workstation; also forget the host keys of the addresses the guest "
                f"reported: {', '.join(guest_ips) or 'none'}."
            )
        raise DestroyError(
            reason,
            DestroyResult(
                dry_run=False,
                name=name,
                was_powered_on=powered_on,
                powered_off=powered_off,
                destroyed=False,
            ),
        ) from exc

    logger.info("VM '%s' destroyed.", name)
    return DestroyResult(
        dry_run=False,
        name=name,
        was_powered_on=powered_on,
        powered_off=powered_off,
        destroyed=True,
        guest_ips=guest_ips,
        name_shared=name_shared,
    )


# ---------------------------------------------------------------------------
# De-onboarding
# ---------------------------------------------------------------------------


def _canonical(address: str) -> str:
    """One spelling per IP address; anything else is returned unchanged (PURE)."""
    try:
        return str(ipaddress.ip_address(address))
    except ValueError:
        return address


def _warn(todo: str) -> None:
    print(f"warning: VM destroyed; {todo}", file=sys.stderr)


def _deonboard(name: str, guest_ips: tuple[str, ...], *, name_shared: bool) -> None:
    """Remove this workstation's traces of a destroyed VM.

    The SSH config block, the host keys (a reused DHCP address would meet the old
    one) and the local credential copies. A host key stays when another managed
    block uses its address. With *name_shared*, the block and the copies may belong
    to the other VM and stay. The VM is already gone, so a failure is a warning
    naming what is left to do.
    """
    addresses = list(guest_ips)
    if name_shared:
        _warn(
            f"more than one VM is named '{name}', so its SSH config block, ~/.vcenter-creds "
            f"copies and Bitwarden item `{item_name(name)}` were left in place"
        )
    else:
        try:
            host = sshconfig.remove_vm(name)
        except (OSError, ValueError) as exc:
            _warn(f"remove its block from ~/.ssh/config.d/vcenter-vms by hand ({exc})")
        else:
            if host is not None:
                addresses.append(host)
    try:
        others = sshconfig.hosts_of_other_vms(None if name_shared else name)
    except (OSError, ValueError) as exc:
        _warn(
            f"host keys left for {', '.join(addresses) or 'its addresses'}: cannot tell which "
            f"addresses other VMs use ({exc})"
        )
    else:
        in_use = {_canonical(host) for host in others}
        for address in dict.fromkeys(addresses):
            if _canonical(address) in in_use:
                _warn(f"kept the host key of {address}: another managed SSH block uses it")
                continue
            try:
                sshconfig.evict_stale_host_key(address)
            except OSError as exc:
                _warn(f"run 'ssh-keygen -R {address} -f {sshconfig.known_hosts_path()}' ({exc})")
    if name_shared:
        return
    for path in default_creds_paths(name):
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            _warn(f"delete {path} by hand ({exc})")


def _leftovers(name: str) -> list[str]:
    """Each local trace of *name* still present, with how to remove it (reads only)."""
    config = "~/.ssh/config.d/vcenter-vms"
    found: list[str] = []
    try:
        host = sshconfig.entry_host(name)
        others = {_canonical(other) for other in sshconfig.hosts_of_other_vms(name)}
    except (OSError, ValueError) as exc:
        found.append(f"SSH config: check {config} by hand ({exc})")
    else:
        if host is not None:
            found.append(
                f"SSH config block: delete '# >>> vcenter-toolkit {name} >>>' through its end "
                f"marker in {config}"
            )
            if _canonical(host) not in others:
                known = shlex.quote(str(sshconfig.known_hosts_path()))
                found.append(f"host key: ssh-keygen -R {shlex.quote(host)} -f {known}")
    found.extend(
        f"credential copy: rm {shlex.quote(str(path))}"
        for path in default_creds_paths(name)
        if path.exists()
    )
    found.append(f"Bitwarden item `{item_name(name)}`, if it exists: remove it by hand")
    return found


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _main(argv: list[str] | None = None) -> int:
    from vcenter.config import load_env_config

    load_env_config()
    logging.Formatter.converter = time.gmtime  # UTC timestamps
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ %(levelname)s %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Destroy a vCenter VM (dry-run by default).")
    parser.add_argument("--name", required=True, help="Name of the VM to destroy")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Power off a running VM before destroying (required if VM is powered on)",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Execute the destroy (default is dry-run preview only)",
    )
    add_safety_flags(parser)
    add_role_flags(parser, default_role="rw")
    args = parser.parse_args(argv)

    role = resolve_role(args, "rw")
    submit = bool(getattr(args, "submit", False)) and not is_ro_preflight(args)
    if is_ro_preflight(args):
        print("[PREFLIGHT] read-only validation (role=ro, no mutation)")

    # Safety guard — preview disposition on dry-run; enforce on --submit.
    try:
        run_safety_check(
            args.name,
            "destroy",
            safety_config_path=args.safety_config,
            approved=args.approve,
            submit=submit,
        )
    except ApprovalRequiredError as exc:
        print(f"[SAFETY DENIED] {exc}", file=sys.stderr)
        return 3
    except OffLimitsError as exc:
        print(f"[SAFETY DENIED] {exc}", file=sys.stderr)
        return 4

    try:
        with vcenter_session(role=role) as si:
            result = destroy(
                si,
                args.name,
                submit=submit,
                force=args.force,
                safety_config_path=args.safety_config,
                approved=args.approve,
            )
    except DestroyError as exc:
        print(f"error: {exc}")
        print(
            f"[PARTIAL] {args.name} (was_powered_on={exc.result.was_powered_on}, "
            f"powered_off={exc.result.powered_off}, destroyed={exc.result.destroyed})"
        )
        return 1
    except VMNotFoundError as exc:
        # Not cleaned here: a renamed or invisible VM looks the same as a destroyed one.
        print(f"error: {exc}")
        print(
            f"If an earlier destroy of '{args.name}' finished after it was reported failed, "
            "check for these (nothing was removed):",
            *_leftovers(args.name),
            sep="\n  - ",
            file=sys.stderr,
        )
        return 1
    except ValueError as exc:
        print(f"error: {exc}")
        return 1

    if result.destroyed:
        _deonboard(args.name, result.guest_ips, name_shared=result.name_shared)
    if result.destroyed and not result.name_shared:
        try:
            with guest_vault("rw") as vault:
                vault.delete(args.name)
        except GuestVaultError as exc:
            print(
                f"warning: VM destroyed; remove its Bitwarden item "
                f"`{item_name(args.name)}` by hand ({exc})",
                file=sys.stderr,
            )

    state = "[DRY RUN]" if result.dry_run else "[DESTROYED]"
    print(
        f"{state} {result.name} "
        f"(was_powered_on={result.was_powered_on}, "
        f"powered_off={result.powered_off}, "
        f"destroyed={result.destroyed})"
    )
    if result.dry_run and result.name_shared:
        print(
            f"[DRY RUN] more than one VM is named '{result.name}': would remove only the "
            "destroyed VM's unused host keys and leave the SSH config block, "
            "~/.vcenter-creds copies and Bitwarden item"
        )
    elif result.dry_run:
        print(
            f"[DRY RUN] would remove the SSH config block, host keys and "
            f"~/.vcenter-creds copies of '{result.name}'"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
