"""`python -m vcenter.onboard --spec vm.toml [--submit]`.

A thin CLI wrapper that *sequences* four already-existing, already-tested toolkit
functions under the standard STAGE->PAUSE->SUBMIT, dry-run-default gate:

    1. provision   (provision_clone | provision_ovf — dispatch on spec.source.kind)
    2. readiness   (wait_ready — blocks until SSH+cloud-init is genuinely usable)
    3. creds       (retrieve_to_file — fetches the Bitwarden-stored guest credential)
    4. sshconfig   (onboard_vm — writes/refreshes the ~/.ssh/config.d/vcenter-vms entry)

Adds NO new provisioning logic — every step is an import
of an existing function, never a shell-out. An operator or autonomous agent runs one
command instead of hand-chaining the four separate CLIs.

Error handling is deliberately ASYMMETRIC across the four steps:
    - Step 1 (provision) raises TypeError/ValueError on failure -> caught.
    - Step 2 (readiness) NEVER raises -- it returns a terminal ReadinessResult.state
      that must be explicitly branched on (READY continues; STILL_BOOTING/UNREACHABLE
      short-circuit before any credential/ssh step ever runs against an unready VM).
    - Step 3 (creds) raises GuestVaultError (e.g. O_EXCL collision) -> caught.
    - Step 4 (sshconfig) raises ValueError only on externally-corrupted marker
      state -> caught.
A single generic try/except around all four calls would swallow the readiness
state-based branching, so each step is handled on its own terms.

Exit-code table (extends, never collides with, vcenter.guest.readiness's own
0/2/3/4 convention):
    0 = full success
    1 = provision / creds / sshconfig stage failure (distinct class from readiness)
    2 = usage error (e.g. missing/invalid --spec, matches readiness's usage-error code),
        or blocked: an existing VM that does not match the spec or lacks its provenance
        (nothing changed)
    3 = STILL_BOOTING (passthrough of readiness's own code)
    4 = UNREACHABLE (passthrough of readiness's own code)

Value-safe: no plaintext credential value ever reaches stdout/argv/logs --
only ``RetrieveResult.path`` (a 0600 file path) ever surfaces. ``run_onboard`` itself
calls no print() (the toolkit-wide API-layer print() ban); print() exists only in
``_main()``, guarded by ``if result.dry_run and not as_json:`` for the STAGE preview.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from ipaddress import ip_interface
from pathlib import Path

from pyVmomi import vim

from vcenter.cli import add_role_flags, is_ro_preflight, resolve_role
from vcenter.client import vcenter_session
from vcenter.config import Role, load_settings
from vcenter.deploy import _guest_net_ip
from vcenter.guest.creds import RetrieveResult, default_creds_path, retrieve_to_file
from vcenter.guest.keys import default_key_path
from vcenter.guest.readiness import ReadinessState, wait_ready
from vcenter.guest.sshconfig import entry_host, entry_state, onboard_vm
from vcenter.guest.vault import GuestVaultError, guest_vault, item_name
from vcenter.host import ensure_autostart
from vcenter.inventory import find_folder, find_resource_pool, find_vm, find_vms
from vcenter.provision.clone import provision_clone
from vcenter.provision.ovf import provision_ovf
from vcenter.provision.spec import load_spec, needs_mac_flow

logger = logging.getLogger(__name__)

# Distinct from readiness.py's usage-error code (2) and STILL_BOOTING/UNREACHABLE
# (3/4) -- this is the class for provision/creds/sshconfig stage failures.
_EXIT_STAGE_FAILURE = 1
_EXIT_USAGE_ERROR = 2
_EXIT_BLOCKED = 2  # an existing VM that does not match, or lacks its credentials
_EXIT_STILL_BOOTING = 3
_EXIT_UNREACHABLE = 4


@dataclass(frozen=True)
class OnboardResult:
    """Outcome of a :func:`run_onboard` call -- value-safe (no secret fields).

    ``dry_run`` distinguishes a STAGE preview (no sub-step invoked) from a real
    ``--submit`` run. ``exit_code`` follows the module's own table above.
    ``error_detail`` carries the caught exception's own actionable message (never
    a raw traceback, never a secret value) so ``_main()`` can surface it to the
    operator on a failed sub-step -- value-safe, exception messages here never
    embed a credential value.
    """

    dry_run: bool
    vm: str
    ip: str | None
    readiness_state: str | None
    creds_path: str | None
    ssh_include_path: str | None
    exit_code: int
    error_detail: str | None = None
    autostart: str | None = None  # ensure_autostart status when the spec asked for it
    steps: tuple[tuple[str, str], ...] = ()  # (step, created|changed|unchanged|ready)


def _resolve_datastore(spec, spec_path: str):
    """Replicate vcenter.provision.__main__'s datastore-fallback block.

    Falsy ``spec.datastore`` -> VCENTER_DEFAULT_DATASTORE; warn-log on fallback;
    fail-closed via SystemExit before any vCenter session opens if both are unset.
    An explicit ``datastore`` in the TOML never touches load_settings() at all.
    """
    if spec.datastore:
        return spec
    settings = load_settings()
    resolved = settings.default_datastore
    if not resolved:
        raise SystemExit(
            "No datastore: set 'datastore' in the spec or export VCENTER_DEFAULT_DATASTORE."
        )
    logger.warning(
        "No datastore in spec '%s', using VCENTER_DEFAULT_DATASTORE=%s", spec_path, resolved
    )
    return spec.model_copy(update={"datastore": resolved})


_AUTOSTART_PRIV = "Host.Config.AutoStart"
_ROLE_SYNC_CMD = "python -m vcenter.rbac ensure-toolkit-roles --role admin --submit"


def _autostart_target_host(content, spec):
    """The host the clone will land on: the pool's host when a pool is named, else the
    clone template's own host. None when it cannot be known (then no preflight)."""
    if spec.resource_pool:
        pool = find_resource_pool(content, spec.resource_pool)
        hosts = list(getattr(getattr(pool, "owner", None), "host", None) or [])
        return hosts[0] if hosts else None
    if spec.source.kind == "clone":
        template = find_vm(content, spec.source.template)
        return getattr(getattr(template, "runtime", None), "host", None)
    return None


def check_autostart_privilege(si, spec) -> str | None:
    """Return a ``blocked`` reason when the session user lacks Host.Config.AutoStart on the
    target host, else None. Runs before any VM exists so a missing role sync costs nothing.

    pyVmomi 9.1: ``AuthorizationManager.FetchUserPrivilegeOnEntities(entities, userName)``
    returns ``UserPrivilegeResult[]`` (``entity``, ``privileges: str[]``).
    """
    try:
        content = si.RetrieveContent()
        host = _autostart_target_host(content, spec)
        if host is None:
            logger.warning(
                "Cannot determine the target host for '%s'; autostart privilege not preflighted.",
                spec.name,
            )
            return None
        user = content.sessionManager.currentSession.userName
        results = content.authorizationManager.FetchUserPrivilegeOnEntities([host], user)
        held = {
            priv
            for r in results
            if getattr(r.entity, "_moId", None) == getattr(host, "_moId", None)
            for priv in r.privileges
        }
    except Exception as exc:  # noqa: BLE001 - an unreadable privilege state is not a pass
        return (
            f"cannot verify {_AUTOSTART_PRIV} on the target host ({exc}); "
            f"run `{_ROLE_SYNC_CMD}` and retry"
        )
    if _AUTOSTART_PRIV in held:
        return None
    return (
        f"the session user lacks {_AUTOSTART_PRIV} on the target host; "
        f"run `{_ROLE_SYNC_CMD}` first (no VM was created)"
    )


_GIB = 1024**3
_POWERED_ON = "poweredOn"


def vm_spec_differences(vm, spec) -> list[str]:
    """Differences between an existing VM and *spec*, limited to what is cheap and certain:
    CPU count, cores per socket and nested virtualization (each when the spec writes it),
    memory, the set of port groups (when the spec lists NICs) and disk size >= ``disk_gb``.
    Unreadable state is a difference.
    """
    try:
        hw = vm.config.hardware
        diffs: list[str] = []
        if hw.numCPU != spec.cpu:
            diffs.append(f"cpu: spec {spec.cpu}, VM {hw.numCPU}")
        if "cores_per_socket" in spec.model_fields_set and (
            hw.numCoresPerSocket != spec.cores_per_socket
        ):
            diffs.append(
                f"cores_per_socket: spec {spec.cores_per_socket}, VM {hw.numCoresPerSocket}"
            )
        if hw.memoryMB != spec.memory_mb:
            diffs.append(f"memory_mb: spec {spec.memory_mb}, VM {hw.memoryMB}")
        if (
            "nested_hv" in spec.model_fields_set
            and bool(vm.config.nestedHVEnabled) != spec.nested_hv
        ):
            diffs.append(f"nested_hv: spec {spec.nested_hv}, VM {bool(vm.config.nestedHVEnabled)}")
        if spec.disk_gb is not None:
            disks = [d for d in hw.device if isinstance(d, vim.vm.device.VirtualDisk)]
            if not disks:
                diffs.append(f"disk: spec >= {spec.disk_gb} GiB, VM has no disk")
            else:
                first = disks[0]
                size = first.capacityInBytes or (first.capacityInKB or 0) * 1024
                if size < spec.disk_gb * _GIB:
                    diffs.append(f"disk: spec >= {spec.disk_gb} GiB, VM {size / _GIB:g} GiB")
        if spec.nics:
            cards = _ethernet_cards(vm)
            if len(cards) != len(spec.nics):
                diffs.append(f"nics: spec {len(spec.nics)}, VM {len(cards)} network cards")
            want = sorted(nic.portgroup for nic in spec.nics)
            have = sorted(str(net.name) for net in vm.network)
            if want != have:
                diffs.append(f"port groups: spec {want}, VM {have}")
        return diffs
    except Exception as exc:  # noqa: BLE001 - unreadable state is blocked, never a pass
        return [f"cannot read the VM's configuration ({exc})"]


def _card_portgroup(card, nets) -> str | None:
    """The port group name a VM ethernet card is backed by (std: device name; dvs: via the
    VM's networks, matched on the portgroup key), or None when it cannot be told."""
    backing = card.backing
    kind = vim.vm.device.VirtualEthernetCard
    if isinstance(backing, kind.DistributedVirtualPortBackingInfo):
        key = getattr(backing.port, "portgroupKey", None)
        for net in nets:
            if key and getattr(net, "key", None) == key:
                return str(net.name)
        return None
    if isinstance(backing, kind.NetworkBackingInfo):
        name = getattr(backing, "deviceName", None)
        return str(name) if name else None
    return None


def _ethernet_cards(vm) -> list:
    return [
        d for d in vm.config.hardware.device if isinstance(d, vim.vm.device.VirtualEthernetCard)
    ]


def resolve_vm_ip(vm, spec) -> tuple[str | None, str | None]:
    """The address onboarding uses, picked the way the deploy path does: ``(ip, reason)``.

    With a MAC-matched spec (two or more NICs, or a static first NIC) it is VMware Tools'
    ``guest.net`` entry for the MAC of the ``ssh_nic`` card; a static spec address must be
    among what Tools reports for that NIC (else blocked) and is used alone only when Tools
    reports nothing for it. Otherwise the legacy single-NIC rule: the spec's static
    ``source.ip_cidr``, else Tools' primary address.
    """
    try:
        if not needs_mac_flow(spec.nics):
            cidr = None if spec.nics else getattr(spec.source, "ip_cidr", None)
            if cidr:
                return str(ip_interface(cidr).ip), None
            return (vm.guest.ipAddress or None), None
        nic = spec.nics[spec.ssh_nic]
        static = str(ip_interface(nic.ip_cidr).ip) if nic.ip_cidr else None
        nets = list(vm.network)
        found = [c for c in _ethernet_cards(vm) if _card_portgroup(c, nets) == nic.portgroup]
        if len(found) != 1:
            return None, (
                f"cannot map ssh_nic {spec.ssh_nic} (port group '{nic.portgroup}') to exactly "
                f"one network card of the VM (found {len(found)})"
            )
        reported = _guest_net_ip(vm, str(found[0].macAddress), static)
        if static:
            if reported is not None and reported != static:
                return None, f"ssh_nic {spec.ssh_nic}: spec ip {static}, VM reports {reported}"
            return static, None
        if reported is None:
            return None, (
                f"VMware Tools reports no address for ssh_nic {spec.ssh_nic} "
                f"({found[0].macAddress})"
            )
        return reported, None
    except Exception as exc:  # noqa: BLE001 - an unreadable address is blocked, never a guess
        return None, f"cannot determine the VM's IP address ({exc})"


def _vault_item(vm_name: str) -> tuple[dict | None, str | None]:
    """``(stored data, None)`` or ``(None, reason)`` when the item is missing or unverifiable."""
    try:
        with guest_vault("ro") as vault:
            return vault.get(vm_name), None
    except GuestVaultError as exc:
        if "No guest credential stored" in str(exc):
            return None, (
                f"VM '{vm_name}' exists but has no Bitwarden item '{item_name(vm_name)}': it "
                "was made outside this flow, so there is no guest password to reuse and a "
                "new one is never set on an existing VM. Adopt it by hand or remove it."
            )
        return None, f"cannot verify the Bitwarden item for '{vm_name}': {exc}"


def _as_utc(value) -> datetime | None:
    try:
        stamp = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)


def provenance_reasons(vm, vm_name: str, ip: str, data: dict) -> list[str]:
    """Reasons to doubt that *vm* is the VM this tool onboarded under *vm_name*.

    Uses only what onboarding already records: the ssh entry's ``HostName``, the vault item's
    ``ip`` and ``created_utc`` (written once the clone exists, so the VM cannot be newer).
    A VM made by hand under a reused name fails at least one of these.
    """
    why = f"VM '{vm_name}' does not look like one this tool onboarded"
    reasons: list[str] = []
    try:
        host = entry_host(vm_name)
    except ValueError as exc:
        return [f"{why}: {exc}"]
    if host != ip:
        reasons.append(f"{why}: its ssh entry names {host or 'no host'}, the VM is at {ip}")
    if data.get("ip") not in (None, "", ip):
        reasons.append(f"{why}: its Bitwarden item records ip {data.get('ip')}, the VM is at {ip}")
    stored = _as_utc(data.get("created_utc"))
    try:
        created = _as_utc(vm.config.createDate)
    except Exception:  # noqa: BLE001
        created = None
    if stored is None or created is None:
        reasons.append(f"{why}: cannot compare the VM's creation time with its Bitwarden item")
    elif created > stored:
        reasons.append(f"{why}: the VM was created after its Bitwarden item (a reused name)")
    return reasons


def check_existing_vm(vm, spec, key_path: Path) -> tuple[str | None, list[str]]:
    """Resume precheck for a VM that already exists: ``(ip, blocking reasons)``.

    Read-only: it never powers, reconfigures or deletes the VM.
    """
    reasons = vm_spec_differences(vm, spec)
    try:
        power = vm.runtime.powerState
    except Exception:  # noqa: BLE001
        power = None
    if power != _POWERED_ON:
        reasons.append(
            f"VM is not powered on ({power}); this tool never power-cycles an existing VM"
        )
    ip, ip_reason = resolve_vm_ip(vm, spec)
    if ip_reason:
        reasons.append(ip_reason)
    elif ip is None:
        reasons.append(
            "cannot determine the VM's IP address (no static ssh_nic address, no Tools IP)"
        )
    data, vault_reason = _vault_item(spec.name)
    if vault_reason:
        reasons.append(vault_reason)
    elif data is not None and ip is not None:
        reasons.extend(provenance_reasons(vm, spec.name, ip, data))
    if not key_path.is_file():
        reasons.append(f"SSH key not found at {key_path}; run `python -m vcenter.guest.keys init`")
    return ip, reasons


def _find_existing_vm(content, spec) -> tuple[object | None, str | None]:
    """The VM this spec names, or ``(None, reason)`` when the name is ambiguous.

    With ``spec.folder`` only that folder's VM counts (the name is unique per folder, so the
    same name elsewhere is another VM); without it the name must be unique inventory-wide.
    """
    found = list(find_vms(content, spec.name))
    if spec.folder:
        folder = find_folder(content, spec.folder)
        found = [vm for vm in found if folder is not None and vm.parent == folder]  # type: ignore[attr-defined]
    if len(found) > 1:
        where = f"in folder '{spec.folder}'" if spec.folder else "in the inventory"
        return None, (
            f"{len(found)} VMs are named '{spec.name}' {where}; set `folder` in the spec to "
            "name the one to resume"
        )
    return (found[0] if found else None), None


def run_onboard(
    spec_path: str,
    *,
    submit: bool,
    role: Role,
    ro_preflight: bool,
    key_path: Path | None = None,
    wait_ready_timeout: float = 300.0,
    wait_ready_interval: float = 5.0,
    creds_field: str = "password",
    creds_to_file: str | None = None,
) -> OnboardResult:
    """Sequence provision -> readiness -> creds -> sshconfig for one VM spec.

    Print()-free (API-layer ban) -- ``_main()`` is the only place output happens.

    When ``submit`` is False (dry-run/STAGE), no sub-step is invoked at all;
    the caller (``_main``) renders the STAGE preview from the loaded spec.
    When ``ro_preflight`` is True, only step 1 (spec load + session open) is
    validated -- steps 2-4 never run against a VM that preflight never created.
    """
    spec = load_spec(spec_path)
    spec = _resolve_datastore(spec, spec_path)
    kind = spec.source.kind
    vm_name = spec.name

    if not submit and not ro_preflight:
        # STAGE preview only -- no sub-step invoked, no vcenter_session opened.
        return OnboardResult(
            dry_run=True,
            vm=vm_name,
            ip=None,
            readiness_state=None,
            creds_path=None,
            ssh_include_path=None,
            exit_code=0,
        )

    # --- Step 1: provision --------------------------------------------------
    resolved_key_path = key_path or default_key_path()
    provision_result = None
    resumed = False
    resume_ip: str | None = None
    try:
        with vcenter_session(role=role) as si:
            if ro_preflight:
                # Preflight scope is step 1 only, read-only: the spec loads, the session opens,
                # and an existing VM is checked for resume vs blocked. Never touch wait_ready/
                # retrieve_to_file/onboard_vm/ensure_autostart.
                found, ambiguous = _find_existing_vm(si.RetrieveContent(), spec)  # type: ignore[attr-defined]
                reasons = [ambiguous] if ambiguous else []
                if found is not None:
                    _, reasons = check_existing_vm(found, spec, resolved_key_path)
                if reasons:
                    detail = "\n".join(f"  - {r}" for r in reasons)
                    return OnboardResult(
                        dry_run=False,
                        vm=vm_name,
                        ip=None,
                        readiness_state=None,
                        creds_path=None,
                        ssh_include_path=None,
                        exit_code=_EXIT_BLOCKED,
                        error_detail=f"VM '{vm_name}' cannot be resumed:\n{detail}",
                    )
                return OnboardResult(
                    dry_run=False,
                    vm=vm_name,
                    ip=None,
                    readiness_state=None,
                    creds_path=None,
                    ssh_include_path=None,
                    exit_code=0,
                    steps=(("resume", "ok" if found is not None else "new VM, nothing to resume"),),
                )
            if kind not in ("clone", "ovf", "ova"):
                raise ValueError(
                    f"onboard does not support source kind '{kind}' "
                    "(iso onboarding not wired -- iso guest-injection is a "
                    "permanent non-goal)"
                )
            existing, ambiguous = _find_existing_vm(si.RetrieveContent(), spec)  # type: ignore[attr-defined]
            if ambiguous:
                return OnboardResult(
                    dry_run=False,
                    vm=vm_name,
                    ip=None,
                    readiness_state=None,
                    creds_path=None,
                    ssh_include_path=None,
                    exit_code=_EXIT_BLOCKED,
                    error_detail=f"VM '{vm_name}' cannot be resumed (nothing was changed):\n"
                    f"  - {ambiguous}",
                )
            if existing is not None:
                # Re-run is the resume: verify, then skip the clone and the mint.
                resumed = True
                resume_ip, reasons = check_existing_vm(existing, spec, resolved_key_path)
                if reasons:
                    detail = "\n".join(f"  - {r}" for r in reasons)
                    logger.error("Existing VM '%s' blocks the resume: %s", vm_name, detail)
                    return OnboardResult(
                        dry_run=False,
                        vm=vm_name,
                        ip=None,
                        readiness_state=None,
                        creds_path=None,
                        ssh_include_path=None,
                        exit_code=_EXIT_BLOCKED,
                        error_detail=(
                            f"VM '{vm_name}' already exists and cannot be resumed "
                            f"(nothing was changed):\n{detail}"
                        ),
                    )
            if spec.autostart and not resumed:
                blocked_reason = check_autostart_privilege(si, spec)
                if blocked_reason is not None:
                    logger.error("Autostart preflight for '%s': %s", vm_name, blocked_reason)
                    return OnboardResult(
                        dry_run=False,
                        vm=vm_name,
                        ip=None,
                        readiness_state=None,
                        creds_path=None,
                        ssh_include_path=None,
                        exit_code=_EXIT_STAGE_FAILURE,
                        error_detail=f"autostart blocked: {blocked_reason}",
                        autostart="blocked",
                    )
            if resumed:
                pass  # the VM exists: no clone, no new guest password
            elif kind == "clone":
                provision_result = provision_clone(si, spec, submit=True)
            else:
                provision_result = provision_ovf(si, spec, submit=True)
            autostart_result = None
            if spec.autostart:
                # Hand over the VM object already resolved (and, on a resume, vetted): the
                # autostart write must never re-find a same-named VM elsewhere by name.
                target = existing
                if target is None:
                    target, ambiguous = _find_existing_vm(si.RetrieveContent(), spec)  # type: ignore[attr-defined]
                    if ambiguous:
                        raise ValueError(f"autostart: {ambiguous}")
                autostart_result = ensure_autostart(si, vm_name, submit=True, vm=target)
    except (TypeError, ValueError) as exc:
        logger.error("Provision step failed for '%s': %s", vm_name, exc)
        return OnboardResult(
            dry_run=False,
            vm=vm_name,
            ip=None,
            readiness_state=None,
            creds_path=None,
            ssh_include_path=None,
            exit_code=_EXIT_STAGE_FAILURE,
            error_detail=f"provision step failed: {exc}",
        )

    steps: list[tuple[str, str]] = [("provision", "unchanged" if resumed else "created")]
    autostart_status: str | None = None
    if autostart_result is not None:
        autostart_status = autostart_result.status
        if autostart_status not in ("pass", "done"):
            reason = autostart_result.reason or "; ".join(autostart_result.plan) or "no detail"
            logger.error("Autostart for '%s' %s: %s", vm_name, autostart_status, reason)
            return OnboardResult(
                dry_run=False,
                vm=vm_name,
                ip=resume_ip if resumed else getattr(provision_result, "ip", None),
                readiness_state=None,
                creds_path=None,
                ssh_include_path=None,
                exit_code=_EXIT_STAGE_FAILURE,
                error_detail=(
                    f"autostart {autostart_status}: {reason} "
                    f"({'the existing VM was not changed' if resumed else 'the VM was created'}; "
                    f"re-run 'python -m vcenter.host autostart --vm {vm_name} --submit' "
                    "once fixed)"
                ),
                autostart=autostart_status,
            )
        steps.append(("autostart", "unchanged" if autostart_status == "pass" else "changed"))

    # An OVF/OVA image that cannot take the injection has no login for the later steps.
    skipped = getattr(provision_result, "guest_inject_skipped", None)
    if isinstance(skipped, str):
        return OnboardResult(
            dry_run=False,
            vm=vm_name,
            ip=getattr(provision_result, "ip", None),
            readiness_state=None,
            creds_path=None,
            ssh_include_path=None,
            exit_code=_EXIT_STAGE_FAILURE,
            error_detail=(
                f"the VM was created, but guest injection was skipped ({skipped}); no login "
                "was set in the guest, so it cannot be onboarded"
            ),
            autostart=autostart_status,
        )

    ip = resume_ip if resumed else getattr(provision_result, "ip", None)
    if not ip:
        logger.error("Provision step for '%s' returned no IP; cannot proceed.", vm_name)
        return OnboardResult(
            dry_run=False,
            vm=vm_name,
            ip=None,
            readiness_state=None,
            creds_path=None,
            ssh_include_path=None,
            exit_code=_EXIT_STAGE_FAILURE,
            autostart=autostart_status,
        )

    # --- Step 2: readiness ---------------------------------------------------
    # wait_ready() never raises -- explicit state branch, not try/except.
    readiness_result = wait_ready(
        ip,
        resolved_key_path,
        timeout=wait_ready_timeout,
        poll_interval=wait_ready_interval,
    )
    if readiness_result.state is ReadinessState.STILL_BOOTING:
        return OnboardResult(
            dry_run=False,
            autostart=autostart_status,
            vm=vm_name,
            ip=ip,
            readiness_state=readiness_result.state.value,
            creds_path=None,
            ssh_include_path=None,
            exit_code=_EXIT_STILL_BOOTING,
        )
    if readiness_result.state is ReadinessState.UNREACHABLE:
        return OnboardResult(
            dry_run=False,
            autostart=autostart_status,
            vm=vm_name,
            ip=ip,
            readiness_state=readiness_result.state.value,
            creds_path=None,
            ssh_include_path=None,
            exit_code=_EXIT_UNREACHABLE,
        )
    # readiness_result.state is READY -- fall through to steps 3-4.
    steps.append(("readiness", "ready"))  # a check, not state (it also refreshes known_hosts)

    # --- Step 3: creds --------------------------------------------------------
    to_file = creds_to_file or str(default_creds_path(vm_name, creds_field))
    try:
        Path(to_file).parent.mkdir(parents=True, exist_ok=True)
        creds_result: RetrieveResult = retrieve_to_file(
            vm_name,
            creds_field,
            to_file,
            replace_stale=creds_to_file is None,
            unchanged_ok=resumed,
        )
    except GuestVaultError as exc:
        logger.error("Credential retrieval failed for '%s': %s", vm_name, exc)
        return OnboardResult(
            dry_run=False,
            autostart=autostart_status,
            vm=vm_name,
            ip=ip,
            readiness_state=readiness_result.state.value,
            creds_path=None,
            ssh_include_path=None,
            exit_code=_EXIT_STAGE_FAILURE,
            error_detail=f"credential retrieval failed: {exc}",
        )

    # The vault item is read, never rewritten, on a resume; the local file is a copy of it, and
    # its state comes from comparing the old bytes with the vault value inside retrieve_to_file.
    steps.append(("credentials", creds_result.state))

    # --- Step 4: sshconfig ------------------------------------------------------
    try:
        ssh_state = entry_state(vm_name, ip, resolved_key_path) if resumed else "created"
        include_path = onboard_vm(vm_name, ip, resolved_key_path)
    except ValueError as exc:
        logger.error("SSH-config onboarding failed for '%s': %s", vm_name, exc)
        return OnboardResult(
            dry_run=False,
            autostart=autostart_status,
            vm=vm_name,
            ip=ip,
            readiness_state=readiness_result.state.value,
            creds_path=creds_result.path,
            ssh_include_path=None,
            exit_code=_EXIT_STAGE_FAILURE,
            error_detail=f"ssh-config onboarding failed: {exc}",
        )

    steps.append(("ssh_config", ssh_state))
    return OnboardResult(
        dry_run=False,
        autostart=autostart_status,
        vm=vm_name,
        ip=ip,
        readiness_state=readiness_result.state.value,
        creds_path=creds_result.path,
        ssh_include_path=str(include_path),
        exit_code=0,
        steps=tuple(steps),
    )


def _main(argv: list[str] | None = None) -> int:
    from vcenter.config import load_env_config

    load_env_config()

    parser = argparse.ArgumentParser(
        prog="python -m vcenter.onboard",
        description=(
            "Onboard a provisioned VM: sequence provision -> readiness -> creds -> "
            "sshconfig under STAGE->PAUSE->SUBMIT. Adds no new provisioning logic."
        ),
    )
    parser.add_argument("--spec", required=True, help="Path to the TOML VM spec file.")
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Execute the full chain (default: STAGE preview only).",
    )
    parser.add_argument(
        "--wait-ready-timeout",
        type=float,
        default=300.0,
        dest="wait_ready_timeout",
        help="Overall readiness poll timeout in seconds (default 300).",
    )
    parser.add_argument(
        "--wait-ready-interval",
        type=float,
        default=5.0,
        dest="wait_ready_interval",
        help="Seconds to sleep between readiness canary attempts (default 5).",
    )
    parser.add_argument(
        "--field",
        choices=("password", "username", "ip"),
        default="password",
        help="Credential field to retrieve (default password).",
    )
    parser.add_argument(
        "--creds-to-file",
        dest="creds_to_file",
        default=None,
        help="Destination path for the retrieved credential (default: "
        "~/.vcenter-creds/<vm>.<field>, mode 0600; a stale regular file of yours at the "
        "default path is replaced on redeploy, an explicit path that exists is refused).",
    )
    parser.add_argument(
        "--key",
        default=None,
        help="SSH private key path (default: vcenter.guest.keys.default_key_path()).",
    )
    add_role_flags(parser, default_role="rw")
    args = parser.parse_args(argv)

    role = resolve_role(args, "rw")
    ro_preflight = is_ro_preflight(args)
    submit = bool(getattr(args, "submit", False)) and not ro_preflight
    if ro_preflight:
        print("[PREFLIGHT] read-only validation (role=ro, no mutation)")

    key_path = Path(args.key).expanduser() if args.key else None

    if not submit and not ro_preflight:
        # STAGE preview: print the 4 steps it WOULD run without opening a session
        # or invoking any sub-step. The only print() site outside error paths.
        spec = load_spec(args.spec)
        spec = _resolve_datastore(spec, args.spec)
        provision_fn = "provision_clone" if spec.source.kind == "clone" else "provision_ovf"
        print(f"[DRY-RUN] onboard '{spec.name}' (source={spec.source.kind}) would run:")
        print(f"  1. provision    -- create/clone '{spec.name}' via {provision_fn}")
        print("  2. readiness    -- wait_ready() until SSH+cloud-init reports READY")
        print(
            f"  3. creds        -- retrieve_to_file(vm='{spec.name}', "
            f"field='{args.field}') -> 0600 file"
        )
        print("  4. sshconfig    -- onboard_vm() -> ~/.ssh/config.d/vcenter-vms")
        if spec.autostart:
            print(
                f"  +  autostart    -- ensure_autostart(vm='{spec.name}'): enable host "
                "autostart defaults if off, add a powerOn entry (waitForHeartbeat yes) after "
                "provision; idempotent"
            )
        return 0

    result = run_onboard(
        args.spec,
        submit=submit,
        role=role,
        ro_preflight=ro_preflight,
        key_path=key_path,
        wait_ready_timeout=args.wait_ready_timeout,
        wait_ready_interval=args.wait_ready_interval,
        creds_field=args.field,
        creds_to_file=args.creds_to_file,
    )

    if ro_preflight:
        if result.exit_code == _EXIT_BLOCKED:
            print(f"[PREFLIGHT] vm='{result.vm}' blocked: {result.error_detail}")
            return result.exit_code
        print(f"[PREFLIGHT] spec '{args.spec}' loads and session opens OK (vm='{result.vm}')")
        for step, status in result.steps:
            print(f"[PREFLIGHT] {step}: {status}")
        return result.exit_code

    if result.exit_code == 0:
        print(
            f"vm='{result.vm}' ip={result.ip} readiness={result.readiness_state} "
            f"creds_path={result.creds_path} ssh_include={result.ssh_include_path}"
            + (f" autostart={result.autostart}" if result.autostart else "")
        )
        for step, status in result.steps:
            print(f"  {step}: {status}")
    elif result.exit_code == _EXIT_BLOCKED:
        print(f"vm='{result.vm}' blocked: {result.error_detail or 'see log above'}")
    elif result.exit_code in (_EXIT_STILL_BOOTING, _EXIT_UNREACHABLE):
        print(
            f"vm='{result.vm}' ip={result.ip} readiness={result.readiness_state} "
            "-- short-circuited before creds/sshconfig steps"
        )
    else:
        detail = result.error_detail or "see log above"
        print(f"vm='{result.vm}' onboard failed at exit_code={result.exit_code}: {detail}")

    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(_main())
