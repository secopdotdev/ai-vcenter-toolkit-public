"""Clone source strategy — maps a unified VmSpec onto vcenter.deploy.

Scope: clone inherits the template's hardware, so the universal hardware block
(disks/firmware/...) does NOT apply here — only cpu/memory/placement/cloud-init
are mapped. A clone spec carrying `disks` is rejected (use an `iso` source for full
hardware control). `[[nics]]` takes N >= 1 entries: entry 1 re-homes the template's
single adapter, entries 2..N are added (via vcenter.deploy's NIC code); `portgroup` and the
per-NIC `ip_cidr`/`gateway`/`nameservers` are honoured. A static first NIC or several NICs
use the MAC flow (see vcenter.deploy.deploy); a lone portgroup-only NIC is unchanged.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass

from vcenter.deploy import DeploymentSpec, DeployResult, deploy
from vcenter.guest import inject
from vcenter.guest.inject import FinalizeResult
from vcenter.provision.spec import CloneSource, VmSpec, needs_mac_flow

logger = logging.getLogger(__name__)

# VmSpec fields that come from the template on clone; writing one is refused, not dropped.
_TEMPLATE_HARDWARE_FIELDS = ("guest_id", "firmware", "efi_secure_boot", "annotation")


@dataclass(frozen=True)
class CloneProvisionResult(DeployResult):
    """A :class:`~vcenter.deploy.DeployResult` that also carries the guest-injection
    ``finalize()`` outcome, so a finalize failure can change the CLI exit code.

    Only returned from the branch below where ``finalize()`` actually ran (live
    submit + injection enabled) — every other path (dry-run, injection disabled,
    or ``deploy()`` raising before finalize could run) returns ``deploy()``'s own
    ``DeployResult`` unchanged, so ``provision_clone``'s delegate-verbatim contract
    holds for every caller that doesn't care about guest injection.
    """

    finalize: FinalizeResult | None = None


def provision_clone(
    si: object,
    spec: VmSpec,
    *,
    submit: bool = False,
    timeout: int = 600,
) -> DeployResult:
    """Clone a template VM per *spec* (delegates to vcenter.deploy.deploy).

    Raises:
        TypeError: spec.source is not a CloneSource.
        ValueError: spec carries disks, or any nic has a type/connect field
            a clone cannot apply, or any error raised by deploy() (template missing,
            duplicate name, ...).
    """
    if not isinstance(spec.source, CloneSource):
        raise TypeError(f"provision_clone requires a clone source, got {spec.source.kind}")

    if spec.disks:
        raise ValueError(
            "A clone source inherits the template's disks; 'disks' are not applied on "
            "clone. Use an 'iso' source to define hardware from scratch."
        )
    for nic in spec.nics:
        # An explicitly written field is rejected even at its default value: a clone
        # keeps the template adapter's type and connect state, so it cannot honour it.
        for field in ("adapter_type", "connected"):
            if field in nic.model_fields_set:
                raise ValueError(
                    f"nics.{field} is not applied on clone: the template adapter keeps its "
                    "own type and connect state; only 'portgroup' and addressing are applied."
                )
    written = [f for f in _TEMPLATE_HARDWARE_FIELDS if f in spec.model_fields_set]
    if written:
        raise ValueError(
            f"A clone keeps the template's hardware; {', '.join(written)} is not applied on "
            "clone. Remove it, or set it on the template."
        )
    per_nic = needs_mac_flow(spec.nics)
    nic_portgroup = spec.nics[0].portgroup if spec.nics and not per_nic else None

    # Resolve guest-credential injection (mints the password on submit; fails fast if
    # the keypair or the rw credential store is unavailable — before any VM is created).
    plan, password = inject.prepare(spec.guest_inject, submit=submit)

    dspec = DeploymentSpec(
        template=spec.source.template,
        name=spec.name,
        cpus=spec.cpu,
        cores_per_socket=(
            spec.cores_per_socket if "cores_per_socket" in spec.model_fields_set else None
        ),
        memory_mb=spec.memory_mb,
        nested_hv=spec.nested_hv if "nested_hv" in spec.model_fields_set else None,
        folder=spec.folder,
        resource_pool=spec.resource_pool,
        datastore=spec.datastore,
        userdata_file=spec.source.cloud_init_userdata,
        cloud_init=spec.source.cloud_init,
        extra_config=spec.source.extra_config,
        disk_provisioning=spec.source.disk_provisioning,
        extra_config_files=spec.source.extra_config_files,
        power_on=spec.power_on,
        hostname=spec.source.hostname,
        ip_cidr=spec.source.ip_cidr,
        gateway=spec.source.gateway,
        nameservers=spec.source.nameservers,
        disk_gb=spec.disk_gb,
        nic_portgroup=nic_portgroup,
        nics=list(spec.nics) if per_nic else [],
        ssh_nic=spec.ssh_nic if per_nic else 0,
        guest_inject=plan.enabled,
        guest_username=plan.username,
        guest_ssh_pubkey=plan.pubkey,
        guest_password_hash=plan.password_hash,
        root_ssh_key=spec.root_ssh_key,
    )
    try:
        result = deploy(si, dspec, submit=submit, timeout=timeout)
    except Exception:
        # A password minted for a deploy that then failed AFTER the clone committed is
        # stranded: the VM may exist (SSH-key reachable) but its break-glass password was
        # never persisted to Bitwarden. Emit a loud, VM-named signal before re-raising.
        if password is not None:
            logger.error(
                "Deploy for VM '%s' failed after a guest password was minted; the password "
                "was NOT persisted to Bitwarden. If the VM exists it is reachable via the "
                "SSH key — re-run guest onboarding manually, or destroy and redeploy.",
                spec.name,
            )
        raise

    # After a successful LIVE deploy, persist the plaintext to Bitwarden + onboard SSH config.
    if plan.enabled and password is not None and not result.dry_run:
        finalize_result = inject.finalize(
            spec.name, username=plan.username, password=password, ip=result.ip
        )
        log = logger.info if finalize_result.ssh_ok and finalize_result.store_ok else logger.warning
        log(
            "VM '%s': guest-credential finalize — ssh_ok=%s ssh_error=%s "
            "store_ok=%s store_error=%s",
            spec.name,
            finalize_result.ssh_ok,
            finalize_result.ssh_error,
            finalize_result.store_ok,
            finalize_result.store_error,
        )
        # Propagate the finalize outcome to the caller (provision/__main__._main())
        # so an SSH-onboard or Bitwarden-store failure can flip the CLI's exit code.
        if isinstance(result, DeployResult) and not isinstance(result, CloneProvisionResult):
            return CloneProvisionResult(
                **{f.name: getattr(result, f.name) for f in dataclasses.fields(result)},
                finalize=finalize_result,
            )
    return result
