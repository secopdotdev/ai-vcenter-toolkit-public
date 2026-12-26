# pyright: reportAttributeAccessIssue=false, reportOptionalMemberAccess=false, reportCallIssue=false
# ^ pyVmomi 9.1 partial stubs (see hardware.py); this module is OvfManager/lease
#   assembly + method calls. Fully exercised by tests/test_provision_ovf.py.
"""OVF/OVA source strategy — native pyVmomi import.

CreateImportSpec -> ImportVApp -> HttpNfcLease -> stream each disk via httpx ->
HttpNfcLeaseComplete, with a keepalive that pings HttpNfcLeaseProgress so the
lease does not time out. STAGE -> PAUSE -> SUBMIT, dry-run default.

The HTTP client, the keepalive, and the sleep are injectable so the upload/lease
state-machine is fully
hermetically testable (and a real run can swap in production implementations).
OVA is a tar(.ovf + .mf + .vmdk); the descriptor and disks are streamed from it.
"""

from __future__ import annotations

import contextlib
import logging
import tarfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import httpx
from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
from pyVmomi import vim

from vcenter.client import build_ssl_context
from vcenter.config import load_settings
from vcenter.deploy import wait_for_ip
from vcenter.guest import inject
from vcenter.guest.cloudinit import build_guest_userdata
from vcenter.guest.injectors import (
    CloudInitArtifact,
    SkippedArtifact,
    build_guestinfo_extra_config,
    detect_guestinfo_support,
    select_injector,
)
from vcenter.inventory import (
    all_of,
    find_datastore,
    find_folder,
    find_network,
    find_resource_pool,
    find_vm,
)
from vcenter.provision.spec import OvfSource, VmSpec
from vcenter.tasks import run_task

logger = logging.getLogger(__name__)
_sleep = time.sleep  # module-level for test patchability
_monotonic = time.monotonic  # module-level for test patchability
_STREAM_VMDK = "application/x-vnd.vmware-streamVmdk"
# Seconds one connect/read/write of the disk upload may block.
_UPLOAD_IO_TIMEOUT = 300.0


@dataclass(frozen=True)
class OvfResult:
    """Outcome of a provision_ovf() call (dry-run or live)."""

    dry_run: bool
    name: str
    source_path: str
    is_ova: bool
    datastore: str
    pool: str
    folder: str | None
    file_count: int
    uploaded: int
    powered_on: bool
    ip: str | None = None
    disk_gb: int | None = None
    finalize: inject.FinalizeResult | None = None
    # Why guest-credential injection was asked for but not done; None otherwise.
    guest_inject_skipped: str | None = None


# ---------------------------------------------------------------------------
# Descriptor + file access (OVF directory vs OVA tar)
# ---------------------------------------------------------------------------


def check_source_path(path: str) -> None:
    """Raise ValueError unless *path* is an existing file.

    Callers run this before opening a vCenter session or minting a credential.
    """
    if not Path(path).is_file():
        raise ValueError(f"OVF/OVA source file not found: {path!r}.")


class _Source:
    """Abstracts reading the descriptor and opening referenced files.

    OVF: files are siblings of the .ovf on disk.
    OVA: files are members of the tar archive.
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self.is_ova = path.lower().endswith(".ova")
        self._tar: tarfile.TarFile | None = None

    def __enter__(self) -> _Source:
        if self.is_ova:
            self._tar = tarfile.open(self.path)  # noqa: SIM115 - closed in __exit__
        return self

    def __exit__(self, *exc: object) -> None:
        if self._tar is not None:
            self._tar.close()

    def descriptor(self) -> str:
        if self._tar is not None:
            member = next(n for n in self._tar.getnames() if n.lower().endswith(".ovf"))
            fh = self._tar.extractfile(member)
            if fh is None:
                raise ValueError(f"OVA {self.path} has no readable .ovf descriptor")
            return fh.read().decode("utf-8")
        return Path(self.path).read_text(encoding="utf-8")

    def open_file(self, rel_path: str) -> IO[bytes]:
        if self._tar is not None:
            fh = self._tar.extractfile(rel_path)
            if fh is None:
                raise ValueError(f"OVA member not found: {rel_path}")
            return fh
        return (Path(self.path).parent / rel_path).open("rb")


# ---------------------------------------------------------------------------
# Keepalive (injectable)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _thread_keepalive(lease: Any, interval: float = 5.0) -> Iterator[None]:
    """Ping HttpNfcLeaseProgress every *interval*s until the block exits."""
    stop = threading.Event()

    def _run() -> None:
        while not stop.wait(interval):
            with contextlib.suppress(Exception):
                lease.HttpNfcLeaseProgress(50)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        t.join(timeout=interval)


# ---------------------------------------------------------------------------
# provision_ovf
# ---------------------------------------------------------------------------

KeepaliveFactory = Callable[[Any], "contextlib.AbstractContextManager[None]"]
ClientFactory = Callable[[], httpx.Client]


def provision_ovf(
    si: object,
    spec: VmSpec,
    *,
    submit: bool = False,
    vcenter_host: str | None = None,
    client_factory: ClientFactory | None = None,
    keepalive_factory: KeepaliveFactory | None = None,
    timeout: int = 600,
) -> OvfResult:
    """Import an OVF/OVA per *spec* via native pyVmomi.

    Raises:
        TypeError: spec.source is not an OVF/OVA source.
        ValueError: name exists; datastore/pool/network unresolved; CreateImportSpec
            error; lease error; or an upload failure.
    """
    if not isinstance(spec.source, OvfSource):  # OvaSource is a subclass
        raise TypeError(f"provision_ovf requires an ovf/ova source, got {spec.source.kind}")
    source_spec = spec.source
    check_source_path(source_spec.path)

    if spec.nics:
        raise ValueError(
            "An OVF/OVA source's networks are wired via 'source.network_mapping'; "
            "'nics' is not applied on ovf/ova import. Use 'network_mapping' to map "
            "OVF network names to target portgroups."
        )

    if len(spec.disks) > 1:
        raise ValueError(
            f"VM '{spec.name}': multi-disk OVF/OVA capacity mapping is not implemented "
            f"('spec.disks' has {len(spec.disks)} entries) -- 'spec.disks' must have at "
            "most one entry for ovf/ova sources."
        )

    content = si.RetrieveContent()

    if find_vm(content, spec.name) is not None:
        raise ValueError(f"VM '{spec.name}' already exists in the inventory.")

    if spec.datastore is None:
        raise ValueError("An OVF/OVA deployment requires 'datastore'.")
    datastore = find_datastore(content, spec.datastore)
    if datastore is None:
        raise ValueError(f"Datastore '{spec.datastore}' not found in vCenter inventory.")

    if spec.resource_pool is None:
        raise ValueError("An OVF/OVA deployment requires 'resource_pool'.")
    pool = find_resource_pool(content, spec.resource_pool)
    if pool is None:
        raise ValueError(f"Resource pool '{spec.resource_pool}' not found in vCenter inventory.")

    folder = _resolve_folder(content, spec.folder)

    with _Source(source_spec.path) as src:
        descriptor = src.descriptor()

        network_mapping = []
        for ovf_net, portgroup in source_spec.network_mapping.items():
            net = find_network(content, portgroup)
            if net is None:
                raise ValueError(f"Network '{portgroup}' (mapped from '{ovf_net}') not found.")
            network_mapping.append(vim.OvfManager.NetworkMapping(name=ovf_net, network=net))

        guestinfo_supported = detect_guestinfo_support(descriptor)
        # Resolve guest-credential injection (mints the password on submit; fails fast if
        # the keypair or the vault is unavailable -- before any vCenter mutation). Nothing
        # is minted for an image that cannot receive it: a password the guest never got
        # must not be stored.
        plan, password = inject.prepare(spec.guest_inject, submit=submit and guestinfo_supported)
        injector = select_injector(spec.source.kind)
        artifact = injector.inject(plan, guestinfo_supported=guestinfo_supported)
        inject_skipped: str | None = None
        if isinstance(artifact, SkippedArtifact):
            if plan.enabled:
                inject_skipped = artifact.reason
                logger.warning(
                    "VM '%s': guest-inject SKIPPED: %s. No login is set in the guest and no "
                    "credential is stored; only source.ovf_properties reach the image.",
                    spec.name,
                    artifact.reason,
                )
            if not submit:
                print(f"[GUEST-INJECT] SKIPPED: {artifact.reason}")

        import_params = vim.OvfManager.CreateImportSpecParams(
            entityName=spec.name,
            diskProvisioning=source_spec.disk_provisioning,
            networkMapping=network_mapping,
            propertyMapping=[
                vim.KeyValue(key=k, value=v) for k, v in source_spec.ovf_properties.items()
            ],
        )
        ovf_manager = content.ovfManager
        import_result = ovf_manager.CreateImportSpec(descriptor, pool, datastore, import_params)
        if import_result.error:
            msgs = "; ".join(getattr(e, "msg", str(e)) for e in import_result.error)
            raise ValueError(f"OVF import spec invalid for '{spec.name}': {msgs}")

        config_spec = import_result.importSpec.configSpec

        # Fleet-default hardware: the descriptor's own numCPUs/memoryMB are almost
        # always the vendor image's minimums (e.g. 1 vCPU / 1 GiB for a bare cloud
        # image) -- CreateImportSpec has no cpu/memory override parameter, so the
        # only way to apply spec.cpu/memory_mb is mutating the in-memory configSpec
        # here, before ImportVApp. Mirrors the extraConfig fold below.
        config_spec.numCPUs = spec.cpu
        config_spec.numCoresPerSocket = spec.cores_per_socket
        config_spec.memoryMB = spec.memory_mb
        _apply_hardware_fields(config_spec, spec)

        # Disk-capacity mechanism: CreateImportSpec has no disk-size override
        # parameter, and folding spec.disks[0].size_gb into the pre-import
        # config_spec.deviceChange does not work (verified against vCenter 8) --
        # a streamed OVF/OVA disk's landed capacity is derived by vCenter from the
        # uploaded VMDK's own stream header at HttpNfcLeaseComplete(), never from any
        # pre-upload configSpec hint. Only the *request* is captured here --
        # validation and the actual resize both happen post-import, on --submit
        # only, via _resize_imported_disk() below.
        disk_gb: int | None = spec.disks[0].size_gb if spec.disks else None

        # Pre-import `importSpec.configSpec.extraConfig` assignment IS settable on
        # the pinned pyVmomi 9.1 -- fold the guestinfo
        # OptionValues into the in-memory importSpec now, BEFORE the dry-run early-return
        # below, so STAGE previews the fold without --submit (no vCenter mutation yet).
        if isinstance(artifact, CloudInitArtifact):
            userdata_text = build_guest_userdata(
                "#cloud-config\n",
                username=artifact.username,
                pubkey=plan.pubkey,  # type: ignore[arg-type] -- non-None when plan.enabled
                password_hash=artifact.password_hash,
            )
            extra_config = build_guestinfo_extra_config(spec.name, userdata_text)
            config_spec.extraConfig = list(config_spec.extraConfig or []) + extra_config

        file_items = list(import_result.fileItem or [])
        result = OvfResult(
            dry_run=not submit,
            name=spec.name,
            source_path=source_spec.path,
            is_ova=src.is_ova,
            datastore=spec.datastore,
            pool=spec.resource_pool,
            folder=spec.folder,
            file_count=len(file_items),
            uploaded=0,
            powered_on=False,
            disk_gb=disk_gb,
            guest_inject_skipped=inject_skipped,
        )

        if not submit:
            _print_preview(result)
            return result

        host = vcenter_host or load_settings().host
        client_factory = client_factory or _default_client
        keepalive_factory = keepalive_factory or _thread_keepalive

        lease = pool.ImportVApp(import_result.importSpec, folder)
        try:
            _wait_lease_ready(lease, timeout)
        except Exception as exc:
            with contextlib.suppress(Exception):
                lease.HttpNfcLeaseAbort()
            raise ValueError(f"Lease for VM '{spec.name}' failed to become ready: {exc}") from exc

        # NFC's upload endpoint (the ESXi host, not vCenter) authorizes the PUT via
        # the SOAP session cookie, not the lease ticket embedded in the URL alone --
        # without it the ESXi host returns 403 Forbidden. Standard pyVmomi pattern
        # (matches VMware's own upload_ovf_to_content_library.py sample).
        cookie = getattr(getattr(si, "_stub", None), "cookie", "")
        if not cookie:
            logger.warning(
                "No SOAP session cookie found on si._stub for VM '%s' -- aborting the NFC "
                "disk upload before it is rejected with 403 Forbidden by the ESXi host.",
                spec.name,
            )
            with contextlib.suppress(Exception):
                lease.HttpNfcLeaseAbort()
            raise ValueError(
                f"No SOAP session cookie found for VM '{spec.name}' -- aborting NFC disk "
                "upload before it is rejected with 403 Forbidden by the ESXi host."
            )

        uploaded = 0
        with keepalive_factory(lease):
            with client_factory() as client:
                device_urls = list(lease.info.deviceUrl)
                for item in file_items:
                    url = _device_url_for(device_urls, item.deviceId, host)
                    try:
                        with src.open_file(item.path) as fh:
                            _put_disk(client, url, fh, cookie=cookie)
                    except Exception as exc:  # noqa: BLE001 - actionable re-raise
                        with contextlib.suppress(Exception):
                            lease.HttpNfcLeaseAbort()
                        raise ValueError(
                            f"Failed to upload '{item.path}' for VM '{spec.name}': {exc}"
                        ) from exc
                    uploaded += 1
            try:
                lease.HttpNfcLeaseComplete()
            except Exception as exc:
                with contextlib.suppress(Exception):
                    lease.HttpNfcLeaseAbort()
                raise ValueError(
                    f"Failed to complete NFC lease for VM '{spec.name}': {exc}"
                ) from exc

    # ImportVApp leaves the VM powered off. Resolve the just-imported VM handle once
    # here when a post-import disk resize is needed (disk_gb is not None) or power-on
    # was requested -- both need the same vm handle. Apply the resize (if any) before
    # the power-on branch below.
    powered_on = False
    vm = None
    try:
        if disk_gb is not None or spec.power_on:
            vm = find_vm(content, spec.name)
            if vm is None:
                raise ValueError(
                    f"VM '{spec.name}' was imported but could not be found to power on."
                )
        if disk_gb is not None:
            _resize_imported_disk(vm, spec.name, disk_gb, timeout=timeout)
    except Exception:
        _salvage_credential(spec.name, plan, password)
        raise

    if spec.power_on:
        try:
            run_task(vm.PowerOnVM_Task(), timeout=timeout)
            powered_on = True
        except Exception as exc:  # noqa: BLE001 - actionable re-raise
            _salvage_credential(spec.name, plan, password)
            raise ValueError(
                f"VM '{spec.name}' was imported but failed to power on: {exc}"
            ) from exc

    # SSH-onboarding parity with clone: acquire the guest IP (only possible once
    # powered on) and persist the credential + onboard ~/.ssh/config. Reuses the `vm`
    # handle already fetched above -- no second find_vm(). When power_on is False there
    # is no vm/IP; finalize still runs (credential store) so the credential isn't stranded,
    # mirroring clone.py's degrade-don't-fail path (SSH onboarding is skipped, logged).
    try:
        ip = wait_for_ip(vm) if (spec.power_on and vm is not None) else None
    except Exception:
        _salvage_credential(spec.name, plan, password)
        raise

    # Captured (not just logged) so provision/__main__._main() can inspect ssh_ok/
    # store_ok and flip the CLI's exit code on a finalize failure.
    finalize_result: inject.FinalizeResult | None = None
    if plan.enabled and password is not None:
        finalize_result = inject.finalize(
            spec.name, username=plan.username, password=password, ip=ip
        )
        _log_finalize_result(spec.name, finalize_result)

    return OvfResult(
        dry_run=False,
        name=spec.name,
        source_path=source_spec.path,
        is_ova=result.is_ova,
        datastore=spec.datastore,
        pool=spec.resource_pool,
        folder=spec.folder,
        file_count=len(file_items),
        uploaded=uploaded,
        powered_on=powered_on,
        ip=ip,
        disk_gb=disk_gb,
        finalize=finalize_result,
        guest_inject_skipped=inject_skipped,
    )


def _apply_hardware_fields(config_spec: Any, spec: VmSpec) -> None:
    """Copy the hardware fields the spec writes onto the descriptor's configSpec.

    Only written fields: VmSpec's defaults (efi, otherGuest64) would override the
    image's own values and can leave it unbootable.
    """
    written = spec.model_fields_set
    if "guest_id" in written:
        config_spec.guestId = spec.guest_id
    if "firmware" in written or spec.efi_secure_boot:
        config_spec.firmware = spec.firmware
    if "efi_secure_boot" in written:
        boot = config_spec.bootOptions or vim.vm.BootOptions()
        boot.efiSecureBootEnabled = spec.efi_secure_boot
        config_spec.bootOptions = boot
    if "nested_hv" in written:
        config_spec.nestedHVEnabled = spec.nested_hv
    if "annotation" in written:
        config_spec.annotation = spec.annotation


_OVF_NS = "{http://schemas.dmtf.org/ovf/envelope/1}"


def _declared_ovf_networks(descriptor: str) -> list[str]:
    """Return every `<Network name="...">` the OVF descriptor declares.

    Best-effort: a malformed descriptor yields an empty list rather than
    raising (mirrors vcenter.provision_baseline's same descriptor-probe).
    """
    try:
        root = ElementTree.fromstring(descriptor)
    except (SyntaxError, DefusedXmlException):
        return []
    return [
        name for net_el in root.iter(f"{_OVF_NS}Network") if (name := net_el.get(f"{_OVF_NS}name"))
    ]


def _resolve_folder(content: object, folder_name: str | None) -> object:
    if folder_name is not None:
        folder = find_folder(content, folder_name)
        if folder is None:
            raise ValueError(f"Folder '{folder_name}' not found in vCenter inventory.")
        return folder
    datacenters = all_of(content, vim.Datacenter)
    if not datacenters:
        raise ValueError("No datacenter found in inventory; cannot place the VM.")
    return datacenters[0].vmFolder


def _salvage_credential(name: str, plan: inject.GuestPlan, password: str | None) -> None:
    """Persist a minted password when a step after the import fails.

    The VM exists, so the password must not be stranded. There is no address to
    SSH-onboard yet.
    """
    if plan.enabled and password is not None:
        _log_finalize_result(
            name,
            inject.finalize(
                name, username=plan.username, password=password, ip=None, skip_store=False
            ),
        )


def _log_finalize_result(vm: str, result: inject.FinalizeResult) -> None:
    """Log a captured :func:`vcenter.guest.inject.finalize` result (never discarded)."""
    log = logger.info if result.ssh_ok and result.store_ok else logger.warning
    log(
        "VM '%s': guest-credential finalize — ssh_ok=%s ssh_error=%s store_ok=%s store_error=%s",
        vm,
        result.ssh_ok,
        result.ssh_error,
        result.store_ok,
        result.store_error,
    )


def _wait_lease_ready(lease: Any, timeout: float) -> None:
    """Block until *lease* leaves the ``initializing`` state, or *timeout* elapses.

    Mirrors vcenter.tasks.run_task's loop shape: the deadline is checked before
    each sleep, so a lease already past ``initializing`` on the very first check
    never trips the timeout (a lease isn't a vCenter Task, so this can't reuse
    run_task() directly).
    """
    start = _monotonic()
    while lease.state == vim.HttpNfcLease.State.initializing:
        if _monotonic() - start >= timeout:
            raise TimeoutError(f"HttpNfcLease did not become ready within {timeout:g}s.")
        _sleep(1)
    if lease.state == vim.HttpNfcLease.State.error:
        raise ValueError(f"HttpNfcLease error: {getattr(lease, 'error', 'unknown')}")


def _resize_imported_disk(vm: Any, name: str, size_gb: int, *, timeout: float) -> None:
    """Grow *vm*'s live VirtualDisk to *size_gb* GiB via a post-import ReconfigVM_Task.

    The only mechanism that actually applies a requested capacity to a streamed
    OVF/OVA import -- see the disk-capacity mechanism comment in provision_ovf()
    above. Mirrors vcenter.reconfigure's already-proven --grow-disk pattern
    (locate the live VirtualDisk device, mutate it in place, wrap it in an
    edit-operation VirtualDeviceSpec, and issue ReconfigVM_Task), with a
    defensive dual-set of capacityInKB/capacityInBytes, because vSphere
    7.0u3+/8 may prefer capacityInBytes over capacityInKB when both are set and
    disagree.

    Raises:
        ValueError: no VirtualDisk device is found on the imported VM; the
            requested size is smaller than the disk's actual post-import
            capacity; or the ReconfigVM_Task itself fails.
    """
    matched = next(
        (dev for dev in vm.config.hardware.device if isinstance(dev, vim.vm.device.VirtualDisk)),
        None,
    )
    if matched is None:
        raise ValueError(
            f"VM '{name}' was imported but no VirtualDisk device was found on it; "
            "cannot apply 'spec.disks[0].size_gb'."
        )

    new_kb = size_gb * 1024 * 1024
    current_kb = matched.capacityInKB
    if new_kb < current_kb:
        raise ValueError(
            f"VM '{name}': requested disk size {size_gb} GiB is smaller than the "
            f"imported disk's actual {current_kb / 1024 / 1024:.0f} GiB capacity; "
            "shrinking after import is not supported."
        )
    if new_kb == current_kb:
        return  # Already at the requested size -- no Reconfigure needed.

    # Mutate the DataObject in place and attach it as an edit device-change,
    # mirroring vcenter.reconfigure's proven grow_disk pattern.
    matched.capacityInKB = new_kb
    matched.capacityInBytes = new_kb * 1024
    dev_spec = vim.vm.device.VirtualDeviceSpec()
    dev_spec.operation = vim.vm.device.VirtualDeviceSpec.Operation.edit
    dev_spec.device = matched
    config_spec = vim.vm.ConfigSpec()
    config_spec.deviceChange = [dev_spec]

    try:
        run_task(vm.ReconfigVM_Task(spec=config_spec), timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - actionable re-raise
        raise ValueError(
            f"VM '{name}': failed to resize disk to {size_gb} GiB after import: {exc}"
        ) from exc


def _device_url_for(device_urls: list[Any], device_id: str, host: str) -> str:
    for du in device_urls:
        if du.importKey == device_id:
            return du.url.replace("*", host)
    raise ValueError(f"No lease deviceUrl for import key '{device_id}'")


def _put_disk(client: httpx.Client, url: str, fh: IO[bytes], cookie: str = "") -> None:
    # NFC's disk-upload endpoint is WebDAV-derived: it always refuses with
    # 403 "File exists, but overwrite was not requested" unless the request
    # carries the WebDAV `Overwrite: t` header -- true even for a brand-new
    # VM name, since ESXi pre-allocates the target as part of ImportVApp.
    # Verified against vCenter 8.
    headers = {"Content-Type": _STREAM_VMDK, "Overwrite": "t"}
    if cookie:
        headers["Cookie"] = cookie
    resp = client.put(url, content=fh, headers=headers)
    resp.raise_for_status()


def _default_client() -> httpx.Client:
    # verify=build_ssl_context(...): the same trust policy vcenter_session() uses for
    # the SOAP connection (VCENTER_TLS_CA_FILE pinned, or the explicit insecure
    # opt-in) -- this upload channel now also carries the SOAP session cookie, so it
    # must honor the operator's TLS trust config rather than always disabling it.
    # httpx bounds each socket operation, not the whole request, so a multi-GB stream is
    # not cut off while bytes still move.
    return httpx.Client(
        verify=build_ssl_context(load_settings()),
        timeout=httpx.Timeout(_UPLOAD_IO_TIMEOUT, connect=30.0),
    )


def _print_preview(r: OvfResult) -> None:
    kind = "OVA" if r.is_ova else "OVF"
    print(f"[DRY-RUN] would import {kind} '{r.source_path}' as VM '{r.name}'")
    print(f"  placement: datastore={r.datastore} pool={r.pool} folder={r.folder or '(default)'}")
    if r.disk_gb is not None:
        print(f"  disk will be resized to {r.disk_gb} GiB immediately after import")
    print(f"  disk files to upload: {r.file_count}   (use --submit to import)")
