"""VM deployment via pyVmomi clone + cloud-init guestinfo.

STAGE → PAUSE → SUBMIT pattern:
  - submit=False  (default): resolve placement, build spec, print preview. No clone.
  - submit=True:             execute Clone + run_task against vCenter.
"""

from __future__ import annotations

import argparse
import base64
import copy
import logging
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from ipaddress import ip_address, ip_interface, ip_network
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator
from pyVmomi import vim

from vcenter.cli import add_role_flags, is_ro_preflight, resolve_role
from vcenter.client import vcenter_session
from vcenter.guest.cloudinit import build_guest_userdata
from vcenter.guest.keys import default_key_path
from vcenter.guest.readiness import ReadinessState, wait_ready
from vcenter.inventory import (
    find_datastore,
    find_folder,
    find_network,
    find_resource_pool,
    find_template,
    find_vm,
)
from vcenter.provision.hardware import build_nic_backing
from vcenter.provision.spec import (
    NicSpec,
    ensure_single_gateway,
    ensure_unique_portgroups,
    needs_mac_flow,
)
from vcenter.reconfigure import build_disk_grow_change, disk_capacity_kb
from vcenter.tasks import run_task

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# DeploymentSpec
# ---------------------------------------------------------------------------


class DeploymentSpec(BaseModel):
    """Immutable specification for a single VM deployment."""

    model_config = ConfigDict(frozen=True)

    template: str
    name: str
    cpus: int = 2
    cores_per_socket: int | None = Field(default=None, gt=0)
    """vCPU cores per socket; None leaves the template's topology (cpus must divide evenly)."""
    memory_mb: int = 2048
    nested_hv: bool | None = None
    """Expose hardware virtualization to the guest; None keeps the template's setting."""
    folder: str | None = None
    resource_pool: str | None = None
    datastore: str | None = None
    userdata_file: str | None = None
    extra_config: dict[str, str] = Field(default_factory=dict)
    """Literal extraConfig key -> value merged into the clone's advanced settings."""
    extra_config_files: dict[str, str] = Field(default_factory=dict)
    """extraConfig key -> file path; the value is the file's bytes, base64, read at build time."""
    cloud_init: bool = True
    """False skips the four cloud-init guestinfo keys (a non-cloud-init guest, e.g. Talos)."""
    hostname: str | None = None
    power_on: bool = True

    # --- Guest-credential injection (vcenter.guest) ---------------------------
    # When guest_inject is True AND guest_ssh_pubkey is set, a `devops` login (SSH
    # pubkey auth, NOPASSWD sudo, key-only SSH) is folded into the cloud-init userdata.
    # guest_password_hash carries ONLY a sha512-crypt hash — never a plaintext password.
    guest_inject: bool = True
    guest_username: str = "devops"
    guest_ssh_pubkey: str | None = None
    guest_password_hash: str | None = None
    root_ssh_key: bool = False
    """Also authorize the guest pubkey for root (needs guest_inject and a pubkey)."""

    # --- Static-IP / multi-NIC fields ----------------------------------------

    ip_cidr: str | None = None
    """Static IP in CIDR notation, e.g. '192.0.2.50/24'.
    When set, a static netplan block is emitted instead of DHCP."""

    gateway: str | None = None
    """Default gateway IP, e.g. '192.0.2.1'.  Required when ip_cidr is set."""

    disk_gb: int | None = Field(default=None, gt=0)
    """Grow the clone's 'Hard disk 1' to this many GiB before first power-on (one reconfigure,
    shared with the MAC-flow netplan write).  Smaller than the template raises; equal is a
    no-op."""

    ssh_nic: int = Field(default=0, ge=0)
    """Index into ``nics`` of the NIC whose address is DeployResult.ip (the address onboard
    waits on, writes to ssh config and stores in the vault).  Default: the first NIC."""

    disk_provisioning: Literal["thin", "thick"] | None = None
    """Explicit disk format for the clone's disks via RelocateSpec.disk (thin, or lazy-zeroed
    thick); None leaves vSphere's default (the clone follows the template's format)."""

    nic_portgroup: str | None = None
    """Port group for the template's single network adapter (clone-time edit).
    The adapter keeps its key and type; its backing changes and its MAC is regenerated for
    the clone."""

    @field_validator("ip_cidr")
    @classmethod
    def _validate_ip_cidr(cls, v: str | None) -> str | None:
        if v is not None:
            ip_network(v, strict=False)  # raises ValueError on bad input
        return v

    @field_validator("gateway")
    @classmethod
    def _validate_gateway(cls, v: str | None) -> str | None:
        if v is not None:
            ip_address(v)
        return v

    nameservers: list[str] = Field(default_factory=list)
    """DNS server IPs injected into the static netplan block.
    Ignored when ip_cidr is None."""

    networks: list[str] = Field(default_factory=list)
    """Extra portgroup/network names for additional VMXNET3 NICs.
    Each entry becomes one extra NIC device on the VM.

    NOTE: combining ip_cidr + networks is intentionally disallowed: the legacy 'e*'
    name match in cloud-init metadata would mis-apply a static address to whichever
    NIC wins the interface-name race.  Use ``nics`` for static multi-NIC: each NIC is
    matched by its MAC address."""

    nics: list[NicSpec] = Field(default_factory=list)
    """Per-NIC form: entry 1 re-homes the template's single adapter, entries 2..N are
    added as VMXNET3 NICs.  With two or more entries, or a static first entry, the VM is
    cloned powered off, its MACs are read, a MAC-matched netplan is written with one
    reconfigure, then it is powered on.  Mutually exclusive with ip_cidr, gateway,
    nameservers, networks and nic_portgroup."""

    @model_validator(mode="after")
    def _validate_root_ssh_key(self) -> DeploymentSpec:
        if self.root_ssh_key and not (self.guest_inject and self.guest_ssh_pubkey):
            raise ValueError(
                "root_ssh_key needs guest injection enabled and a guest SSH public key"
            )
        return self

    @model_validator(mode="after")
    def _validate_network_fields(self) -> DeploymentSpec:
        """Enforce consistency rules for static-IP and multi-NIC fields."""
        if self.nics:
            legacy = [
                name
                for name, used in (
                    ("ip_cidr", self.ip_cidr),
                    ("gateway", self.gateway),
                    ("nameservers", self.nameservers),
                    ("networks", self.networks),
                    ("nic_portgroup", self.nic_portgroup),
                )
                if used
            ]
            if legacy:
                raise ValueError(
                    f"nics is the per-NIC form and cannot be combined with {', '.join(legacy)}"
                )
            ensure_single_gateway(self.nics)
            ensure_unique_portgroups(self.nics)
            if self.ssh_nic >= len(self.nics):
                raise ValueError(
                    f"ssh_nic {self.ssh_nic} is out of range for {len(self.nics)} nics"
                )
            return self
        if self.ssh_nic:
            raise ValueError("ssh_nic needs the per-NIC 'nics' form")
        if self.ip_cidr is not None and self.gateway is None:
            raise ValueError(
                "static IP requires a gateway (gateway must be set when ip_cidr is set)"
            )
        if self.ip_cidr is not None and self.networks:
            raise ValueError(
                "static-IP combined with multi-NIC is not supported: additional NIC "
                "interface names are unpredictable on cloud images and would cause the "
                "static address to be mis-applied.  Use DHCP (omit ip_cidr) for "
                "multi-NIC deployments."
            )
        return self

    @computed_field
    @property
    def effective_hostname(self) -> str:
        """Return hostname if set, else fall back to name."""
        return self.hostname or self.name


# ---------------------------------------------------------------------------
# Placement (resolved managed objects)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Placement:
    """Resolved vCenter placement objects (any may be None to use vCenter defaults)."""

    folder: object  # vim.Folder | None
    pool: object  # vim.ResourcePool | None
    datastore: object  # vim.Datastore | None
    networks: tuple = ()  # resolved vim.Network / vim.dvs.DistributedVirtualPortgroup objects
    nic_edit: object = None  # (template card copy, resolved network) for a backing edit, or None
    template_disks: tuple = ()  # the template's vim.vm.device.VirtualDisk devices (thin/thick)


# ---------------------------------------------------------------------------
# DeployResult
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeployResult:
    """Outcome of a deploy() call, returned whether dry-run or live."""

    dry_run: bool
    name: str
    template: str
    folder: str | None
    pool: str | None
    datastore: str | None
    cpus: int
    memory_mb: int
    powered_on: bool
    hostname: str
    ip: str | None = None


# ---------------------------------------------------------------------------
# build_cloud_init_extra_config
# ---------------------------------------------------------------------------

_METADATA_TEMPLATE = """\
instance-id: {instance_id}
local-hostname: {local_hostname}
network:
  version: 2
  ethernets:
    id0:
      match: {{name: "e*"}}
      dhcp4: true
"""

_DEFAULT_USERDATA = "#cloud-config\npackage_update: true\n"


def _build_static_metadata(spec: DeploymentSpec) -> str:
    """Build the metadata YAML string for a static-IP configuration (PURE).

    The brace-literal in 'match: {name: "e*"}' is built as a plain string
    constant to avoid escaping hazards with str.format / f-strings.
    """
    _MATCH_LINE = '      match: {name: "e*"}'  # literal braces — not a format field
    # Default route uses the modern netplan `routes:` form. `gateway4` is
    # deprecated (netplan emits a warning and it is slated for removal); the
    # `- to: default / via:` form is the canonical replacement for both IPv4
    # and IPv6. See https://github.com/canonical/netplan netplan-yaml.md.
    lines = [
        f"instance-id: {spec.name}",
        f"local-hostname: {spec.effective_hostname}",
        "network:",
        "  version: 2",
        "  ethernets:",
        "    id0:",
        _MATCH_LINE,
        "      dhcp4: false",
        f"      addresses: [{spec.ip_cidr}]",
        "      routes:",
        "        - to: default",
        f"          via: {spec.gateway}",
    ]
    if spec.nameservers:
        lines.append("      nameservers:")
        ns_list = ", ".join(spec.nameservers)
        lines.append(f"        addresses: [{ns_list}]")
    lines.append("")  # trailing newline
    return "\n".join(lines)


def build_network_config(nics: Sequence[NicSpec], macs: Sequence[str | None]) -> dict[str, Any]:
    """Build the netplan v2 ``network`` section, one MAC-matched entry per NIC (PURE).

    ``macs[i]`` is NIC ``i``'s MAC address.  Matching by MAC (never ``e*``) is what makes
    static addressing safe on several NICs: interface names are non-deterministic, MACs
    are not.  The default route goes on the one NIC that carries a gateway, if any.

    Raises:
        ValueError: no NICs, MAC count differs from NIC count, a blank or duplicate MAC,
            or more than one gateway.
    """
    if not nics:
        raise ValueError("build_network_config needs at least one NIC")
    if len(macs) != len(nics):
        raise ValueError(f"MAC count ({len(macs)}) must equal NIC count ({len(nics)})")
    clean = [m.strip().lower() if isinstance(m, str) else "" for m in macs]
    if not all(clean):
        raise ValueError(f"blank MAC address among {list(macs)}; refusing to write a netplan")
    if len(set(clean)) != len(clean):
        raise ValueError(f"duplicate MAC address among {clean}")
    ensure_single_gateway(nics)

    ethernets: dict[str, Any] = {}
    for i, (nic, mac) in enumerate(zip(nics, clean, strict=True)):
        entry: dict[str, Any] = {"match": {"macaddress": mac}}
        if nic.ip_cidr is None:
            entry["dhcp4"] = True
        else:
            entry["dhcp4"] = False
            entry["addresses"] = [nic.ip_cidr]
            if nic.gateway is not None:
                entry["routes"] = [{"to": "default", "via": nic.gateway}]
            if nic.nameservers:
                entry["nameservers"] = {"addresses": list(nic.nameservers)}
        ethernets[f"nic{i}"] = entry
    return {"version": 2, "ethernets": ethernets}


def _metadata_extra_config(metadata_yaml: str) -> list[Any]:
    """The guestinfo.metadata + .encoding OptionValues for *metadata_yaml* (PURE)."""
    metadata_b64 = base64.b64encode(metadata_yaml.encode()).decode()
    return [
        vim.option.OptionValue(key="guestinfo.metadata", value=metadata_b64),  # type: ignore[call-arg]
        vim.option.OptionValue(key="guestinfo.metadata.encoding", value="base64"),  # type: ignore[call-arg]
    ]


def build_mac_metadata_extra_config(spec: DeploymentSpec, macs: Sequence[str | None]) -> list[Any]:
    """guestinfo.metadata OptionValues carrying the MAC-matched netplan for ``spec.nics``."""
    metadata = {
        "instance-id": spec.name,
        "local-hostname": spec.effective_hostname,
        "network": build_network_config(spec.nics, macs),
    }
    return _metadata_extra_config(yaml.safe_dump(metadata, sort_keys=False))


def build_cloud_init_extra_config(spec: DeploymentSpec) -> list[Any]:
    """Build the four VMware guestinfo OptionValues for cloud-init (PURE).

    Returns exactly four vim.option.OptionValue objects:
      guestinfo.metadata, guestinfo.metadata.encoding,
      guestinfo.userdata,  guestinfo.userdata.encoding

    When spec.ip_cidr is set a static netplan block is emitted; otherwise
    the existing DHCP block is used unchanged.
    """
    if spec.ip_cidr is not None:
        metadata_yaml = _build_static_metadata(spec)
    else:
        metadata_yaml = _METADATA_TEMPLATE.format(
            instance_id=spec.name,
            local_hostname=spec.effective_hostname,
        )

    if spec.userdata_file is not None:
        with open(spec.userdata_file, encoding="utf-8") as fh:  # noqa: PTH123
            userdata_text = fh.read()
    else:
        userdata_text = _DEFAULT_USERDATA

    # Fold in the `devops` guest login when injection is enabled and a pubkey is set.
    # (No pubkey → legacy behaviour: userdata passes through unchanged.)
    if spec.guest_inject and spec.guest_ssh_pubkey:
        userdata_text = build_guest_userdata(
            userdata_text,
            username=spec.guest_username,
            pubkey=spec.guest_ssh_pubkey,
            password_hash=spec.guest_password_hash,
            root_ssh_key=spec.root_ssh_key,
        )

    userdata_b64 = base64.b64encode(userdata_text.encode()).decode()

    return [
        *_metadata_extra_config(metadata_yaml),
        vim.option.OptionValue(key="guestinfo.userdata", value=userdata_b64),  # type: ignore[call-arg]
        vim.option.OptionValue(key="guestinfo.userdata.encoding", value="base64"),  # type: ignore[call-arg]
    ]


_EXTRA_CONFIG_FILE_MAX_BYTES = 256 * 1024


def build_user_extra_config(spec: DeploymentSpec) -> list[Any]:
    """Build the caller-supplied extraConfig OptionValues (PURE apart from reading files).

    Literal ``extra_config`` entries first, then one base64 value per ``extra_config_files``
    entry (the file is read here, so a missing file raises FileNotFoundError before any clone).
    Values are never logged.
    """
    options: list[Any] = [
        vim.option.OptionValue(key=k, value=v)  # type: ignore[call-arg]
        for k, v in spec.extra_config.items()
    ]
    for key, path in spec.extra_config_files.items():
        try:
            with open(path, "rb") as fh:  # noqa: PTH123
                raw = fh.read(_EXTRA_CONFIG_FILE_MAX_BYTES + 1)
        except OSError as exc:
            raise ValueError(f"extra_config_files[{key}]: cannot read {path}") from exc
        if len(raw) > _EXTRA_CONFIG_FILE_MAX_BYTES:
            raise ValueError(
                f"extra_config_files[{key}]: {path} is larger than "
                f"{_EXTRA_CONFIG_FILE_MAX_BYTES} bytes"
            )
        value = base64.b64encode(raw).decode()
        options.append(vim.option.OptionValue(key=key, value=value))  # type: ignore[call-arg]
    return options


# ---------------------------------------------------------------------------
# build_clone_spec
# ---------------------------------------------------------------------------


def _disk_locator(disk: Any, datastore: object, *, thin: bool) -> Any:
    """A RelocateSpec.DiskLocator that clones *disk* thin or lazy-zeroed thick (PURE).

    The disk stays on the requested datastore, else on the template disk's own datastore.
    """
    source = disk.backing
    if not isinstance(source, vim.vm.device.VirtualDisk.FlatVer2BackingInfo):
        raise ValueError(
            f"disk {disk.key}: disk_provisioning needs a FlatVer2 (vmdk) backing, "
            f"found {type(source).__name__}"
        )
    backing = vim.vm.device.VirtualDisk.FlatVer2BackingInfo()
    backing.fileName = ""  # required by the type; the server picks the clone's file
    backing.diskMode = source.diskMode
    backing.thinProvisioned = thin
    return vim.vm.RelocateSpec.DiskLocator(
        diskId=disk.key,  # type: ignore[call-arg]
        datastore=datastore if datastore is not None else disk.backing.datastore,  # type: ignore[call-arg]
        diskBackingInfo=backing,  # type: ignore[call-arg]
    )


def build_clone_spec(
    spec: DeploymentSpec,
    placement: Placement,
) -> vim.vm.CloneSpec:
    """Build a CloneSpec from a resolved placement + DeploymentSpec (PURE).

    NIC backing is chosen by the resolved network object's type:
    - vim.dvs.DistributedVirtualPortgroup → DistributedVirtualPortBackingInfo
    - anything else (vim.Network / standard vSwitch) → NetworkBackingInfo
    """
    relocate_kwargs: dict[str, object] = {}
    if placement.pool is not None:
        relocate_kwargs["pool"] = placement.pool
    if placement.datastore is not None:
        relocate_kwargs["datastore"] = placement.datastore

    if spec.disk_provisioning is not None:
        relocate_kwargs["disk"] = [
            _disk_locator(disk, placement.datastore, thin=spec.disk_provisioning == "thin")
            for disk in placement.template_disks
        ]

    relocate = vim.vm.RelocateSpec(**relocate_kwargs)

    config = vim.vm.ConfigSpec()
    config.numCPUs = spec.cpus
    if spec.cores_per_socket is not None:
        config.numCoresPerSocket = spec.cores_per_socket
    config.memoryMB = spec.memory_mb  # type: ignore[attr-defined]
    if spec.nested_hv is not None:
        config.nestedHVEnabled = spec.nested_hv
    config.extraConfig = [
        *(build_cloud_init_extra_config(spec) if spec.cloud_init else []),
        *build_user_extra_config(spec),
    ]

    device_changes = []
    for i, net in enumerate(placement.networks):
        nic = vim.vm.device.VirtualDeviceSpec()
        nic.operation = vim.vm.device.VirtualDeviceSpec.Operation.add
        card = vim.vm.device.VirtualVmxnet3()
        card.key = -(i + 1)  # distinct negative temporary key per added device
        card.backing = build_nic_backing(net)
        card.connectable = vim.vm.device.VirtualDevice.ConnectInfo()
        card.connectable.startConnected = True
        card.connectable.allowGuestControl = True
        nic.device = card
        device_changes.append(nic)
    if placement.nic_edit is not None:
        template_card, net = placement.nic_edit  # type: ignore[misc]
        edited = copy.deepcopy(template_card)  # never touch the template's own device
        edited.backing = build_nic_backing(net)
        # Never carry the template's MAC onto the clone: a manual one would give every clone the
        # same address. A cleared address with type "generated" makes vSphere mint a fresh one.
        edited.addressType = "generated"
        edited.macAddress = None
        edit = vim.vm.device.VirtualDeviceSpec()
        edit.operation = vim.vm.device.VirtualDeviceSpec.Operation.edit
        edit.device = edited
        device_changes.append(edit)
    if device_changes:
        config.deviceChange = device_changes

    clone = vim.vm.CloneSpec()
    clone.location = relocate
    clone.config = config
    clone.powerOn = spec.power_on
    clone.template = False
    return clone


# ---------------------------------------------------------------------------
# wait_for_ip — poll guest IP after clone
# ---------------------------------------------------------------------------


def wait_for_ip(vm: object, timeout: int = 600) -> str | None:
    """Poll vm.guest.ipAddress until VMware Tools reports it or timeout expires.

    Returns the IP string, or None on timeout.  Requires VMware Tools running
    inside the guest.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ip = vm.guest.ipAddress  # type: ignore[attr-defined]
        if ip:
            return str(ip)
        time.sleep(5)
    logger.warning("VM IP not available within %ds timeout", timeout)
    return None


def _guest_net_ip(vm: Any, mac: str, static_ip: str | None) -> str | None:
    """The IPv4 VMware Tools reports on the NIC with *mac* (guest.net), or None (PURE-ish read).

    Link-local and IPv6 addresses are skipped; the NIC's static address wins when present.
    """
    want = mac.strip().lower()
    for nic in getattr(vm.guest, "net", None) or []:
        if str(getattr(nic, "macAddress", "")).strip().lower() != want:
            continue
        found: list[str] = []
        for raw in getattr(nic, "ipAddress", None) or []:
            try:
                addr = ip_address(raw)
            except ValueError:
                continue
            if addr.version == 4 and not addr.is_link_local:
                found.append(str(addr))
        if static_ip and static_ip in found:
            return static_ip
        return found[0] if found else None
    return None


def wait_for_nic_ip(vm: Any, mac: str, static_ip: str | None, timeout: int = 600) -> str | None:
    """Poll for one NIC's address: guest.net by MAC, else its static address once Tools is up.

    Returns None on timeout (a DHCP NIC Tools never reported).
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        found = _guest_net_ip(vm, mac, static_ip)
        if found:
            return found
        if static_ip and vm.guest.ipAddress:
            return static_ip
        time.sleep(5)
    logger.warning("No address for NIC %s within %ds timeout", mac, timeout)
    return None


def _pool_label(pool: object) -> str | None:
    """Best-effort human label for a resolved resource pool (display only).

    Reads ``.name`` when the pool is a live, stub-bound MOR; falls back to the
    managed-object id when the name can't be fetched (e.g. an unbound MOR in a
    hermetic test). Never raises — this value is purely cosmetic (preview line +
    DeployResult.pool) and must not affect the clone.
    """
    if pool is None:
        return None
    try:
        return pool.name  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 -- cosmetic label; any fetch failure -> moId
        return getattr(pool, "_moId", None)


def _derive_pool_from_template(template_vm: Any) -> object:
    """Resolve the pool to clone into from the template's own placement (PURE-ish read).

    A template VM carries no ``resourcePool`` of its own, so when the operator does not
    pass ``--resource-pool`` the CloneSpec would otherwise leave ``RelocateSpec.pool``
    unset and vCenter rejects the clone with ``spec.location.pool``.  Derive it
    deterministically from the template's ``runtime.host -> parent (compute/cluster) ->
    resourcePool`` — this yields the template host's own cluster pool every time, which
    also avoids the ambiguity of a by-name ``find_resource_pool`` when two clusters both
    expose a default pool named "Resources".

    Raises:
        ValueError: the template has no runtime host (e.g. disconnected) or the host's
            parent compute resource exposes no resource pool — either way the operator
            must pass ``--resource-pool`` explicitly.
    """
    runtime = getattr(template_vm, "runtime", None)
    host = getattr(runtime, "host", None) if runtime is not None else None
    if host is None:
        raise ValueError(
            f"Cannot derive a resource pool for template '{template_vm.name}': it has no "
            "runtime host (disconnected?). Pass --resource-pool explicitly."
        )
    compute = getattr(host, "parent", None)
    pool = getattr(compute, "resourcePool", None) if compute is not None else None
    if pool is None:
        raise ValueError(
            f"Cannot derive a resource pool for template '{template_vm.name}': host "
            f"'{getattr(host, 'name', '?')}' has no parent resource pool. "
            "Pass --resource-pool explicitly."
        )
    return pool


def _backing_key(backing: object) -> tuple[str, str] | None:
    """Identify the port group behind a NIC backing (PURE): std name or dvportgroup key."""
    card = vim.vm.device.VirtualEthernetCard
    if isinstance(backing, card.DistributedVirtualPortBackingInfo):
        key = getattr(backing.port, "portgroupKey", None)
        return ("dvs", str(key)) if key else None
    if isinstance(backing, card.NetworkBackingInfo):
        name = getattr(backing, "deviceName", None)
        return ("std", str(name)) if name else None
    return None


def _nic_keys(nets: Sequence[object]) -> list[tuple[str, str] | None]:
    """The backing key each resolved network produces, in NIC order (PURE)."""
    return [_backing_key(build_nic_backing(n)) for n in nets]


def _macs_in_nic_order(
    vm: Any, nets: Sequence[object], nics: Sequence[NicSpec]
) -> list[str | None]:
    """MAC of each spec NIC, found by the port group its device is backed by (not by order).

    Raises:
        ValueError: a NIC's port group matches no device or more than one, or the VM has
            ethernet cards that no spec NIC accounts for.
    """
    cards = [
        d for d in vm.config.hardware.device if isinstance(d, vim.vm.device.VirtualEthernetCard)
    ]
    if len(cards) != len(nets):
        raise ValueError(f"VM has {len(cards)} ethernet cards, the spec has {len(nets)} NICs")
    by_key: dict[tuple[str, str] | None, list[Any]] = {}
    for card in cards:
        by_key.setdefault(_backing_key(card.backing), []).append(card)
    macs: list[str | None] = []
    for key, nic in zip(_nic_keys(nets), nics, strict=True):
        found = by_key.get(key, []) if key is not None else []
        if len(found) != 1:
            raise ValueError(
                f"cannot map NIC on port group '{nic.portgroup}' to exactly one network card "
                f"of the VM (found {len(found)}); refusing to write a netplan"
            )
        macs.append(found[0].macAddress)
    return macs


_ROOT_DISK_LABEL = "Hard disk 1"


def _verify_reconfigure(
    vm: Any,
    spec: DeploymentSpec,
    nets: Sequence[object],
    macs: list[str | None] | None,
    grown_kb: int | None,
) -> None:
    """Re-read the VM after the reconfigure; raise on any difference from what was written.

    Checks Hard disk 1's size (when a grow was sent) and each NIC's MAC (when the MAC flow
    wrote a netplan keyed on them). The caller has not powered the VM on, so it stays off.
    """
    problems: list[str] = []
    if grown_kb is not None:
        got = disk_capacity_kb(vm, _ROOT_DISK_LABEL)
        if got != grown_kb:
            problems.append(
                f"{_ROOT_DISK_LABEL} is {got} KB after the reconfigure, expected {grown_kb} KB"
            )
    if macs is not None:
        try:
            now = _macs_in_nic_order(vm, nets, spec.nics)
        except ValueError as exc:
            problems.append(f"NIC MAC re-read failed: {exc}")
        else:
            if now != macs:
                problems.append(f"NIC MACs changed from {macs} to {now}")
    if problems:
        raise ValueError(
            f"Read-back of '{spec.name}' after the reconfigure does not match what was written: "
            + "; ".join(problems)
            + ". The VM exists and is left powered off."
        )


def _describe_nics(spec: DeploymentSpec) -> str:
    """One line per NIC (port group, address or dhcp, gateway) plus ssh_nic, for the preview."""
    if not spec.nics:
        return ""
    lines = [
        f"  nic {i}     : {n.portgroup}  {n.ip_cidr or 'dhcp'}  gateway {n.gateway or '-'}\n"
        for i, n in enumerate(spec.nics)
    ]
    return "".join(lines) + f"  ssh_nic   : {spec.ssh_nic}\n"


def _reconfigure_and_power_on(
    vm: Any, spec: DeploymentSpec, nets: Sequence[object], *, mac_flow: bool, timeout: float
) -> list[str | None] | None:
    """One ReconfigVM_Task on the powered-off clone, then power on (when the spec asks).

    The reconfigure carries the MAC-matched netplan (``mac_flow``; each spec NIC is mapped to
    its device by the device's backing port group, so device order can never hand one NIC's
    address to another's card) and/or the ``disk_gb`` grow of Hard disk 1.  Nothing to change
    (equal disk size, no MAC flow) means no reconfigure.

    Returns the MACs the netplan was keyed on (NIC order), or None without the MAC flow.

    Raises:
        ValueError: a MAC is missing/blank or a NIC cannot be mapped (nothing written), the
            disk cannot be grown, or the reconfigure or power-on task fails.  The VM is never
            powered on without its netplan or its disk.
    """
    config = vim.vm.ConfigSpec()
    changed = False
    macs: list[str | None] = []
    grown_kb: int | None = None
    if mac_flow:
        macs = _macs_in_nic_order(vm, nets, spec.nics)
        config.extraConfig = build_mac_metadata_extra_config(spec, macs)
        changed = True
    if spec.disk_gb is not None:
        change = build_disk_grow_change(
            vm, spec.name, _ROOT_DISK_LABEL, spec.disk_gb, allow_noop=True, mutate=False
        )
        if change is not None:
            config.deviceChange = [change]
            grown_kb = spec.disk_gb * 1024 * 1024
            changed = True
    if changed:
        try:
            run_task(vm.ReconfigVM_Task(spec=config), timeout=timeout)
        except Exception as exc:
            raise ValueError(
                f"Reconfiguring '{spec.name}' before power-on (netplan/disk) failed: {exc}. "
                "The VM exists and is left powered off."
            ) from exc
        _verify_reconfigure(vm, spec, nets, macs if mac_flow else None, grown_kb)
    if spec.power_on:
        try:
            run_task(vm.PowerOnVM_Task(), timeout=timeout)
        except Exception as exc:
            raise ValueError(f"Power-on of '{spec.name}' failed: {exc}") from exc
    return macs if mac_flow else None


# ---------------------------------------------------------------------------
# deploy — STAGE → PAUSE → SUBMIT
# ---------------------------------------------------------------------------


def deploy(
    si: object,
    spec: DeploymentSpec,
    *,
    submit: bool = False,
    timeout: int = 600,
    clone_timeout: float = 3600.0,
) -> DeployResult:
    """Clone a template VM according to *spec*.

    submit=False (default): resolve placement + build CloneSpec, print a preview,
        return DeployResult(dry_run=True) — Clone is NEVER called.
    submit=True: execute Clone + run_task; return DeployResult(dry_run=False).

    Note:
        ``clone_timeout``: bounds the Clone task via run_task; defaults to 3600 s.
        ``timeout``: bounds ``wait_for_ip()`` — the guest IP poll that runs after Clone
        when ``submit=True`` and ``spec.power_on=True``.  Requires VMware Tools.

    Raises:
        ValueError: if the template is not found, or the target VM name already exists.
        vim.fault.DuplicateName: re-raised with an actionable message on Clone fault.
        vim.fault.InsufficientResourcesFault: re-raised with an actionable message.
    """
    content = si.RetrieveContent()  # type: ignore[attr-defined]

    # ---- STAGE: resolve template ------------------------------------------
    template_vm = find_template(content, spec.template)
    if template_vm is None:
        raise ValueError(
            f"Template '{spec.template}' not found in vCenter inventory. "
            "Verify the template name and that it is visible to the connected account."
        )

    # ---- STAGE: duplicate guard -------------------------------------------
    if find_vm(content, spec.name) is not None:
        raise ValueError(
            f"VM '{spec.name}' already exists in the inventory. "
            "Choose a different name or remove the existing VM first."
        )

    # ---- STAGE: resolve placement -----------------------------------------
    resolved_folder: object = None
    if spec.folder is not None:
        resolved_folder = find_folder(content, spec.folder)
        if resolved_folder is None:
            raise ValueError(f"Folder '{spec.folder}' not found in vCenter inventory.")

    resolved_pool: object = None
    if spec.resource_pool is not None:
        resolved_pool = find_resource_pool(content, spec.resource_pool)
        if resolved_pool is None:
            raise ValueError(
                f"Resource pool '{spec.resource_pool}' not found in vCenter inventory."
            )
    else:
        # No pool given: templates carry no resourcePool, so derive one from the
        # template's own host/cluster or vCenter rejects the clone (spec.location.pool).
        resolved_pool = _derive_pool_from_template(template_vm)
    pool_label = _pool_label(resolved_pool)

    resolved_datastore: object = None
    if spec.datastore is not None:
        resolved_datastore = find_datastore(content, spec.datastore)
        if resolved_datastore is None:
            raise ValueError(f"Datastore '{spec.datastore}' not found in vCenter inventory.")

    # ---- STAGE: resolve networks (fail-fast if any name is unresolvable) -----
    # Per-NIC form: entry 1 re-homes the template adapter, entries 2..N are added NICs; the
    # legacy fields feed the very same two code paths below.
    edit_portgroup = spec.nic_portgroup
    extra_networks = spec.networks
    if spec.nics:
        edit_portgroup = spec.nics[0].portgroup
        extra_networks = [n.portgroup for n in spec.nics[1:]]
    mac_flow = needs_mac_flow(spec.nics)
    hold_power = mac_flow or spec.disk_gb is not None

    resolved_networks: list[object] = []
    for network_name in extra_networks:
        net = find_network(content, network_name)
        if net is None:
            raise ValueError(f"Network '{network_name}' not found in vCenter inventory.")
        resolved_networks.append(net)

    nic_edit: tuple[object, object] | None = None
    edit_net: object = None
    if edit_portgroup is not None:
        cards = [
            d
            for d in template_vm.config.hardware.device  # type: ignore[attr-defined]
            if isinstance(d, vim.vm.device.VirtualEthernetCard)
        ]
        if len(cards) != 1:
            raise ValueError(
                f"Template '{spec.template}' has {len(cards)} network adapters; a clone "
                "port-group override needs exactly one adapter to edit."
            )
        net = find_network(content, edit_portgroup)
        if net is None:
            raise ValueError(f"Network '{edit_portgroup}' not found in vCenter inventory.")
        nic_edit = (cards[0], net)
        edit_net = net

    nic_nets = [edit_net, *resolved_networks] if spec.nics else []
    if mac_flow:
        keys = _nic_keys(nic_nets)
        if len(set(keys)) != len(keys):
            raise ValueError(
                "two NICs resolve to the same port group; each NIC must sit on its own port "
                "group so its MAC can be matched to it independent of device order"
            )

    template_disks = (
        tuple(
            d
            for d in template_vm.config.hardware.device  # type: ignore[attr-defined]
            if isinstance(d, vim.vm.device.VirtualDisk)
        )
        if spec.disk_provisioning is not None
        else ()
    )

    placement = Placement(
        folder=resolved_folder,
        pool=resolved_pool,
        datastore=resolved_datastore,
        networks=tuple(resolved_networks),
        nic_edit=nic_edit,
        template_disks=template_disks,
    )

    if spec.disk_gb is not None:
        # Plan-time guard (dry-run too): a shrink or a missing disk fails before any clone.
        build_disk_grow_change(
            template_vm,
            spec.template,
            _ROOT_DISK_LABEL,
            spec.disk_gb,
            allow_noop=True,
            mutate=False,
        )

    # MAC flow / disk grow: clone powered OFF so the first boot sees the final netplan and
    # the final disk size.
    clone_spec = build_clone_spec(
        spec.model_copy(update={"power_on": False}) if hold_power else spec, placement
    )

    # Determine the target folder: resolved spec folder, else template's parent
    target_folder = resolved_folder if resolved_folder is not None else template_vm.parent  # type: ignore[attr-defined]

    # ---- PAUSE: dry-run preview -------------------------------------------
    userdata_source = spec.userdata_file if spec.userdata_file is not None else "default"
    logger.info(
        "Deploy preview | name=%s template=%s folder=%s pool=%s datastore=%s "
        "cpus=%d memory_mb=%d hostname=%s userdata=%s power_on=%s",
        spec.name,
        spec.template,
        spec.folder,
        spec.resource_pool,
        spec.datastore,
        spec.cpus,
        spec.memory_mb,
        spec.effective_hostname,
        userdata_source,
        spec.power_on,
    )

    if not submit:
        print(
            f"[DRY RUN] clone '{spec.template}' -> '{spec.name}'\n"
            f"  folder    : {spec.folder or '(template parent)'}\n"
            f"  pool      : {pool_label or '(template default)'}\n"
            f"  datastore : {spec.datastore or '(template default)'}\n"
            f"  cpus      : {spec.cpus}  memory_mb: {spec.memory_mb}\n"
            + (f"  disk_gb   : {spec.disk_gb}\n" if spec.disk_gb is not None else "")
            + (
                f"  cores_per_socket: {spec.cores_per_socket}\n"
                if spec.cores_per_socket is not None
                else ""
            )
            + _describe_nics(spec)
            + (
                "  extra_config: "
                + ", ".join(sorted({*spec.extra_config, *spec.extra_config_files}))
                + "\n"
                if spec.extra_config or spec.extra_config_files
                else ""
            )
            + f"  root_ssh_key: {spec.root_ssh_key}\n"
            + f"  hostname  : {spec.effective_hostname}\n"
            f"  userdata  : {userdata_source}\n"
            f"  power_on  : {spec.power_on}\n"
            "Pass --submit to execute."
        )
        return DeployResult(
            dry_run=True,
            name=spec.name,
            template=spec.template,
            folder=spec.folder,
            pool=pool_label,
            datastore=spec.datastore,
            cpus=spec.cpus,
            memory_mb=spec.memory_mb,
            powered_on=spec.power_on,
            hostname=spec.effective_hostname,
        )

    # ---- SUBMIT: execute Clone --------------------------------------------
    logger.info("Submitting Clone task for VM '%s' ...", spec.name)
    cloned_vm: object = None
    try:
        task = template_vm.Clone(  # type: ignore[attr-defined]
            folder=target_folder,
            name=spec.name,
            spec=clone_spec,
        )
        cloned_vm = run_task(task, timeout=clone_timeout)
    except vim.fault.DuplicateName as exc:
        raise ValueError(
            f"vCenter reports a duplicate name for '{spec.name}'. "
            "The VM may have been created between the duplicate check and the clone."
        ) from exc
    except vim.fault.InsufficientResourcesFault as exc:
        raise ValueError(
            f"Insufficient resources to deploy '{spec.name}': {getattr(exc, 'msg', str(exc))}"
        ) from exc
    except Exception as exc:
        raise ValueError(f"Clone task for '{spec.name}' failed: {exc}") from exc

    pre_macs: list[str | None] | None = None
    if hold_power and cloned_vm is not None:
        pre_macs = _reconfigure_and_power_on(
            cloned_vm, spec, nic_nets, mac_flow=mac_flow, timeout=clone_timeout
        )

    logger.info("VM '%s' deployed successfully.", spec.name)
    ip: str | None = None
    if spec.power_on and cloned_vm is not None:
        # The IP poll is best-effort: the VM already exists, so a poll fault must
        # degrade to ip=None, never raise out of a committed clone (which would strand
        # a minted guest password — see provision_clone's post-deploy persistence).
        try:
            if mac_flow:
                nic = spec.nics[spec.ssh_nic]
                now = _macs_in_nic_order(cloned_vm, nic_nets, spec.nics)
                if pre_macs is not None and now != pre_macs:
                    logger.error(
                        "VM '%s': NIC MAC changed at power-on; its netplan may not match.",
                        spec.name,
                    )
                mac = now[spec.ssh_nic]
                static = str(ip_interface(nic.ip_cidr).ip) if nic.ip_cidr else None
                ip = wait_for_nic_ip(cloned_vm, str(mac), static, timeout=timeout)
            else:
                ip = wait_for_ip(cloned_vm, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 -- IP poll is cosmetic; VM exists regardless
            logger.warning(
                "IP poll for VM '%s' failed (%s: %s); continuing with ip=None.",
                spec.name,
                type(exc).__name__,
                exc,
            )
    return DeployResult(
        dry_run=False,
        name=spec.name,
        template=spec.template,
        folder=spec.folder,
        pool=spec.resource_pool,
        datastore=spec.datastore,
        cpus=spec.cpus,
        memory_mb=spec.memory_mb,
        powered_on=spec.power_on,
        hostname=spec.effective_hostname,
        ip=ip,
    )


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

    parser = argparse.ArgumentParser(
        description="Deploy a VM from a vCenter template (dry-run by default)."
    )
    parser.add_argument("--template", required=True, help="Source template name")
    parser.add_argument("--name", required=True, help="Name for the new VM")
    parser.add_argument("--cpus", type=int, default=2, help="vCPU count (default 2)")
    parser.add_argument(
        "--memory",
        type=int,
        default=2048,
        dest="memory_mb",
        help="Memory in MB (default 2048)",
    )
    parser.add_argument("--folder", default=None, help="Target VM folder name")
    parser.add_argument(
        "--resource-pool", default=None, dest="resource_pool", help="Target resource pool name"
    )
    parser.add_argument("--datastore", default=None, help="Target datastore name")
    parser.add_argument(
        "--userdata", default=None, dest="userdata_file", help="Path to cloud-init user-data file"
    )
    parser.add_argument("--hostname", default=None, help="Guest hostname (defaults to --name)")
    parser.add_argument(
        "--ip-cidr",
        default=None,
        dest="ip_cidr",
        help="Static IP in CIDR notation, e.g. 192.0.2.50/24 (requires --gateway; "
        "for static addressing on several NICs use a provision spec with [[nics]])",
    )
    parser.add_argument(
        "--gateway", default=None, help="Default gateway IP (required with --ip-cidr)"
    )
    parser.add_argument(
        "--nameserver",
        action="append",
        dest="nameservers",
        default=None,
        help="DNS server IP for the static netplan block (repeatable)",
    )
    parser.add_argument(
        "--network",
        action="append",
        dest="networks",
        default=None,
        help="Extra portgroup name for an additional NIC (repeatable; DHCP on every NIC; "
        "for static addresses per NIC use a provision spec with [[nics]])",
    )
    parser.add_argument(
        "--no-power-on",
        action="store_false",
        dest="power_on",
        help="Leave VM powered off after cloning",
    )
    parser.add_argument(
        "--wait-ready",
        action="store_true",
        dest="wait_ready",
        help="After a successful --submit clone, block until the VM is SSH-ready "
        "(proves cloud-init finished, not just VMware Tools presence).",
    )
    parser.add_argument(
        "--wait-ready-timeout",
        type=float,
        default=300.0,
        dest="wait_ready_timeout",
        help="Overall --wait-ready poll timeout in seconds (default 300.0).",
    )
    parser.add_argument(
        "--wait-ready-interval",
        type=float,
        default=5.0,
        dest="wait_ready_interval",
        help="Seconds to sleep between --wait-ready canary attempts (default 5.0).",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Execute the clone (default is dry-run preview only)",
    )
    add_role_flags(parser, default_role="rw")
    args = parser.parse_args(argv)

    role = resolve_role(args, "rw")
    submit = bool(getattr(args, "submit", False)) and not is_ro_preflight(args)
    if is_ro_preflight(args):
        print("[PREFLIGHT] read-only validation (role=ro, no mutation)")

    spec = DeploymentSpec(
        template=args.template,
        name=args.name,
        cpus=args.cpus,
        memory_mb=args.memory_mb,
        folder=args.folder,
        resource_pool=args.resource_pool,
        datastore=args.datastore,
        userdata_file=args.userdata_file,
        hostname=args.hostname,
        power_on=args.power_on,
        ip_cidr=args.ip_cidr,
        gateway=args.gateway,
        nameservers=args.nameservers or [],
        networks=args.networks or [],
    )

    with vcenter_session(role=role) as si:
        result = deploy(si, spec, submit=submit)

    ip_str = f", ip={result.ip}" if result.ip else ""
    print(
        f"{'[DRY RUN]' if result.dry_run else '[DEPLOYED]'} "
        f"{result.name} (template={result.template}, "
        f"cpus={result.cpus}, memory_mb={result.memory_mb}, "
        f"hostname={result.hostname}, powered_on={result.powered_on}{ip_str})"
    )

    # CLI-level --wait-ready integration point (waits for guest SSH readiness).
    # This is deliberately a CLI-layer concern, not a change to deploy()'s own
    # return contract.
    if not args.wait_ready:
        return 0
    if result.dry_run:
        print("[WAIT-READY] skipped: dry-run has no IP to check")
        return 0
    if result.ip is None:
        print("[WAIT-READY] skipped: no IP available (see prior warning)")
        return 0

    key_path = default_key_path()
    readiness_result = wait_ready(
        result.ip,
        key_path,
        timeout=args.wait_ready_timeout,
        poll_interval=args.wait_ready_interval,
    )
    print(
        f"[WAIT-READY] ip={readiness_result.vm_ip} state={readiness_result.state.value} "
        f"detail='{readiness_result.detail}'"
    )
    if readiness_result.state is ReadinessState.READY:
        return 0
    if readiness_result.state is ReadinessState.STILL_BOOTING:
        return 3
    return 4  # UNREACHABLE


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
