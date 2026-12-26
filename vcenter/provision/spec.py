"""Declarative VM provisioning spec — TOML in, validated `VmSpec` out.

A single `VmSpec` describes any VM: a universal hardware block (CPU/cores, RAM,
firmware, disks, NICs, ...) plus a **source-discriminated** block selecting how
the VM is created (`clone` | `iso` | `ovf` | `ova`). The source is a Pydantic v2
discriminated union keyed on ``source.kind``.

Loaded from TOML via stdlib ``tomllib`` (binary mode). All models are frozen and
reject unknown keys (``extra="forbid"``) so a typo in the TOML fails fast rather
than being silently ignored.

Note: the hardware block is universal in the *schema*; each source strategy
consumes the subset it can apply. The clone strategy honours cpu/memory +
cloud-init, re-homes/adds NICs (N >= 1 ``[[nics]]``, optional per-NIC addressing) and
rejects disk/firmware overrides (a template supplies those);
the ISO strategy builds from scratch and honours the full block.
"""

from __future__ import annotations

import logging
import tomllib
from collections.abc import Sequence
from ipaddress import ip_address, ip_interface
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Hardware sub-specs
# ---------------------------------------------------------------------------


class DiskSpec(BaseModel):
    """One virtual disk on the VM."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    size_gb: int = Field(default=80, gt=0, description="Disk capacity in GiB.")
    datastore: str | None = Field(
        default=None, description="Datastore name; None = same as the VM's datastore."
    )
    provisioning: Literal["thin", "thick_lazy", "thick_eager"] = "thick_lazy"
    controller: Literal["paravirtual", "lsilogicsas", "nvme", "sata"] = "paravirtual"
    unit_number: int = Field(default=0, ge=0, description="Slot on the controller bus.")


class NicSpec(BaseModel):
    """One virtual NIC on the VM, with optional static addressing (clone source)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    portgroup: str = Field(description="Standard portgroup name or distributed portgroup name.")
    adapter_type: Literal["vmxnet3", "e1000e", "e1000"] = "vmxnet3"
    connected: bool = True
    ip_cidr: str | None = Field(
        default=None,
        description="Static address in CIDR notation, e.g. '192.0.2.150/24'; None = DHCP.",
    )
    gateway: str | None = Field(
        default=None,
        description="Default gateway on this NIC (at most one NIC per VM). Needs ip_cidr.",
    )
    nameservers: list[str] = Field(
        default_factory=list, description="DNS server IPs for this NIC's static block."
    )

    @field_validator("ip_cidr")
    @classmethod
    def _check_ip_cidr(cls, v: str | None) -> str | None:
        if v is not None:
            ip_interface(v)  # ValueError on a bad address, prefix or empty string
        return v

    @field_validator("gateway")
    @classmethod
    def _check_gateway(cls, v: str | None) -> str | None:
        if v is not None:
            ip_address(v)
        return v

    @field_validator("nameservers")
    @classmethod
    def _check_nameservers(cls, v: list[str]) -> list[str]:
        for ns in v:
            ip_address(ns)
        return v

    @model_validator(mode="after")
    def _gateway_needs_address(self) -> NicSpec:
        if self.gateway is not None and self.ip_cidr is None:
            raise ValueError("gateway requires ip_cidr on the same NIC")
        return self


def ensure_single_gateway(nics: Sequence[NicSpec]) -> None:
    """Raise ValueError when more than one NIC carries the default gateway."""
    gateways = [n.gateway for n in nics if n.gateway is not None]
    if len(gateways) > 1:
        raise ValueError(
            f"at most one NIC may carry a gateway (default route); got {len(gateways)}: {gateways}"
        )


def ensure_unique_portgroups(nics: Sequence[NicSpec]) -> None:
    """Raise ValueError when two NICs share a port group.

    The NIC -> MAC mapping (vcenter.deploy) identifies each NIC by the port group its device
    is backed by; two NICs on one port group would be indistinguishable, and no
    order-independent key exists before the VM has its MACs.
    """
    seen: set[str] = set()
    for n in nics:
        if n.portgroup in seen:
            raise ValueError(
                f"two NICs share the port group '{n.portgroup}'; each NIC must sit on its own "
                "port group so its MAC can be matched to it independent of device order"
            )
        seen.add(n.portgroup)


def needs_mac_flow(nics: Sequence[NicSpec]) -> bool:
    """True when a clone must be MAC-matched: two or more NICs, or a static first NIC."""
    return len(nics) > 1 or (len(nics) == 1 and nics[0].ip_cidr is not None)


# ---------------------------------------------------------------------------
# Source-discriminated blocks (union on `kind`)
# ---------------------------------------------------------------------------


_CLOUD_INIT_KEY_PREFIXES = ("guestinfo.userdata", "guestinfo.metadata")


class CloneSource(BaseModel):
    """Clone an existing template VM (+ optional cloud-init), via `vcenter.deploy`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["clone"]
    template: str = Field(description="Source template VM name.")
    cloud_init_userdata: str | None = Field(
        default=None, description="Path to a #cloud-config user-data file (read at build time)."
    )
    cloud_init: bool = Field(
        default=True,
        description="False skips the four cloud-init guestinfo keys (instance-id, hostname, "
        "userdata) for a guest that is not cloud-init, e.g. Talos.",
    )
    extra_config: dict[str, str] = Field(
        default_factory=dict,
        description="Literal VM advanced settings (extraConfig) key -> value, e.g. "
        "{'disk.enableUUID': '1'}.",
    )
    extra_config_files: dict[str, str] = Field(
        default_factory=dict,
        description="extraConfig key -> file path; the value is the base64 of the file bytes, "
        "read when the clone spec is built (never stored in the spec).",
    )
    disk_provisioning: Literal["thin", "thick"] | None = Field(
        default=None,
        description="Explicit disk format for the clone's disks ('thin', or 'thick' = "
        "lazy-zeroed). Unset: the clone follows the template's format.",
    )
    hostname: str | None = Field(
        default=None, description="Guest hostname override (defaults to VmSpec.name)."
    )
    ip_cidr: str | None = Field(
        default=None,
        description="Static IP in CIDR notation, e.g. '192.0.2.80/24'. "
        "When set, static netplan is emitted instead of DHCP.",
    )
    gateway: str | None = Field(
        default=None, description="Default gateway IP. Required when ip_cidr is set."
    )
    nameservers: list[str] = Field(
        default_factory=list,
        description="DNS server IPs for the static netplan block. Ignored when ip_cidr is None.",
    )

    @model_validator(mode="after")
    def _check_extra_config_keys(self) -> CloneSource:
        # VMX keys are case-insensitive, so every comparison is on the lower-cased key.
        seen: dict[str, str] = {}
        for key in (*self.extra_config, *self.extra_config_files):
            if not key:
                raise ValueError("extra_config keys must be non-empty")
            if key != key.strip() or any(c.isspace() for c in key):
                raise ValueError(f"extra_config key {key!r} must not contain whitespace")
            folded = key.lower()
            if folded.startswith(_CLOUD_INIT_KEY_PREFIXES):
                raise ValueError(f"extra_config key '{key}' is reserved for the cloud-init builder")
            if folded in seen:
                where = "both maps" if key == seen[folded] else "differing only in case"
                raise ValueError(
                    f"extra_config key '{key}' repeats '{seen[folded]}' (in {where}, "
                    "keys are case-insensitive)"
                )
            seen[folded] = key
        return self


class IsoSource(BaseModel):
    """Create a blank VM and boot an installer ISO."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["iso"]
    iso_path: str = Field(description="Datastore-path ISO, e.g. '[datastore1] iso/ubuntu.iso'.")


class OvfSource(BaseModel):
    """Import an OVF descriptor."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["ovf"]
    path: str = Field(description="Path to the .ovf descriptor.")
    disk_provisioning: Literal["thin", "thick"] = "thick"
    # "thick" here maps to pyVmomi's OvfCreateImportSpecParams.diskProvisioning
    # value "thick", which vSphere resolves to LAZY-ZEROED thick (NOT eager-zeroed;
    # eager-zeroed thick requires the distinct API string "eagerZeroedThick", which
    # this Literal does not currently expose). The default is "thick" (lazy).
    # Disk size for an OVF/OVA import defaults to
    # the source's own descriptor/streamed-disk capacity and is NOT settable via any
    # pre-import CreateImportSpec/deviceChange override (vSphere derives a streamed
    # disk's landed capacity from the uploaded VMDK's own stream header at
    # HttpNfcLeaseComplete(), verified against vCenter 8); when the top-level
    # VmSpec.disks carries exactly one DiskSpec, vcenter.provision.ovf.provision_ovf
    # instead applies spec.disks[0].size_gb via an automatic post-import
    # ReconfigVM_Task issued immediately after the import completes and before
    # power-on (mirroring vcenter.reconfigure's proven grow-disk pattern); shrinking
    # below the disk's actual landed capacity is rejected; more than one DiskSpec
    # still raises (multi-disk mapping not implemented); every other DiskSpec field
    # (datastore, provisioning, controller, unit_number) is still silently ignored
    # for ovf/ova sources -- only size_gb is honored.
    network_mapping: dict[str, str] = Field(
        default_factory=dict, description="OVF network name -> target portgroup name."
    )
    ovf_properties: dict[str, str] = Field(
        default_factory=dict, description="OVF/vApp property key -> value."
    )


class OvaSource(OvfSource):
    """Import an OVA archive. Same fields as OVF; `kind` discriminates."""

    kind: Literal["ova"]


Source = Annotated[
    CloneSource | IsoSource | OvfSource | OvaSource,
    Field(discriminator="kind"),
]


# ---------------------------------------------------------------------------
# Top-level spec
# ---------------------------------------------------------------------------


class VmSpec(BaseModel):
    """A complete, validated provisioning intent for a single VM."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(description="New VM name (must be unique in the target folder).")
    guest_id: str = Field(
        default="otherGuest64",
        description="vSphere guestId (e.g. 'ubuntu64Guest'); set to match the installed OS.",
    )
    cpu: int = Field(default=2, gt=0)
    cores_per_socket: int = Field(default=1, gt=0)
    memory_mb: int = Field(default=2048, gt=0)
    firmware: Literal["bios", "efi"] = "efi"
    efi_secure_boot: bool = False
    nested_hv: bool = False
    annotation: str = ""

    disks: list[DiskSpec] = Field(default_factory=list)
    disk_gb: int | None = Field(
        default=None,
        gt=0,
        description="Clone only: grow the template's 'Hard disk 1' to this many GiB after the "
        "clone and before first power-on (cloud-init growpart then expands the root "
        "filesystem). Smaller than the template is rejected; equal is a no-op. Exclusive "
        "with 'disks'.",
    )
    nics: list[NicSpec] = Field(default_factory=list)

    # Placement (optional; strategy resolves defaults from the source/template).
    folder: str | None = None
    resource_pool: str | None = None
    datastore: str | None = None

    power_on: bool = True
    guest_inject: bool = Field(
        default=True,
        description="Fold a 'devops' login (SSH pubkey auth, NOPASSWD sudo, credential-store "
        "password) into cloud-init. Applies across all source kinds "
        "(clone/iso/ovf/ova) and IS wired for ovf/ova via vcenter.provision.ovf. "
        "For ovf/ova, auto-injection only fires when the OVF descriptor declares "
        "'guestinfo.userdata' (vcenter.guest.injectors.detect_guestinfo_support); "
        "otherwise injection is skipped and reported (no login is set, nothing is "
        "stored) and only source.ovf_properties reach the image. Set false to "
        "opt this VM out of auto-injection.",
    )

    ssh_nic: int = Field(
        default=0,
        ge=0,
        description="Clone only: index into 'nics' of the NIC whose address onboard uses for "
        "the READY wait, the ssh config entry and the vault item (default: the first NIC). "
        "Read from guest.net by MAC, else the NIC's static ip_cidr address.",
    )
    root_ssh_key: bool = Field(
        default=False,
        description="Clone only: also authorize the guest SSH key for root (key-only; sshd "
        "PermitRootLogin prohibit-password, passwords stay off). Needs guest_inject.",
    )

    autostart: bool = Field(
        default=False,
        description="Honoured by vcenter.onboard: after the VM exists, ensure the ESXi host "
        "powers it on with the host (vcenter.host.ensure_autostart; idempotent). Needs the "
        "rw role (Host.Config.AutoStart).",
    )

    source: Source

    @model_validator(mode="after")
    def _check_invariants(self) -> VmSpec:
        if self.efi_secure_boot and self.firmware != "efi":
            raise ValueError("efi_secure_boot=true requires firmware='efi'")
        if self.cpu % self.cores_per_socket != 0:
            raise ValueError(
                f"cpu ({self.cpu}) must be a multiple of cores_per_socket ({self.cores_per_socket})"
            )
        ensure_single_gateway(self.nics)
        ensure_unique_portgroups(self.nics)
        if self.disk_gb is not None:
            if self.disks:
                raise ValueError("disk_gb and disks are mutually exclusive")
            if not isinstance(self.source, CloneSource):
                raise ValueError(
                    "disk_gb applies to clone sources only (it grows the template's disk); "
                    "use 'disks' for other source kinds"
                )
        if self.ssh_nic and self.ssh_nic >= len(self.nics):
            raise ValueError(
                f"ssh_nic {self.ssh_nic} is out of range: the spec has {len(self.nics)} nics"
            )
        if self.root_ssh_key:
            if not isinstance(self.source, CloneSource):
                raise ValueError("root_ssh_key applies to clone sources only")
            if not self.guest_inject:
                raise ValueError("root_ssh_key needs guest_inject = true (it reuses the guest key)")
        if (
            isinstance(self.source, CloneSource)
            and self.source.ip_cidr is not None
            and (len(self.nics) > 1 or any(n.ip_cidr is not None for n in self.nics))
        ):
            raise ValueError(
                "source.ip_cidr/gateway/nameservers is the single-NIC shorthand; it cannot be "
                "combined with per-NIC addressing or two or more [[nics]] (use per-NIC "
                "ip_cidr/gateway/nameservers)"
            )
        slots: set[tuple[str, int]] = set()
        for disk in self.disks:
            slot = (disk.controller, disk.unit_number)
            if slot in slots:
                raise ValueError(
                    f"two disks use unit_number {disk.unit_number} on the {disk.controller} "
                    "controller; give each disk on one controller its own unit_number"
                )
            slots.add(slot)
        if (
            self.guest_inject
            and isinstance(self.source, OvfSource | OvaSource)
            and self.source.ovf_properties
        ):
            logger.warning(
                "VmSpec '%s': guest_inject=true with non-empty source.ovf_properties. "
                "Auto-injection only activates when the OVF descriptor declares "
                "'guestinfo.userdata'; otherwise it is skipped and reported, and only "
                "source.ovf_properties reach the image. If manual injection is intended, "
                "set guest_inject=false to avoid relying on descriptor-probe behavior.",
                self.name,
            )
        return self


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def load_spec_raw(path: str | Path) -> dict:
    """Load a `VmSpec` TOML file into a raw dict, WITHOUT schema validation.

    Exposes which top-level keys the operator actually wrote (vs. a `VmSpec`
    field default filled in by Pydantic) -- needed by callers that apply their
    own environment-driven defaults only for keys the operator omitted
    entirely (e.g. `vcenter.provision.__main__`'s cpu/memory/datastore
    resolution). Use :func:`load_spec` when raw omission-detection isn't needed.

    Raises:
        FileNotFoundError: the path does not exist.
        ValueError: the file is not valid TOML (wraps ``tomllib.TOMLDecodeError``).
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Provision spec not found: {p}")
    with p.open("rb") as fh:  # tomllib requires binary mode
        try:
            return tomllib.load(fh)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"Invalid TOML in {p}: {exc}") from exc


def load_spec(path: str | Path) -> VmSpec:
    """Load and validate a `VmSpec` from a TOML file.

    Raises:
        FileNotFoundError: the path does not exist.
        ValueError: the file is not valid TOML (wraps ``tomllib.TOMLDecodeError``).
        pydantic.ValidationError: the contents fail schema validation.
    """
    data = load_spec_raw(path)
    return VmSpec.model_validate(data)
