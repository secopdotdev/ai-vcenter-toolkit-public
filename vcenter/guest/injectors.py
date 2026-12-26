"""Pure dispatch/probe layer for guest-credential injection across `source.kind`.

No vCenter I/O of its own — this module answers "can/should this source get
cloud-init guestinfo folded in, and what OptionValues result." It does NOT
replace :func:`vcenter.guest.inject.prepare`/:func:`vcenter.guest.inject.finalize`,
which stay the sole owner of minting the password, preflighting the Bitwarden wrapper,
and persisting + SSH-onboarding after a successful deploy. The caller resolves a
:class:`~vcenter.guest.inject.GuestPlan` via `inject.prepare()` BEFORE calling
into this module; the injector classes here never call `prepare()`/`finalize()`
themselves (calling `prepare()` twice would mint a second password) and never
`print()` (the caller owns the single STAGE-preview print site).

# pyright: reportMissingTypeStubs=false
"""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING, Annotated, Literal, Protocol
from xml.etree.ElementTree import ParseError

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException
from pydantic import BaseModel, ConfigDict, Field
from pyVmomi import vim

if TYPE_CHECKING:
    from vcenter.guest.inject import GuestPlan

_OVF_PROPERTY_TAG = "{http://schemas.dmtf.org/ovf/envelope/1}Property"
_OVF_KEY_ATTR = "{http://schemas.dmtf.org/ovf/envelope/1}key"
_REQUIRED_KEY = "guestinfo.userdata"  # guestinfo.metadata is NOT required

_METADATA_TEMPLATE = "instance-id: {instance_id}\nlocal-hostname: {local_hostname}\n"


def detect_guestinfo_support(descriptor_xml: str) -> bool:
    """True if the OVF descriptor declares a `guestinfo.userdata` property.

    A heuristic proxy, not a guarantee: an image whose cloud-init reads the
    guestinfo namespace via VMware Tools transport but does not explicitly
    declare the property in its ProductSection will false-negative here
    (routes to NullInjector, loud STAGE skip, operator can override). Fails
    CLOSED (returns False) on any parse error — same posture as
    `vcenter.provision_baseline.discover_property_keys()`.
    `guestinfo.metadata` is NOT required — `guestinfo.userdata` alone is
    sufficient.
    """
    try:
        root = ElementTree.fromstring(descriptor_xml)
    except (ParseError, DefusedXmlException):
        return False
    return any(el.get(_OVF_KEY_ATTR) == _REQUIRED_KEY for el in root.iter(_OVF_PROPERTY_TAG))


def build_guestinfo_extra_config(name: str, userdata_text: str) -> list[vim.option.OptionValue]:
    """Build the four VMware guestinfo OptionValues for cloud-init (PURE).

    A thin, deliberate duplicate of `vcenter.deploy.build_cloud_init_extra_config`'s
    4-key shape (that function takes a `DeploymentSpec`, so it cannot be reused
    directly). Returns exactly four `vim.option.OptionValue` objects:
    `guestinfo.metadata`, `guestinfo.metadata.encoding`, `guestinfo.userdata`,
    `guestinfo.userdata.encoding` — in that order, matching deploy.py's contract.
    """
    metadata_yaml = _METADATA_TEMPLATE.format(instance_id=name, local_hostname=name)
    metadata_b64 = base64.b64encode(metadata_yaml.encode()).decode()
    userdata_b64 = base64.b64encode(userdata_text.encode()).decode()

    return [
        vim.option.OptionValue(key="guestinfo.metadata", value=metadata_b64),  # type: ignore[call-arg]
        vim.option.OptionValue(key="guestinfo.metadata.encoding", value="base64"),  # type: ignore[call-arg]
        vim.option.OptionValue(key="guestinfo.userdata", value=userdata_b64),  # type: ignore[call-arg]
        vim.option.OptionValue(key="guestinfo.userdata.encoding", value="base64"),  # type: ignore[call-arg]
    ]


# ---------------------------------------------------------------------------
# InjectionArtifact discriminated union
# ---------------------------------------------------------------------------


class CloudInitArtifact(BaseModel):
    """Guestinfo cloud-init userdata/metadata was folded in (clone, or ovf/ova
    when the descriptor probe found guestinfo.userdata declared).

    Value-safe: carries only `username` + `password_hash` — never the plaintext
    password. The field set is exactly `{kind, username, password_hash}`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["cloud_init"]
    username: str
    password_hash: str | None


class SkippedArtifact(BaseModel):
    """Injection was not attempted; STAGE preview must print a loud reason."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["skipped"]
    reason: str


class SeedIsoArtifact(BaseModel):
    """A NoCloud seed-ISO was (or will be) built for autoinstall-based injection.

    Minimal forward-compatible stub — no `GuestInjector` constructs one; only a
    future autoinstall injector would. Present in the union so the 3-member
    shape already exists; such an injector may ADD fields to this model without
    restructuring the union itself.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["seed_iso"]
    iso_path: str  # datastore-relative path to the built seed ISO


InjectionArtifact = Annotated[
    CloudInitArtifact | SeedIsoArtifact | SkippedArtifact,
    Field(discriminator="kind"),
]


# ---------------------------------------------------------------------------
# GuestInjector Protocol + concrete injectors
# ---------------------------------------------------------------------------


class GuestInjector(Protocol):
    """Consumes an already-resolved GuestPlan (from `inject.prepare()`, called
    by the caller BEFORE this) plus the descriptor probe result; does NOT call
    `prepare()`/`finalize()` itself, and does NOT print anything — the caller
    (e.g. `provision_ovf()`) owns the STAGE preview print, so there is exactly
    one print site regardless of which injector fired.
    """

    def inject(self, plan: GuestPlan, *, guestinfo_supported: bool) -> InjectionArtifact: ...


class CloudInitInjector:
    """Builds a CloudInitArtifact from an already-minted GuestPlan.

    Used by ovf/ova once `detect_guestinfo_support()` returns True AND
    `plan.enabled` is True. Does not call `build_guest_userdata()` itself at
    inject()-time — that happens where the actual OptionValues are
    constructed, keeping this class a thin plan -> artifact mapper.
    """

    def inject(self, plan: GuestPlan, *, guestinfo_supported: bool) -> InjectionArtifact:
        if not (plan.enabled and guestinfo_supported):
            reason = (
                "OVF descriptor does not declare guestinfo.userdata; cloud-init support unconfirmed"
                if plan.enabled
                else "guest_inject=False in spec (or VCENTER_GUEST_INJECT kill-switch)"
            )
            return SkippedArtifact(kind="skipped", reason=reason)
        return CloudInitArtifact(
            kind="cloud_init", username=plan.username, password_hash=plan.password_hash
        )


class NullInjector:
    """Always returns SkippedArtifact with a fixed reason.

    Used for source kinds that have no injection mechanism at all (iso: there
    is no autoinstall injector). Does NOT print;
    the caller prints once, per the single-print-site rule.
    """

    def inject(self, plan: GuestPlan, *, guestinfo_supported: bool) -> InjectionArtifact:
        return SkippedArtifact(
            kind="skipped",
            reason="iso source: autoinstall guest-injection is not implemented",
        )


def select_injector(kind: str) -> GuestInjector:
    """Dispatch `source.kind` -> `GuestInjector`. Every kind has an explicit arm.

    ovf/ova -> CloudInitInjector; iso -> NullInjector. clone does NOT route
    through this Protocol — `clone.py` calls
    `inject.prepare()`/`inject.finalize()` directly; a "clone" kind
    passed here returns a CloudInitInjector for dispatch-table symmetry only
    (clone.py never calls this function).
    """
    if kind in ("ovf", "ova", "clone"):
        return CloudInitInjector()
    return NullInjector()
