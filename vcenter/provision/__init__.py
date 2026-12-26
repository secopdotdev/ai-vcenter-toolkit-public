"""Multi-source VM provisioning: clone / ISO / OVF / OVA.

A single TOML-driven spec (`vcenter.provision.spec`) describes any VM; per-source
strategies turn it into the right pyVmomi calls. Safe-by-default (dry-run preview;
``--submit`` to act), mirroring ``vcenter.deploy`` / ``vcenter.destroy``.
"""

from __future__ import annotations

from vcenter.provision.spec import (
    CloneSource,
    DiskSpec,
    IsoSource,
    NicSpec,
    OvaSource,
    OvfSource,
    VmSpec,
    load_spec,
)

__all__ = [
    "CloneSource",
    "DiskSpec",
    "IsoSource",
    "NicSpec",
    "OvaSource",
    "OvfSource",
    "VmSpec",
    "load_spec",
]
