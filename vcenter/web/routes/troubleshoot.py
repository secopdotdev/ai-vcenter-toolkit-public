"""Troubleshoot route: combined diagnostic page."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, Request
from fastapi.templating import Jinja2Templates
from pyVmomi import vim

from vcenter.inventory import (
    all_of,
    cluster_summary,
    datastore_host_mounts,
    datastore_summary,
    host_hba_detail,
    host_scsi_lun_detail,
    host_summary,
    vm_summary,
)
from vcenter.web.deps import get_templates
from vcenter.web.session import get_content

router = APIRouter(prefix="/troubleshoot")


@router.get("")
async def troubleshoot_page(
    request: Request,
    templates: Jinja2Templates = Depends(get_templates),
) -> object:
    def _fetch() -> dict:
        content = get_content()

        # --- Stranded datastores: accessible in vCenter but no host mounts ---
        stranded_datastores = []
        for ds in all_of(content, vim.Datastore):
            summary = datastore_summary(ds)
            mounts = datastore_host_mounts(ds)
            mounted = [m for m in mounts if m.get("mounted")]
            if not mounted:
                vms = []
                for vm_ref in ds.vm or []:
                    try:
                        vms.append(vm_summary(vm_ref))
                    except Exception:  # noqa: BLE001, S110 - skip an unreadable VM
                        pass
                stranded_datastores.append(
                    {
                        "ds": summary,
                        "mounts": mounts,
                        "vms": vms,
                    }
                )

        # --- HBA / SCSI inventory per host ---
        hba_report = []
        for h in all_of(content, vim.HostSystem):
            hbas = host_hba_detail(h)
            luns = host_scsi_lun_detail(h)
            has_iscsi = any(entry.get("is_iscsi") for entry in hbas)
            hba_report.append(
                {
                    "host": host_summary(h),
                    "hbas": hbas,
                    "luns": luns,
                    "has_iscsi": has_iscsi,
                    "lun_count": len(luns),
                }
            )

        # --- Cluster health: HA/unused-vSAN check ---
        cluster_health = []
        for c in all_of(content, vim.ClusterComputeResource):
            cs = cluster_summary(c)
            issues = []
            if cs["vsan_enabled"]:
                # Check vsanDatastore VM count
                vsan_vm_count = 0
                for ds in all_of(content, vim.Datastore):
                    try:
                        is_vsan_ds = ds.summary.name == "vsanDatastore"
                    except Exception:  # noqa: BLE001 - any read fault of a stale MoRef
                        # An unreadable datastore's summary must not abort the
                        # cluster-health scan — see the same pattern in
                        # explore.datastore_detail.
                        is_vsan_ds = getattr(ds, "name", None) == "vsanDatastore"
                    if is_vsan_ds:
                        vsan_vm_count = len(list(ds.vm or []))
                if vsan_vm_count == 0:
                    issues.append(
                        "vSAN enabled but vsanDatastore has 0 VMs"
                        " — vSAN looks unused; check before enabling HA"
                    )
            if not cs["ha_enabled"]:
                issues.append("HA disabled")
            cluster_health.append({"cluster": cs, "issues": issues})

        return {
            "stranded_datastores": stranded_datastores,
            "hba_report": hba_report,
            "cluster_health": cluster_health,
        }

    data = await asyncio.to_thread(_fetch)
    return templates.TemplateResponse(request, "troubleshoot/index.html", data)
