"""Read-only exploration routes: hosts, VMs, datastores, clusters."""

from __future__ import annotations

import asyncio
import urllib.parse

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates
from pyVmomi import vim

from vcenter.inventory import (
    all_of,
    cluster_summary,
    datastore_host_mounts,
    datastore_summary,
    host_filesystem_detail,
    host_hba_detail,
    host_network_detail,
    host_scsi_lun_detail,
    host_summary,
    vm_summary,
)
from vcenter.web.deps import get_templates
from vcenter.web.session import get_content

router = APIRouter()


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------


@router.get("/")
async def dashboard(
    request: Request,
    templates: Jinja2Templates = Depends(get_templates),
) -> object:
    def _fetch() -> dict:
        content = get_content()
        hosts = [host_summary(h) for h in all_of(content, vim.HostSystem)]
        datastores = [datastore_summary(d) for d in all_of(content, vim.Datastore)]
        vms = all_of(content, vim.VirtualMachine)
        on = sum(
            1
            for v in vms
            if str(getattr(getattr(v, "runtime", None), "powerState", "")) == "poweredOn"
        )
        clusters = [cluster_summary(c) for c in all_of(content, vim.ClusterComputeResource)]
        return {
            "hosts": hosts,
            "datastores": datastores,
            "vm_total": len(vms),
            "vm_on": on,
            "clusters": clusters,
        }

    data = await asyncio.to_thread(_fetch)
    return templates.TemplateResponse(request, "index.html", data)


@router.get("/api/summary")
async def api_summary() -> JSONResponse:
    def _fetch() -> dict:
        content = get_content()
        hosts = all_of(content, vim.HostSystem)
        vms = all_of(content, vim.VirtualMachine)
        on = sum(
            1
            for v in vms
            if str(getattr(getattr(v, "runtime", None), "powerState", "")) == "poweredOn"
        )
        return {
            "hosts": len(hosts),
            "vms_total": len(vms),
            "vms_on": on,
            "datastores": len(all_of(content, vim.Datastore)),
            "clusters": len(all_of(content, vim.ClusterComputeResource)),
        }

    return JSONResponse(await asyncio.to_thread(_fetch))


# ---------------------------------------------------------------------------
# Hosts
# ---------------------------------------------------------------------------


@router.get("/hosts")
async def hosts_list(
    request: Request,
    templates: Jinja2Templates = Depends(get_templates),
) -> object:
    def _fetch() -> list[dict]:
        content = get_content()
        return [host_summary(h) for h in all_of(content, vim.HostSystem)]

    hosts = await asyncio.to_thread(_fetch)
    return templates.TemplateResponse(request, "explore/hosts.html", {"hosts": hosts})


@router.get("/hosts/{name:path}")
async def host_detail(
    name: str,
    request: Request,
    templates: Jinja2Templates = Depends(get_templates),
) -> object:
    decoded = urllib.parse.unquote(name)

    def _fetch() -> dict:
        content = get_content()
        for h in all_of(content, vim.HostSystem):
            if h.name == decoded:
                summary = host_summary(h)
                vmks = host_network_detail(h)
                hbas = host_hba_detail(h)
                luns = host_scsi_lun_detail(h)
                fsvols = host_filesystem_detail(h)
                vms = [vm_summary(v) for v in (h.vm or [])]
                return {
                    "host": summary,
                    "vmks": vmks,
                    "hbas": hbas,
                    "luns": luns,
                    "fsvols": fsvols,
                    "vms": vms,
                }
        return {}

    data = await asyncio.to_thread(_fetch)
    if not data:
        from fastapi import HTTPException

        raise HTTPException(status_code=404, detail=f"Host '{decoded}' not found")
    return templates.TemplateResponse(request, "explore/host_detail.html", data)


# ---------------------------------------------------------------------------
# Virtual Machines
# ---------------------------------------------------------------------------


@router.get("/vms")
async def vms_list(
    request: Request,
    host_filter: str = "",
    ds_filter: str = "",
    state_filter: str = "",
    templates: Jinja2Templates = Depends(get_templates),
) -> object:
    def _fetch() -> list[dict]:
        content = get_content()
        vms = [vm_summary(v) for v in all_of(content, vim.VirtualMachine)]
        if host_filter:
            vms = [v for v in vms if v.get("host") == host_filter]
        if ds_filter:
            vms = [v for v in vms if ds_filter in (v.get("datastores") or [])]
        if state_filter:
            vms = [v for v in vms if v.get("power_state") == state_filter]
        return sorted(vms, key=lambda v: (v.get("host") or "", v.get("name") or ""))

    vms = await asyncio.to_thread(_fetch)

    def _hosts() -> list[str]:
        content = get_content()
        return sorted(h.name for h in all_of(content, vim.HostSystem))

    host_names = await asyncio.to_thread(_hosts)
    return templates.TemplateResponse(
        request,
        "explore/vms.html",
        {
            "vms": vms,
            "host_names": host_names,
            "host_filter": host_filter,
            "ds_filter": ds_filter,
            "state_filter": state_filter,
        },
    )


@router.get("/vms/{name:path}")
async def vm_detail(
    name: str,
    request: Request,
    templates: Jinja2Templates = Depends(get_templates),
) -> object:
    decoded = urllib.parse.unquote(name)

    def _fetch() -> dict:
        content = get_content()
        for v in all_of(content, vim.VirtualMachine):
            if v.name == decoded:
                return vm_summary(v)
        return {}

    data = await asyncio.to_thread(_fetch)
    if not data:
        from fastapi import HTTPException

        raise HTTPException(status_code=404, detail=f"VM '{decoded}' not found")
    return templates.TemplateResponse(request, "explore/vm_detail.html", {"vm": data})


# ---------------------------------------------------------------------------
# Datastores
# ---------------------------------------------------------------------------


@router.get("/datastores")
async def datastores_list(
    request: Request,
    templates: Jinja2Templates = Depends(get_templates),
) -> object:
    def _fetch() -> list[dict]:
        content = get_content()
        return sorted(
            [datastore_summary(d) for d in all_of(content, vim.Datastore)],
            key=lambda d: d.get("name", ""),
        )

    datastores = await asyncio.to_thread(_fetch)
    return templates.TemplateResponse(
        request, "explore/datastores.html", {"datastores": datastores}
    )


@router.get("/datastores/{name:path}")
async def datastore_detail(
    name: str,
    request: Request,
    templates: Jinja2Templates = Depends(get_templates),
) -> object:
    decoded = urllib.parse.unquote(name)

    def _fetch() -> dict:
        content = get_content()
        for d in all_of(content, vim.Datastore):
            try:
                matched = d.summary.name == decoded
            except Exception:  # noqa: BLE001 - any read fault of a stale MoRef
                # summary is unreadable on this MoRef — fall back to the
                # ManagedEntity name so the scan neither raises nor skips
                # past the very datastore the caller asked for.
                matched = getattr(d, "name", None) == decoded
            if matched:
                summary = datastore_summary(d)
                mounts = datastore_host_mounts(d)
                vms = []
                for vm_ref in d.vm or []:
                    try:
                        vms.append(vm_summary(vm_ref))
                    except Exception:  # noqa: BLE001, S110 - skip an unreadable VM
                        pass
                return {"ds": summary, "mounts": mounts, "vms": vms}
        return {}

    data = await asyncio.to_thread(_fetch)
    if not data:
        from fastapi import HTTPException

        raise HTTPException(status_code=404, detail=f"Datastore '{decoded}' not found")
    return templates.TemplateResponse(request, "explore/ds_detail.html", data)


# ---------------------------------------------------------------------------
# Clusters
# ---------------------------------------------------------------------------


@router.get("/clusters")
async def clusters_list(
    request: Request,
    templates: Jinja2Templates = Depends(get_templates),
) -> object:
    def _fetch() -> list[dict]:
        content = get_content()
        return [cluster_summary(c) for c in all_of(content, vim.ClusterComputeResource)]

    clusters = await asyncio.to_thread(_fetch)
    return templates.TemplateResponse(request, "explore/clusters.html", {"clusters": clusters})
