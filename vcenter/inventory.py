"""Reusable pyVmomi container-view inventory helpers."""

from __future__ import annotations

import logging

from pyVmomi import vim

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Serialisers — convert live pyVmomi objects to plain dicts.
# All property accesses are wrapped in try/except so a stale/incomplete
# vCenter inventory never raises from inside a web request handler. The catch is
# broad because such a read can raise any vmodl, link or attribute error; each
# failed read is logged at debug.
# ---------------------------------------------------------------------------


def host_summary(host: object) -> dict:
    """Serialise a HostSystem to a flat dict suitable for template rendering."""
    try:
        hw = host.summary.hardware  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - any stale read renders as unknown
        logger.debug("host hardware summary unreadable", exc_info=True)
        hw = None
    try:
        rt = host.summary.runtime  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - any stale read renders as unknown
        logger.debug("host runtime summary unreadable", exc_info=True)
        rt = None
    try:
        vm_refs = list(host.vm or [])  # type: ignore[attr-defined]
        vm_count = len(vm_refs)
    except Exception:  # noqa: BLE001 - any stale read counts as none
        logger.debug("host VM list unreadable", exc_info=True)
        vm_count = 0
    return {
        "name": getattr(host, "name", "?"),
        "cpu_model": getattr(hw, "cpuModel", "unknown") if hw else "unknown",
        "num_cpu_cores": getattr(hw, "numCpuCores", 0) if hw else 0,
        "memory_gb": round(getattr(hw, "memorySize", 0) / 1024**3) if hw else 0,
        "power_state": str(getattr(rt, "powerState", "unknown")) if rt else "unknown",
        "connection_state": str(getattr(rt, "connectionState", "unknown")) if rt else "unknown",
        "in_maintenance": bool(getattr(rt, "inMaintenanceMode", False)) if rt else False,
        "vm_count": vm_count,
    }


def host_network_detail(host: object) -> list[dict]:
    """Return vmkernel adapters for a HostSystem."""
    result: list[dict] = []
    try:
        for nic in host.config.network.vnic:  # type: ignore[attr-defined]
            ip = getattr(nic.spec, "ip", None) if hasattr(nic, "spec") else None
            result.append(
                {
                    "device": getattr(nic, "device", "?"),
                    "ip": getattr(ip, "ipAddress", "?") if ip else "?",
                    "subnet_mask": getattr(ip, "subnetMask", "?") if ip else "?",
                    "dhcp": bool(getattr(ip, "dhcp", False)) if ip else False,
                    "mac": getattr(nic, "mac", "?"),
                }
            )
    except Exception:  # noqa: BLE001 - keep the rows read so far
        logger.debug("host vmkernel adapters unreadable", exc_info=True)
    return result


def host_hba_detail(host: object) -> list[dict]:
    """Return HBA list for a HostSystem, flagging iSCSI adapters."""
    result: list[dict] = []
    try:
        for hba in host.config.storageDevice.hostBusAdapter:  # type: ignore[attr-defined]
            entry: dict = {
                "hba_type": type(hba).__name__,
                "device": getattr(hba, "device", "?"),
                "model": getattr(hba, "model", "?"),
                "is_iscsi": isinstance(hba, vim.host.InternetScsiHba),
            }
            if isinstance(hba, vim.host.InternetScsiHba):
                entry["iscsi_iqn"] = getattr(hba, "iScsiName", "?")
            result.append(entry)
    except Exception:  # noqa: BLE001 - keep the rows read so far
        logger.debug("host HBA list unreadable", exc_info=True)
    return result


def host_scsi_lun_detail(host: object) -> list[dict]:
    """Return SCSI LUNs visible to a HostSystem."""
    result: list[dict] = []
    try:
        for lun in host.config.storageDevice.scsiLun:  # type: ignore[attr-defined]
            result.append(
                {
                    "lun_class": type(lun).__name__,
                    "lun_type": getattr(lun, "lunType", "?"),
                    "display_name": getattr(lun, "displayName", "?"),
                    "canonical": getattr(lun, "canonicalName", "?"),
                }
            )
    except Exception:  # noqa: BLE001 - keep the rows read so far
        logger.debug("host SCSI LUNs unreadable", exc_info=True)
    return result


def host_filesystem_detail(host: object) -> list[dict]:
    """Return filesystem mount info (ground-truth of what ESXi actually mounts)."""
    result: list[dict] = []
    try:
        for mi in host.config.fileSystemVolume.mountInfo:  # type: ignore[attr-defined]
            vol = mi.volume
            cap = getattr(vol, "capacity", 0)
            entry: dict = {
                "vol_type": type(vol).__name__,
                "name": getattr(vol, "name", "?"),
                "capacity_gb": round(cap / 1e9, 2),
                "mounted": bool(getattr(mi.mountInfo, "mounted", False)),
                "accessible": bool(getattr(mi.mountInfo, "accessible", False)),
                "path": getattr(mi.mountInfo, "path", "?"),
                "extents": [],
            }
            if isinstance(vol, vim.host.VmfsVolume):
                for ext in vol.extent or []:
                    entry["extents"].append({"disk": ext.diskName, "partition": ext.partition})
            result.append(entry)
    except Exception:  # noqa: BLE001 - keep the rows read so far
        logger.debug("host filesystem mounts unreadable", exc_info=True)
    return result


def vm_summary(vm: object) -> dict:
    """Serialise a VirtualMachine to a flat dict."""
    try:
        host_name = vm.runtime.host.name  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - any stale read renders as unknown
        logger.debug("VM host unreadable", exc_info=True)
        host_name = None
    try:
        ds_names = [d.name for d in (vm.datastore or [])]  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - any stale read renders as empty
        logger.debug("VM datastores unreadable", exc_info=True)
        ds_names = []
    try:
        cfg = vm.config  # type: ignore[attr-defined]
        num_cpu = cfg.hardware.numCPU if cfg else 0
        memory_mb = cfg.hardware.memoryMB if cfg else 0
        guest_os = cfg.guestFullName if cfg else ""
    except Exception:  # noqa: BLE001 - any stale read renders as empty
        logger.debug("VM config unreadable", exc_info=True)
        num_cpu = 0
        memory_mb = 0
        guest_os = ""
    try:
        ip = vm.guest.ipAddress  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - any stale read renders as unknown
        logger.debug("VM guest address unreadable", exc_info=True)
        ip = None
    return {
        "name": getattr(vm, "name", "?"),
        "power_state": str(getattr(getattr(vm, "runtime", None), "powerState", "unknown")),
        "host": host_name,
        "datastores": ds_names,
        "num_cpu": num_cpu,
        "memory_mb": memory_mb,
        "memory_gb": round(memory_mb / 1024, 1),
        "guest_os": guest_os,
        "ip": ip,
    }


def datastore_summary(ds: object) -> dict:
    """Serialise a Datastore to a flat dict with usage percentage."""
    try:
        s = ds.summary  # type: ignore[attr-defined]
        cap = getattr(s, "capacity", 0) or 0
        free = getattr(s, "freeSpace", 0) or 0
        used = cap - free
        pct = round((used / cap) * 100) if cap else 0
        return {
            "name": getattr(s, "name", "?"),
            "ds_type": getattr(s, "type", "?"),
            "capacity_gb": round(cap / 1e9, 1),
            "free_gb": round(free / 1e9, 1),
            "used_gb": round(used / 1e9, 1),
            "used_pct": pct,
            "accessible": bool(getattr(s, "accessible", False)),
            "maintenance_mode": getattr(s, "maintenanceMode", "normal"),
            "url": getattr(s, "url", ""),
            "multi_host": bool(
                getattr(ds, "host", None) and len(list(ds.host or [])) > 1  # type: ignore[attr-defined]
            ),
        }
    except Exception:  # noqa: BLE001 - any stale read gives an error row
        logger.debug("datastore summary unreadable", exc_info=True)
        # ds.summary is what just raised — re-reading it here would raise again
        # and turn this fallback into the very crash it exists to prevent.
        # ManagedEntity.name is a separate top-level property and safe to read.
        return {"name": getattr(ds, "name", "?"), "error": True}


def datastore_host_mounts(ds: object) -> list[dict]:
    """Return per-host mount state for a Datastore."""
    result: list[dict] = []
    try:
        for hm in ds.host or []:  # type: ignore[attr-defined]
            try:
                host_name = hm.key.name
            except Exception:  # noqa: BLE001 - any stale read renders as unknown
                logger.debug("datastore mount host unreadable", exc_info=True)
                host_name = "?"
            try:
                mi = hm.mountInfo
                result.append(
                    {
                        "host": host_name,
                        "accessible": bool(mi.accessible),
                        "mounted": bool(mi.mounted),
                        "read_only": bool(getattr(mi, "readOnly", False)),
                    }
                )
            except Exception:  # noqa: BLE001 - any stale read renders as not mounted
                logger.debug("datastore mount info unreadable", exc_info=True)
                result.append(
                    {"host": host_name, "accessible": False, "mounted": False, "read_only": False}
                )
    except Exception:  # noqa: BLE001 - keep the rows read so far
        logger.debug("datastore mounts unreadable", exc_info=True)
    return result


def cluster_summary(cluster: object) -> dict:
    """Serialise a ClusterComputeResource to a flat dict."""
    try:
        cfg = cluster.configurationEx  # type: ignore[attr-defined]
        das = cfg.dasConfig
        drs = cfg.drsConfig
        vsan = getattr(cfg, "vsanConfigInfo", None)
    except Exception:  # noqa: BLE001 - any stale read renders as disabled
        logger.debug("cluster configuration unreadable", exc_info=True)
        das = drs = vsan = None
    try:
        host_names = [h.name for h in (cluster.host or [])]  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - any stale read renders as empty
        logger.debug("cluster host list unreadable", exc_info=True)
        host_names = []
    return {
        "name": getattr(cluster, "name", "?"),
        "ha_enabled": bool(getattr(das, "enabled", False)) if das else False,
        "drs_enabled": bool(getattr(drs, "enabled", False)) if drs else False,
        "drs_behavior": str(getattr(drs, "defaultVmBehavior", "")) if drs else "",
        "vsan_enabled": bool(getattr(vsan, "enabled", False)) if vsan else False,
        "hosts": host_names,
        "host_count": len(host_names),
    }


class DuplicateNameError(ValueError):
    """Two or more inventory objects share the name, so no single one is meant."""


def find_by_name(content: object, vimtype: type, name: str) -> object | None:
    """Return the managed object of *vimtype* whose `.name == name`, or None.

    A container view is created and **always** destroyed in a ``finally`` block,
    even when no match is found or an exception is raised during iteration.

    Raises:
        DuplicateNameError: more than one object has the name; acting on whichever
            comes first could hit the wrong one.
    """
    view = content.viewManager.CreateContainerView(  # type: ignore[attr-defined]
        content.rootFolder,  # type: ignore[attr-defined]
        [vimtype],
        True,
    )
    try:
        matches = [obj for obj in view.view if obj.name == name]
    finally:
        view.Destroy()
    if len(matches) > 1:
        kind = vimtype.__name__.rpartition(".")[2]
        ids = ", ".join(str(getattr(obj, "_moId", "?")) for obj in matches)
        raise DuplicateNameError(
            f"{len(matches)} {kind} objects are named '{name}' ({ids}); "
            "rename all but one, then retry."
        )
    return matches[0] if matches else None


def find_vms(content: object, name: str) -> list[object]:
    """Return every VirtualMachine named *name* (the same name may recur across folders)."""
    view = content.viewManager.CreateContainerView(  # type: ignore[attr-defined]
        content.rootFolder,  # type: ignore[attr-defined]
        [vim.VirtualMachine],
        True,
    )
    try:
        return [obj for obj in view.view if obj.name == name]
    finally:
        view.Destroy()


def find_vm(content: object, name: str) -> object | None:
    """Return the VirtualMachine named *name*, or None; DuplicateNameError if several."""
    return find_by_name(content, vim.VirtualMachine, name)


def find_template(content: object, name: str) -> object | None:
    """Return the VirtualMachine template named *name*, or None if absent.

    Raises ValueError if a VM with that name exists but is NOT marked as a
    template (guards against accidentally cloning a live VM).
    """
    obj = find_by_name(content, vim.VirtualMachine, name)
    if obj is not None and not obj.config.template:  # type: ignore[attr-defined]
        raise ValueError(
            f"'{name}' is a live VM, not a template. "
            "Convert it to a template before using it as a clone source."
        )
    return obj


def find_folder(content: object, name: str) -> object | None:
    """Return the Folder named *name*, or None; DuplicateNameError if several."""
    return find_by_name(content, vim.Folder, name)


def find_resource_pool(content: object, name: str) -> object | None:
    """Return the ResourcePool named *name*, or None; DuplicateNameError if several."""
    return find_by_name(content, vim.ResourcePool, name)


def find_datastore(content: object, name: str) -> object | None:
    """Return the Datastore named *name*, or None; DuplicateNameError if several."""
    return find_by_name(content, vim.Datastore, name)


def find_network(content: object, name: str) -> object | None:
    """Return the Network named *name*, or None; DuplicateNameError if several."""
    return find_by_name(content, vim.Network, name)


def find_host(content: object, name: str) -> object | None:
    """Return the HostSystem named *name*, or None; DuplicateNameError if several.

    Hosts are typically named by IP/FQDN in the inventory (e.g. '192.0.2.11').
    """
    return find_by_name(content, vim.HostSystem, name)


def find_cluster(content: object, name: str) -> object | None:
    """Return the ClusterComputeResource named *name*, or None; DuplicateNameError if several."""
    return find_by_name(content, vim.ClusterComputeResource, name)


def find_datacenter(content: object, name: str) -> object | None:
    """Return the Datacenter named *name*, or None; DuplicateNameError if several."""
    return find_by_name(content, vim.Datacenter, name)


def all_of(content: object, vimtype: type) -> list:
    """Return a list of all managed objects of *vimtype* in the inventory.

    The container view is always destroyed in a ``finally`` block.
    """
    view = content.viewManager.CreateContainerView(  # type: ignore[attr-defined]
        content.rootFolder,  # type: ignore[attr-defined]
        [vimtype],
        True,
    )
    try:
        return list(view.view)
    finally:
        view.Destroy()


def count_inventory(content: object) -> dict[str, int]:
    """Return counts of datacenters, clusters, hosts, and VMs in the inventory.

    Iterates a single ManagedEntity container view and classifies each object
    by its concrete type.  The view is always destroyed in a ``finally`` block.
    """
    view = content.viewManager.CreateContainerView(  # type: ignore[attr-defined]
        content.rootFolder,  # type: ignore[attr-defined]
        [vim.ManagedEntity],
        True,
    )
    counts: dict[str, int] = {"datacenters": 0, "clusters": 0, "hosts": 0, "vms": 0}
    try:
        for entity in view.view:
            if isinstance(entity, vim.Datacenter):
                counts["datacenters"] += 1
            elif isinstance(entity, vim.ClusterComputeResource):
                counts["clusters"] += 1
            elif isinstance(entity, vim.HostSystem):
                counts["hosts"] += 1
            elif isinstance(entity, vim.VirtualMachine):
                counts["vms"] += 1
    finally:
        view.Destroy()
    return counts
