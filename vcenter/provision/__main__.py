"""`python -m vcenter.provision --spec vm.toml [--submit]`.

Loads a TOML VmSpec and dispatches to the source strategy. Dry-run by default;
``--submit`` performs the live create/clone (the explicit SUBMIT gate).
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import sys
from pathlib import Path

from vcenter.cli import add_output_flags, add_role_flags, emit, is_ro_preflight, resolve_role
from vcenter.client import vcenter_session
from vcenter.config import load_settings
from vcenter.provision.clone import provision_clone
from vcenter.provision.iso import provision_iso
from vcenter.provision.ovf import _declared_ovf_networks, check_source_path, provision_ovf
from vcenter.provision.spec import OvfSource, VmSpec, load_spec_raw
from vcenter.provision_baseline import _read_descriptor

logger = logging.getLogger(__name__)


def _apply_fleet_defaults(raw: dict, spec_path: str) -> VmSpec:
    """Fill cpu/memory_mb/datastore/network_mapping from VCENTER_DEFAULT_* for
    keys the TOML omitted.

    Omission is judged against the raw TOML dict (not the validated `VmSpec`),
    since `cpu`/`memory_mb` carry non-None `VmSpec` field defaults (4/2048) that
    are indistinguishable from an operator-supplied value once validated. A
    missing datastore/cpu/memory with no VCENTER_DEFAULT_* configured is a hard
    failure -- the fleet-default env vars exist precisely so 'deploy a VM,
    nothing specified' has a defined outcome.
    """
    resolved = dict(raw)
    source = raw.get("source")
    ovf_network_open = (
        isinstance(source, dict)
        and source.get("kind") in ("ovf", "ova")
        and not source.get("network_mapping")
    )
    needs_settings = (
        not raw.get("datastore") or "cpu" not in raw or "memory_mb" not in raw or ovf_network_open
    )
    if not needs_settings:
        return VmSpec.model_validate(resolved)

    settings = load_settings()

    if "datastore" not in raw or not raw.get("datastore"):
        if not settings.default_datastore:
            raise SystemExit(
                "No datastore: set 'datastore' in the spec or export VCENTER_DEFAULT_DATASTORE."
            )
        logger.warning(
            "No datastore in spec '%s', using VCENTER_DEFAULT_DATASTORE=%s",
            spec_path,
            settings.default_datastore,
        )
        resolved["datastore"] = settings.default_datastore

    if "cpu" not in raw and settings.default_cpu is not None:
        logger.warning(
            "No cpu in spec '%s', using VCENTER_DEFAULT_CPU=%s", spec_path, settings.default_cpu
        )
        resolved["cpu"] = settings.default_cpu

    if "memory_mb" not in raw and settings.default_memory_mb is not None:
        logger.warning(
            "No memory_mb in spec '%s', using VCENTER_DEFAULT_MEMORY_MB=%s",
            spec_path,
            settings.default_memory_mb,
        )
        resolved["memory_mb"] = settings.default_memory_mb

    if ovf_network_open and settings.default_portgroup and isinstance(source, dict):
        path = source.get("path")
        # A missing file is reported by check_source_path() in _main().
        declared = (
            _declared_ovf_networks(_read_descriptor(Path(path)))
            if path and Path(path).is_file()
            else []
        )
        if declared:
            logger.warning(
                "No source.network_mapping in spec '%s', mapping every descriptor "
                "network to VCENTER_DEFAULT_PORTGROUP=%s",
                spec_path,
                settings.default_portgroup,
            )
            resolved["source"] = {
                **source,
                "network_mapping": dict.fromkeys(declared, settings.default_portgroup),
            }

    return VmSpec.model_validate(resolved)


def _main(argv: list[str] | None = None) -> int:
    # Guest-injection settings are honored from .env too; secrets are not.
    from vcenter.config import load_env_config

    load_env_config()

    parser = argparse.ArgumentParser(
        prog="python -m vcenter.provision",
        description="Provision a VM from a TOML spec (clone | iso | ovf | ova).",
    )
    parser.add_argument("--spec", required=True, help="Path to the TOML VM spec file.")
    add_output_flags(parser)
    add_role_flags(parser, default_role="rw")
    args = parser.parse_args(argv)

    role = resolve_role(args, "rw")
    submit = bool(getattr(args, "submit", False)) and not is_ro_preflight(args)
    if is_ro_preflight(args) and not args.as_json:
        print("[PREFLIGHT] read-only validation (role=ro, no mutation)")

    raw = load_spec_raw(args.spec)
    spec = _apply_fleet_defaults(raw, args.spec)
    kind = spec.source.kind
    if spec.autostart:
        logger.warning(
            "spec '%s' sets autostart = true, which vcenter.provision does not apply: "
            "autostart is applied by vcenter.onboard or `python -m vcenter.host autostart`.",
            spec.name,
        )

    # provision_clone/iso/ovf (and deploy() underneath clone) print their own
    # [DRY RUN]/preview text unconditionally -- none of them take an as_json/quiet
    # parameter, and adding one would mean changing deploy.py's signature for every
    # other caller of vcenter.deploy, not just this one. Under --json, redirect
    # their stdout into a sink instead: the only thing that must reach real stdout
    # is the single JSON line emit() prints below, matching every sibling CLI
    # module's "if as_json: json else: human" contract.
    sink = io.StringIO() if args.as_json else None
    try:
        with contextlib.redirect_stdout(sink) if sink is not None else contextlib.nullcontext():
            if isinstance(spec.source, OvfSource):  # OvaSource is a subclass
                check_source_path(spec.source.path)
            with vcenter_session(role=role) as si:
                if kind == "clone":
                    result = provision_clone(si, spec, submit=submit)
                elif kind == "iso":
                    result = provision_iso(si, spec, submit=submit)
                else:  # ovf | ova
                    result = provision_ovf(si, spec, submit=submit)
    except (TypeError, ValueError) as exc:
        if args.as_json:
            print(
                json.dumps(
                    {
                        "name": spec.name,
                        "kind": kind,
                        "dry_run": not submit,
                        "applied": False,
                        "error": str(exc),
                    },
                    sort_keys=True,
                )
            )
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1

    # finalize is only present on clone/ovf results (guest-credential injection);
    # iso never injects (a deliberate non-goal) so getattr()
    # degrades to None there rather than requiring a per-kind branch.
    finalize = getattr(result, "finalize", None)
    finalize_failed = finalize is not None and (not finalize.ssh_ok or not finalize.store_ok)

    state = "[DRY RUN]" if result.dry_run else "[DONE]"
    human = f"{state} provisioned '{result.name}' (kind={kind}, ip={getattr(result, 'ip', None)})"
    if finalize is not None:
        human += f" finalize(ssh_ok={finalize.ssh_ok} store_ok={finalize.store_ok})"
        if finalize_failed:
            human += " -- guest-credential finalize FAILED, see logs"
    skipped = getattr(result, "guest_inject_skipped", None)
    if isinstance(skipped, str):
        human += f" -- guest-inject SKIPPED: {skipped}"
    emit(result, as_json=args.as_json, human=human)

    return 1 if finalize_failed else 0


if __name__ == "__main__":
    raise SystemExit(_main())
