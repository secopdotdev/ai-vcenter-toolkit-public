"""`python -m vcenter.provision_baseline [--submit]`.

Thin wrapper around `vcenter.provision.ovf.provision_ovf()` for one recurring
job: import the single staged OVA/OVF in `staged-images/` as a reusable
bare-Ubuntu VM (default name `ubuntu-base`). That VM then serves as a clone
source for `python -m vcenter.deploy --template ubuntu-base ...` — no new
clone/template machinery here, this module only gets the image into inventory.
`deploy` refuses a live VM as a source. Shut the VM down and run
`python -m vcenter.template --name ubuntu-base --role rw --submit` first (it is
safety-guarded: pass `--safety-config`, plus `--approve` for an owned VM).

Does not modify vcenter.provision.ovf/spec — this is composition only.
"""

from __future__ import annotations

import argparse
import logging
import re
import tarfile
from pathlib import Path
from xml.etree.ElementTree import ParseError

from defusedxml import ElementTree
from defusedxml.common import DefusedXmlException

from vcenter.cli import (
    add_output_flags,
    add_role_flags,
    configure_logging,
    is_ro_preflight,
    resolve_role,
)
from vcenter.client import vcenter_session
from vcenter.config import load_settings
from vcenter.provision.ovf import provision_ovf
from vcenter.provision.spec import OvaSource, OvfSource, VmSpec

_STAGED_IMAGES_DIR = Path(__file__).resolve().parent.parent / "staged-images"
_OVF_PROPERTY_TAG = "{http://schemas.dmtf.org/ovf/envelope/1}Property"
_KEY_VALUE_RE = re.compile(r"^(?P<key>[^=]+)=(?P<value>.*)$")


def find_staged_image(directory: Path = _STAGED_IMAGES_DIR) -> Path:
    """Return the single staged `.ova`/`.ovf` in *directory*.

    Raises:
        FileNotFoundError: no staged image found.
        ValueError: more than one staged image found (ambiguous, refuses to guess).
    """
    matches = sorted(directory.glob("*.ova")) + sorted(directory.glob("*.ovf"))
    if not matches:
        raise FileNotFoundError(
            f"No .ova/.ovf staged in {directory}. Stage exactly one image "
            f"(see {directory / 'README.md'}) and re-run."
        )
    if len(matches) > 1:
        names = ", ".join(m.name for m in matches)
        raise ValueError(
            f"Multiple staged images found in {directory}: {names}. "
            "Stage exactly one .ova or .ovf at a time."
        )
    return matches[0]


def _read_descriptor(path: Path) -> str:
    """Read the OVF XML descriptor text from an .ova (tar member) or .ovf file."""
    if path.suffix.lower() == ".ova":
        with tarfile.open(path) as tf:
            member = next(n for n in tf.getnames() if n.lower().endswith(".ovf"))
            fh = tf.extractfile(member)
            if fh is None:
                raise ValueError(f"OVA {path} has no readable .ovf descriptor")
            return fh.read().decode("utf-8")
    return path.read_text(encoding="utf-8")


def discover_property_keys(path: Path) -> list[str]:
    """Parse the OVF descriptor and return every declared vApp/Product property key.

    Informational only — this toolkit does not guess which key maps to
    hostname/SSH-key/etc; the operator supplies that mapping explicitly via
    repeated --ovf-property KEY=VALUE flags after inspecting this list.
    """
    descriptor = _read_descriptor(path)
    try:
        root = ElementTree.fromstring(descriptor)
    except (ParseError, DefusedXmlException):
        return []
    return [
        key
        for el in root.iter(_OVF_PROPERTY_TAG)
        if (key := el.get("{http://schemas.dmtf.org/ovf/envelope/1}key")) is not None
    ]


def _parse_ovf_property(raw: str) -> tuple[str, str]:
    m = _KEY_VALUE_RE.match(raw)
    if not m:
        raise argparse.ArgumentTypeError(f"--ovf-property expects KEY=VALUE, got: {raw!r}")
    return m.group("key"), m.group("value")


def _build_spec(
    *,
    image: Path,
    name: str,
    datastore: str,
    resource_pool: str,
    network_portgroup: str | None,
    ovf_properties: dict[str, str],
) -> VmSpec:
    kind = "ova" if image.suffix.lower() == ".ova" else "ovf"
    network_mapping = {}
    if network_portgroup is not None:
        # Map every network the descriptor declares onto the single target portgroup
        # (the common case for a single-NIC cloud image); provision_ovf resolves and
        # validates the portgroup exists before importing.
        descriptor = _read_descriptor(image)
        try:
            root = ElementTree.fromstring(descriptor)
            ovf_ns = "{http://schemas.dmtf.org/ovf/envelope/1}"
            for net_el in root.iter(f"{ovf_ns}Network"):
                ovf_net_name = net_el.get(f"{ovf_ns}name")
                if ovf_net_name:
                    network_mapping[ovf_net_name] = network_portgroup
        except (ParseError, DefusedXmlException):
            pass

    source_cls = OvaSource if kind == "ova" else OvfSource
    source = source_cls(
        kind=kind,  # type: ignore[arg-type]
        path=str(image),
        network_mapping=network_mapping,
        ovf_properties=ovf_properties,
    )
    return VmSpec(
        name=name,
        datastore=datastore,
        resource_pool=resource_pool,
        source=source,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vcenter.provision_baseline",
        description=(
            "Import the single staged-images/*.ova|*.ovf as a reusable bare-Ubuntu "
            "VM (clone source for future deploys). STAGE -> PAUSE -> SUBMIT."
        ),
    )
    parser.add_argument(
        "--name", default="ubuntu-base", help="Target VM name (default: ubuntu-base)."
    )
    parser.add_argument("--datastore", default=None, help="Overrides VCENTER_DEFAULT_DATASTORE.")
    parser.add_argument(
        "--resource-pool", default=None, help="Overrides VCENTER_DEFAULT_RESOURCE_POOL."
    )
    parser.add_argument("--portgroup", default=None, help="Overrides VCENTER_DEFAULT_PORTGROUP.")
    parser.add_argument(
        "--ovf-property",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        type=_parse_ovf_property,
        help="OVF/vApp property to set (repeatable). See dry-run preview for available keys.",
    )
    add_output_flags(parser)
    add_role_flags(parser, default_role="rw")
    return parser


def _main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    role = resolve_role(args, "rw")
    submit = bool(getattr(args, "submit", False)) and not is_ro_preflight(args)
    if is_ro_preflight(args) and not args.as_json:
        print("[PREFLIGHT] read-only validation (role=ro, no mutation)")

    settings = load_settings()
    datastore = args.datastore or settings.default_datastore
    if not args.datastore and datastore:
        logging.getLogger(__name__).warning(
            "No --datastore given, using VCENTER_DEFAULT_DATASTORE=%s", datastore
        )
    resource_pool = args.resource_pool or settings.default_resource_pool
    portgroup = args.portgroup or settings.default_portgroup
    if not datastore:
        raise SystemExit("No datastore: pass --datastore or set VCENTER_DEFAULT_DATASTORE.")
    if not resource_pool:
        raise SystemExit(
            "No resource pool: pass --resource-pool or set VCENTER_DEFAULT_RESOURCE_POOL."
        )

    image = find_staged_image()
    available_keys = discover_property_keys(image)
    if available_keys:
        print(f"[INFO] {image.name} declares OVF properties: {', '.join(available_keys)}")
        print("[INFO] map any of these via --ovf-property KEY=VALUE")

    spec = _build_spec(
        image=image,
        name=args.name,
        datastore=datastore,
        resource_pool=resource_pool,
        network_portgroup=portgroup,
        ovf_properties=dict(args.ovf_property),
    )

    with vcenter_session(role=role) as si:
        provision_ovf(si, spec, submit=submit)

    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
