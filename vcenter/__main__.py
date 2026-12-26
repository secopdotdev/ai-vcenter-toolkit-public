"""Smoke test: connect to vCenter and print version + inventory summary."""

from __future__ import annotations

import logging
import time

from vcenter.client import vcenter_session
from vcenter.config import load_settings
from vcenter.inventory import count_inventory


def main() -> int:
    logging.Formatter.converter = time.gmtime  # UTC timestamps
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)sZ %(levelname)s %(name)s: %(message)s",
    )
    settings = load_settings()
    with vcenter_session(settings) as si:
        content = si.RetrieveContent()  # type: ignore[attr-defined]
        about = content.about
        print(f"Connected to: {about.fullName}")
        print(f"API version : {about.apiVersion}")
        counts = count_inventory(content)
        print(
            "Inventory   : "
            f"{counts['datacenters']} datacenters, {counts['clusters']} clusters, "
            f"{counts['hosts']} hosts, {counts['vms']} VMs"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
