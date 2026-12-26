"""A CLI takes non-secret settings from .env, and never a password, key or token."""

from __future__ import annotations

import importlib
import os
import runpy
from pathlib import Path

import pytest

from vcenter.config import load_env_config

SECRETS = (
    "VCENTER_PASSWORD",
    "VCENTER_PASSWORD_RO",
    "VCENTER_PASSWORD_OPS",
    "VCENTER_PASSWORD_RW",
    "VCENTER_BACKUP_PASSWORD",
    "NETBOX_API_TOKEN",
    "ESXI_PASSWORD",
)

CLIS = (
    "grow",
    "networking",
    "onboard",
    "uplinks",
    "uplink_remediation",
    "provision.__main__",
    "guest.creds",
    "guest.firstlogon",
    "guest.growdisk",
    "guest.inject",
    "guest.keys",
    "guest.readiness",
    "guest.sshconfig",
    "backup",
    # guarded commands and the safety check read VCENTER_SAFETY_CONFIG; deploy the guest settings
    "deploy",
    "destroy",
    "library",
    "maintenance",
    "migrate",
    "power",
    "reconfigure",
    "safety",
    "snapshot",
    "template",
    "unregister",
)


@pytest.fixture(autouse=True)
def _env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A .env in the working directory, holding secrets beside a non-secret setting."""
    lines = [f"{name}=from-the-file" for name in SECRETS]
    lines.append("VCENTER_GUEST_USERNAME=from-the-file")
    lines.append("VCENTER_BACKUP_LOCATION_USER=from-the-file")
    (tmp_path / ".env").write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    for name in (*SECRETS, "VCENTER_GUEST_USERNAME", "VCENTER_BACKUP_LOCATION_USER"):
        monkeypatch.setenv(name, "")  # registers the restore, then unset
        monkeypatch.delenv(name)


def _leaked() -> list[str]:
    return [name for name in SECRETS if name in os.environ]


def test_load_env_config_takes_only_non_secret_names() -> None:
    load_env_config()
    assert os.environ.get("VCENTER_GUEST_USERNAME") == "from-the-file"
    assert os.environ.get("VCENTER_BACKUP_LOCATION_USER") == "from-the-file"
    assert _leaked() == []


def test_load_env_config_keeps_the_process_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VCENTER_GUEST_USERNAME", "from-the-shell")
    load_env_config()
    assert os.environ["VCENTER_GUEST_USERNAME"] == "from-the-shell"


@pytest.mark.parametrize("module", CLIS)
def test_cli_loads_no_secret_from_env_file(module: str) -> None:
    main = importlib.import_module(f"vcenter.{module}")._main
    with pytest.raises(SystemExit):
        main(["--help"])
    assert _leaked() == []
    assert os.environ.get("VCENTER_GUEST_USERNAME") == "from-the-file"


def test_safety_config_named_in_the_env_file_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vcenter.safety import _main

    monkeypatch.setenv("VCENTER_SAFETY_CONFIG", "")  # registers the restore, then unset
    monkeypatch.delenv("VCENTER_SAFETY_CONFIG")
    policy = tmp_path / "policy.yaml"
    policy.write_text('version: 1\nvalidation_test_patterns: ["test-*"]\n', encoding="utf-8")
    (tmp_path / ".env").write_text(f"VCENTER_SAFETY_CONFIG={policy}\n", encoding="utf-8")
    assert _main(["--vm", "test-x", "--op", "destroy"]) == 0


def test_web_entry_point_loads_no_secret_from_env_file() -> None:
    runpy.run_module("vcenter.web.__main__", run_name="not_main")
    assert _leaked() == []
