"""The autouse fixtures in ``conftest.py`` keep a developer's shell and HOME out of the tests."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from vcenter.guest.keys import default_key_path

_EXPORTED = (
    "ESXI_HOST",
    "ESXI_TLS_CA_FILE",
    "VCENTER_BACKUP_LOCATION",
    "XDG_CONFIG_HOME",
)


@pytest.fixture(scope="module", autouse=True)
def exported_shell_variables() -> Iterator[None]:
    """Stand in for an operator's shell: module scope runs before the per-test cleanup."""
    with pytest.MonkeyPatch.context() as mp:
        for name in _EXPORTED:
            mp.setenv(name, "from-the-shell")
        yield


def test_exported_variables_are_stripped() -> None:
    assert [name for name in _EXPORTED if name in os.environ] == []


def test_home_is_a_private_tmp_dir(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    home = Path.home()
    assert home.is_relative_to(tmp_path_factory.getbasetemp())
    assert Path("~/.ssh").expanduser() == home / ".ssh"
    assert default_key_path() == home / ".ssh" / "vcenter_vms"
    assert list(tmp_path.iterdir()) == []
