"""Hermetic tests for vcenter.__main__.main() — no live vCenter required."""

from __future__ import annotations

import contextlib
from typing import Any
from unittest.mock import MagicMock

import pytest

from vcenter.config import Settings

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

NO_ENV = "does-not-exist.env"


def _fake_settings() -> Settings:
    """Return a minimal valid Settings object (no real .env or env vars needed)."""
    return Settings(
        host="vcenter.test.local",
        user="administrator@vsphere.local",
        _env_file=NO_ENV,  # type: ignore[call-arg]
    )


def _make_fake_vcenter_session(si: Any) -> Any:
    """Return a context-manager-compatible replacement for vcenter_session()."""

    @contextlib.contextmanager
    def fake_session(*args: Any, **kwargs: Any):  # noqa: ANN202
        yield si

    return fake_session


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestMain:
    def test_happy_path_returns_zero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """main() returns 0 on a successful connection."""
        si = MagicMock()
        content = si.RetrieveContent.return_value
        content.about.fullName = "VMware vCenter Server 8.0.3 build-12345"
        content.about.apiVersion = "8.0.3.0"

        fake_counts = {"datacenters": 1, "clusters": 2, "hosts": 4, "vms": 10}

        monkeypatch.setattr(
            "vcenter.__main__.vcenter_session",
            _make_fake_vcenter_session(si),
        )
        monkeypatch.setattr(
            "vcenter.__main__.load_settings",
            lambda: _fake_settings(),
        )
        monkeypatch.setattr(
            "vcenter.__main__.count_inventory",
            lambda content: fake_counts,
        )

        from vcenter.__main__ import main

        result = main()
        assert result == 0

    def test_happy_path_prints_connection_line(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """main() prints the 'Connected to:' line with the fullName from vCenter."""
        si = MagicMock()
        content = si.RetrieveContent.return_value
        content.about.fullName = "VMware vCenter Server 8.0.3 build-99999"
        content.about.apiVersion = "8.0.3.0"

        monkeypatch.setattr(
            "vcenter.__main__.vcenter_session",
            _make_fake_vcenter_session(si),
        )
        monkeypatch.setattr(
            "vcenter.__main__.load_settings",
            lambda: _fake_settings(),
        )
        monkeypatch.setattr(
            "vcenter.__main__.count_inventory",
            lambda content: {"datacenters": 0, "clusters": 0, "hosts": 0, "vms": 0},
        )

        from vcenter.__main__ import main

        main()
        out = capsys.readouterr().out
        assert "Connected to: VMware vCenter Server 8.0.3 build-99999" in out

    def test_happy_path_prints_api_version(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """main() prints the 'API version :' line with the apiVersion from vCenter."""
        si = MagicMock()
        content = si.RetrieveContent.return_value
        content.about.fullName = "VMware vCenter Server"
        content.about.apiVersion = "7.0.2.0"

        monkeypatch.setattr(
            "vcenter.__main__.vcenter_session",
            _make_fake_vcenter_session(si),
        )
        monkeypatch.setattr(
            "vcenter.__main__.load_settings",
            lambda: _fake_settings(),
        )
        monkeypatch.setattr(
            "vcenter.__main__.count_inventory",
            lambda content: {"datacenters": 1, "clusters": 1, "hosts": 2, "vms": 5},
        )

        from vcenter.__main__ import main

        main()
        out = capsys.readouterr().out
        assert "API version : 7.0.2.0" in out

    def test_happy_path_prints_inventory_summary(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """main() prints the inventory line with counts from count_inventory."""
        si = MagicMock()
        content = si.RetrieveContent.return_value
        content.about.fullName = "VMware vCenter Server"
        content.about.apiVersion = "8.0.0.0"

        fake_counts = {"datacenters": 3, "clusters": 5, "hosts": 12, "vms": 47}

        monkeypatch.setattr(
            "vcenter.__main__.vcenter_session",
            _make_fake_vcenter_session(si),
        )
        monkeypatch.setattr(
            "vcenter.__main__.load_settings",
            lambda: _fake_settings(),
        )
        monkeypatch.setattr(
            "vcenter.__main__.count_inventory",
            lambda content: fake_counts,
        )

        from vcenter.__main__ import main

        main()
        out = capsys.readouterr().out
        assert "3 datacenters" in out
        assert "5 clusters" in out
        assert "12 hosts" in out
        assert "47 VMs" in out

    def test_count_inventory_receives_content(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """main() passes the content object (from si.RetrieveContent()) to count_inventory."""
        si = MagicMock()
        content = si.RetrieveContent.return_value
        content.about.fullName = "VMware vCenter Server"
        content.about.apiVersion = "8.0.0.0"

        received: list[Any] = []

        def spy_count(c: Any) -> dict[str, int]:
            received.append(c)
            return {"datacenters": 0, "clusters": 0, "hosts": 0, "vms": 0}

        monkeypatch.setattr(
            "vcenter.__main__.vcenter_session",
            _make_fake_vcenter_session(si),
        )
        monkeypatch.setattr(
            "vcenter.__main__.load_settings",
            lambda: _fake_settings(),
        )
        monkeypatch.setattr("vcenter.__main__.count_inventory", spy_count)

        from vcenter.__main__ import main

        main()
        assert len(received) == 1
        assert received[0] is content

    def test_retrieve_content_called_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """main() calls si.RetrieveContent() exactly once per invocation."""
        si = MagicMock()
        content = si.RetrieveContent.return_value
        content.about.fullName = "VMware vCenter Server"
        content.about.apiVersion = "8.0.0.0"

        monkeypatch.setattr(
            "vcenter.__main__.vcenter_session",
            _make_fake_vcenter_session(si),
        )
        monkeypatch.setattr(
            "vcenter.__main__.load_settings",
            lambda: _fake_settings(),
        )
        monkeypatch.setattr(
            "vcenter.__main__.count_inventory",
            lambda content: {"datacenters": 0, "clusters": 0, "hosts": 0, "vms": 0},
        )

        from vcenter.__main__ import main

        main()
        si.RetrieveContent.assert_called_once()

    def test_zero_counts_inventory_line(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """main() formats zero counts correctly (boundary: all-zero inventory)."""
        si = MagicMock()
        content = si.RetrieveContent.return_value
        content.about.fullName = "VMware vCenter Server"
        content.about.apiVersion = "8.0.0.0"

        monkeypatch.setattr(
            "vcenter.__main__.vcenter_session",
            _make_fake_vcenter_session(si),
        )
        monkeypatch.setattr(
            "vcenter.__main__.load_settings",
            lambda: _fake_settings(),
        )
        monkeypatch.setattr(
            "vcenter.__main__.count_inventory",
            lambda content: {"datacenters": 0, "clusters": 0, "hosts": 0, "vms": 0},
        )

        from vcenter.__main__ import main

        main()
        out = capsys.readouterr().out
        assert "0 datacenters" in out
        assert "0 clusters" in out
        assert "0 hosts" in out
        assert "0 VMs" in out

    def test_load_settings_called_with_session(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """main() calls load_settings() before opening the session."""
        call_order: list[str] = []

        si = MagicMock()
        content = si.RetrieveContent.return_value
        content.about.fullName = "VMware vCenter Server"
        content.about.apiVersion = "8.0.0.0"

        settings = _fake_settings()

        def spy_load_settings() -> Settings:
            call_order.append("load_settings")
            return settings

        @contextlib.contextmanager
        def spy_session(s: Any, **kwargs: Any):  # noqa: ANN202
            call_order.append("vcenter_session")
            yield si

        monkeypatch.setattr("vcenter.__main__.vcenter_session", spy_session)
        monkeypatch.setattr("vcenter.__main__.load_settings", spy_load_settings)
        monkeypatch.setattr(
            "vcenter.__main__.count_inventory",
            lambda content: {"datacenters": 0, "clusters": 0, "hosts": 0, "vms": 0},
        )

        from vcenter.__main__ import main

        main()
        assert call_order == ["load_settings", "vcenter_session"]

    def test_inventory_line_format(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """main() uses the exact 'Inventory   :' label and comma-separated format."""
        si = MagicMock()
        content = si.RetrieveContent.return_value
        content.about.fullName = "VMware vCenter Server"
        content.about.apiVersion = "8.0.0.0"

        monkeypatch.setattr(
            "vcenter.__main__.vcenter_session",
            _make_fake_vcenter_session(si),
        )
        monkeypatch.setattr(
            "vcenter.__main__.load_settings",
            lambda: _fake_settings(),
        )
        monkeypatch.setattr(
            "vcenter.__main__.count_inventory",
            lambda content: {"datacenters": 2, "clusters": 1, "hosts": 3, "vms": 8},
        )

        from vcenter.__main__ import main

        main()
        out = capsys.readouterr().out
        assert "Inventory   : 2 datacenters, 1 clusters, 3 hosts, 8 VMs" in out
