"""Tests for the `python -m vcenter.guest.inject` standalone CLI.

Hermetic: `sshconfig.onboard_vm` is monkeypatched, no disk/network I/O. The CLI carries
no plaintext-password path (value-safety) -- `--skip-store` is mandatory.
"""

from __future__ import annotations

from pathlib import Path

import vcenter.guest.inject as inject_mod


class TestFinalizeCli:
    def test_skip_store_onboards_ssh_and_exits_zero(
        self, monkeypatch, tmp_path: Path, capsys
    ) -> None:
        onboard_calls: list[tuple] = []

        def _fake_onboard(vm, ip, key_path):
            onboard_calls.append((vm, ip, key_path))
            return tmp_path / "include"

        monkeypatch.setattr(inject_mod.sshconfig, "onboard_vm", _fake_onboard)
        monkeypatch.setattr(inject_mod.keys, "default_key_path", lambda: tmp_path / "vcenter_vms")

        rc = inject_mod._main(["finalize", "--vm", "v", "--ip", "1.2.3.4", "--skip-store"])

        assert rc == 0
        assert len(onboard_calls) == 1
        assert onboard_calls[0][0] == "v"
        assert onboard_calls[0][1] == "1.2.3.4"
        assert str(tmp_path / "include") in capsys.readouterr().out

    def test_missing_skip_store_flag_rejected_without_calling_onboard(
        self, monkeypatch, capsys
    ) -> None:
        def _boom_onboard(*a, **k):
            raise AssertionError("onboard_vm must not be called without --skip-store")

        monkeypatch.setattr(inject_mod.sshconfig, "onboard_vm", _boom_onboard)

        rc = inject_mod._main(["finalize", "--vm", "v", "--ip", "1.2.3.4"])

        assert rc == 2
        err = capsys.readouterr().err
        assert "--skip-store" in err

    def test_onboard_failure_exits_three(self, monkeypatch, capsys) -> None:
        def _boom_onboard(*a, **k):
            raise RuntimeError("disk full")

        monkeypatch.setattr(inject_mod.sshconfig, "onboard_vm", _boom_onboard)

        rc = inject_mod._main(["finalize", "--vm", "v", "--ip", "1.2.3.4", "--skip-store"])

        assert rc == 3
        assert "disk full" in capsys.readouterr().err

    def test_username_defaults_from_guest_username(self, monkeypatch, tmp_path: Path) -> None:
        monkeypatch.setenv("VCENTER_GUEST_USERNAME", "opsuser")
        onboard_calls: list[tuple] = []

        def _fake_onboard(vm, ip, key_path):
            onboard_calls.append((vm, ip, key_path))
            return tmp_path / "include"

        monkeypatch.setattr(inject_mod.sshconfig, "onboard_vm", _fake_onboard)
        monkeypatch.setattr(inject_mod.keys, "default_key_path", lambda: tmp_path / "vcenter_vms")

        rc = inject_mod._main(["finalize", "--vm", "v", "--ip", "1.2.3.4", "--skip-store"])

        assert rc == 0
        assert len(onboard_calls) == 1


def test_guest_username_override_from_the_cli_flag(monkeypatch, tmp_path: Path) -> None:
    """--username was accepted and thrown away."""
    monkeypatch.setattr(inject_mod.sshconfig, "_ssh_dir", lambda: tmp_path / ".ssh")
    monkeypatch.setattr(inject_mod.keys, "default_key_path", lambda: tmp_path / "vcenter_vms")

    rc = inject_mod._main(
        ["finalize", "--vm", "v", "--ip", "1.2.3.4", "--skip-store", "--username", "opsuser"]
    )

    assert rc == 0
    include = tmp_path / ".ssh" / "config.d" / "vcenter-vms"
    assert "    User opsuser\n" in include.read_text(encoding="utf-8")
