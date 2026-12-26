"""Tests for vcenter.guest.keys — dedicated Ed25519 guest SSH keypair."""

from __future__ import annotations

from pathlib import Path

import pytest

from vcenter.guest.keys import _main, default_key_path, ensure_keypair, read_public_key


class TestDefaultKeyPath:
    def test_honors_env_override(self, monkeypatch, tmp_path: Path) -> None:
        override = tmp_path / "custom_key"
        monkeypatch.setenv("VCENTER_GUEST_SSH_KEY", str(override))
        assert default_key_path() == override

    def test_falls_back_to_home_ssh_when_unset(self, monkeypatch) -> None:
        monkeypatch.delenv("VCENTER_GUEST_SSH_KEY", raising=False)
        assert default_key_path() == Path.home() / ".ssh" / "vcenter_vms"

    def test_env_override_expands_user(self, monkeypatch) -> None:
        monkeypatch.setenv("VCENTER_GUEST_SSH_KEY", "~/somewhere/key")
        assert default_key_path() == Path("~/somewhere/key").expanduser()


class TestReadPublicKey:
    def test_raises_when_absent(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            read_public_key(tmp_path / "nope")

    def test_reads_and_strips_pub_file(self, tmp_path: Path) -> None:
        priv = tmp_path / "k"
        pub = tmp_path / "k.pub"
        pub.write_text("ssh-ed25519 AAAA comment\n\n", encoding="utf-8")
        assert read_public_key(priv) == "ssh-ed25519 AAAA comment"


class TestEnsureKeypair:
    def test_generates_ed25519_keypair(self, tmp_path: Path) -> None:
        priv = tmp_path / "vcenter_vms"
        pub_line = ensure_keypair(priv)
        assert pub_line.startswith("ssh-ed25519 ")
        assert priv.is_file()
        assert (tmp_path / "vcenter_vms.pub").is_file()

    def test_private_key_mode_0600(self, tmp_path: Path) -> None:
        priv = tmp_path / "vcenter_vms"
        ensure_keypair(priv)
        assert oct(priv.stat().st_mode)[-3:] == "600"

    def test_public_key_file_contains_pub_line(self, tmp_path: Path) -> None:
        priv = tmp_path / "vcenter_vms"
        pub_line = ensure_keypair(priv)
        pub_path = Path(f"{priv}.pub")
        assert pub_path.read_text(encoding="utf-8").strip() == pub_line

    def test_idempotent_second_call_returns_same_pubkey(self, tmp_path: Path) -> None:
        priv = tmp_path / "vcenter_vms"
        first = ensure_keypair(priv)
        priv_bytes_before = priv.read_bytes()
        second = ensure_keypair(priv)
        assert second == first
        assert priv.read_bytes() == priv_bytes_before

    def test_idempotent_does_not_overwrite_private_key_bytes(self, tmp_path: Path) -> None:
        priv = tmp_path / "vcenter_vms"
        ensure_keypair(priv)
        original_mtime_ns = priv.stat().st_mtime_ns
        original_bytes = priv.read_bytes()
        ensure_keypair(priv)
        assert priv.read_bytes() == original_bytes
        # mtime should be unchanged since the file was never reopened for write.
        assert priv.stat().st_mtime_ns == original_mtime_ns

    def test_creates_parent_directory(self, tmp_path: Path) -> None:
        priv = tmp_path / "nested" / "dir" / "vcenter_vms"
        ensure_keypair(priv)
        assert priv.parent.is_dir()

    def test_default_path_used_when_none_given(self, monkeypatch, tmp_path: Path) -> None:
        override = tmp_path / "defaultkey"
        monkeypatch.setenv("VCENTER_GUEST_SSH_KEY", str(override))
        pub_line = ensure_keypair(None)
        assert override.is_file()
        assert pub_line.startswith("ssh-ed25519 ")


class TestMainCli:
    def test_init_generates_keypair_and_prints_pubkey(
        self, monkeypatch, tmp_path: Path, capsys
    ) -> None:
        priv = tmp_path / "genkey"
        rc = _main(["init", "--path", str(priv)])
        assert rc == 0
        assert priv.is_file()
        out = capsys.readouterr().out.strip()
        assert out.startswith("ssh-ed25519 ")

    def test_init_uses_default_path_when_omitted(self, monkeypatch, tmp_path: Path, capsys) -> None:
        override = tmp_path / "defaultkey"
        monkeypatch.setenv("VCENTER_GUEST_SSH_KEY", str(override))
        rc = _main(["init"])
        assert rc == 0
        assert override.is_file()

    def test_show_prints_existing_public_key(self, tmp_path: Path, capsys) -> None:
        priv = tmp_path / "genkey"
        ensure_keypair(priv)
        capsys.readouterr()  # discard init's own output if any
        rc = _main(["show", "--path", str(priv)])
        assert rc == 0
        out = capsys.readouterr().out.strip()
        assert out.startswith("ssh-ed25519 ")

    def test_show_missing_key_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            _main(["show", "--path", str(tmp_path / "nope")])

    def test_no_subcommand_exits_nonzero(self) -> None:
        with pytest.raises(SystemExit):
            _main([])
