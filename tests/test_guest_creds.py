"""Tests for vcenter.guest.creds — deploy-time mint/store + operator retrieval CLI.

Network is never touched: ``vcenter.guest.creds.guest_vault`` is monkeypatched with a
fake context manager. Value-safety is asserted via capsys (no secret in stdout/stderr)
and via the RetrieveResult repr (path only).
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import pytest

import vcenter.guest.creds as creds_mod
from vcenter.guest.creds import RetrieveResult, _main, retrieve_to_file, store_guest_credential
from vcenter.guest.vault import GuestVaultError

_SENTINEL_SECRET = "s3kr1t-sentinel-value-91827"


class _FakeVault:
    def __init__(self, get_data: dict | None = None) -> None:
        self.put_calls: list[tuple[str, dict]] = []
        self._get_data = get_data or {}

    def put(self, vm: str, data: dict) -> None:
        self.put_calls.append((vm, data))

    def get(self, vm: str) -> dict:
        return self._get_data


def _fake_guest_vault_factory(vault: _FakeVault):
    @contextmanager
    def _fake_guest_vault(role, **kwargs):
        yield vault

    return _fake_guest_vault


# ---------------------------------------------------------------------------
# store_guest_credential
# ---------------------------------------------------------------------------


class TestStoreGuestCredential:
    def test_puts_expected_fields_via_rw_vault(self, monkeypatch) -> None:
        vault = _FakeVault()
        monkeypatch.setattr(creds_mod, "guest_vault", _fake_guest_vault_factory(vault))

        store_guest_credential(
            "myvm",
            username="devops",
            password=_SENTINEL_SECRET,
            ip="192.0.2.5",
            created_utc="2026-07-13T00:00:00+00:00",
        )

        assert len(vault.put_calls) == 1
        vm, data = vault.put_calls[0]
        assert vm == "myvm"
        assert data == {
            "username": "devops",
            "password": _SENTINEL_SECRET,
            "created_utc": "2026-07-13T00:00:00+00:00",
            "ip": "192.0.2.5",
        }

    def test_omits_ip_when_none(self, monkeypatch) -> None:
        vault = _FakeVault()
        monkeypatch.setattr(creds_mod, "guest_vault", _fake_guest_vault_factory(vault))

        store_guest_credential(
            "myvm", username="devops", password="pw", ip=None, created_utc="2026-07-13T00:00:00Z"
        )
        _, data = vault.put_calls[0]
        assert "ip" not in data

    def test_secret_value_never_in_stdout_or_stderr(self, monkeypatch, capsys) -> None:
        vault = _FakeVault()
        monkeypatch.setattr(creds_mod, "guest_vault", _fake_guest_vault_factory(vault))

        store_guest_credential(
            "myvm",
            username="devops",
            password=_SENTINEL_SECRET,
            ip=None,
            created_utc="2026-07-13T00:00:00Z",
        )
        captured = capsys.readouterr()
        assert _SENTINEL_SECRET not in captured.out
        assert _SENTINEL_SECRET not in captured.err


# ---------------------------------------------------------------------------
# retrieve_to_file
# ---------------------------------------------------------------------------


class TestRetrieveToFile:
    def test_writes_value_to_file_and_returns_path_only(self, monkeypatch, tmp_path: Path) -> None:
        vault = _FakeVault(get_data={"password": _SENTINEL_SECRET})
        monkeypatch.setattr(creds_mod, "guest_vault", _fake_guest_vault_factory(vault))

        dest = tmp_path / "out.txt"
        result = retrieve_to_file("myvm", "password", str(dest))

        assert result == RetrieveResult(vm="myvm", field="password", path=str(dest))
        assert dest.read_text(encoding="utf-8") == _SENTINEL_SECRET

    def test_file_created_mode_0600(self, monkeypatch, tmp_path: Path) -> None:
        vault = _FakeVault(get_data={"password": "pw"})
        monkeypatch.setattr(creds_mod, "guest_vault", _fake_guest_vault_factory(vault))

        dest = tmp_path / "out.txt"
        retrieve_to_file("myvm", "password", str(dest))
        assert oct(dest.stat().st_mode)[-3:] == "600"

    def test_raises_when_field_missing(self, monkeypatch, tmp_path: Path) -> None:
        vault = _FakeVault(get_data={"username": "devops"})
        monkeypatch.setattr(creds_mod, "guest_vault", _fake_guest_vault_factory(vault))

        with pytest.raises(GuestVaultError, match="not stored"):
            retrieve_to_file("myvm", "password", str(tmp_path / "out.txt"))

    def test_secret_value_never_in_stdout_stderr_or_repr(
        self, monkeypatch, tmp_path: Path, capsys
    ) -> None:
        vault = _FakeVault(get_data={"password": _SENTINEL_SECRET})
        monkeypatch.setattr(creds_mod, "guest_vault", _fake_guest_vault_factory(vault))

        dest = tmp_path / "out.txt"
        result = retrieve_to_file("myvm", "password", str(dest))

        captured = capsys.readouterr()
        assert _SENTINEL_SECRET not in captured.out
        assert _SENTINEL_SECRET not in captured.err
        assert _SENTINEL_SECRET not in repr(result)


# ---------------------------------------------------------------------------
# CLI (_main)
# ---------------------------------------------------------------------------


class TestMainCli:
    def test_get_prints_only_path(self, monkeypatch, tmp_path: Path, capsys) -> None:
        vault = _FakeVault(get_data={"password": _SENTINEL_SECRET})
        monkeypatch.setattr(creds_mod, "guest_vault", _fake_guest_vault_factory(vault))

        dest = tmp_path / "out.txt"
        rc = _main(["get", "--vm", "myvm", "--to-file", str(dest)])

        assert rc == 0
        captured = capsys.readouterr()
        assert captured.out.strip() == str(dest)
        assert _SENTINEL_SECRET not in captured.out
        assert _SENTINEL_SECRET not in captured.err

    def test_get_default_field_is_password(self, monkeypatch, tmp_path: Path) -> None:
        vault = _FakeVault(get_data={"password": "pw", "username": "devops"})
        monkeypatch.setattr(creds_mod, "guest_vault", _fake_guest_vault_factory(vault))

        dest = tmp_path / "out.txt"
        _main(["get", "--vm", "myvm", "--to-file", str(dest)])
        assert dest.read_text(encoding="utf-8") == "pw"

    def test_get_explicit_field(self, monkeypatch, tmp_path: Path) -> None:
        vault = _FakeVault(get_data={"password": "pw", "username": "devops"})
        monkeypatch.setattr(creds_mod, "guest_vault", _fake_guest_vault_factory(vault))

        dest = tmp_path / "out.txt"
        _main(["get", "--vm", "myvm", "--field", "username", "--to-file", str(dest)])
        assert dest.read_text(encoding="utf-8") == "devops"

    def test_error_returns_1_and_prints_error_line(
        self, monkeypatch, tmp_path: Path, capsys
    ) -> None:
        def _raise(*args, **kwargs):
            raise GuestVaultError("No guest credential stored for VM 'myvm'.")

        monkeypatch.setattr(creds_mod, "retrieve_to_file", _raise)

        rc = _main(["get", "--vm", "myvm", "--to-file", str(tmp_path / "out.txt")])
        assert rc == 1
        captured = capsys.readouterr()
        assert captured.out.startswith("error:")
        assert "No guest credential stored" in captured.out

    def test_invalid_field_choice_rejected_by_argparse(self, tmp_path: Path) -> None:
        with pytest.raises(SystemExit):
            _main(
                [
                    "get",
                    "--vm",
                    "myvm",
                    "--field",
                    "not-a-real-field",
                    "--to-file",
                    str(tmp_path / "out.txt"),
                ]
            )

    def test_missing_required_args_rejected_by_argparse(self) -> None:
        with pytest.raises(SystemExit):
            _main(["get"])


def test_retrieve_refuses_existing_path(monkeypatch, tmp_path):
    """O_EXCL: retrieval must not follow a symlink or reuse a loose-mode stale file."""
    vault = _FakeVault(get_data={"password": _SENTINEL_SECRET})
    monkeypatch.setattr(creds_mod, "guest_vault", _fake_guest_vault_factory(vault))
    dest = tmp_path / "out"
    dest.write_text("stale")  # pre-existing path
    with pytest.raises(GuestVaultError, match="Refusing to write"):
        retrieve_to_file("vm", "password", str(dest))
    # The stale contents are untouched; the secret was never written.
    assert dest.read_text() == "stale"


# ---------------------------------------------------------------------------
# retrieve_to_file(replace_stale=True) — default-path redeploy
# ---------------------------------------------------------------------------


class TestReplaceStale:
    def _patch(self, monkeypatch, value: str = _SENTINEL_SECRET) -> None:
        vault = _FakeVault(get_data={"password": value})
        monkeypatch.setattr(creds_mod, "guest_vault", _fake_guest_vault_factory(vault))

    def test_stale_regular_file_replaced_mode_0600(self, monkeypatch, tmp_path: Path) -> None:
        self._patch(monkeypatch)
        dest = tmp_path / "vm.password"
        dest.write_text("old-stale")
        dest.chmod(0o644)
        result = retrieve_to_file("vm", "password", str(dest), replace_stale=True)
        assert result.path == str(dest)
        assert dest.read_text(encoding="utf-8") == _SENTINEL_SECRET
        assert oct(dest.stat().st_mode)[-3:] == "600"
        assert [p.name for p in tmp_path.iterdir()] == ["vm.password"]

    def test_fresh_path_works(self, monkeypatch, tmp_path: Path) -> None:
        self._patch(monkeypatch)
        dest = tmp_path / "vm.password"
        retrieve_to_file("vm", "password", str(dest), replace_stale=True)
        assert dest.read_text(encoding="utf-8") == _SENTINEL_SECRET
        assert oct(dest.stat().st_mode)[-3:] == "600"

    def test_symlink_refused_target_untouched(self, monkeypatch, tmp_path: Path) -> None:
        self._patch(monkeypatch)
        real = tmp_path / "real.txt"
        real.write_text("keep")
        dest = tmp_path / "vm.password"
        dest.symlink_to(real)
        with pytest.raises(GuestVaultError, match="Refusing to write to existing path"):
            retrieve_to_file("vm", "password", str(dest), replace_stale=True)
        assert real.read_text() == "keep"
        assert dest.is_symlink()

    def test_non_regular_file_refused(self, monkeypatch, tmp_path: Path) -> None:
        self._patch(monkeypatch)
        dest = tmp_path / "vm.password"
        dest.mkdir()
        with pytest.raises(GuestVaultError, match="Refusing to write to existing path"):
            retrieve_to_file("vm", "password", str(dest), replace_stale=True)

    def test_other_uid_refused(self, monkeypatch, tmp_path: Path) -> None:
        self._patch(monkeypatch)
        dest = tmp_path / "vm.password"
        dest.write_text("theirs")
        monkeypatch.setattr(creds_mod, "_current_uid", lambda: -12345)
        with pytest.raises(GuestVaultError, match="Refusing to write to existing path"):
            retrieve_to_file("vm", "password", str(dest), replace_stale=True)
        assert dest.read_text() == "theirs"

    def test_explicit_path_existing_still_refused(self, monkeypatch, tmp_path: Path) -> None:
        self._patch(monkeypatch)
        dest = tmp_path / "vm.password"
        dest.write_text("old")
        with pytest.raises(GuestVaultError, match="Refusing to write to existing path"):
            retrieve_to_file("vm", "password", str(dest))
        assert dest.read_text() == "old"

    def test_temp_cleaned_and_target_kept_on_write_failure(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        self._patch(monkeypatch)
        dest = tmp_path / "vm.password"
        dest.write_text("old")

        def _boom(fd, data):
            raise OSError("disk full")

        monkeypatch.setattr(creds_mod.os, "write", _boom)
        with pytest.raises(OSError):
            retrieve_to_file("vm", "password", str(dest), replace_stale=True)
        monkeypatch.undo()
        assert [p.name for p in tmp_path.iterdir()] == ["vm.password"]
        assert dest.read_text() == "old"

    def test_file_and_directory_are_fsynced_around_the_replace(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        """Data fsync before os.replace, directory fsync after it (rename durability)."""
        import os
        import stat

        self._patch(monkeypatch)
        dest = tmp_path / "vm.password"
        dest.write_text("old-stale")
        events: list[str] = []
        real_fsync, real_replace = os.fsync, os.replace

        def _spy_fsync(fd: int) -> None:
            kind = "dir" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file"
            events.append(f"fsync-{kind}")
            real_fsync(fd)

        def _spy_replace(src, dst) -> None:
            events.append("replace")
            real_replace(src, dst)

        monkeypatch.setattr(creds_mod.os, "fsync", _spy_fsync)
        monkeypatch.setattr(creds_mod.os, "replace", _spy_replace)
        retrieve_to_file("vm", "password", str(dest), replace_stale=True)
        assert events == ["fsync-file", "replace", "fsync-dir"]

    def test_temp_name_is_random_and_opened_exclusively(self, monkeypatch, tmp_path: Path) -> None:
        import os
        import re

        self._patch(monkeypatch)
        dest = tmp_path / "vm.password"
        opened: list[tuple[str, int, int]] = []
        real_open = os.open

        def _spy_open(path, flags, mode=0o777, **kw):
            if str(path).endswith(".tmp"):
                opened.append((str(path), flags, mode))
            return real_open(path, flags, mode, **kw)

        monkeypatch.setattr(creds_mod.os, "open", _spy_open)
        for _ in range(2):
            dest.write_text("old-stale")
            retrieve_to_file("vm", "password", str(dest), replace_stale=True)
        assert len(opened) == 2
        names = [os.path.basename(p) for p, _f, _m in opened]
        assert all(re.fullmatch(r"\.vm\.password\.[0-9a-f]{16}\.tmp", n) for n in names), names
        assert names[0] != names[1]  # a random component, not a fixed `.vm.password.tmp`
        for _p, flags, mode in opened:
            assert flags & os.O_EXCL and flags & os.O_CREAT
            assert not flags & os.O_TRUNC
            assert mode == 0o600

    def test_pre_planted_temp_name_is_never_written_through(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        """O_EXCL: a file already at the temp name makes the replace fail, untouched."""
        self._patch(monkeypatch)
        monkeypatch.setattr(creds_mod.secrets, "token_hex", lambda _n=None: "deadbeef")
        dest = tmp_path / "vm.password"
        dest.write_text("old-stale")
        planted = tmp_path / ".vm.password.deadbeef.tmp"
        planted.write_text("planted")
        with pytest.raises(FileExistsError):
            retrieve_to_file("vm", "password", str(dest), replace_stale=True)
        assert planted.read_text() == "planted"
        assert dest.read_text() == "old-stale"
