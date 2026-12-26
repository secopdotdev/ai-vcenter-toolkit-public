"""Tests for vcenter.guest.inject — deploy-path guest-injection orchestration.

All I/O boundaries (keypair read, credential-store auth/store, ssh config onboarding, password
generation) are monkeypatched so these tests never touch disk outside tmp_path,
never touch the network, and never depend on wall-clock content beyond "was called".
"""

from __future__ import annotations

import subprocess
from contextlib import contextmanager
from pathlib import Path

import pytest

import vcenter.guest.inject as inject_mod
from vcenter.guest.inject import (
    FinalizeResult,
    GuestPlan,
    finalize,
    guest_username,
    injection_enabled,
    prepare,
)
from vcenter.guest.vault import GuestVaultError


@pytest.fixture(autouse=True)
def _temp_home(monkeypatch, tmp_path_factory) -> None:
    """These paths touch ~/.ssh/known_hosts.d; never the real one."""
    home = str(tmp_path_factory.mktemp("home"))
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)


_FAKE_PUBKEY = "ssh-ed25519 AAAAtest guest"


def _bw_status(vault: str = "unlocked", approval: str = "approved", via: str = "") -> str:
    """``bw-status`` stdout in its usual shape."""
    return (
        f"vault: {vault}\nlast-sync: 2026-01-01T00:00:00.000Z\nunlocked-until: 00:30\n"
        f"enrolled: yes\nrepo: /src/example-repo {approval}{via}\n"
    )


def _fake_toolkit(monkeypatch, *, status: str, status_rc: int = 0, find_rc: int = 6) -> list:
    """Run the real GuestVault with only subprocess.run faked; returns the argv log."""
    calls: list[list[str]] = []

    def _fake_run(argv, **kwargs):
        calls.append(argv)
        if argv[0].endswith("bw-status"):
            return subprocess.CompletedProcess(argv, status_rc, status, "")
        return subprocess.CompletedProcess(argv, find_rc, "", "")

    monkeypatch.setattr("vcenter.guest.vault.shutil.which", lambda n: f"/fake/{n}")
    monkeypatch.setattr("vcenter.guest.vault.subprocess.run", _fake_run)
    return calls


class _FakePreflightVault:
    """Mimics a real GuestVault whose preflight sentinel is (correctly) absent."""

    def check_ready(self) -> None:
        pass

    def get(self, vm: str) -> dict:
        raise GuestVaultError(f"No guest credential stored for VM '{vm}'.")


@contextmanager
def _noop_guest_vault(role, **kwargs):
    yield _FakePreflightVault()


@contextmanager
def _raising_guest_vault(role, **kwargs):
    raise GuestVaultError("rw credential store cannot authenticate")
    yield  # pragma: no cover - unreachable, keeps this a generator


# ---------------------------------------------------------------------------
# injection_enabled
# ---------------------------------------------------------------------------


class TestInjectionEnabled:
    def test_false_when_source_flag_false(self, monkeypatch) -> None:
        monkeypatch.delenv("VCENTER_GUEST_INJECT", raising=False)
        assert injection_enabled(False) is False

    def test_true_by_default_when_source_flag_true(self, monkeypatch) -> None:
        monkeypatch.delenv("VCENTER_GUEST_INJECT", raising=False)
        assert injection_enabled(True) is True

    @pytest.mark.parametrize("value", ["false", "0", "no", "off", "FALSE", "Off"])
    def test_env_kill_switch_disables(self, monkeypatch, value: str) -> None:
        monkeypatch.setenv("VCENTER_GUEST_INJECT", value)
        assert injection_enabled(True) is False

    @pytest.mark.parametrize("value", ["true", "1", "yes", "on"])
    def test_env_truthy_values_keep_enabled(self, monkeypatch, value: str) -> None:
        monkeypatch.setenv("VCENTER_GUEST_INJECT", value)
        assert injection_enabled(True) is True

    def test_source_flag_false_short_circuits_before_env_check(self, monkeypatch) -> None:
        monkeypatch.setenv("VCENTER_GUEST_INJECT", "true")
        assert injection_enabled(False) is False


# ---------------------------------------------------------------------------
# guest_username
# ---------------------------------------------------------------------------


class TestGuestUsername:
    def test_defaults_to_devops(self, monkeypatch) -> None:
        monkeypatch.delenv("VCENTER_GUEST_USERNAME", raising=False)
        assert guest_username() == "devops"

    def test_env_override(self, monkeypatch) -> None:
        monkeypatch.setenv("VCENTER_GUEST_USERNAME", "opsuser")
        assert guest_username() == "opsuser"

    def test_empty_string_env_falls_back_to_default(self, monkeypatch) -> None:
        monkeypatch.setenv("VCENTER_GUEST_USERNAME", "")
        assert guest_username() == "devops"


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------


class TestPrepare:
    def test_disabled_returns_empty_plan_and_no_password(self, monkeypatch) -> None:
        monkeypatch.setenv("VCENTER_GUEST_INJECT", "false")
        plan, password = prepare(True, submit=False)
        assert plan == GuestPlan(enabled=False, username="devops", pubkey=None, password_hash=None)
        assert password is None

    def test_disabled_does_not_touch_keys_or_vault(self, monkeypatch) -> None:
        monkeypatch.setenv("VCENTER_GUEST_INJECT", "false")

        def _boom(*a, **k):
            raise AssertionError("should not be called when injection disabled")

        monkeypatch.setattr(inject_mod.keys, "read_public_key", _boom)
        monkeypatch.setattr(inject_mod, "guest_vault", _boom)
        plan, password = prepare(False, submit=True)
        assert plan.enabled is False
        assert password is None

    def test_dry_run_returns_pubkey_only_no_password(self, monkeypatch) -> None:
        monkeypatch.delenv("VCENTER_GUEST_INJECT", raising=False)
        monkeypatch.setattr(inject_mod.keys, "read_public_key", lambda: _FAKE_PUBKEY)

        plan, password = prepare(True, submit=False)
        assert plan.enabled is True
        assert plan.pubkey == _FAKE_PUBKEY
        assert plan.password_hash is None
        assert password is None

    def test_dry_run_does_not_touch_vault(self, monkeypatch) -> None:
        monkeypatch.delenv("VCENTER_GUEST_INJECT", raising=False)
        monkeypatch.setattr(inject_mod.keys, "read_public_key", lambda: _FAKE_PUBKEY)

        def _boom(*a, **k):
            raise AssertionError("dry-run must not touch the vault")

        monkeypatch.setattr(inject_mod, "guest_vault", _boom)
        prepare(True, submit=False)

    def test_submit_mints_password_and_returns_hash(self, monkeypatch) -> None:
        monkeypatch.delenv("VCENTER_GUEST_INJECT", raising=False)
        monkeypatch.setattr(inject_mod.keys, "read_public_key", lambda: _FAKE_PUBKEY)
        monkeypatch.setattr(inject_mod, "guest_vault", _noop_guest_vault)
        monkeypatch.setattr(inject_mod, "generate_password", lambda: "<mint3d-pw>")

        plan, password = prepare(True, submit=True)
        assert plan.enabled is True
        assert plan.pubkey == _FAKE_PUBKEY
        assert plan.password_hash is not None
        assert plan.password_hash.startswith("$6$")
        assert password == "<mint3d-pw>"

    def test_submit_preflights_rw_token_before_minting_password(self, monkeypatch) -> None:
        monkeypatch.delenv("VCENTER_GUEST_INJECT", raising=False)
        monkeypatch.setattr(inject_mod.keys, "read_public_key", lambda: _FAKE_PUBKEY)
        monkeypatch.setattr(inject_mod, "guest_vault", _raising_guest_vault)

        def _boom(*a, **k):
            raise AssertionError("password must not be minted if the store preflight fails")

        monkeypatch.setattr(inject_mod, "generate_password", _boom)

        with pytest.raises(GuestVaultError, match="rw credential store"):
            prepare(True, submit=True)

    @pytest.mark.parametrize(
        "status",
        [
            _bw_status(),
            _bw_status(vault="locked"),
            _bw_status(via=" (via /src)"),
        ],
    )
    def test_submit_preflight_checks_status_then_the_sentinel(self, monkeypatch, status) -> None:
        # The preflight must reach a real toolkit call (bw-find on the sentinel name) to
        # be a genuine auth check. Real GuestVault/guest_vault run; only subprocess.run
        # is mocked. bw-find exit 6 (no match) is the "sentinel absent" outcome.
        monkeypatch.delenv("VCENTER_GUEST_INJECT", raising=False)
        monkeypatch.setattr(inject_mod.keys, "read_public_key", lambda: _FAKE_PUBKEY)
        monkeypatch.setattr(inject_mod, "generate_password", lambda: "<mint3d-pw>")
        calls = _fake_toolkit(monkeypatch, status=status)

        plan, password = prepare(True, submit=True)

        assert [c[0] for c in calls] == ["/fake/bw-status", "/fake/bw-find"]
        assert inject_mod._PREFLIGHT_SENTINEL in calls[1][1]
        assert password == "<mint3d-pw>"
        assert plan.enabled is True

    @pytest.mark.parametrize(
        ("status", "status_rc"),
        [
            (_bw_status(approval="not-approved"), 0),
            (_bw_status(approval="not-approved", via=" (via /src)"), 0),
            (_bw_status(vault="unauthenticated"), 0),
            (_bw_status(vault="unknown"), 0),
            (_bw_status(), 2),
            ("", 0),
            ("vault: unlocked\n", 0),
            ("repo: /src/example-repo approved\n", 0),
            (_bw_status() + "repo: /other not-approved\n", 0),
        ],
    )
    def test_submit_preflight_fails_closed_on_status(self, monkeypatch, status, status_rc) -> None:
        monkeypatch.delenv("VCENTER_GUEST_INJECT", raising=False)
        monkeypatch.setattr(inject_mod.keys, "read_public_key", lambda: _FAKE_PUBKEY)

        def _boom(*a, **k):
            raise AssertionError("password must not be minted if the vault preflight fails")

        monkeypatch.setattr(inject_mod, "generate_password", _boom)
        _fake_toolkit(monkeypatch, status=status, status_rc=status_rc)

        with pytest.raises(GuestVaultError, match="bw-status"):
            prepare(True, submit=True)

    def test_submit_preflight_unrunnable_status_fails(self, monkeypatch) -> None:
        monkeypatch.delenv("VCENTER_GUEST_INJECT", raising=False)
        monkeypatch.setattr(inject_mod.keys, "read_public_key", lambda: _FAKE_PUBKEY)
        monkeypatch.setattr("vcenter.guest.vault.shutil.which", lambda n: f"/fake/{n}")

        def _fake_run(argv, **kwargs):
            raise OSError("exec format error")

        monkeypatch.setattr("vcenter.guest.vault.subprocess.run", _fake_run)

        with pytest.raises(GuestVaultError, match="bw-status could not run"):
            prepare(True, submit=True)

    def test_submit_preflight_real_auth_failure_propagates(self, monkeypatch) -> None:
        # A genuine failure (vault locked, exit 3) at the sentinel lookup must still
        # surface as the real preflight failure -- not be swallowed as "sentinel absent".
        monkeypatch.delenv("VCENTER_GUEST_INJECT", raising=False)
        monkeypatch.setattr(inject_mod.keys, "read_public_key", lambda: _FAKE_PUBKEY)

        def _boom(*a, **k):
            raise AssertionError("password must not be minted if the vault preflight fails")

        monkeypatch.setattr(inject_mod, "generate_password", _boom)
        _fake_toolkit(monkeypatch, status=_bw_status(vault="locked"), find_rc=3)

        with pytest.raises(GuestVaultError, match="unlock the vault"):
            prepare(True, submit=True)

    def test_missing_keypair_raises_file_not_found(self, monkeypatch) -> None:
        monkeypatch.delenv("VCENTER_GUEST_INJECT", raising=False)

        def _raise(*a, **k):
            raise FileNotFoundError("no keypair")

        monkeypatch.setattr(inject_mod.keys, "read_public_key", _raise)
        with pytest.raises(FileNotFoundError):
            prepare(True, submit=False)


# ---------------------------------------------------------------------------
# finalize
# ---------------------------------------------------------------------------


class TestFinalize:
    def test_stores_credential_and_onboards_ssh_when_ip_given(
        self, monkeypatch, tmp_path: Path
    ) -> None:
        store_calls: list[dict] = []
        onboard_calls: list[tuple] = []

        def _fake_store(vm, *, username, password, ip, created_utc):
            store_calls.append(
                {
                    "vm": vm,
                    "username": username,
                    "password": password,
                    "ip": ip,
                    "created_utc": created_utc,
                }
            )

        def _fake_onboard(vm, ip, key_path):
            onboard_calls.append((vm, ip, key_path))
            return tmp_path / "include"

        monkeypatch.setattr(inject_mod, "store_guest_credential", _fake_store)
        monkeypatch.setattr(inject_mod.sshconfig, "onboard_vm", _fake_onboard)
        monkeypatch.setattr(inject_mod.keys, "default_key_path", lambda: tmp_path / "vcenter_vms")

        result = finalize("myvm", username="devops", password="<pw-2>", ip="192.0.2.5")

        assert result == FinalizeResult(
            ssh_ok=True, ssh_error=None, store_ok=True, store_error=None
        )

        assert len(store_calls) == 1
        assert store_calls[0]["vm"] == "myvm"
        assert store_calls[0]["username"] == "devops"
        assert store_calls[0]["password"] == "<pw-2>"
        assert store_calls[0]["ip"] == "192.0.2.5"
        assert store_calls[0]["created_utc"]  # non-empty ISO timestamp

        assert len(onboard_calls) == 1
        assert onboard_calls[0][0] == "myvm"
        assert onboard_calls[0][1] == "192.0.2.5"

    def test_skips_ssh_onboarding_and_warns_when_ip_none(self, monkeypatch, caplog) -> None:
        store_calls: list[dict] = []

        def _fake_store(vm, *, username, password, ip, created_utc):
            store_calls.append({"vm": vm, "ip": ip})

        def _boom_onboard(*a, **k):
            raise AssertionError("must not onboard ssh config when ip is None")

        monkeypatch.setattr(inject_mod, "store_guest_credential", _fake_store)
        monkeypatch.setattr(inject_mod.sshconfig, "onboard_vm", _boom_onboard)

        with caplog.at_level("WARNING"):
            result = finalize("myvm", username="devops", password="<pw-2>", ip=None)

        assert result.ssh_ok is False
        assert result.ssh_error is not None
        assert "<pw-2>" not in result.ssh_error
        assert result.store_ok is True
        assert result.store_error is None

        assert len(store_calls) == 1
        assert store_calls[0]["ip"] is None
        assert any("no IP" in rec.message for rec in caplog.records)

    def test_ssh_failure_does_not_prevent_credential_store(self, monkeypatch, caplog) -> None:
        store_calls: list[dict] = []

        def _fake_store(vm, *, username, password, ip, created_utc):
            store_calls.append({"vm": vm, "ip": ip})

        def _boom_onboard(*a, **k):
            raise RuntimeError("ssh config write failed")

        monkeypatch.setattr(inject_mod, "store_guest_credential", _fake_store)
        monkeypatch.setattr(inject_mod.sshconfig, "onboard_vm", _boom_onboard)

        with caplog.at_level("ERROR"):
            result = finalize("myvm", username="devops", password="<pw-2>", ip="192.0.2.5")

        assert result.ssh_ok is False
        assert result.ssh_error is not None
        assert "ssh config write failed" in result.ssh_error
        assert "<pw-2>" not in result.ssh_error
        assert result.store_ok is True
        assert result.store_error is None

        assert len(store_calls) == 1
        assert store_calls[0]["ip"] == "192.0.2.5"
        assert any("SSH config onboarding failed" in rec.message for rec in caplog.records)

    def test_store_failure_does_not_propagate_after_ssh_succeeds(
        self, monkeypatch, caplog, tmp_path: Path
    ) -> None:
        onboard_calls: list[tuple] = []

        def _fake_onboard(vm, ip, key_path):
            onboard_calls.append((vm, ip, key_path))
            return tmp_path / "include"

        def _boom_store(*a, **k):
            raise RuntimeError("store unreachable")

        monkeypatch.setattr(inject_mod, "store_guest_credential", _boom_store)
        monkeypatch.setattr(inject_mod.sshconfig, "onboard_vm", _fake_onboard)
        monkeypatch.setattr(inject_mod.keys, "default_key_path", lambda: tmp_path / "vcenter_vms")

        with caplog.at_level("ERROR"):
            result = finalize("myvm", username="devops", password="<pw-2>", ip="192.0.2.5")

        assert result.ssh_ok is True
        assert result.ssh_error is None
        assert result.store_ok is False
        assert result.store_error is not None
        assert "store unreachable" in result.store_error
        assert "<pw-2>" not in result.store_error

        assert len(onboard_calls) == 1
        assert any("Bitwarden credential store failed" in rec.message for rec in caplog.records)

    def test_skip_store_never_calls_store(self, monkeypatch, tmp_path: Path) -> None:
        onboard_calls: list[tuple] = []

        def _fake_onboard(vm, ip, key_path):
            onboard_calls.append((vm, ip, key_path))
            return tmp_path / "include"

        def _boom_store(*a, **k):
            raise AssertionError("store_guest_credential must not be called when skip_store=True")

        monkeypatch.setattr(inject_mod, "store_guest_credential", _boom_store)
        monkeypatch.setattr(inject_mod.sshconfig, "onboard_vm", _fake_onboard)
        monkeypatch.setattr(inject_mod.keys, "default_key_path", lambda: tmp_path / "vcenter_vms")

        result = finalize(
            "myvm", username="devops", password="<pw-2>", ip="192.0.2.5", skip_store=True
        )

        assert result == FinalizeResult(
            ssh_ok=True, ssh_error=None, store_ok=False, store_error=None
        )

        assert len(onboard_calls) == 1


def test_host_key_verified_after_reprovision(monkeypatch, tmp_path: Path) -> None:
    """finalize() drops the previous VM's host key for a re-used address."""
    order: list[tuple[str, str]] = []
    monkeypatch.setattr(
        inject_mod.sshconfig, "evict_stale_host_key", lambda ip: order.append(("evict", ip))
    )
    monkeypatch.setattr(
        inject_mod.sshconfig,
        "onboard_vm",
        lambda vm, ip, key_path: order.append(("onboard", ip)) or tmp_path / "include",
    )
    result = inject_mod.finalize(
        "v", username="devops", password="x", ip="192.0.2.9", skip_store=True
    )
    assert result.ssh_ok is True
    assert order == [("evict", "192.0.2.9"), ("onboard", "192.0.2.9")]


class TestGeneratePassword:
    def test_default_and_custom_length(self) -> None:
        assert len(inject_mod.generate_password()) == inject_mod._PASSWORD_LENGTH
        assert len(inject_mod.generate_password(length=32)) == 32

    def test_uses_only_the_safe_alphabet(self) -> None:
        assert set(inject_mod.generate_password(length=500)) <= set(inject_mod._PASSWORD_ALPHABET)
        assert not set("0OlI1 \t") & set(inject_mod._PASSWORD_ALPHABET)

    def test_two_calls_differ(self) -> None:
        assert inject_mod.generate_password() != inject_mod.generate_password()
