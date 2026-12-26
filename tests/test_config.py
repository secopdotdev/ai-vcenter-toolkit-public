from pathlib import Path

import pytest
from pydantic import ValidationError

from vcenter.config import load_settings

# Point env_file at a path that does not exist so no real .env is read;
# the autouse clean_vcenter_env fixture (conftest.py) strips real VCENTER_* vars.
NO_ENV = "does-not-exist.env"


def test_minimal_settings(monkeypatch):
    monkeypatch.setenv("VCENTER_HOST", "vcenter.example.com")
    monkeypatch.setenv("VCENTER_USER", "administrator@vsphere.local")
    settings = load_settings(env_file=NO_ENV)
    assert settings.host == "vcenter.example.com"
    assert settings.user == "administrator@vsphere.local"
    assert settings.port == 443
    assert settings.tls_ca_file is None
    assert settings.tls_insecure is False


def test_missing_host_raises(monkeypatch):
    monkeypatch.setenv("VCENTER_USER", "u")
    with pytest.raises(ValidationError, match="host"):
        load_settings(env_file=NO_ENV)


def test_missing_user_raises(monkeypatch):
    monkeypatch.setenv("VCENTER_HOST", "h")
    with pytest.raises(ValidationError, match="user"):
        load_settings(env_file=NO_ENV)


def test_tls_insecure_truthy(monkeypatch):
    monkeypatch.setenv("VCENTER_HOST", "h")
    monkeypatch.setenv("VCENTER_USER", "u")
    monkeypatch.setenv("VCENTER_TLS_INSECURE", "TRUE")
    assert load_settings(env_file=NO_ENV).tls_insecure is True


def test_empty_ca_file_becomes_none(monkeypatch):
    monkeypatch.setenv("VCENTER_HOST", "h")
    monkeypatch.setenv("VCENTER_USER", "u")
    monkeypatch.setenv("VCENTER_TLS_CA_FILE", "")
    assert load_settings(env_file=NO_ENV).tls_ca_file is None


def test_tls_ca_file_and_port(monkeypatch):
    monkeypatch.setenv("VCENTER_HOST", "h")
    monkeypatch.setenv("VCENTER_USER", "u")
    monkeypatch.setenv("VCENTER_PORT", "8443")
    monkeypatch.setenv("VCENTER_TLS_CA_FILE", "C:\\certs\\vc.pem")
    s = load_settings(env_file=NO_ENV)
    assert s.port == 8443
    assert s.tls_ca_file == "C:\\certs\\vc.pem"


def test_backup_location_defaults_none(monkeypatch):
    monkeypatch.setenv("VCENTER_HOST", "h")
    monkeypatch.setenv("VCENTER_USER", "u")
    s = load_settings(env_file=NO_ENV)
    assert s.backup_location is None
    assert s.backup_location_type is None


def test_backup_location_from_env(monkeypatch):
    monkeypatch.setenv("VCENTER_HOST", "h")
    monkeypatch.setenv("VCENTER_USER", "u")
    monkeypatch.setenv("VCENTER_BACKUP_LOCATION", "sftp://backup.lan/vcsa")
    monkeypatch.setenv("VCENTER_BACKUP_LOCATION_TYPE", "SFTP")
    s = load_settings(env_file=NO_ENV)
    assert s.backup_location == "sftp://backup.lan/vcsa"
    assert s.backup_location_type == "SFTP"


def test_backup_location_empty_becomes_none(monkeypatch):
    monkeypatch.setenv("VCENTER_HOST", "h")
    monkeypatch.setenv("VCENTER_USER", "u")
    monkeypatch.setenv("VCENTER_BACKUP_LOCATION", "")
    monkeypatch.setenv("VCENTER_BACKUP_LOCATION_TYPE", "")
    s = load_settings(env_file=NO_ENV)
    assert s.backup_location is None
    assert s.backup_location_type is None


# --- default .env resolution: bounded to the git checkout (a worktree also checks the main one) ---


def _env_file(path, host: str, user: str = "u") -> None:
    path.write_text(f"VCENTER_HOST={host}\nVCENTER_USER={user}\n", encoding="utf-8")


def _fake_repo(root: Path) -> Path:
    """A checkout root: a directory holding a ``.git`` directory."""
    (root / ".git").mkdir(parents=True)
    return root


def _fake_linked_worktree(main: Path, worktree: Path) -> None:
    """A main checkout with a linked worktree, laid out as ``git worktree add`` writes it."""
    admin = main / ".git" / "worktrees" / worktree.name
    admin.mkdir(parents=True)
    (admin / "commondir").write_text("../..\n", encoding="utf-8")
    (admin / "gitdir").write_text(f"{worktree / '.git'}\n", encoding="utf-8")
    worktree.mkdir(parents=True)
    (worktree / ".git").write_text(f"gitdir: {admin}\n", encoding="utf-8")


def test_default_env_file_found_in_a_parent_of_the_cwd_within_the_repo(monkeypatch, tmp_path):
    repo = _fake_repo(tmp_path / "repo")
    _env_file(repo / ".env", "repo-host")
    nested = repo / "pkg" / "sub"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    assert load_settings().host == "repo-host"


def test_default_env_file_nearest_wins(monkeypatch, tmp_path):
    repo = _fake_repo(tmp_path / "repo")
    _env_file(repo / ".env", "repo-host")
    nested = repo / "sub"
    nested.mkdir()
    _env_file(nested / ".env", "near-host")
    monkeypatch.chdir(nested)
    assert load_settings().host == "near-host"


def test_env_file_above_the_repo_root_is_not_used(monkeypatch, tmp_path):
    _env_file(tmp_path / ".env", "above-host")
    repo = _fake_repo(tmp_path / "repo")
    nested = repo / "sub"
    nested.mkdir()
    monkeypatch.chdir(nested)
    with pytest.raises(ValidationError, match="host"):
        load_settings()


def test_env_file_above_a_worktree_file_marker_is_not_used(monkeypatch, tmp_path):
    # a ``.git`` that is a plain file (submodule / linked worktree without commondir) also bounds
    _env_file(tmp_path / ".env", "above-host")
    root = tmp_path / "sub-checkout"
    root.mkdir()
    (root / ".git").write_text("gitdir: ../elsewhere\n", encoding="utf-8")
    monkeypatch.chdir(root)
    with pytest.raises(ValidationError, match="host"):
        load_settings()


def test_no_repo_means_only_the_cwd_is_checked(monkeypatch, tmp_path):
    _env_file(tmp_path / ".env", "parent-host")
    nested = tmp_path / "sub"
    nested.mkdir()
    monkeypatch.chdir(nested)
    with pytest.raises(ValidationError, match="host"):
        load_settings()
    _env_file(nested / ".env", "cwd-host")
    assert load_settings().host == "cwd-host"


def test_linked_worktree_finds_the_main_checkout_env_and_nothing_above(monkeypatch, tmp_path):
    main = _fake_repo(tmp_path / "main")
    worktree = tmp_path / "main" / "worktrees" / "feat"
    _fake_linked_worktree(main, worktree)
    nested = worktree / "pkg"
    nested.mkdir()
    monkeypatch.chdir(nested)
    _env_file(tmp_path / ".env", "above-main-host")
    with pytest.raises(ValidationError, match="host"):
        load_settings()
    _env_file(main / ".env", "main-host")
    assert load_settings().host == "main-host"


def test_linked_worktree_own_env_beats_the_main_checkout(monkeypatch, tmp_path):
    main = _fake_repo(tmp_path / "main")
    worktree = tmp_path / "main" / "worktrees" / "feat"
    _fake_linked_worktree(main, worktree)
    _env_file(main / ".env", "main-host")
    _env_file(worktree / ".env", "worktree-host")
    monkeypatch.chdir(worktree)
    assert load_settings().host == "worktree-host"


def test_linked_worktree_outside_the_main_tree_still_checks_exactly_the_main_root(
    monkeypatch, tmp_path
):
    main = _fake_repo(tmp_path / "elsewhere" / "main")
    worktree = tmp_path / "wt" / "feat"
    _fake_linked_worktree(main, worktree)
    _env_file(tmp_path / ".env", "above-host")
    _env_file(tmp_path / "elsewhere" / ".env", "main-parent-host")
    monkeypatch.chdir(worktree)
    with pytest.raises(ValidationError, match="host"):
        load_settings()
    _env_file(main / ".env", "main-host")
    assert load_settings().host == "main-host"


def test_explicit_env_file_path_is_unchanged(monkeypatch, tmp_path):
    repo = _fake_repo(tmp_path / "repo")
    _env_file(repo / ".env", "repo-host")
    other = tmp_path / "other.env"
    _env_file(other, "explicit-host")
    nested = repo / "sub"
    nested.mkdir()
    monkeypatch.chdir(nested)
    assert load_settings(env_file=str(other)).host == "explicit-host"
    assert load_settings(env_file=other).host == "explicit-host"


def test_explicit_missing_env_file_does_not_walk_up(monkeypatch, tmp_path):
    repo = _fake_repo(tmp_path / "repo")
    _env_file(repo / ".env", "repo-host")
    nested = repo / "sub"
    nested.mkdir()
    monkeypatch.chdir(nested)
    with pytest.raises(ValidationError, match="host"):
        load_settings(env_file="does-not-exist.env")


def test_explicit_relative_env_file_is_not_searched_upward(monkeypatch, tmp_path):
    # a custom name that exists in a PARENT must not be found from a nested cwd
    repo = _fake_repo(tmp_path / "repo")
    _env_file(repo / "custom.env", "parent-host")
    nested = repo / "sub"
    nested.mkdir()
    monkeypatch.chdir(nested)
    with pytest.raises(ValidationError, match="host"):
        load_settings(env_file="custom.env")
    _env_file(nested / "custom.env", "cwd-host")  # relative to the cwd, exactly as given
    assert load_settings(env_file="custom.env").host == "cwd-host"


def test_no_env_file_found_behaves_as_before(monkeypatch, tmp_path):
    monkeypatch.chdir(_fake_repo(tmp_path / "repo"))  # no .env anywhere
    with pytest.raises(ValidationError, match="host"):
        load_settings()
    monkeypatch.setenv("VCENTER_HOST", "env-host")
    monkeypatch.setenv("VCENTER_USER", "env-user")
    assert load_settings().host == "env-host"  # environment variables still work


# --- suite isolation from the operator's real .env (tests/conftest.py guard) -------------------


def test_conftest_guard_hides_and_flags_an_env_file_outside_pytest_tmp(
    no_default_env_file_outside_pytest_tmp,
):
    import tempfile

    import vcenter.config as config

    with tempfile.TemporaryDirectory() as outside:  # not under pytest's base temp dir
        (Path(outside) / ".git").mkdir()
        _env_file(Path(outside) / ".env", "outside-host")
        # the guard hides it from the caller (so the sentinel value is never loaded) ...
        assert config._find_env_file(start=Path(outside)) is None
    # ... and records it, which would fail the test at teardown: clear it so this one passes.
    assert no_default_env_file_outside_pytest_tmp == [".env"]
    no_default_env_file_outside_pytest_tmp.clear()
