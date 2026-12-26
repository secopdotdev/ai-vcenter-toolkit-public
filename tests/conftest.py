import functools
import os
import tempfile
from pathlib import Path

import dotenv.main
import pytest

import vcenter.config
import vcenter.guest.keys

# Stripped by prefix so a new variable needs no edit here.
ENV_PREFIXES = ("VCENTER_", "ESXI_", "XDG_")


@pytest.fixture(autouse=True)
def clean_vcenter_env(monkeypatch, tmp_path, tmp_path_factory):
    """Hermetic env for every test.

    Four leak sources are closed:
      0. ``HOME`` is a fresh temp dir, so nothing reads or writes the real one.
      1. Real process env vars with an ``ENV_PREFIXES`` prefix are stripped.
      2. A developer's on-disk ``.env`` is hidden by running each test from an
         empty temp dir. Pydantic ``BaseSettings`` resolves ``env_file=".env"``
         relative to CWD at construction time, so ``monkeypatch.delenv`` alone
         (which only touches ``os.environ``) cannot stop a real ``.env`` from
         bleeding ``VCENTER_TLS_INSECURE=true`` into ``Settings(...)`` builds.
      3. ``python-dotenv``'s ``find_dotenv()`` (invoked internally by any bare
         ``load_dotenv()`` call in code under test, e.g.
         ``vcenter/provision/__main__.py``'s ``_main()``) is trace-sensitive:
         its own ``_is_debugger(): return sys.gettrace() is not None`` check
         decides whether it resolves relative to ``os.getcwd()`` or instead
         frame-walks UP from the *calling module's own file location* on
         disk, ignoring CWD entirely. Under a normal ``pytest -q`` run
         ``sys.gettrace()`` is ``None``, so the chdir in leak-source #2 does
         **nothing** to stop ``find_dotenv()`` from walking back up to the
         real repo-root ``.env`` and leaking real production
         ``VCENTER_HOST``/``VCENTER_USER``/credentials into
         ``os.environ`` before ``Settings()`` ever runs. This only
         accidentally self-corrects when something else (e.g.
         ``coverage.py`` under ``--cov``) happens to leave a trace function
         installed, flipping ``sys.gettrace()`` non-``None`` and forcing the
         CWD-anchored branch — that is a coincidence of run mode, not a
         deliberate control, so it is neutralized unconditionally here:
         ``dotenv.main.find_dotenv`` is monkeypatched to always force
         ``usecwd=True``, independent of ``sys.gettrace()`` state, so a bare
         ``load_dotenv()`` call anywhere in code under test resolves
         relative to the already-chdir'd (empty) ``tmp_path`` every time.
    """
    for var in [name for name in os.environ if name.startswith(ENV_PREFIXES)]:
        monkeypatch.delenv(var)
    # Not inside tmp_path: tests assert that tmp_path stays empty.
    home = Path(tempfile.mkdtemp(prefix="home-", dir=tmp_path_factory.getbasetemp()))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # Windows Path.home()
    # Computed from the real HOME at import time, so the variable alone does not move it.
    monkeypatch.setattr(vcenter.guest.keys, "DEFAULT_KEY_PATH", home / ".ssh" / "vcenter_vms")
    # Guest injection defaults ON in production; force it OFF for tests so provisioning
    # tests don't hit the operator's real ~/.ssh/vcenter_vms.pub. Tests that exercise
    # injection set VCENTER_GUEST_INJECT=true (and monkeypatch the guest collaborators).
    monkeypatch.setenv("VCENTER_GUEST_INJECT", "false")
    monkeypatch.chdir(tmp_path)
    force_usecwd_find_dotenv = functools.partial(dotenv.main.find_dotenv, usecwd=True)
    monkeypatch.setattr(dotenv.main, "find_dotenv", force_usecwd_find_dotenv)
    yield


@pytest.fixture(autouse=True)
def no_default_env_file_outside_pytest_tmp(monkeypatch, tmp_path_factory):
    """``load_settings()``'s default lookup must never resolve an env file outside pytest's tmp.

    ``vcenter.config._find_env_file`` is bounded to the git checkout (and, from a linked worktree,
    the main checkout's root), which is exactly where the operator's real ``.env`` lives. The
    ``clean_vcenter_env`` chdir to ``tmp_path`` already keeps the lookup away from it; this
    fixture makes that a checked property: a lookup that resolves a file outside the pytest base
    temp dir is hidden from the code under test (returns ``None``, the real file is never loaded)
    and fails the test at teardown.
    """
    real = vcenter.config._find_env_file
    base = tmp_path_factory.getbasetemp().resolve()
    leaked: list[str] = []

    def guarded(*args: object, **kwargs: object) -> Path | None:
        found = real(*args, **kwargs)  # type: ignore[arg-type]
        if found is not None and not found.resolve().is_relative_to(base):
            leaked.append(found.name)  # the name only; the path and contents stay unprinted
            return None
        return found

    monkeypatch.setattr(vcenter.config, "_find_env_file", guarded)
    yield leaked
    assert not leaked, "load_settings() default lookup found an env file outside the pytest tmp"


@pytest.fixture
def library_safety_config(monkeypatch, tmp_path_factory):
    """Allow the fake VM names of tests that submit through the library functions.

    destroy/power/reconfigure/migrate/grow refuse a submit without a safety config.
    """
    path = tmp_path_factory.mktemp("library-safety") / "vm-safety.yaml"
    path.write_text(
        'version: 1\nvalidation_test_patterns: ["*vm*", "v", "web*", "*test*"]\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("VCENTER_SAFETY_CONFIG", str(path))
    return path
