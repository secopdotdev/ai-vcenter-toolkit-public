"""Tests for vcenter.guest.vault — Bitwarden-backed per-VM guest credential store.

Only ``subprocess.run`` is mocked (the boundary to the bw-* toolkit CLIs).
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Any

import pytest

from vcenter.guest import vault as vault_mod
from vcenter.guest.vault import (
    ITEM_PREFIX,
    GuestVault,
    GuestVaultError,
    guest_vault,
    item_name,
    item_ref,
    store_guest_credential,
)

DATA = {"username": "devops", "password": "<pw-4>", "created_utc": "2026-11-21T00:00:00Z"}


class FakeBw:
    """Scripted stand-in for subprocess.run; records every call."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], str | None]] = []
        self.find_ids: list[str] = []
        self.find_name = "toolkit-guest: web1"
        self.usable = True
        self.has_notes = True
        self.find_script: list[list[dict[str, Any]]] = []  # per-call override of bw-find
        self.exit_for: dict[str, int] = {}
        self.fields = {
            "username": "devops",
            "password": "<pw-4>",
            "notes": json.dumps({"created_utc": "2026-11-21T00:00:00Z"}),
        }

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        tool = Path(argv[0]).name
        self.calls.append((argv, kwargs.get("input")))
        code = self.exit_for.get(tool, 0)
        if tool == "bw-find":
            if code == 0 and not self.find_ids:
                code = 6
            recs = [
                {
                    "id": i,
                    "name": self.find_name,
                    "usable": self.usable,
                    "has_notes": self.has_notes,
                }
                for i in self.find_ids
            ]
            if self.find_script:
                recs = self.find_script.pop(0)
                code = 0 if recs else 6
            out = json.dumps(recs)
            return subprocess.CompletedProcess(argv, code, out if code == 0 else "", "")
        if tool == "bw-run":
            if code != 0:
                return subprocess.CompletedProcess(argv, 125, "", f"x (before run; code {code})")
            ref = argv[argv.index("-e") + 1]
            return subprocess.CompletedProcess(argv, 0, self.fields[ref.rsplit("/", 1)[1]], "")
        if tool == "bw-create" and code == 0:
            self.find_ids = ["new-id"]  # the created item is findable afterwards
            self.find_name = "toolkit-guest: web1"
        return subprocess.CompletedProcess(argv, code, "", "")

    def tools(self) -> list[str]:
        return [Path(a[0]).name for a, _ in self.calls]


@pytest.fixture
def bw(monkeypatch: pytest.MonkeyPatch) -> FakeBw:
    fake = FakeBw()
    monkeypatch.setattr("vcenter.guest.vault.subprocess.run", fake)
    monkeypatch.setattr("vcenter.guest.vault.shutil.which", lambda n: f"/fake/{n}")
    return fake


def test_put_creates_item_then_sets_password_on_stdin(bw: FakeBw) -> None:
    GuestVault().put("web1", DATA)

    assert bw.tools() == ["bw-find", "bw-create", "bw-find", "bw-set"]
    create_argv, create_in = bw.calls[1]
    assert create_argv[1:] == ["toolkit-guest: web1", "--username", "devops", "--note-stdin"]
    assert json.loads(create_in or "") == {"created_utc": "2026-11-21T00:00:00Z"}
    set_argv, set_in = bw.calls[3]
    assert set_argv[1:] == ["new-id", "password", "--stdin"]
    assert set_in == "<pw-4>"
    assert all("<pw-4>" not in a for argv, _ in bw.calls for a in argv)


def test_put_existing_item_updates_password_only(bw: FakeBw) -> None:
    bw.find_ids = ["id-1"]
    GuestVault().put("web1", DATA)

    assert "bw-create" not in bw.tools()
    # bw-set runs against the resolved UUID, never the name
    sets = [a for a, _ in bw.calls if Path(a[0]).name == "bw-set"]
    assert [a[1:3] for a in sets] == [["id-1", "notes"], ["id-1", "password"]]
    assert bw.calls[-1][1] == "<pw-4>"


def test_put_ambiguous_match_raises(bw: FakeBw) -> None:
    bw.find_ids = ["id-1", "id-2"]
    with pytest.raises(GuestVaultError, match="ambiguous"):
        GuestVault().put("web1", DATA)
    assert bw.tools() == ["bw-find"]


def test_put_ignores_fuzzy_non_exact_matches(bw: FakeBw) -> None:
    bw.find_ids = ["id-1"]
    bw.find_name = "toolkit-guest: web10"
    GuestVault().put("web1", DATA)
    assert "bw-create" in bw.tools()


def test_get_round_trips_put_shape(bw: FakeBw) -> None:
    bw.find_ids = ["id-1"]
    assert GuestVault().get("web1") == DATA
    runs = [a for a, _ in bw.calls if Path(a[0]).name == "bw-run"]
    assert len(runs) == 3
    assert all("--no-mask" in a and a[a.index("-e") + 1].startswith("V=bw://id-1/") for a in runs)


def test_get_empty_notes_gives_username_password_only(bw: FakeBw) -> None:
    # Real contract: bw-find says has_notes false and bw-run exits 125 with code 6 on an
    # empty field, so notes must not be read at all.
    bw.find_ids = ["id-1"]
    bw.has_notes = False
    bw.fields["notes"] = ""
    assert GuestVault().get("web1") == {"username": "devops", "password": "<pw-4>"}
    runs = [a for a, _ in bw.calls if Path(a[0]).name == "bw-run"]
    assert len(runs) == 2
    assert not any(a[a.index("-e") + 1].endswith("/notes") for a in runs)


@pytest.mark.parametrize("notes", ["not json", "[1]"])
def test_get_bad_notes_raises(bw: FakeBw, notes: str) -> None:
    bw.find_ids = ["id-1"]
    bw.fields["notes"] = notes
    with pytest.raises(GuestVaultError, match="notes") as ei:
        GuestVault().get("web1")
    assert "<pw-4>" not in str(ei.value)
    assert notes not in str(ei.value)


def test_get_missing_vm_message_is_exact(bw: FakeBw) -> None:
    with pytest.raises(GuestVaultError) as ei:
        GuestVault().get("web1")
    assert str(ei.value) == "No guest credential stored for VM 'web1'."


def test_get_field_exit_6_says_item_exists_field_empty(bw: FakeBw) -> None:
    bw.find_ids = ["id-1"]
    bw.exit_for["bw-run"] = 6
    with pytest.raises(GuestVaultError) as ei:
        GuestVault().get("web1")
    assert str(ei.value) == (
        "Bitwarden item for VM 'web1' exists but field 'username' is empty or missing."
    )
    assert "No guest credential" not in str(ei.value)


def test_unusable_item_is_distinct_from_missing(bw: FakeBw) -> None:
    bw.find_ids = ["id-1"]
    bw.usable = False
    for call in (lambda: GuestVault().get("web1"), lambda: GuestVault().put("web1", DATA)):
        with pytest.raises(GuestVaultError, match="exists but is not usable") as ei:
            call()
        assert "outside folder vm-guests or re-prompt on" in str(ei.value)
        assert "No guest credential" not in str(ei.value)
        assert "<pw-4>" not in str(ei.value)
    assert "bw-create" not in bw.tools()
    assert "bw-set" not in bw.tools()


def test_usable_item_chosen_over_unusable_twin(bw: FakeBw) -> None:
    bw.find_script = [
        [
            {"id": "bad", "name": "toolkit-guest: web1", "usable": False, "has_notes": True},
            {"id": "good", "name": "toolkit-guest: web1", "usable": True, "has_notes": True},
        ]
    ]
    GuestVault().put("web1", DATA)
    sets = [a for a, _ in bw.calls if Path(a[0]).name == "bw-set"]
    assert all(a[1] == "good" for a in sets)


def test_put_create_exit_5_race_updates_existing_item(bw: FakeBw) -> None:
    bw.find_script = [
        [],
        [{"id": "id-9", "name": "toolkit-guest: web1", "usable": True, "has_notes": True}],
    ]
    bw.exit_for["bw-create"] = 5
    GuestVault().put("web1", DATA)
    sets = [a for a, _ in bw.calls if Path(a[0]).name == "bw-set"]
    assert [a[1:3] for a in sets] == [["id-9", "notes"], ["id-9", "password"]]


def test_put_create_exit_5_with_unusable_twin_is_accurate(bw: FakeBw) -> None:
    bw.find_script = [
        [],
        [{"id": "id-9", "name": "toolkit-guest: web1", "usable": False, "has_notes": True}],
    ]
    bw.exit_for["bw-create"] = 5
    with pytest.raises(GuestVaultError, match="exists but is not usable"):
        GuestVault().put("web1", DATA)


def test_put_create_exit_5_nothing_found_is_policy_refusal(bw: FakeBw) -> None:
    bw.find_script = [[], []]
    bw.exit_for["bw-create"] = 5
    with pytest.raises(GuestVaultError, match="refused by policy") as ei:
        GuestVault().put("web1", DATA)
    assert "approve this repo" in str(ei.value)


def test_put_duplicate_appearing_after_create_is_ambiguous(bw: FakeBw) -> None:
    twin = [
        {"id": f"id-{n}", "name": "toolkit-guest: web1", "usable": True, "has_notes": True}
        for n in (1, 2)
    ]
    bw.find_script = [[], twin]
    with pytest.raises(GuestVaultError, match="ambiguous"):
        GuestVault().put("web1", DATA)


def test_put_item_vanishing_before_bw_set_is_not_reported_as_missing_vm(bw: FakeBw) -> None:
    bw.find_ids = ["id-1"]
    bw.exit_for["bw-set"] = 6
    with pytest.raises(GuestVaultError, match="removed or became ambiguous") as ei:
        GuestVault().put("web1", DATA)
    assert "No guest credential" not in str(ei.value)


def test_put_exit_5_message_is_policy_not_only_approve(bw: FakeBw) -> None:
    bw.find_ids = ["id-1"]
    bw.exit_for["bw-set"] = 5
    with pytest.raises(GuestVaultError) as ei:
        GuestVault().put("web1", DATA)
    msg = str(ei.value)
    assert "refused by policy" in msg
    for part in ("repo not approved", "outside folder vm-guests", "re-prompt on", "empty value"):
        assert part in msg


@pytest.mark.parametrize(
    ("code", "remedy"),
    [(3, "unlock the vault"), (4, "log in to the vault"), (5, "approve this repo")],
)
def test_locked_vault_names_exit_and_remedy(bw: FakeBw, code: int, remedy: str) -> None:
    bw.exit_for["bw-find"] = code
    with pytest.raises(GuestVaultError) as ei:
        GuestVault().put("web1", DATA)
    assert f"exit {code}" in str(ei.value)
    assert remedy in str(ei.value)
    assert "<pw-4>" not in str(ei.value)


def test_no_raise_path_leaks_password(bw: FakeBw) -> None:
    bw.find_ids = ["id-1"]
    for tool in ("bw-set", "bw-find"):
        for code in (3, 4, 5, 6, 70):
            bw.exit_for = {tool: code}
            for call in (lambda: GuestVault().put("web1", DATA), lambda: GuestVault().get("web1")):
                try:
                    call()
                except GuestVaultError as exc:  # some tool/code pairs succeed; that is fine
                    assert "<pw-4>" not in str(exc)
                    assert "<pw-4>" not in repr(exc)


def test_failure_in_each_write_step_raises(bw: FakeBw) -> None:
    for tool in ("bw-create", "bw-set"):
        bw.exit_for = {tool: 70}
        with pytest.raises(GuestVaultError, match="exit 70"):
            GuestVault().put("web1", DATA)
        bw.find_script = []
    bw.find_ids = ["id-1"]
    with pytest.raises(GuestVaultError, match="exit 70"):
        GuestVault().put("web1", DATA)  # existing item: notes update fails


def test_find_other_failure_and_garbage_output(bw: FakeBw, monkeypatch: pytest.MonkeyPatch) -> None:
    bw.exit_for["bw-find"] = 70
    with pytest.raises(GuestVaultError, match="exit 70"):
        GuestVault().get("web1")

    def garbage(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 0, "not json", "")

    monkeypatch.setattr("vcenter.guest.vault.subprocess.run", garbage)
    with pytest.raises(GuestVaultError, match="unparseable"):
        GuestVault().get("web1")


def test_delete_logs_and_does_not_raise(bw: FakeBw, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        GuestVault().delete("web1")
    assert bw.calls == []
    assert "toolkit-guest: web1" in caplog.text


def test_item_name_with_pipe_and_space() -> None:
    assert ITEM_PREFIX == "toolkit-guest: "
    assert item_name("a b|c") == "toolkit-guest: a b|c"
    assert item_ref(item_name("a b|c"), "password") == "bw://toolkit-guest: a b|c/password"


def test_secret_never_logged(bw: FakeBw, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG):
        GuestVault().put("web1", DATA)
        bw.find_ids = ["id-1"]
        GuestVault().get("web1")
    assert "<pw-4>" not in caplog.text


def test_guest_vault_context_and_store_helper(bw: FakeBw) -> None:
    with guest_vault("ro") as v:
        assert isinstance(v, GuestVault)
    store_guest_credential(
        "web1",
        username="devops",
        password="<pw-4>",
        ip="192.0.2.5",
        created_utc="2026-11-21T00:00:00Z",
    )
    assert json.loads(bw.calls[1][1] or "") == {
        "created_utc": "2026-11-21T00:00:00Z",
        "ip": "192.0.2.5",
    }


def test_tool_fallback_and_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("vcenter.guest.vault.shutil.which", lambda n: None)
    monkeypatch.delenv("VCENTER_BW_BIN_DIR", raising=False)
    with pytest.raises(GuestVaultError, match="not found"):
        vault_mod._tool("bw-find")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    monkeypatch.setenv("VCENTER_BW_BIN_DIR", str(bindir))
    (bindir / "bw-find").write_text("")
    assert vault_mod._tool("bw-find") == str(bindir / "bw-find")


def test_timeout_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(argv: list[str], **kw: Any) -> None:
        raise subprocess.TimeoutExpired(argv, 1)

    monkeypatch.setattr("vcenter.guest.vault.subprocess.run", boom)
    monkeypatch.setattr("vcenter.guest.vault.shutil.which", lambda n: f"/fake/{n}")
    with pytest.raises(GuestVaultError, match="timed out"):
        GuestVault().get("web1")


def test_oserror_from_the_tool_is_a_vault_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(argv: list[str], **kw: Any) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("vcenter.guest.vault.subprocess.run", boom)
    monkeypatch.setattr("vcenter.guest.vault.shutil.which", lambda n: f"/fake/{n}")
    with pytest.raises(GuestVaultError, match="could not run"):
        GuestVault().get("web1")


_HEAD = "vault: unlocked\nlast-sync: now\nunlocked-until: later\nenrolled: yes\n"


def _status(monkeypatch: pytest.MonkeyPatch, stdout: str) -> None:
    def run(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(argv, 0, stdout, "")

    monkeypatch.setattr("vcenter.guest.vault.subprocess.run", run)
    monkeypatch.setattr("vcenter.guest.vault.shutil.which", lambda n: f"/fake/{n}")


@pytest.mark.parametrize(
    "repo",
    ["repo: /x approved", "repo: /x approved (via /main)"],
)
def test_check_ready_accepts_approved_status(monkeypatch: pytest.MonkeyPatch, repo: str) -> None:
    _status(monkeypatch, f"{_HEAD}{repo}\n")
    GuestVault().check_ready()


@pytest.mark.parametrize(
    "path",
    [
        "/x approved\n-rest",
        "/x approved\r-rest",
        "/x approved\r\n-rest",
        "/x approved\x0b-rest",
        "/x approved\x0c-rest",
        "/x approved\x1c-rest",
        "/x approved\x85-rest",
        "/x approved\u2028-rest",
        "/x approved\u2029-rest",
        "/x approved\nrepo: y",
        "/x approved\nenrolled: y",
        "/x approved\nvault: locked",
        "/x approved (via q",
        "/x\u2028y",
    ],
)
def test_check_ready_rejects_crafted_directory_names(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    suffix = " not-approved (via /main)" if path.endswith("(via q") else " not-approved"
    if path == "/x\u2028y":
        suffix = " approved"
    _status(monkeypatch, f"{_HEAD}repo: {path}{suffix}\n")
    with pytest.raises(GuestVaultError):
        GuestVault().check_ready()


@pytest.mark.parametrize(
    "stdout",
    [
        # repo line not last, with no earlier enrolled line to duplicate
        "vault: unlocked\nrepo: /x approved\nenrolled: y not-approved\n",
        # a known line twice
        f"{_HEAD}enrolled: yes\nrepo: /x approved\n",
        # an unknown line
        f"noise\n{_HEAD}repo: /x approved\n",
        f"{_HEAD}repo: /x approved\n\n",
    ],
)
def test_check_ready_rejects_unexpected_layout(
    monkeypatch: pytest.MonkeyPatch, stdout: str
) -> None:
    _status(monkeypatch, stdout)
    with pytest.raises(GuestVaultError):
        GuestVault().check_ready()


def test_undecodable_output_is_a_vault_error_without_the_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(argv: list[str], **kw: Any) -> None:
        raise UnicodeDecodeError("utf-8", b"<pw-4>\xff", 6, 7, "invalid start byte")

    monkeypatch.setattr("vcenter.guest.vault.subprocess.run", boom)
    monkeypatch.setattr("vcenter.guest.vault.shutil.which", lambda n: f"/fake/{n}")
    with pytest.raises(GuestVaultError, match="not valid text") as caught:
        GuestVault().get("web1")
    assert "<pw-4>" not in str(caught.value)
    assert "0xff" not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__
