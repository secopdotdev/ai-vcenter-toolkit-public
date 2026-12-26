"""Per-VM guest credential store on Bitwarden, through a set of ``bw-*`` wrapper CLIs.

One Bitwarden login item per VM, named ``toolkit-guest: <vm>`` in folder ``vm-guests``:
username = ``data["username"]``, password = ``data["password"]``, notes = JSON of the
remaining keys (``created_utc``, ``ip``). ``get`` returns the same dict shape ``put``
received.

A secret value travels only on stdin (``bw-set --stdin``) or in a child's environment
(``bw-run -e``); it never appears in argv, logs or exception text.

The wrapper contract (implement these five over your own vault):

* ``bw-status``: exit 0; print one line ``vault: unlocked`` (or ``locked`` if the wrapper unlocks
  itself) and one line ``repo: <name> approved``. Anything else blocks.
* ``bw-find <name> --format json``: a JSON list of ``{"id", "name", "usable", "has_notes"}``.
* ``bw-create <name> --username <user> --note-stdin``: create; notes on stdin.
* ``bw-set <id> <password|notes> --stdin``: update one field from stdin.
* ``bw-run --no-mask -e V=bw://<id>/<field> -- <command>``: run the command with the value in ``V``.
  A failure before the command runs may exit 125 with ``(before run; code N)`` on stderr.

Exit codes: 0 ok, 3 locked, 4 logged out, 5 refused by policy (or name already exists, for
``bw-create``), 6 no such item or field.

The tools are found at runtime (``shutil.which``, then ``$VCENTER_BW_BIN_DIR``). The wrapper set has
no delete tool, so :meth:`GuestVault.delete` only logs the item name for the operator.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

VaultRole = Literal["ro", "rw"]

ITEM_PREFIX = "toolkit-guest: "

_TIMEOUT_S = 120
_BIN_DIR_ENV = "VCENTER_BW_BIN_DIR"
_REMEDY = {
    3: "the operator must unlock the vault",
    4: "the operator must log in to the vault",
    5: (
        "refused by policy: repo not approved (operator: approve this repo in your wrapper), "
        "entry outside folder vm-guests, re-prompt on, or empty value"
    ),
}
_BEFORE_RUN = re.compile(r"\(before run; code (\d+)\)")
# bw-status lines that allow a write. ``locked`` is fine: the wrapper auto-unlocks.
_STATUS_VAULT_OK = re.compile(r"vault: (?:unlocked|locked)")
_STATUS_REPO_OK = re.compile(r"repo: .+ approved(?: \(via .+\))?")
# Every line bw-status prints starts with one of these, each at most once, ``repo:`` last.
_STATUS_PREFIXES = ("vault: ", "last-sync: ", "unlocked-until: ", "enrolled: ", "repo: ")


class GuestVaultError(RuntimeError):
    """A Bitwarden request failed (locked, unauthenticated, refused, or not found)."""


def item_name(vm: str) -> str:
    """Return the exact Bitwarden item name for *vm*."""
    return f"{ITEM_PREFIX}{vm}"


def item_ref(item: str, field: str) -> str:
    """Return the ``bw://`` reference for *field* of *item* (plain, unencoded form).

    *item* is an exact name or an item UUID. The percent-encoded form does not resolve.
    """
    return f"bw://{item}/{field}"


def _tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    extra = os.environ.get(_BIN_DIR_ENV)
    if extra and (Path(extra) / name).is_file():
        return str(Path(extra) / name)
    raise GuestVaultError(f"{name} not found on PATH or in ${_BIN_DIR_ENV}.")


def _run(argv: list[str], *, stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    argv = [_tool(argv[0]), *argv[1:]]
    try:
        return subprocess.run(  # noqa: S603 - fixed argv to bw-* tools, no shell
            argv,
            input=stdin,
            capture_output=True,
            text=True,
            check=False,
            timeout=_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise GuestVaultError(f"{argv[0]} timed out after {_TIMEOUT_S}s.") from exc
    except OSError as exc:
        raise GuestVaultError(f"{argv[0]} could not run: {exc}") from exc
    except UnicodeDecodeError:
        # The exception holds the raw output, which may be a secret: drop it entirely.
        raise GuestVaultError(f"{argv[0]} returned output that is not valid text.") from None


def _exit_code(proc: subprocess.CompletedProcess[str]) -> int:
    """Effective exit code: bw-run reports a pre-run failure as 125 plus ``code N``."""
    if proc.returncode == 125:
        match = _BEFORE_RUN.search(proc.stderr or "")
        if match:
            return int(match.group(1))
    return proc.returncode


def _fail(tool: str, code: int, vm: str) -> GuestVaultError:
    if code == 6 and tool in ("bw-set", "bw-create"):
        return GuestVaultError(
            f"{tool} could not resolve the item for VM '{vm}' (exit 6): it was removed or "
            "became ambiguous during the update; re-run."
        )
    if code == 6:
        return GuestVaultError(f"No guest credential stored for VM '{vm}'.")
    remedy = _REMEDY.get(code)
    suffix = f": {remedy}" if remedy else ""
    return GuestVaultError(f"{tool} failed for VM '{vm}' (exit {code}){suffix}.")


@dataclass(frozen=True)
class _Item:
    id: str
    has_notes: bool


def _find_single(vm: str) -> _Item | None:
    """Return the one usable item named exactly ``item_name(vm)``, or None if none exists.

    Raises:
        GuestVaultError: ambiguous usable duplicates, only unusable items (outside folder
            ``vm-guests`` or re-prompt on), a wrapper failure or unparseable output.
    """
    name = item_name(vm)
    proc = _run(["bw-find", name, "--format", "json"])
    code = _exit_code(proc)
    if code == 6:
        return None
    if code != 0:
        raise _fail("bw-find", code, vm)
    try:
        exact = [i for i in json.loads(proc.stdout) if i.get("name") == name]
        usable = [
            _Item(str(i["id"]), bool(i.get("has_notes"))) for i in exact if i.get("usable") is True
        ]
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise GuestVaultError(f"bw-find returned unparseable output for VM '{vm}'.") from exc
    if len(usable) > 1:
        raise GuestVaultError(
            f"ambiguous: {len(usable)} Bitwarden items are named '{name}'; "
            "the operator must remove the duplicates."
        )
    if usable:
        return usable[0]
    if exact:
        raise GuestVaultError(
            f"Bitwarden item '{name}' exists but is not usable (outside folder vm-guests or "
            "re-prompt on); the operator must move it to folder vm-guests with re-prompt off."
        )
    return None


def _read_field(item_id: str, field: str, vm: str) -> str:
    proc = _run(
        [
            "bw-run",
            "--no-mask",
            "-e",
            f"V={item_ref(item_id, field)}",
            "--",
            sys.executable,
            "-I",
            "-c",
            "import os,sys;sys.stdout.write(os.environ['V'])",
        ]
    )
    code = _exit_code(proc)
    if code == 6:
        raise GuestVaultError(
            f"Bitwarden item for VM '{vm}' exists but field '{field}' is empty or missing."
        )
    if code != 0:
        raise _fail("bw-run", code, vm)
    return proc.stdout


class GuestVault:
    """Bitwarden-backed accessor for per-VM guest credentials."""

    def check_ready(self) -> None:
        """Require ``bw-status`` to show a usable vault and this repo approved.

        ``bw-status`` exits 0 whatever the state, so the two lines decide; anything else
        than exactly one passing ``vault:`` line and one passing ``repo:`` line fails. The
        repo line holds a directory name, so an unknown, repeated or trailing line, or
        any line-break character other than the separating newline, fails too.

        Raises:
            GuestVaultError: unauthenticated, not approved, or bw-status cannot be run or
                its output cannot be parsed.
        """
        proc = _run(["bw-status"])
        lines = proc.stdout.removesuffix("\n").split("\n")
        vault = [line for line in lines if line.startswith("vault:")]
        repo = [line for line in lines if line.startswith("repo:")]
        prefixes = [next((p for p in _STATUS_PREFIXES if x.startswith(p)), None) for x in lines]
        well_formed = (
            all(line.splitlines() == [line] for line in lines)
            and None not in prefixes
            and len(set(prefixes)) == len(prefixes)
            and prefixes[-1] == "repo: "
        )
        if (
            proc.returncode == 0
            and well_formed
            and len(vault) == 1
            and len(repo) == 1
            and _STATUS_VAULT_OK.fullmatch(vault[0])
            and _STATUS_REPO_OK.fullmatch(repo[0])
            # A directory named "... approved (via x" would otherwise pass as approved.
            and " not-approved" not in repo[0]
        ):
            return
        raise GuestVaultError(
            f"bw-status (exit {proc.returncode}) does not show a usable vault and an approved "
            f"repo: {vault + repo}. The operator must log in to the vault (unauthenticated) or "
            "approve this repo in your wrapper (not-approved)."
        )

    def put(self, vm: str, data: dict[str, str]) -> None:
        """Create or update the item for *vm*. The password goes on stdin only.

        Raises:
            GuestVaultError: vault locked/unauthenticated/refused, ambiguous name,
                or any other nonzero wrapper exit.
        """
        name = item_name(vm)
        extra = {k: v for k, v in data.items() if k not in ("username", "password")}
        notes = json.dumps(extra, sort_keys=True)
        item = _find_single(vm)
        if item is None:
            proc = _run(
                ["bw-create", name, "--username", data["username"], "--note-stdin"],
                stdin=notes,
            )
            if proc.returncode != 0:
                code = _exit_code(proc)
                # bw-create exits 5 when the name already exists (a race with another writer).
                item = _find_single(vm) if code == 5 else None
                if item is None:
                    raise _fail("bw-create", code, vm)
                self._update(item, notes, vm)
            else:
                created = _find_single(vm)
                if created is None:
                    raise GuestVaultError(
                        f"Bitwarden item for VM '{vm}' was created but cannot be found again."
                    )
                item = created
        else:
            self._update(item, notes, vm)
        proc = _run(["bw-set", item.id, "password", "--stdin"], stdin=data["password"])
        if proc.returncode != 0:
            raise _fail("bw-set", _exit_code(proc), vm)
        logger.info("Stored guest credential for VM '%s' in Bitwarden.", vm)  # name only

    @staticmethod
    def _update(item: _Item, notes: str, vm: str) -> None:
        proc = _run(["bw-set", item.id, "notes", "--stdin"], stdin=notes)
        if proc.returncode != 0:
            raise _fail("bw-set", _exit_code(proc), vm)

    def get(self, vm: str) -> dict[str, Any]:
        """Return the stored data dict for *vm* (the shape ``put`` received).

        Raises:
            GuestVaultError: no credential for *vm* (exact message
                ``No guest credential stored for VM '<vm>'.``), ambiguous name, or a
                wrapper failure.
        """
        item = _find_single(vm)
        if item is None:
            raise GuestVaultError(f"No guest credential stored for VM '{vm}'.")
        username = _read_field(item.id, "username", vm)
        password = _read_field(item.id, "password", vm)
        notes = _read_field(item.id, "notes", vm) if item.has_notes else ""
        try:
            extra = json.loads(notes) if notes.strip() else {}
        except ValueError as exc:
            raise GuestVaultError(f"Bitwarden notes for VM '{vm}' are not valid JSON.") from exc
        if not isinstance(extra, dict):
            raise GuestVaultError(f"Bitwarden notes for VM '{vm}' are not a JSON object.")
        return {"username": username, "password": password, **extra}

    def delete(self, vm: str) -> None:
        """Log the item name for the operator; the wrapper has no delete tool."""
        logger.warning(
            "No bw-delete tool: the operator must remove the Bitwarden item '%s' by hand.",
            item_name(vm),
        )


@contextmanager
def guest_vault(role: VaultRole) -> Iterator[GuestVault]:
    """Yield a :class:`GuestVault`. *role* is kept for call-site compatibility and ignored."""
    del role
    yield GuestVault()


def store_guest_credential(
    vm: str,
    *,
    username: str,
    password: str,
    ip: str | None,
    created_utc: str,
) -> None:
    """Persist the per-VM guest credential to Bitwarden (value-safe).

    The *password* is passed on stdin to ``bw-set`` and is never logged or returned.
    Idempotent: an existing item is updated, not duplicated.
    """
    data = {"username": username, "password": password, "created_utc": created_utc}
    if ip:
        data["ip"] = ip
    with guest_vault("rw") as vault:
        vault.put(vm, data)
