# pyright: reportAttributeAccessIssue=false, reportCallIssue=false, reportArgumentType=false
# ruff: noqa: E501
"""Hermetic tests for the ``licence`` action of ``vcenter.host``.

Real pyVmomi DataObjects carry every licence, assignment, about-info and CPU record
(``vim.LicenseManager.LicenseInfo``, ``vim.LicenseAssignmentManager.LicenseAssignment``,
``vim.host.CpuInfo`` ...); only the ManagedObject surface (``LicenseManager`` and
``LicenseAssignmentManager`` methods, the host) is mocked.

Call shapes come from the installed pyVmomi 9.1 type metadata:
  LicenseManager.AddLicense(licenseKey, labels?)            -> LicenseInfo   (Global.Licenses)
  LicenseManager.DecodeLicense(licenseKey)                  -> LicenseInfo   (Global.Licenses)
  LicenseAssignmentManager.QueryAssignedLicenses(entityId?) -> LicenseAssignment[] (System.View)
  LicenseAssignmentManager.UpdateAssignedLicense(entity, licenseKey, entityDisplayName?)
  LicenseInfo.costUnit is one of host | cpuCore | cpuPackage | server | vm.

Contract pinned (names the tests import or call):
  vcenter.host.ensure_licences(si, host_name, keys, *, submit=False) -> LicenceResult
      ``keys`` is {"vcenter": <key>, "esxi": <key>}; dry run unless submit.
  vcenter.host.read_licences(si, host_name) -> LicenceResult     (the --ro read, no keys)
  vcenter.host.LicenceResult  frozen dataclass: status, dry_run, changed, entities, reason=None
      status "pass" | "planned" | "done" (exit 0), "failed" (1), "blocked" (2).
      entities: [{"entity": "vcenter"|"esxi", "entity_id": str, "evaluation": bool,
                  "action": "read"|"planned"|"unchanged"|"assigned", ...}] vcenter first.
  vcenter.host.is_evaluation_licence(info) -> bool
  CLI: ``python -m vcenter.host licence --host <name> [--ro] [--submit] [--json] [--role admin]``
      keys from env VSPHERE_LICENCE_VCENTER and VSPHERE_LICENCE_ESXI; default role admin.
      Env values are stripped; whitespace-only counts as missing.
      A session that cannot open (InvalidLogin, any MethodFault, OSError, ValueError from a
      missing password) exits 2 with one stderr line naming only the exception type; InvalidLogin
      says "stop, do not retry". Capacity is ``total - used`` against the need; per-core need is
      packages x max(16, ceil(cores / packages)).
"""

from __future__ import annotations

import ast
import dataclasses
import json
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

import vcenter.host as host_mod
from vcenter.host import _main


# Resolved at call time so a missing symbol fails each test on its own
# (AttributeError) instead of aborting collection of the whole file.
def ensure_licences(*args: Any, **kwargs: Any) -> Any:
    return host_mod.ensure_licences(*args, **kwargs)


def read_licences(*args: Any, **kwargs: Any) -> Any:
    return host_mod.read_licences(*args, **kwargs)


def is_evaluation_licence(*args: Any, **kwargs: Any) -> Any:
    return host_mod.is_evaluation_licence(*args, **kwargs)


LI = vim.LicenseManager.LicenseInfo
LA = vim.LicenseAssignmentManager.LicenseAssignment

VC_UUID = "5200aaaa-0000-1111-2222-333344445555"
HOST_MOID = "host-12"
HOST_NAME = "192.0.2.11"
# Distinct, greppable sentinels: neither may ever reach stdout, stderr, JSON or logs.
VC_KEY = "AAAAA-BBBBB-CCCCC-DDDDD-VCVC1"
ESXI_KEY = "EEEEE-FFFFF-GGGGG-HHHHH-ESXI2"
EVAL_KEY = "00000-00000-00000-00000-00000"
ENV_VC = "VSPHERE_LICENCE_VCENTER"
ENV_ESXI = "VSPHERE_LICENCE_ESXI"


def _lic(
    key: str,
    *,
    name: str = "vSphere",
    edition: str = "esx.enterprisePlus",
    total: int = 2,
    unit: str = "cpuPackage",
) -> Any:
    return LI(licenseKey=key, editionKey=edition, name=name, total=total, used=0, costUnit=unit)


def _eval_lic() -> Any:
    return _lic(EVAL_KEY, name="Evaluation Mode", edition="eval", total=0, unit="server")


def _assign(entity_id: str, info: Any) -> Any:
    return LA(entityId=entity_id, entityDisplayName=entity_id, assignedLicense=info)


class Estate:
    """vCenter + one host, with a stateful licence assignment manager and a call log."""

    def __init__(
        self,
        *,
        vc_assigned: Any | None = None,
        host_assigned: Any | None = None,
        packages: int = 2,
        cores: int = 16,  # TOTAL cores on the host (CpuInfo.numCpuCores), not per package
        decode: dict[str, Any] | None = None,
    ) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.assignments: dict[str, list[Any]] = {
            VC_UUID: [_assign(VC_UUID, vc_assigned or _eval_lic())],
            HOST_MOID: [_assign(HOST_MOID, host_assigned or _eval_lic())],
        }
        self.decode_map = (
            decode
            if decode is not None
            else {
                VC_KEY: _lic(
                    VC_KEY,
                    name="vCenter Server Standard",
                    edition="vc.standard.instance",
                    total=1,
                    unit="server",
                ),
                ESXI_KEY: _lic(ESXI_KEY, total=2, unit="cpuPackage"),
            }
        )
        self.apply_updates = True

        lam = MagicMock(spec=vim.LicenseAssignmentManager)
        lam.QueryAssignedLicenses.side_effect = self._query
        lam.UpdateAssignedLicense.side_effect = self._update
        lm = MagicMock(spec=vim.LicenseManager)
        lm.licenseAssignmentManager = lam
        lm.AddLicense.side_effect = self._add
        lm.DecodeLicense.side_effect = self._decode
        self.lm, self.lam = lm, lam

        # ServiceInstanceContent and HostSystem.hardware are DataObjects: build the real ones.
        content = vim.ServiceInstanceContent(
            about=vim.AboutInfo(instanceUuid=VC_UUID), licenseManager=lm
        )
        self.si = MagicMock(spec=vim.ServiceInstance)
        self.si.RetrieveContent.return_value = content
        self.si.content = content

        self.host = MagicMock(spec=vim.HostSystem)
        self.host.name = HOST_NAME
        self.host._moId = HOST_MOID
        self.host.hardware = vim.host.HardwareInfo(
            cpuInfo=vim.host.CpuInfo(
                numCpuPackages=packages,
                numCpuCores=cores,
                numCpuThreads=cores * 2,
                hz=2_400_000_000,
            )
        )

    # --- fakes -----------------------------------------------------------
    def _query(self, entityId: str | None = None) -> list[Any]:  # noqa: N803
        self.calls.append(("query", entityId))
        if entityId is None:
            return [a for rows in self.assignments.values() for a in rows]
        return list(self.assignments.get(entityId, []))

    def _decode(self, licenseKey: str) -> Any:  # noqa: N803
        self.calls.append(("decode", licenseKey))
        return self.decode_map[licenseKey]

    def _add(self, licenseKey: str, labels: Any = None) -> Any:  # noqa: N803
        self.calls.append(("add", licenseKey))
        return self.decode_map[licenseKey]

    def _update(self, entity: str, licenseKey: str, entityDisplayName: Any = None) -> Any:  # noqa: N803
        self.calls.append(("update", entity, licenseKey))
        if self.apply_updates:
            self.assignments[entity] = [_assign(entity, self.decode_map[licenseKey])]
        return self.decode_map[licenseKey]

    # --- views -----------------------------------------------------------
    def writes(self) -> list[tuple[Any, ...]]:
        return [c for c in self.calls if c[0] in ("add", "update")]


KEYS = {"vcenter": VC_KEY, "esxi": ESXI_KEY}


@pytest.fixture
def estate(monkeypatch: Any) -> Estate:
    e = Estate()
    monkeypatch.setattr(
        "vcenter.host.find_host", lambda content, name: e.host if name == HOST_NAME else None
    )
    return e


def test_estate_uses_real_dataobjects_and_mocks_only_managed_objects(estate: Estate) -> None:
    content = estate.si.RetrieveContent()
    assert not isinstance(content, MagicMock)
    assert type(content) is vim.ServiceInstanceContent
    assert type(estate.host.hardware) is vim.host.HardwareInfo
    assert type(estate.host.hardware.cpuInfo) is vim.host.CpuInfo
    assert type(content.about) is vim.AboutInfo
    assert isinstance(estate.lm, MagicMock)  # ManagedObjects stay mocked


def _rows(result: Any) -> dict[str, dict[str, Any]]:
    return {r["entity"]: r for r in result.entities}


# ---------------------------------------------------------------------------
# is_evaluation_licence (pure)
# ---------------------------------------------------------------------------


class TestIsEvaluation:
    @pytest.mark.parametrize(
        "info",
        [
            _lic(EVAL_KEY, name="Product Evaluation", edition="eval"),
            _lic("11111-11111-11111-11111-11111", name="Evaluation Mode", edition="x"),
            _lic("11111-11111-11111-11111-11111", name="vSphere", edition="eval"),
            _lic(EVAL_KEY, name="vSphere", edition="esx.enterprisePlus"),
        ],
    )
    def test_evaluation(self, info: Any) -> None:
        assert is_evaluation_licence(info) is True

    def test_real_licence_is_not_evaluation(self) -> None:
        assert (
            is_evaluation_licence(
                _lic(VC_KEY, name="vCenter Server Standard", edition="vc.standard.instance")
            )
            is False
        )


# ---------------------------------------------------------------------------
# --ro read
# ---------------------------------------------------------------------------


class TestRead:
    def test_both_entities_evaluation(self, estate: Estate) -> None:
        r = read_licences(estate.si, HOST_NAME)
        rows = _rows(r)
        assert [x["entity"] for x in r.entities] == ["vcenter", "esxi"]
        assert rows["vcenter"]["entity_id"] == VC_UUID
        assert rows["esxi"]["entity_id"] == HOST_MOID
        assert rows["vcenter"]["evaluation"] is True
        assert rows["esxi"]["evaluation"] is True
        assert {x["action"] for x in r.entities} == {"read"}
        assert (r.status, r.dry_run, r.changed) == ("pass", True, False)

    def test_licensed_entities_report_not_evaluation(self, monkeypatch: Any) -> None:
        e = Estate(
            vc_assigned=_lic(VC_KEY, name="vCenter Server Standard", total=1, unit="server"),
            host_assigned=_lic(ESXI_KEY),
        )
        monkeypatch.setattr("vcenter.host.find_host", lambda c, n: e.host)
        rows = _rows(read_licences(e.si, HOST_NAME))
        assert rows["vcenter"]["evaluation"] is False
        assert rows["esxi"]["evaluation"] is False

    def test_queries_the_right_entities_and_writes_nothing(self, estate: Estate) -> None:
        read_licences(estate.si, HOST_NAME)
        queried = {c[1] for c in estate.calls if c[0] == "query"}
        assert queried == {VC_UUID, HOST_MOID}
        assert estate.writes() == []
        estate.lm.AddLicense.assert_not_called()
        estate.lam.UpdateAssignedLicense.assert_not_called()
        estate.lm.DecodeLicense.assert_not_called()

    def test_unknown_host_blocked(self, estate: Estate) -> None:
        r = read_licences(estate.si, "nope")
        assert r.status == "blocked"
        assert r.reason

    def test_unreadable_assignment_blocked(self, estate: Estate) -> None:
        estate.lam.QueryAssignedLicenses.side_effect = RuntimeError("boom")
        assert read_licences(estate.si, HOST_NAME).status == "blocked"

    def test_entity_without_assignment_is_blocked_not_pass(self, estate: Estate) -> None:
        estate.assignments[HOST_MOID] = []
        assert read_licences(estate.si, HOST_NAME).status == "blocked"


# ---------------------------------------------------------------------------
# dry run (ensure_licences, submit=False)
# ---------------------------------------------------------------------------


class TestDryRun:
    def test_plans_each_entity_with_no_write(self, estate: Estate) -> None:
        r = ensure_licences(estate.si, HOST_NAME, KEYS)
        assert (r.status, r.dry_run, r.changed) == ("planned", True, False)
        assert {x["entity"]: x["action"] for x in r.entities} == {
            "vcenter": "planned",
            "esxi": "planned",
        }
        assert estate.writes() == []
        estate.lm.AddLicense.assert_not_called()
        estate.lam.UpdateAssignedLicense.assert_not_called()

    def test_capacity_decoded_from_the_key_without_adding_it(self, estate: Estate) -> None:
        ensure_licences(estate.si, HOST_NAME, KEYS)
        decoded = {c[1] for c in estate.calls if c[0] == "decode"}
        assert decoded == {VC_KEY, ESXI_KEY}

    def test_already_assigned_reports_unchanged(self, monkeypatch: Any) -> None:
        e = Estate(vc_assigned=_lic(VC_KEY, total=1, unit="server"), host_assigned=_lic(ESXI_KEY))
        monkeypatch.setattr("vcenter.host.find_host", lambda c, n: e.host)
        r = ensure_licences(e.si, HOST_NAME, KEYS)
        assert (r.status, r.changed) == ("pass", False)
        assert {x["action"] for x in r.entities} == {"unchanged"}
        assert e.writes() == []

    @pytest.mark.parametrize(
        ("unit", "total", "packages", "cores", "ok"),
        [
            ("cpuPackage", 2, 2, 16, True),
            ("cpuPackage", 4, 2, 16, True),
            ("cpuPackage", 1, 2, 16, False),
            # per-core: need = packages x max(16, ceil(cores / packages)); there is a 16-core
            # minimum per CPU
            ("cpuCore", 32, 2, 16, True),  # 2 x 8 cores is charged as 2 x 16
            ("cpuCore", 31, 2, 16, False),
            ("cpuCore", 28, 2, 24, False),  # 2 x 12 cores is charged 32
            ("cpuCore", 32, 2, 24, True),
            ("cpuCore", 40, 2, 40, True),  # above the minimum: 2 x 20 = 40
            ("cpuCore", 32, 2, 40, False),
            ("cpuCore", 34, 2, 33, True),  # uneven split rounds up: 2 x ceil(16.5) = 34
            ("cpuCore", 33, 2, 33, False),
            ("cpuCore", 16, 1, 6, True),  # 1 socket with 6 cores is charged as 16
            ("cpuCore", 15, 1, 6, False),
            ("cpuCore", 16, 2, 32, False),
            ("cpuCore", 2, 2, 32, False),
            ("server", 1, 2, 32, True),
            ("server", 0, 2, 32, False),
        ],
    )
    def test_host_key_capacity_against_cpu_need(
        self, monkeypatch: Any, unit: str, total: int, packages: int, cores: int, ok: bool
    ) -> None:
        e = Estate(
            packages=packages,
            cores=cores,
            decode={
                VC_KEY: _lic(VC_KEY, total=1, unit="server"),
                ESXI_KEY: _lic(ESXI_KEY, total=total, unit=unit),
            },
        )
        monkeypatch.setattr("vcenter.host.find_host", lambda c, n: e.host)
        r = ensure_licences(e.si, HOST_NAME, KEYS)
        assert r.status == ("planned" if ok else "failed")
        rows = _rows(r)
        assert rows["esxi"]["capacity_ok"] is ok
        assert rows["vcenter"]["capacity_ok"] is True
        assert e.writes() == []

    @pytest.mark.parametrize("unit", ["vm", "bananas"])
    def test_unrecognised_cost_unit_is_blocked_not_pass(self, monkeypatch: Any, unit: str) -> None:
        e = Estate(
            decode={
                VC_KEY: _lic(VC_KEY, total=1, unit="server"),
                ESXI_KEY: _lic(ESXI_KEY, total=9, unit=unit),
            }
        )
        monkeypatch.setattr("vcenter.host.find_host", lambda c, n: e.host)
        r = ensure_licences(e.si, HOST_NAME, KEYS)
        assert r.status == "blocked"
        assert e.writes() == []

    def test_vcenter_key_with_no_capacity_fails(self, monkeypatch: Any) -> None:
        e = Estate(decode={VC_KEY: _lic(VC_KEY, total=0, unit="server"), ESXI_KEY: _lic(ESXI_KEY)})
        monkeypatch.setattr("vcenter.host.find_host", lambda c, n: e.host)
        r = ensure_licences(e.si, HOST_NAME, KEYS)
        assert r.status == "failed"
        assert _rows(r)["vcenter"]["capacity_ok"] is False

    @pytest.mark.parametrize("packages", [0, -1])
    def test_per_core_with_unreadable_package_count_is_blocked(
        self, monkeypatch: Any, packages: int
    ) -> None:
        e = Estate(
            packages=packages,
            cores=24,
            decode={
                VC_KEY: _lic(VC_KEY, total=1, unit="server"),
                ESXI_KEY: _lic(ESXI_KEY, total=99, unit="cpuCore"),
            },
        )
        monkeypatch.setattr("vcenter.host.find_host", lambda c, n: e.host)
        r = ensure_licences(e.si, HOST_NAME, KEYS)
        assert r.status == "blocked"
        assert e.writes() == []

    @pytest.mark.parametrize(
        ("unit", "total", "used", "ok"),
        [
            ("cpuPackage", 2, 0, True),
            ("cpuPackage", 2, None, True),
            (
                "cpuPackage",
                2,
                1,
                False,
            ),  # key already in inventory with 1 of 2 used: 1 free < 2 needed
            ("cpuPackage", 3, 1, True),
            ("cpuCore", 40, 10, False),  # 30 free < 32 charged
            ("cpuCore", 42, 10, True),
        ],
    )
    def test_capacity_is_total_minus_used(
        self, monkeypatch: Any, unit: str, total: int, used: int | None, ok: bool
    ) -> None:
        esxi = LI(
            licenseKey=ESXI_KEY,
            editionKey="esx.enterprisePlus",
            name="vSphere",
            total=total,
            used=used,
            costUnit=unit,
        )
        e = Estate(
            packages=2,
            cores=24,
            decode={VC_KEY: _lic(VC_KEY, total=1, unit="server"), ESXI_KEY: esxi},
        )
        monkeypatch.setattr("vcenter.host.find_host", lambda c, n: e.host)
        r = ensure_licences(e.si, HOST_NAME, KEYS)
        assert r.status == ("planned" if ok else "failed")
        assert _rows(r)["esxi"]["capacity_ok"] is ok
        assert e.writes() == []

    def test_vcenter_server_key_already_fully_used_fails(self, monkeypatch: Any) -> None:
        vc = LI(
            licenseKey=VC_KEY,
            editionKey="vc.standard.instance",
            name="vCenter",
            total=1,
            used=1,
            costUnit="server",
        )
        e = Estate(decode={VC_KEY: vc, ESXI_KEY: _lic(ESXI_KEY)})
        monkeypatch.setattr("vcenter.host.find_host", lambda c, n: e.host)
        r = ensure_licences(e.si, HOST_NAME, KEYS)
        assert r.status == "failed"
        assert _rows(r)["vcenter"]["capacity_ok"] is False

    def test_decode_fault_is_blocked_and_never_carries_the_key(self, monkeypatch: Any) -> None:
        e = Estate()
        monkeypatch.setattr("vcenter.host.find_host", lambda c, n: e.host)

        def _boom(licenseKey: str) -> Any:  # noqa: N803
            e.calls.append(("decode", licenseKey))
            raise vim.fault.InvalidLicense(licenseContent=licenseKey)

        e.lm.DecodeLicense.side_effect = _boom
        for submit in (False, True):
            r = ensure_licences(e.si, HOST_NAME, KEYS, submit=submit)
            assert r.status == "blocked"
            assert r.reason
            blob = json.dumps(dataclasses.asdict(r), default=str) + repr(r)
            assert VC_KEY not in blob
            assert ESXI_KEY not in blob
            assert "AAAAA-BBBBB" not in blob
            assert "EEEEE-FFFFF" not in blob
        assert e.writes() == []

    def test_unknown_host_blocked(self, estate: Estate) -> None:
        assert ensure_licences(estate.si, "nope", KEYS).status == "blocked"

    def test_unreadable_cpu_info_blocked(self, estate: Estate) -> None:
        estate.host.hardware = vim.host.HardwareInfo()  # cpuInfo unset
        r = ensure_licences(estate.si, HOST_NAME, KEYS)
        assert r.status == "blocked"
        assert estate.writes() == []


# ---------------------------------------------------------------------------
# --submit
# ---------------------------------------------------------------------------


class TestSubmit:
    def test_adds_then_assigns_each_entity(self, estate: Estate) -> None:
        r = ensure_licences(estate.si, HOST_NAME, KEYS, submit=True)
        assert (r.status, r.dry_run, r.changed) == ("done", False, True)
        assert {x["entity"]: x["action"] for x in r.entities} == {
            "vcenter": "assigned",
            "esxi": "assigned",
        }
        w = estate.writes()
        assert sorted(w) == sorted(
            [
                ("add", VC_KEY),
                ("update", VC_UUID, VC_KEY),
                ("add", ESXI_KEY),
                ("update", HOST_MOID, ESXI_KEY),
            ]
        )
        assert w.index(("add", VC_KEY)) < w.index(("update", VC_UUID, VC_KEY))
        assert w.index(("add", ESXI_KEY)) < w.index(("update", HOST_MOID, ESXI_KEY))

    def test_call_shapes_are_keyword_arguments(self, estate: Estate) -> None:
        ensure_licences(estate.si, HOST_NAME, KEYS, submit=True)
        add_calls = [c.kwargs for c in estate.lm.AddLicense.call_args_list]
        assert {"licenseKey": VC_KEY} in add_calls
        assert {"licenseKey": ESXI_KEY} in add_calls
        upd = [c.kwargs for c in estate.lam.UpdateAssignedLicense.call_args_list]
        assert {"entity": VC_UUID, "licenseKey": VC_KEY} in upd
        assert {"entity": HOST_MOID, "licenseKey": ESXI_KEY} in upd

    def test_assigned_state_is_read_back(self, estate: Estate) -> None:
        ensure_licences(estate.si, HOST_NAME, KEYS, submit=True)
        # a query follows the last update for each entity (post-check)
        last_update = max(i for i, c in enumerate(estate.calls) if c[0] == "update")
        assert any(c[0] == "query" for c in estate.calls[last_update:])
        assert read_licences(estate.si, HOST_NAME).entities[0]["evaluation"] is False

    def test_rerun_is_idempotent_no_calls_unchanged(self, estate: Estate) -> None:
        ensure_licences(estate.si, HOST_NAME, KEYS, submit=True)
        estate.calls.clear()
        estate.lm.AddLicense.reset_mock()
        estate.lam.UpdateAssignedLicense.reset_mock()
        r = ensure_licences(estate.si, HOST_NAME, KEYS, submit=True)
        assert (r.status, r.changed) == ("pass", False)
        assert {x["action"] for x in r.entities} == {"unchanged"}
        assert estate.writes() == []
        estate.lm.AddLicense.assert_not_called()
        estate.lam.UpdateAssignedLicense.assert_not_called()

    def test_only_the_unassigned_entity_is_written(self, monkeypatch: Any) -> None:
        e = Estate(vc_assigned=_lic(VC_KEY, total=1, unit="server"))
        monkeypatch.setattr("vcenter.host.find_host", lambda c, n: e.host)
        r = ensure_licences(e.si, HOST_NAME, KEYS, submit=True)
        assert (r.status, r.changed) == ("done", True)
        assert {x["entity"]: x["action"] for x in r.entities} == {
            "vcenter": "unchanged",
            "esxi": "assigned",
        }
        assert e.writes() == [("add", ESXI_KEY), ("update", HOST_MOID, ESXI_KEY)]

    def test_capacity_shortfall_blocks_every_write(self, monkeypatch: Any) -> None:
        e = Estate(
            decode={
                VC_KEY: _lic(VC_KEY, total=1, unit="server"),
                ESXI_KEY: _lic(ESXI_KEY, total=1, unit="cpuPackage"),
            }
        )
        monkeypatch.setattr("vcenter.host.find_host", lambda c, n: e.host)
        r = ensure_licences(e.si, HOST_NAME, KEYS, submit=True)
        assert r.status == "failed"
        assert r.changed is False
        assert e.writes() == []  # not even the vCenter key, which is fine on its own

    def test_readback_mismatch_is_failed(self, estate: Estate) -> None:
        estate.apply_updates = False
        r = ensure_licences(estate.si, HOST_NAME, KEYS, submit=True)
        assert r.status == "failed"

    def test_add_fault_is_failed_and_does_not_assign(self, estate: Estate) -> None:
        def _boom(licenseKey: str, labels: Any = None) -> Any:  # noqa: N803
            estate.calls.append(("add", licenseKey))
            raise vim.fault.InvalidLicense(licenseContent=licenseKey)

        estate.lm.AddLicense.side_effect = _boom
        r = ensure_licences(estate.si, HOST_NAME, KEYS, submit=True)
        assert r.status == "failed"
        assert [c for c in estate.calls if c[0] == "update"] == []
        blob = json.dumps(r.__dict__, default=str)
        assert VC_KEY not in blob
        assert ESXI_KEY not in blob

    def test_dry_run_flag_default_false_writes_nothing(self, estate: Estate) -> None:
        ensure_licences(estate.si, HOST_NAME, KEYS, submit=False)
        assert estate.writes() == []


# ---------------------------------------------------------------------------
# no print in library functions
# ---------------------------------------------------------------------------


class TestLibraryHasNoPrint:
    def test_library_functions_do_not_write_to_streams(
        self, estate: Estate, capsys: Any, caplog: Any
    ) -> None:
        caplog.set_level(logging.DEBUG)
        read_licences(estate.si, HOST_NAME)
        ensure_licences(estate.si, HOST_NAME, KEYS)
        ensure_licences(estate.si, HOST_NAME, KEYS, submit=True)
        out = capsys.readouterr()
        assert out.out == ""
        assert out.err == ""
        for k in (VC_KEY, ESXI_KEY):
            assert k not in caplog.text

    def test_no_print_call_in_licence_library_functions(self) -> None:
        tree = ast.parse(Path(host_mod.__file__).read_text())
        funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        for name in ("ensure_licences", "read_licences", "is_evaluation_licence"):
            assert name in funcs, f"{name} missing from vcenter/host.py"
            prints = [
                n
                for n in ast.walk(funcs[name])
                if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "print"
            ]
            assert prints == [], f"print() inside {name}"


# ---------------------------------------------------------------------------
# CLI: _main(["licence", ...])
# ---------------------------------------------------------------------------


class TestCli:
    @staticmethod
    def _session(monkeypatch: Any, estate: Estate, roles: list[str]) -> None:
        @contextmanager
        def fake(*a: Any, role: str = "ro", **k: Any):
            roles.append(role)
            yield estate.si

        monkeypatch.setattr("vcenter.host.vcenter_session", fake)

    @staticmethod
    def _env(monkeypatch: Any, vc: str | None = VC_KEY, esxi: str | None = ESXI_KEY) -> None:
        for name, val in ((ENV_VC, vc), (ENV_ESXI, esxi)):
            if val is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, val)

    def test_default_is_admin_dry_run(self, monkeypatch: Any, estate: Estate, capsys: Any) -> None:
        roles: list[str] = []
        self._session(monkeypatch, estate, roles)
        self._env(monkeypatch)
        assert _main(["licence", "--host", HOST_NAME, "--json"]) == 0
        assert roles == ["admin"]
        out = json.loads(capsys.readouterr().out)
        assert out["status"] == "planned"
        assert estate.writes() == []

    def test_submit_applies_and_exits_zero(
        self, monkeypatch: Any, estate: Estate, capsys: Any
    ) -> None:
        self._session(monkeypatch, estate, [])
        self._env(monkeypatch)
        assert _main(["licence", "--host", HOST_NAME, "--role", "admin", "--submit", "--json"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["status"] == "done"
        assert out["changed"] is True
        assert ("update", HOST_MOID, ESXI_KEY) in estate.calls
        assert ("update", VC_UUID, VC_KEY) in estate.calls

    def test_rerun_submit_reports_unchanged(
        self, monkeypatch: Any, estate: Estate, capsys: Any
    ) -> None:
        self._session(monkeypatch, estate, [])
        self._env(monkeypatch)
        assert _main(["licence", "--host", HOST_NAME, "--submit", "--json"]) == 0
        capsys.readouterr()
        estate.calls.clear()
        assert _main(["licence", "--host", HOST_NAME, "--submit", "--json"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["status"] == "pass"
        assert out["changed"] is False
        assert {e["action"] for e in out["entities"]} == {"unchanged"}
        assert estate.writes() == []

    def test_ro_forces_ro_role_no_write_and_needs_no_keys(
        self, monkeypatch: Any, estate: Estate, capsys: Any
    ) -> None:
        roles: list[str] = []
        self._session(monkeypatch, estate, roles)
        self._env(monkeypatch, None, None)
        assert _main(["licence", "--host", HOST_NAME, "--ro", "--submit", "--json"]) == 0
        assert roles == ["ro"]
        out = json.loads(capsys.readouterr().out)
        assert {e["entity"]: e["evaluation"] for e in out["entities"]} == {
            "vcenter": True,
            "esxi": True,
        }
        assert estate.writes() == []
        estate.lm.DecodeLicense.assert_not_called()

    @pytest.mark.parametrize("role", ["rw", "ops", "ro"])
    def test_non_admin_role_refused_before_session(
        self, monkeypatch: Any, capsys: Any, role: str
    ) -> None:
        monkeypatch.setattr(
            "vcenter.host.vcenter_session", lambda *a, **k: pytest.fail("session opened")
        )
        self._env(monkeypatch)
        assert _main(["licence", "--host", HOST_NAME, "--role", role]) == 2
        err = capsys.readouterr().err
        assert "ROLE DENIED" in err
        assert "admin" in err
        assert VC_KEY not in err
        assert ESXI_KEY not in err

    @pytest.mark.parametrize(
        ("vc", "esxi"),
        [(None, ESXI_KEY), (VC_KEY, None), (None, None), ("", ESXI_KEY), (VC_KEY, "")],
    )
    def test_missing_key_variable_exits_2_without_session_or_leak(
        self, monkeypatch: Any, capsys: Any, vc: str | None, esxi: str | None
    ) -> None:
        monkeypatch.setattr(
            "vcenter.host.vcenter_session", lambda *a, **k: pytest.fail("session opened")
        )
        self._env(monkeypatch, vc, esxi)
        for extra in ([], ["--submit"]):
            assert _main(["licence", "--host", HOST_NAME, *extra]) == 2
            cap = capsys.readouterr()
            combined = cap.out + cap.err
            assert VC_KEY not in combined
            assert ESXI_KEY not in combined
        # the message names the variable that is missing, never its value
        assert ENV_VC in combined or ENV_ESXI in combined

    def test_capacity_failure_exits_1(self, monkeypatch: Any, capsys: Any) -> None:
        e = Estate(
            decode={
                VC_KEY: _lic(VC_KEY, total=1, unit="server"),
                ESXI_KEY: _lic(ESXI_KEY, total=1, unit="cpuPackage"),
            }
        )
        monkeypatch.setattr("vcenter.host.find_host", lambda c, n: e.host)
        self._session(monkeypatch, e, [])
        self._env(monkeypatch)
        assert _main(["licence", "--host", HOST_NAME, "--json"]) == 1
        assert json.loads(capsys.readouterr().out)["status"] == "failed"

    def test_unknown_host_exits_2(self, monkeypatch: Any, estate: Estate, capsys: Any) -> None:
        self._session(monkeypatch, estate, [])
        self._env(monkeypatch)
        assert _main(["licence", "--host", "nope", "--json"]) == 2
        assert json.loads(capsys.readouterr().out)["status"] == "blocked"

    @pytest.mark.parametrize(
        "mode", [[], ["--submit"], ["--ro"], ["--submit", "--json"], ["--json"]]
    )
    def test_key_never_appears_in_any_output(
        self, monkeypatch: Any, estate: Estate, capsys: Any, caplog: Any, mode: list[str]
    ) -> None:
        caplog.set_level(logging.DEBUG)
        self._session(monkeypatch, estate, [])
        self._env(monkeypatch)
        # run twice so the already-assigned (key present in the query result) path is covered too
        for _ in range(2):
            _main(["licence", "--host", HOST_NAME, *mode])
        cap = capsys.readouterr()
        for key in (VC_KEY, ESXI_KEY):
            assert key not in cap.out
            assert key not in cap.err
            assert key not in caplog.text
        # fragments of a key are not printed either (no partial reveal beyond the masked tail)
        for frag in ("AAAAA-BBBBB", "EEEEE-FFFFF"):
            assert frag not in cap.out + cap.err

    def test_rejected_key_fault_does_not_leak_through_the_error(
        self, monkeypatch: Any, estate: Estate, capsys: Any, caplog: Any
    ) -> None:
        caplog.set_level(logging.DEBUG)

        def _boom(licenseKey: str, labels: Any = None) -> Any:  # noqa: N803
            raise vim.fault.InvalidLicense(licenseContent=licenseKey)

        estate.lm.AddLicense.side_effect = _boom
        self._session(monkeypatch, estate, [])
        self._env(monkeypatch)
        assert _main(["licence", "--host", HOST_NAME, "--submit", "--json"]) == 1
        cap = capsys.readouterr()
        assert json.loads(cap.out)["status"] == "failed"
        for key in (VC_KEY, ESXI_KEY):
            assert key not in cap.out + cap.err + caplog.text

    def test_human_output_names_status(self, monkeypatch: Any, estate: Estate, capsys: Any) -> None:
        self._session(monkeypatch, estate, [])
        self._env(monkeypatch)
        assert _main(["licence", "--host", HOST_NAME]) == 0
        assert "PLANNED" in capsys.readouterr().out

    def test_host_flag_is_required(self, monkeypatch: Any, capsys: Any) -> None:
        monkeypatch.setattr(
            "vcenter.host.vcenter_session", lambda *a, **k: pytest.fail("session opened")
        )
        with pytest.raises(SystemExit) as exc:
            _main(["licence"])
        assert exc.value.code == 2
        err = capsys.readouterr().err
        assert "vcenter.host licence" in err  # parser prog, as for ``autostart``
        assert "--host" in err

    # --- a session that cannot open is "could not check" (exit 2), never a traceback ---
    @staticmethod
    def _failing_session(monkeypatch: Any, exc: BaseException) -> None:
        @contextmanager
        def fake(*a: Any, role: str = "ro", **k: Any):
            raise exc
            yield  # pragma: no cover

        monkeypatch.setattr("vcenter.host.vcenter_session", fake)

    @pytest.mark.parametrize("mode", [[], ["--submit"], ["--ro"], ["--json"], ["--ro", "--json"]])
    def test_invalid_login_exits_2_one_line_stop_no_retry(
        self, monkeypatch: Any, capsys: Any, caplog: Any, mode: list[str]
    ) -> None:
        caplog.set_level(logging.DEBUG)
        self._failing_session(monkeypatch, vim.fault.InvalidLogin())
        self._env(monkeypatch)
        assert _main(["licence", "--host", HOST_NAME, *mode]) == 2  # raises on a traceback
        cap = capsys.readouterr()
        lines = [x for x in cap.err.splitlines() if x.strip()]
        assert len(lines) == 1
        assert "Traceback" not in cap.err + cap.out
        assert "stop" in lines[0].lower()
        assert "do not retry" in lines[0].lower()
        for key in (VC_KEY, ESXI_KEY):
            assert key not in cap.out + cap.err + caplog.text

    @pytest.mark.parametrize(
        "exc",
        [
            OSError("connection refused secret-detail-xyz"),
            ConnectionRefusedError("secret-detail-xyz"),
            ValueError(
                "VCENTER_PASSWORD is not set secret-detail-xyz"
            ),  # require_password, no password
            vim.fault.HostConnectFault(),
            vim.fault.NoPermission(),
        ],
        ids=["OSError", "ConnectionRefused", "ValueError", "HostConnectFault", "NoPermission"],
    )
    @pytest.mark.parametrize("mode", [[], ["--ro"]])
    def test_any_connect_fault_exits_2_one_line_type_name_only(
        self, monkeypatch: Any, capsys: Any, exc: BaseException, mode: list[str]
    ) -> None:
        self._failing_session(monkeypatch, exc)
        self._env(monkeypatch)
        assert _main(["licence", "--host", HOST_NAME, *mode]) == 2
        cap = capsys.readouterr()
        lines = [x for x in cap.err.splitlines() if x.strip()]
        assert len(lines) == 1
        assert "Traceback" not in cap.err + cap.out
        assert type(exc).__name__ in lines[0]
        assert "secret-detail-xyz" not in cap.out + cap.err  # the exception text is never echoed
        assert "do not retry" not in lines[0].lower()  # that advice is for a rejected login only
        for key in (VC_KEY, ESXI_KEY):
            assert key not in cap.out + cap.err

    def test_missing_password_through_the_real_session_exits_2(
        self, monkeypatch: Any, capsys: Any
    ) -> None:
        # No vcenter_session patch: the real one reaches require_password, which raises ValueError.
        for var in (
            "VCENTER_PASSWORD",
            "VCENTER_PASSWORD_RO",
            "VCENTER_PASSWORD_RW",
            "VCENTER_PASSWORD_OPS",
        ):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setattr("vcenter.client.load_settings", lambda: MagicMock(), raising=False)
        monkeypatch.setattr(
            "vcenter.client.require_password",
            lambda *a, **k: (_ for _ in ()).throw(ValueError("no password secret-detail-xyz")),
            raising=False,
        )
        self._env(monkeypatch)
        assert _main(["licence", "--host", HOST_NAME, "--ro"]) == 2
        cap = capsys.readouterr()
        assert "Traceback" not in cap.err + cap.out
        assert "secret-detail-xyz" not in cap.out + cap.err

    # --- key values from the environment are stripped ---
    def test_env_key_values_are_stripped(
        self, monkeypatch: Any, estate: Estate, capsys: Any
    ) -> None:
        self._session(monkeypatch, estate, [])
        self._env(monkeypatch, f"  {VC_KEY}\n", f"\t{ESXI_KEY} \n")
        assert _main(["licence", "--host", HOST_NAME, "--submit", "--json"]) == 0
        capsys.readouterr()
        assert ("add", VC_KEY) in estate.calls
        assert ("add", ESXI_KEY) in estate.calls
        assert ("update", HOST_MOID, ESXI_KEY) in estate.calls
        assert not [
            c
            for c in estate.calls
            if c[0] in ("add", "update", "decode") and c[-1] != c[-1].strip()
        ]

    def test_stripped_key_already_assigned_is_unchanged(
        self, monkeypatch: Any, capsys: Any
    ) -> None:
        e = Estate(vc_assigned=_lic(VC_KEY, total=1, unit="server"), host_assigned=_lic(ESXI_KEY))
        monkeypatch.setattr("vcenter.host.find_host", lambda c, n: e.host)
        self._session(monkeypatch, e, [])
        self._env(monkeypatch, f"{VC_KEY}\n", f" {ESXI_KEY}")
        assert _main(["licence", "--host", HOST_NAME, "--submit", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["status"] == "pass"
        assert e.writes() == []

    @pytest.mark.parametrize(("vc", "esxi"), [("   ", ESXI_KEY), (VC_KEY, "\n"), ("\t ", " ")])
    def test_whitespace_only_key_counts_as_missing(
        self, monkeypatch: Any, capsys: Any, vc: str, esxi: str
    ) -> None:
        monkeypatch.setattr(
            "vcenter.host.vcenter_session", lambda *a, **k: pytest.fail("session opened")
        )
        self._env(monkeypatch, vc, esxi)
        assert _main(["licence", "--host", HOST_NAME]) == 2
        cap = capsys.readouterr()
        assert VC_KEY not in cap.out + cap.err
        assert ESXI_KEY not in cap.out + cap.err

    # --- a rejected decode never puts the key in the output ---
    def test_decode_fault_through_the_cli_exits_2_and_hides_the_key(
        self, monkeypatch: Any, estate: Estate, capsys: Any, caplog: Any
    ) -> None:
        caplog.set_level(logging.DEBUG)

        def _boom(licenseKey: str) -> Any:  # noqa: N803
            raise vim.fault.InvalidLicense(licenseContent=licenseKey)

        estate.lm.DecodeLicense.side_effect = _boom
        self._session(monkeypatch, estate, [])
        self._env(monkeypatch)
        for extra in ([], ["--submit"]):
            assert _main(["licence", "--host", HOST_NAME, "--json", *extra]) == 2
            cap = capsys.readouterr()
            assert json.loads(cap.out)["status"] == "blocked"
            for key in (VC_KEY, ESXI_KEY):
                assert key not in cap.out + cap.err + caplog.text
        assert estate.writes() == []

    def test_help_exits_zero(self, capsys: Any) -> None:
        with pytest.raises(SystemExit) as exc:
            _main(["licence", "--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert "--submit" in out
        assert "vcenter.host licence" in out
