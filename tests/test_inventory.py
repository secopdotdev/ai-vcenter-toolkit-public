"""Hermetic tests for vcenter.inventory helpers."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pyVmomi import vim

import vcenter.inventory as inv

# ---------------------------------------------------------------------------
# Helpers: build a fake content + view
# ---------------------------------------------------------------------------


def _make_content(view_objects: list) -> tuple[MagicMock, MagicMock]:
    """Return (content_mock, view_mock) wired so CreateContainerView -> view_mock."""
    view_mock = MagicMock()
    view_mock.view = view_objects
    view_mock.Destroy = MagicMock()

    content = MagicMock()
    content.viewManager.CreateContainerView.return_value = view_mock
    return content, view_mock


def _named(obj: object, name: str) -> object:
    """Attach a .name attribute to any object (useful for plain MagicMocks)."""
    obj.name = name  # type: ignore[attr-defined]
    return obj


# ---------------------------------------------------------------------------
# find_by_name
# ---------------------------------------------------------------------------


class TestFindByName:
    def test_returns_matching_object(self):
        target = MagicMock()
        target.name = "vm-alpha"
        other = MagicMock()
        other.name = "vm-beta"

        content, view = _make_content([other, target])
        result = inv.find_by_name(content, vim.VirtualMachine, "vm-alpha")

        assert result is target

    def test_returns_none_on_miss(self):
        obj = MagicMock()
        obj.name = "vm-beta"

        content, view = _make_content([obj])
        result = inv.find_by_name(content, vim.VirtualMachine, "vm-missing")

        assert result is None

    def test_destroy_called_on_hit(self):
        obj = MagicMock()
        obj.name = "vm-hit"

        content, view = _make_content([obj])
        inv.find_by_name(content, vim.VirtualMachine, "vm-hit")

        view.Destroy.assert_called_once()

    def test_destroy_called_on_miss(self):
        obj = MagicMock()
        obj.name = "vm-other"

        content, view = _make_content([obj])
        inv.find_by_name(content, vim.VirtualMachine, "vm-missing")

        view.Destroy.assert_called_once()

    def test_destroy_called_on_exception(self):
        """Destroy must run even when iteration raises."""
        view_mock = MagicMock()
        view_mock.view = None  # iterating None raises TypeError
        view_mock.Destroy = MagicMock()

        content = MagicMock()
        content.viewManager.CreateContainerView.return_value = view_mock

        with pytest.raises(TypeError):
            inv.find_by_name(content, vim.VirtualMachine, "any")

        view_mock.Destroy.assert_called_once()


# ---------------------------------------------------------------------------
# Typed wrappers (smoke: correct vim type passed to CreateContainerView)
# ---------------------------------------------------------------------------


class TestTypedWrappers:
    def _vimtype_used(self, content: MagicMock) -> type:
        call_args = content.viewManager.CreateContainerView.call_args
        return call_args[0][1][0]  # positional arg [1] is the type list

    def _make_empty(self) -> MagicMock:
        content, _ = _make_content([])
        return content

    def test_find_vm_uses_virtual_machine(self):
        content = self._make_empty()
        inv.find_vm(content, "x")
        assert self._vimtype_used(content) is vim.VirtualMachine

    def test_find_template_uses_virtual_machine(self):
        content = self._make_empty()
        inv.find_template(content, "x")
        assert self._vimtype_used(content) is vim.VirtualMachine

    def test_find_folder_uses_folder(self):
        content = self._make_empty()
        inv.find_folder(content, "x")
        assert self._vimtype_used(content) is vim.Folder

    def test_find_resource_pool_uses_resource_pool(self):
        content = self._make_empty()
        inv.find_resource_pool(content, "x")
        assert self._vimtype_used(content) is vim.ResourcePool

    def test_find_datastore_uses_datastore(self):
        content = self._make_empty()
        inv.find_datastore(content, "x")
        assert self._vimtype_used(content) is vim.Datastore

    def test_find_network_uses_network(self):
        content = self._make_empty()
        inv.find_network(content, "x")
        assert self._vimtype_used(content) is vim.Network

    def test_find_host_uses_host_system(self):
        content = self._make_empty()
        inv.find_host(content, "x")
        assert self._vimtype_used(content) is vim.HostSystem

    def test_find_cluster_uses_cluster_compute_resource(self):
        content = self._make_empty()
        inv.find_cluster(content, "x")
        assert self._vimtype_used(content) is vim.ClusterComputeResource

    def test_find_datacenter_uses_datacenter(self):
        content = self._make_empty()
        inv.find_datacenter(content, "x")
        assert self._vimtype_used(content) is vim.Datacenter


# ---------------------------------------------------------------------------
# find_template — template-flag guard
# ---------------------------------------------------------------------------


class _FakeConfig:
    """Minimal stand-in for VirtualMachine.config."""

    def __init__(self, is_template: bool) -> None:
        self.template = is_template


class _FakeVM:
    """Minimal stand-in with .name and .config.template."""

    def __init__(self, name: str, is_template: bool) -> None:
        self.name = name
        self.config = _FakeConfig(is_template)


class TestFindTemplate:
    def test_returns_template_vm_when_template_flag_true(self):
        fake = _FakeVM("my-tmpl", is_template=True)
        content, _ = _make_content([fake])
        result = inv.find_template(content, "my-tmpl")
        assert result is fake

    def test_raises_value_error_when_template_flag_false(self):
        fake = _FakeVM("live-vm", is_template=False)
        content, _ = _make_content([fake])
        with pytest.raises(ValueError, match="live VM"):
            inv.find_template(content, "live-vm")

    def test_raises_names_the_vm(self):
        fake = _FakeVM("my-live-vm", is_template=False)
        content, _ = _make_content([fake])
        with pytest.raises(ValueError, match="my-live-vm"):
            inv.find_template(content, "my-live-vm")

    def test_returns_none_when_absent(self):
        content, _ = _make_content([])
        result = inv.find_template(content, "ghost-tmpl")
        assert result is None


# ---------------------------------------------------------------------------
# all_of
# ---------------------------------------------------------------------------


class TestAllOf:
    def test_returns_view_list(self):
        objs = [MagicMock(), MagicMock()]
        content, view = _make_content(objs)
        result = inv.all_of(content, vim.VirtualMachine)
        assert result == objs

    def test_destroy_called(self):
        content, view = _make_content([])
        inv.all_of(content, vim.VirtualMachine)
        view.Destroy.assert_called_once()


# ---------------------------------------------------------------------------
# count_inventory
# ---------------------------------------------------------------------------


class TestCountInventory:
    def _build_mixed_view(self) -> list:
        return [
            vim.Datacenter("datacenter-1"),
            vim.Datacenter("datacenter-2"),
            vim.ClusterComputeResource("domain-c1"),
            vim.HostSystem("host-1"),
            vim.HostSystem("host-2"),
            vim.HostSystem("host-3"),
            vim.VirtualMachine("vm-1"),
            vim.VirtualMachine("vm-2"),
            vim.VirtualMachine("vm-3"),
            vim.VirtualMachine("vm-4"),
        ]

    def test_counts_are_correct(self):
        content, view = _make_content(self._build_mixed_view())
        counts = inv.count_inventory(content)

        assert counts["datacenters"] == 2
        assert counts["clusters"] == 1
        assert counts["hosts"] == 3
        assert counts["vms"] == 4

    def test_returns_all_keys(self):
        content, view = _make_content([])
        counts = inv.count_inventory(content)
        assert set(counts.keys()) == {"datacenters", "clusters", "hosts", "vms"}

    def test_empty_view_all_zeros(self):
        content, view = _make_content([])
        counts = inv.count_inventory(content)
        assert all(v == 0 for v in counts.values())

    def test_destroy_called(self):
        content, view = _make_content(self._build_mixed_view())
        inv.count_inventory(content)
        view.Destroy.assert_called_once()

    def test_uses_managed_entity_vimtype(self):
        content, _ = _make_content([])
        inv.count_inventory(content)
        vimtype = content.viewManager.CreateContainerView.call_args[0][1][0]
        assert vimtype is vim.ManagedEntity


# ---------------------------------------------------------------------------
# Two objects with one name is an error, never "the first one"
# ---------------------------------------------------------------------------


def test_duplicate_name_is_an_error_naming_every_match():
    first = SimpleNamespace(name="dup", _moId="vm-1")
    second = SimpleNamespace(name="dup", _moId="vm-2")
    content, view = _make_content([first, SimpleNamespace(name="other"), second])

    with pytest.raises(inv.DuplicateNameError, match=r"2 VirtualMachine.*'dup'.*vm-1, vm-2"):
        inv.find_by_name(content, vim.VirtualMachine, "dup")

    view.Destroy.assert_called_once()


@pytest.mark.parametrize("finder", [inv.find_vm, inv.find_host, inv.find_resource_pool])
def test_duplicate_name_is_rejected_by_typed_wrappers(finder):
    content, _ = _make_content(
        [SimpleNamespace(name="dup", _moId="a"), SimpleNamespace(name="dup", _moId="b")]
    )
    with pytest.raises(inv.DuplicateNameError):
        finder(content, "dup")


def test_duplicate_name_still_lists_every_vm_through_find_vms():
    content, _ = _make_content([SimpleNamespace(name="dup"), SimpleNamespace(name="dup")])
    assert len(inv.find_vms(content, "dup")) == 2
