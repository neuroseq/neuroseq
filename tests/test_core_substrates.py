from __future__ import annotations

import sys
import types
from collections.abc import Iterator

import pytest

from neuroseq.core import substrates
from neuroseq.core.extensions import AdoptsOtherKinds
from neuroseq.core.extensions import KeepsProjectState
from neuroseq.core.extensions import ReadsOlderFiles
from neuroseq.core.substrates import register_substrate
from neuroseq.core.substrates import substrate
from tests.fake_network import FakeAdapter


@pytest.fixture(autouse=True)
def clean_registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    substrates._reset_registry_for_tests()
    monkeypatch.setattr(substrates.metadata, "entry_points", lambda group: [])
    yield
    substrates._reset_registry_for_tests()


def test_register_and_find() -> None:
    adapter = FakeAdapter()
    register_substrate(adapter)
    register_substrate(adapter)  # same object again is fine
    assert substrate("fake") is adapter
    assert adapter in substrates.substrates()
    with pytest.raises(ValueError):
        register_substrate(FakeAdapter())


def test_failing_builtin_is_recorded_not_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    good = types.ModuleType("neuroseq_test_good_substrate")
    good.__dict__["ADAPTER"] = None
    monkeypatch.setitem(sys.modules, "neuroseq_test_good_substrate", good)
    monkeypatch.setattr(
        substrates,
        "builtin_substrate_modules",
        lambda: ("neuroseq_test_missing_substrate", "neuroseq_test_good_substrate"),
    )
    assert substrate("fake") is None
    unavailable = substrates.unavailable_substrates()
    assert "neuroseq_test_missing_substrate" in unavailable  # not under the package
    assert "neuroseq_test_good_substrate" not in unavailable


def test_entry_points_are_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    class EntryPoint:
        def __init__(self, name, loaded):
            self.name, self._loaded = name, loaded

        def load(self):
            if isinstance(self._loaded, Exception):
                raise self._loaded
            return self._loaded

    monkeypatch.setattr(
        substrates.metadata,
        "entry_points",
        lambda group: [
            EntryPoint("fake", FakeAdapter),
            EntryPoint("broken", ImportError("no lib")),
        ],
    )
    assert isinstance(substrate("fake"), FakeAdapter)
    assert "broken" in substrates.unavailable_substrates()


class _DuckTypedAdapter:
    """An adapter written against the old duck-typed surface."""

    kind = "duck"
    display_name = "Duck"
    version = "1"
    max_per_project = None


def test_adapters_must_subclass_base_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(TypeError, match="BaseAdapter"):
        register_substrate(_DuckTypedAdapter())  # type: ignore[arg-type]

    class EntryPoint:
        name = "duck"

        def load(self):
            return _DuckTypedAdapter

    monkeypatch.setattr(
        substrates.metadata, "entry_points", lambda group: [EntryPoint()]
    )
    assert substrate("duck") is None
    assert "BaseAdapter" in substrates.unavailable_substrates()["duck"]


def test_optional_adapter_members_have_defaults() -> None:
    adapter = FakeAdapter()
    assert adapter.default_network_name == "Fake"
    assert adapter.legacy_kinds == () and adapter.analysis_plugin_dirs == ()
    assert not (adapter.in_new_projects or adapter.always_saved)
    assert not adapter.holds_imported_data and adapter.gui_module is None
    assert adapter.load_settings({"a": 1}, {}) == {"a": 1}
    assert adapter.load_settings(None, {}) == {}
    # What only some substrates do is a feature protocol, not a default.
    assert not isinstance(
        adapter, KeepsProjectState | ReadsOlderFiles | AdoptsOtherKinds
    )


def test_adapter_archive_round_trip() -> None:
    adapter = FakeAdapter()
    network = adapter.create({"n_neurons": 6}, name="N")
    payload = adapter.to_archive(network)
    restored = adapter.from_archive(payload, network_id=network.id, name="N")
    assert len(restored.neurons()) == 6 and restored.id == network.id


def test_builtin_substrates_come_from_the_substrates_package() -> None:
    from neuroseq import substrates as package

    modules = substrates.builtin_substrate_modules()
    assert modules == tuple(f"neuroseq.substrates.{n}.adapter" for n in package.BUILTIN)
    missing = substrates.unavailable_substrates()
    assert [a.kind for a in substrates.substrates()] == [
        kind for kind in package.BUILTIN if kind not in missing
    ]


def test_a_private_substrate_without_its_package_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Public NeuroSeq ships only the adapter of a private substrate; without
    the package it is listed as unavailable, with the reason."""
    with pytest.raises(substrates.PrivateBackendMissing, match="available on request"):
        substrates.private_adapter("x", "neuroseq_test_no_such_backend", "X")
    backend = types.ModuleType("neuroseq_test_backend")
    backend.__dict__["ADAPTER"] = FakeAdapter()
    monkeypatch.setitem(sys.modules, "neuroseq_test_backend", backend)
    assert substrates.private_adapter("fake", "neuroseq_test_backend", "F") is (
        backend.ADAPTER
    )
    with pytest.raises(ImportError, match="no ADAPTER of kind"):
        substrates.private_adapter("other", "neuroseq_test_backend", "F")
    monkeypatch.setattr(
        substrates,
        "builtin_substrate_modules",
        lambda: ("neuroseq.substrates.private_x.adapter",),
    )

    def missing(name, *args, **kwargs):
        raise substrates.PrivateBackendMissing("X needs the private package 'p'.")

    real_import = substrates.importlib.import_module
    monkeypatch.setattr(
        substrates.importlib,
        "import_module",
        lambda name, *a: (
            missing(name) if "private_x" in name else real_import(name, *a)
        ),
    )
    assert substrates.unavailable_substrates()["private_x"] == (
        "X needs the private package 'p'."
    )


def test_roles_are_found_by_what_substrates_declare() -> None:
    imaging = substrates.imaging_substrate()
    imported = substrates.imported_data_substrate()
    assert imaging is not None and imaging.kind == "biological_network"
    assert imported is not None and imported.kind == "recorded"
    from neuroseq.project import Project

    assert substrates.imaging_ops().segmentation_cell_count(Project()) == 0
