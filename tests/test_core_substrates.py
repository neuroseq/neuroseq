from __future__ import annotations

import sys
import types
from collections.abc import Iterator

import pytest

from neuroseq.core import substrates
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
    assert "neuroseq_test_missing_substrate" in unavailable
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
    assert [a.kind for a in substrates.substrates()] == list(package.BUILTIN)


def test_roles_are_found_by_what_substrates_declare() -> None:
    imaging = substrates.imaging_substrate()
    imported = substrates.imported_data_substrate()
    assert imaging is not None and imaging.kind == "slice"
    assert imported is not None and imported.kind == "recorded"
    state = imaging.new_state()  # type: ignore[attr-defined]
    assert imaging.cell_count(state) == 0  # type: ignore[attr-defined]
