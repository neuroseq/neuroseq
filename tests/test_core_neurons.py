from __future__ import annotations

import json

import pytest

from neuroseq.core.neurons import NeuronEntry
from neuroseq.core.neurons import NeuronId
from neuroseq.core.neurons import NeuronLocator
from neuroseq.core.neurons import NeuronRegistry


def _entry(i: int, *tags: str) -> NeuronEntry:
    return NeuronEntry(
        NeuronId(i),
        f"ROI {i}",
        NeuronLocator("cellpose_roi", {"roi": i, "x": 1.5}),
        frozenset(tags),
    )


def test_range_registry_ids_labels_and_locators() -> None:
    registry = NeuronRegistry.range(3, "brian2")
    assert registry.ids() == (0, 1, 2)
    assert [e.label for e in registry] == ["N0", "N1", "N2"]
    assert registry.get(NeuronId(2)).locator.data["index"] == 2
    assert NeuronId(1) in registry and NeuronId(3) not in registry
    assert len(registry) == 3


def test_duplicate_ids_are_refused() -> None:
    with pytest.raises(ValueError):
        NeuronRegistry([_entry(1), _entry(1)])


def test_with_tag_and_replaced() -> None:
    registry = NeuronRegistry([_entry(0, "opsin+"), _entry(1), _entry(2, "opsin+")])
    assert [e.id for e in registry.with_tag("opsin+")] == [0, 2]
    assert registry.replaced([_entry(5)]).ids() == (5,)
    assert registry.ids() == (0, 1, 2)


def test_locator_data_is_read_only() -> None:
    locator = NeuronLocator("x", {"a": 1})
    with pytest.raises(TypeError):
        locator.data["a"] = 2  # type: ignore[index]


def test_round_trip_through_json() -> None:
    registry = NeuronRegistry([_entry(0, "opsin+"), _entry(7)])
    restored = NeuronRegistry.from_dict(json.loads(json.dumps(registry.to_dict())))
    assert restored == registry
