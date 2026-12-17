"""Neuron identity: stable ids within a network, and where each neuron lives."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from types import MappingProxyType
from typing import Any
from typing import NewType

NeuronId = NewType("NeuronId", int)


@dataclass(frozen=True)
class NeuronLocator:
    """Where a neuron lives on its substrate.

    ``kind`` is adapter-defined ("simulator", "device", "cellpose_roi",
    "recorded"); ``data`` is JSON-safe, e.g. ``{"index": 3}`` or
    ``{"roi": 17, "x": 210.5, "y": 88.0}``.
    """

    kind: str
    data: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "data", MappingProxyType(dict(self.data)))

    def __hash__(self) -> int:
        return hash((self.kind, tuple(sorted(self.data.items(), key=str))))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "data": dict(self.data)}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> NeuronLocator:
        return cls(str(payload["kind"]), dict(payload.get("data", {})))


@dataclass(frozen=True)
class NeuronEntry:
    id: NeuronId
    label: str
    locator: NeuronLocator
    tags: frozenset[str] = frozenset()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": int(self.id),
            "label": self.label,
            "locator": self.locator.to_dict(),
            "tags": sorted(self.tags),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> NeuronEntry:
        return cls(
            NeuronId(int(payload["id"])),
            str(payload["label"]),
            NeuronLocator.from_dict(payload["locator"]),
            frozenset(payload.get("tags", ())),
        )


class NeuronRegistry:
    """Immutable, ordered collection of neurons with unique ids."""

    def __init__(self, entries: Iterable[NeuronEntry] = ()) -> None:
        self._entries = tuple(entries)
        self._by_id = {entry.id: entry for entry in self._entries}
        if len(self._by_id) != len(self._entries):
            raise ValueError("Neuron ids must be unique within a registry.")

    @classmethod
    def range(cls, n: int, kind: str, label_prefix: str = "N") -> NeuronRegistry:
        """Neurons 0..n-1 with locator data ``{"index": i}``."""
        return cls(
            NeuronEntry(
                NeuronId(i), f"{label_prefix}{i}", NeuronLocator(kind, {"index": i})
            )
            for i in range(n)
        )

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self) -> Iterator[NeuronEntry]:
        return iter(self._entries)

    def __contains__(self, neuron_id: object) -> bool:
        return neuron_id in self._by_id

    def __eq__(self, other: object) -> bool:
        return isinstance(other, NeuronRegistry) and self._entries == other._entries

    def __hash__(self) -> int:
        return hash(self._entries)

    def __repr__(self) -> str:
        return f"NeuronRegistry({len(self)} neurons)"

    def ids(self) -> tuple[NeuronId, ...]:
        return tuple(entry.id for entry in self._entries)

    def get(self, neuron_id: NeuronId) -> NeuronEntry:
        return self._by_id[neuron_id]

    def with_tag(self, tag: str) -> tuple[NeuronEntry, ...]:
        return tuple(entry for entry in self._entries if tag in entry.tags)

    def replaced(self, entries: Iterable[NeuronEntry]) -> NeuronRegistry:
        return NeuronRegistry(entries)

    def to_dict(self) -> dict[str, Any]:
        return {"neurons": [entry.to_dict() for entry in self._entries]}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> NeuronRegistry:
        return cls(NeuronEntry.from_dict(item) for item in payload.get("neurons", ()))
