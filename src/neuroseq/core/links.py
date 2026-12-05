"""Links between networks (same tissue, model twin, derived) and neuron maps."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from neuroseq.core.neurons import NeuronId


class LinkKind(StrEnum):
    SAME_TISSUE = "same_tissue"
    TWIN = "twin"
    DERIVED = "derived"


@dataclass(frozen=True)
class NeuronMap:
    """Pairs (source neuron, target neuron); each side appears at most once."""

    pairs: tuple[tuple[NeuronId, NeuronId], ...] = ()

    def __post_init__(self) -> None:
        sources = [s for s, _ in self.pairs]
        targets = [t for _, t in self.pairs]
        if len(set(sources)) != len(sources) or len(set(targets)) != len(targets):
            raise ValueError("A neuron may appear at most once on each side of a map.")

    def target_for(self, source: NeuronId) -> NeuronId | None:
        return next((t for s, t in self.pairs if s == source), None)

    def source_for(self, target: NeuronId) -> NeuronId | None:
        return next((s for s, t in self.pairs if t == target), None)

    def inverted(self) -> NeuronMap:
        return NeuronMap(tuple((t, s) for s, t in self.pairs))

    def to_dict(self) -> dict[str, Any]:
        return {"pairs": [[int(s), int(t)] for s, t in self.pairs]}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> NeuronMap:
        return cls(
            tuple((NeuronId(int(s)), NeuronId(int(t))) for s, t in payload["pairs"])
        )


@dataclass(frozen=True)
class NetworkLink:
    id: str
    kind: LinkKind
    source_id: str
    target_id: str
    neuron_map: NeuronMap = NeuronMap()
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": str(self.kind),
            "source_id": self.source_id,
            "target_id": self.target_id,
            "neuron_map": self.neuron_map.to_dict(),
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> NetworkLink:
        return cls(
            str(payload["id"]),
            LinkKind(payload["kind"]),
            str(payload["source_id"]),
            str(payload["target_id"]),
            NeuronMap.from_dict(payload.get("neuron_map", {"pairs": []})),
            str(payload.get("note", "")),
        )
