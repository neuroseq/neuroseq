"""Which neuron of a network each stimulus channel (input array column)
is assigned to (ID assignment)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any

from neuroseq.core.neurons import NeuronId
from neuroseq.core.neurons import NeuronRegistry

if TYPE_CHECKING:
    from neuroseq.core.links import NeuronMap


@dataclass(frozen=True)
class IdAssignment:
    """Channel k (StimArray column k) to a neuron id, or None (unbound)."""

    targets: tuple[NeuronId | None, ...] = ()

    @classmethod
    def identity(cls, n_channels: int) -> IdAssignment:
        return cls(tuple(NeuronId(i) for i in range(n_channels)))

    @classmethod
    def from_registry(cls, registry: NeuronRegistry) -> IdAssignment:
        return cls(registry.ids())

    @property
    def n_channels(self) -> int:
        return len(self.targets)

    def neuron_for(self, channel: int) -> NeuronId | None:
        if 0 <= channel < len(self.targets):
            return self.targets[channel]
        return None

    def channels_for(self, neuron_id: NeuronId) -> tuple[int, ...]:
        return tuple(i for i, target in enumerate(self.targets) if target == neuron_id)

    def via(self, neuron_map: NeuronMap) -> IdAssignment:
        """This assignment carried over a link: each channel goes to the neuron
        its target maps to (unmapped targets become unbound, which the
        generic compile checks report)."""
        return IdAssignment(
            tuple(
                None if target is None else neuron_map.target_for(target)
                for target in self.targets
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {"targets": [None if t is None else int(t) for t in self.targets]}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> IdAssignment:
        return cls(
            tuple(None if t is None else NeuronId(int(t)) for t in payload["targets"])
        )
