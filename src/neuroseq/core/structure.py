"""What a network is made of, as far as its substrate can say (numpy only).

Every network has neurons. Some also know where they are (positions), how
they are connected (a static weight matrix and/or weights over time stored
as a SynapseData data set) and which populations they form. Nothing is
invented: a substrate that does not report connectivity leaves it None.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from neuroseq.core.neurons import NeuronId
    from neuroseq.core.neurons import NeuronRegistry


@dataclass(frozen=True)
class ConnectivitySource:
    #: The current weights (n×n, rows = source, columns = target), or None.
    static: Callable[[], NDArray[np.floating] | None] = lambda: None
    #: Name of a SynapseData data set (without the group) with weights over
    #: time, looked up in the data groups of the network (its runs).
    over_time: str | None = None
    #: What the matrix values mean, e.g. "we (nS)" or "connected".
    unit: str = ""


@dataclass(frozen=True)
class NetworkStructure:
    neurons: NeuronRegistry
    #: (n, 2) or (n, 3) positions in neuron order, or None.
    positions: NDArray[np.floating] | None = None
    position_unit: str = ""
    connectivity: ConnectivitySource | None = None
    #: Populations or tags: name -> neuron ids.
    groups: Mapping[str, tuple[NeuronId, ...]] = field(default_factory=dict)

    def group_of(self, neuron_id: NeuronId) -> str:
        """The smallest group containing ``neuron_id`` (a subpopulation
        before its parent; "" when none)."""
        containing = [
            (len(members), name)
            for name, members in self.groups.items()
            if neuron_id in members
        ]
        return min(containing)[1] if containing else ""


def network_structure(network: Any) -> NetworkStructure:
    """``network.structure()`` when the network offers it, else its neurons."""
    structure = getattr(network, "structure", None)
    if callable(structure):
        return structure()
    return NetworkStructure(network.neurons())


def positions_from_locators(
    neurons: NeuronRegistry, x: str = "x", y: str = "y"
) -> NDArray[np.floating] | None:
    """Positions from locator data (e.g. ROI centroids); NaN for neurons
    without one (e.g. not mapped to a cell); None when none has one."""
    points = []
    for entry in neurons:
        data = entry.locator.data
        if x in data and y in data:
            points.append((float(data[x]), float(data[y])))
        else:
            points.append((np.nan, np.nan))
    array = np.asarray(points, dtype=float).reshape(-1, 2)
    return array if np.isfinite(array).any() else None


def groups_from_tags(neurons: NeuronRegistry) -> dict[str, tuple[NeuronId, ...]]:
    groups: dict[str, list[NeuronId]] = {}
    for entry in neurons:
        for tag in sorted(entry.tags):
            groups.setdefault(tag, []).append(entry.id)
    return {name: tuple(ids) for name, ids in groups.items()}
