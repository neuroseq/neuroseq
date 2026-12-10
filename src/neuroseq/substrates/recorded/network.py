"""A recorded network: the home of imported data (kind "recorded").

Patch-clamp files, a colleague's suite2p output, published datasets:
NeuroSeq never controlled these neurons, but analyses, comparisons and
links (DERIVED, TWIN) can still refer to the network the data came from.
It takes no input (execution mode NONE); its neurons and observables follow
the data groups attached to it.

Template role: the network (see substrates/template).
"""

from __future__ import annotations

from neuroseq.core.calibration import Calibration
from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.capabilities import ObservableCapability
from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.network import BaseNetwork
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.substrates.recorded import KIND
from neuroseq.substrates.recorded import VERSION


class RecordedNetwork(BaseNetwork):
    substrate = KIND
    adapter_version = VERSION

    def __init__(
        self,
        *,
        n_neurons: int = 0,
        kinds: tuple[str, ...] = (),
        source: str = "",
        name: str = "Recording",
        network_id: str | None = None,
    ) -> None:
        super().__init__(network_id=network_id, name=name)
        self.n_neurons = int(n_neurons)
        self.kinds = tuple(dict.fromkeys(kinds))
        #: Where the data came from (free text: file, lab, publication).
        self.source = source

    def neurons(self) -> NeuronRegistry:
        return NeuronRegistry.range(self.n_neurons, KIND)

    def capabilities(self) -> Capabilities:
        observables = []
        for kind in self.kinds:
            try:
                observables.append(ObservableCapability(ObservableKind(kind), ""))
            except ValueError:
                continue
        return Capabilities(
            observables=tuple(observables),
            execution_modes=frozenset({ExecutionMode.NONE}),
            notes=("Imported data; NeuroSeq does not control this network.",),
        )

    def calibration(self) -> Calibration:
        """No inputs, so nothing to calibrate."""
        return Calibration()

    def include_data(self, n_neurons: int, kinds: tuple[str, ...]) -> None:
        """Grow to cover a newly attached data group."""
        self.n_neurons = max(self.n_neurons, int(n_neurons))
        self.kinds = tuple(dict.fromkeys((*self.kinds, *kinds)))
