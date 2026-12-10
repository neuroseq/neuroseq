"""A recorded network: the home of imported data (kind "recorded").

Patch-clamp files, a colleague's suite2p output, published datasets:
NeuroSeq never controlled these neurons, but analyses, comparisons and
links (DERIVED, TWIN) can still refer to the network the data came from.
It takes no input (execution mode NONE); its neurons and observables follow
the data groups attached to it.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from typing import Any

from neuroseq.core.calibration import Calibration
from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.capabilities import ObservableCapability
from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.network import BaseNetwork
from neuroseq.core.network import NeuralNetwork
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.core.substrates import ArchivePayload
from neuroseq.core.substrates import BaseAdapter
from neuroseq.core.substrates import register_substrate

KIND = "recorded"
VERSION = "1"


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


class RecordedAdapter(BaseAdapter):
    kind = KIND
    display_name = "Recorded data"
    #: Imported data groups get a network of this kind when the user asks
    #: for a new one (core.substrates.imported_data_substrate).
    holds_imported_data = True
    version = VERSION
    max_per_project: int | None = None
    #: Saved even without network definitions (it describes recorded data).
    always_saved = True

    def default_config(self) -> dict[str, Any]:
        return {"n_neurons": 0, "kinds": [], "source": ""}

    def create(
        self, config: Mapping[str, Any], *, name: str, network_id: str | None = None
    ) -> RecordedNetwork:
        return RecordedNetwork(
            n_neurons=int(config.get("n_neurons", 0)),
            kinds=tuple(str(k) for k in config.get("kinds", ())),
            source=str(config.get("source", "")),
            name=name,
            network_id=network_id,
        )

    def to_archive(
        self, network: NeuralNetwork, *, include_state: bool = True
    ) -> ArchivePayload:
        assert isinstance(network, RecordedNetwork)
        return ArchivePayload(
            {
                "kind": KIND,
                "adapter_version": VERSION,
                "schema": 1,
                "config": {
                    "n_neurons": network.n_neurons,
                    "kinds": list(network.kinds),
                    "source": network.source,
                },
            }
        )

    def from_archive(
        self,
        payload: ArchivePayload,
        *,
        network_id: str,
        name: str,
        report: Callable[[int], None] | None = None,
    ) -> RecordedNetwork:
        return self.create(
            payload.manifest.get("config", {}), name=name, network_id=network_id
        )


ADAPTER = RecordedAdapter()
register_substrate(ADAPTER)
