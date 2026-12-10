"""The recorded-data substrate's adapter (template role: adapter).

Creates, saves and loads recorded networks (network.py); networks of this
kind stand for imported recordings (``holds_imported_data``).
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from typing import Any

from neuroseq.core.network import NeuralNetwork
from neuroseq.core.substrates import ArchivePayload
from neuroseq.core.substrates import BaseAdapter
from neuroseq.core.substrates import register_substrate
from neuroseq.substrates.recorded import KIND
from neuroseq.substrates.recorded import VERSION
from neuroseq.substrates.recorded.network import RecordedNetwork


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
