"""Template role: the adapter (the registry's entry for this substrate).

It names the substrate, creates networks from a config and saves/loads
them (delegating to archive.py). Optional BaseAdapter members keep their
defaults except ``developer_only``: menus offer the template substrate
only in developer mode. ``ADAPTER`` is what the registry imports.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from typing import Any

from neuroseq.core.network import NeuralNetwork
from neuroseq.core.substrates import ArchivePayload
from neuroseq.core.substrates import BaseAdapter
from neuroseq.core.substrates import register_substrate
from neuroseq.substrates.template import KIND
from neuroseq.substrates.template import VERSION
from neuroseq.substrates.template import archive
from neuroseq.substrates.template.config import TemplateConfig
from neuroseq.substrates.template.network import TemplateNetwork


class TemplateAdapter(BaseAdapter):
    kind = KIND
    display_name = "Template network"
    version = VERSION
    developer_only = True

    def default_config(self) -> dict[str, Any]:
        return TemplateConfig().to_dict()

    def create(
        self,
        config: Mapping[str, Any],
        *,
        name: str,
        network_id: str | None = None,
    ) -> TemplateNetwork:
        return TemplateNetwork(
            TemplateConfig.from_dict(config), network_id=network_id, name=name
        )

    def to_archive(
        self, network: NeuralNetwork, *, include_state: bool = True
    ) -> ArchivePayload:
        assert isinstance(network, TemplateNetwork)
        return archive.to_payload(network, include_state=include_state)

    def from_archive(
        self,
        payload: ArchivePayload,
        *,
        network_id: str,
        name: str,
        report: Callable[[int], None] | None = None,
    ) -> TemplateNetwork:
        manifest = archive.migrate(dict(payload.manifest))
        network = self.create(
            manifest.get("config", {}), name=name, network_id=network_id
        )
        network.load_port_calibration(manifest.get("ports", {}))
        state, checkpoints = archive.read_state(payload)
        if state:
            network.load_state_arrays(state)
        network.load_checkpoints(checkpoints)
        return network


ADAPTER = TemplateAdapter()
register_substrate(ADAPTER)
