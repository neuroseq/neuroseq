"""Python-model substrate: the adapter, and finding a project's network
(template role: adapter). Networks are in network.py.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from collections.abc import Mapping
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from neuroseq.core.network import NeuralNetwork
from neuroseq.core.substrates import ArchivePayload
from neuroseq.core.substrates import BaseAdapter
from neuroseq.core.substrates import LegacyNetwork
from neuroseq.core.substrates import register_substrate

if TYPE_CHECKING:
    from neuroseq.project import Project

from neuroseq.substrates.python_model import KIND
from neuroseq.substrates.python_model import VERSION
from neuroseq.substrates.python_model.network import PythonModelNetwork
from neuroseq.substrates.python_model.network import default_name


def _json_default(value: object) -> object:
    """numpy scalars/arrays in parameters as plain JSON values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")


class PythonModelAdapter(BaseAdapter):
    kind = KIND
    display_name = "Python model"
    version = VERSION
    max_per_project: int | None = None
    SCHEMA = 1

    def read_v2_archive(
        self,
        zf: Any,
        metadata: Mapping[str, Any],
        entries: list[dict],
        report: Any = None,
        **_options: Any,
    ) -> list[LegacyNetwork]:
        """A version-2 archive's external simulate function as a network
        (before the refactor it took precedence over the Brian2 model)."""
        source = metadata.get("external_simulate_path")
        if not source:
            return []
        network = self.create(
            {"source": source, "params": metadata.get("external_simulate_params", {})},
            name=default_name(str(source)),
        )
        return [LegacyNetwork(network, activate=True)]

    def default_config(self) -> dict[str, Any]:
        return {"source": "", "params": {}}

    def create(
        self, config: Mapping[str, Any], *, name: str, network_id: str | None = None
    ) -> PythonModelNetwork:
        return PythonModelNetwork(
            str(config["source"]),
            config.get("params") or {},
            name=name,
            network_id=network_id,
        )

    def to_archive(
        self, network: NeuralNetwork, *, include_state: bool = True
    ) -> ArchivePayload:
        assert isinstance(network, PythonModelNetwork)
        manifest = {
            "kind": KIND,
            "adapter_version": VERSION,
            "schema": self.SCHEMA,
            "source": network.source,
            "time_run_s": network.time_run_s,
            "ports": network.port_calibration_dict(),
        }
        params = json.dumps(network.params, default=_json_default).encode()
        return ArchivePayload(manifest, {"params.json": params})

    def from_archive(
        self,
        payload: ArchivePayload,
        *,
        network_id: str,
        name: str,
        report: Callable[[int], None] | None = None,
    ) -> PythonModelNetwork:
        params = json.loads(payload.blobs.get("params.json", b"{}").decode())
        network = PythonModelNetwork(
            str(payload.manifest["source"]), params, network_id=network_id, name=name
        )
        network.time_run_s = float(payload.manifest.get("time_run_s", 0.0))
        network.load_port_calibration(payload.manifest.get("ports", {}))
        return network


ADAPTER = PythonModelAdapter()
register_substrate(ADAPTER)


def add_python_model_network(
    project: Project,
    source: str,
    params: Mapping[str, Mapping[str, Any]] | None = None,
    name: str | None = None,
    *,
    activate: bool = False,
) -> PythonModelNetwork:
    """``project.new_network("python_model", ...)``, typed; named after its
    source by default."""
    network = project.new_network(
        KIND,
        {"source": source, "params": params or {}},
        name=name or default_name(source),
        activate=activate,
    )
    assert isinstance(network, PythonModelNetwork)
    return network


def python_model_network(project: Project) -> PythonModelNetwork | None:
    """The project's (first) Python-model network, if any."""
    for network in project.networks.values():
        if isinstance(network, PythonModelNetwork):
            return network
    return None


def require_python_model_network(project: Project) -> PythonModelNetwork:
    """The project's (first) Python-model network; ValueError if none."""
    network = python_model_network(project)
    if network is None:
        raise ValueError("The project has no Python model.")
    return network
