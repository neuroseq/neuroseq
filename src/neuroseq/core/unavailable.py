"""Placeholder for a network whose adapter is missing on this computer."""

from __future__ import annotations

from typing import Any

from neuroseq.core.calibration import Calibration
from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.network import BaseNetwork
from neuroseq.core.network import NetworkState
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.core.substrates import ArchivePayload


class UnavailableNetwork(BaseNetwork):
    """Keeps the archive payload byte for byte, so saving loses nothing.

    It stays UNAVAILABLE, so the shared lifecycle refuses it: compile gives a
    ``substrate_unavailable`` error, prepare and submit failed handles, all
    with ``reason``.
    """

    def __init__(
        self, payload: ArchivePayload, *, network_id: str, name: str, reason: str
    ) -> None:
        super().__init__(
            network_id=network_id, name=name, state=NetworkState.UNAVAILABLE
        )
        self.payload = payload
        self.reason = reason
        self.substrate = str(payload.manifest.get("kind", "unknown"))
        self.adapter_version = str(payload.manifest.get("adapter_version", "?"))
        self._fault_message = reason

    def neurons(self) -> NeuronRegistry:
        return NeuronRegistry()

    def capabilities(self) -> Capabilities:
        return Capabilities(execution_modes=frozenset({ExecutionMode.NONE}))

    def calibration(self) -> Calibration:
        return Calibration()

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "reason": self.reason}
