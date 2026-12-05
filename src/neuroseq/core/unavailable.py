"""Placeholder for a network whose adapter is missing on this computer."""

from __future__ import annotations

from typing import Any

from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.compile import BlockRequest
from neuroseq.core.compile import CompiledBlock
from neuroseq.core.compile import CompileIssue
from neuroseq.core.compile import CompileReport
from neuroseq.core.compile import Severity
from neuroseq.core.compile import block_content_hash
from neuroseq.core.network import BaseNetwork
from neuroseq.core.network import NetworkState
from neuroseq.core.runs import RunHandle
from neuroseq.core.substrates import ArchivePayload


class UnavailableNetwork(BaseNetwork):
    """Keeps the archive payload byte for byte, so saving loses nothing."""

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

    def capabilities(self) -> Capabilities:
        return Capabilities(execution_modes=frozenset({ExecutionMode.NONE}))

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "reason": self.reason}

    def compile(self, request: BlockRequest) -> CompiledBlock:
        report = CompileReport(
            (
                CompileIssue(
                    Severity.ERROR,
                    "substrate_unavailable",
                    f"'{self.name}' cannot run here: {self.reason}",
                ),
            )
        )
        return CompiledBlock(request, self.id, report, block_content_hash(request))

    def prepare(self) -> RunHandle:
        return RunHandle.failed(self.reason)

    def submit(self, block: CompiledBlock) -> RunHandle:
        return RunHandle.failed(self.reason)
