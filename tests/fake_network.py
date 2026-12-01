"""A configurable in-memory network and adapter for substrate-agnostic tests.

``FakeNetwork`` keeps a submitted block RUNNING until the test calls
``complete()``/``fail()``, or finishes at once with ``auto_complete=True``
(readout from ``readout_factory(block)``). Its clock advances by the
window length on completion when the network is CONTINUOUS.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from typing import Any

from neuroseq.core.binding import Binding
from neuroseq.core.calibration import Calibration
from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import StateContinuity
from neuroseq.core.compile import CompiledBlock
from neuroseq.core.network import BaseNetwork
from neuroseq.core.network import NetworkState
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.core.runs import Readout
from neuroseq.core.runs import RunHandle
from neuroseq.core.substrates import ArchivePayload


class FakeNetwork(BaseNetwork):
    substrate = "fake"

    def __init__(
        self,
        *,
        n_neurons: int = 4,
        capabilities: Capabilities | None = None,
        calibration: Calibration | None = None,
        registry: NeuronRegistry | None = None,
        auto_complete: bool = False,
        readout_factory: Callable[[CompiledBlock], Readout | None] | None = None,
        network_id: str | None = None,
        name: str = "Fake network",
        state: NetworkState = NetworkState.READY,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(network_id=network_id, name=name, state=state)
        self._registry = registry or NeuronRegistry.range(n_neurons, "fake")
        self._capabilities = capabilities or Capabilities()
        self._calibration = calibration or Calibration()
        self.auto_complete = auto_complete
        self.readout_factory = readout_factory or (lambda _block: Readout())
        self.config = dict(config or {})
        self.submitted: list[CompiledBlock] = []
        self.pending: RunHandle | None = None
        self._clock = 0.0
        self._pending_block: CompiledBlock | None = None

    def neurons(self) -> NeuronRegistry:
        return self._registry

    def capabilities(self) -> Capabilities:
        return self._capabilities

    def calibration(self) -> Calibration:
        return self._calibration

    def default_binding(self) -> Binding:
        return Binding.from_registry(self._registry)

    def clock_s(self) -> float:
        return self._clock

    def _submit_native(self, block: CompiledBlock) -> RunHandle:
        self.submitted.append(block)
        handle = RunHandle(canceller=self._cancel)
        handle._running()
        self.pending, self._pending_block = handle, block
        if self.auto_complete:
            self.complete()
        return handle

    def complete(self, readout: Readout | None = None) -> None:
        assert self.pending is not None and self._pending_block is not None
        handle, block = self.pending, self._pending_block
        self.pending = self._pending_block = None
        if self._capabilities.state_continuity == StateContinuity.CONTINUOUS:
            start, stop = block.request.window_s
            self._clock = stop
        handle._finish(readout if readout is not None else self.readout_factory(block))

    def fail(self, message: str = "failed") -> None:
        assert self.pending is not None
        handle = self.pending
        self.pending = self._pending_block = None
        handle._fail(message)

    def _cancel(self) -> None:
        if self.pending is not None:
            handle = self.pending
            self.pending = self._pending_block = None
            handle._cancelled()


class FakeAdapter:
    kind = "fake"
    display_name = "Fake"
    version = "1"
    max_per_project: int | None = None

    def default_config(self) -> dict[str, Any]:
        return {"n_neurons": 4}

    def create(
        self, config: Mapping[str, Any], *, name: str, network_id: str | None = None
    ) -> FakeNetwork:
        return FakeNetwork(
            n_neurons=int(config.get("n_neurons", 4)),
            name=name,
            network_id=network_id,
            config=config,
        )

    def to_archive(self, network: Any, *, include_state: bool = True) -> ArchivePayload:
        return ArchivePayload(
            {
                "kind": self.kind,
                "adapter_version": self.version,
                "schema": 1,
                "config": dict(network.config),
            },
            {"blob.bin": b"\x00fake\xff"},
        )

    def from_archive(
        self,
        payload: ArchivePayload,
        *,
        network_id: str,
        name: str,
        report: Any = None,
    ) -> FakeNetwork:
        return self.create(
            payload.manifest.get("config", {}), name=name, network_id=network_id
        )
