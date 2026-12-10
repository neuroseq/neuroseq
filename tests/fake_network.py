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

from neuroseq.core.calibration import Calibration
from neuroseq.core.calibration import PortCalibrations
from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import StateContinuity
from neuroseq.core.compile import CompiledBlock
from neuroseq.core.id_assignment import IdAssignment
from neuroseq.core.network import BaseNetwork
from neuroseq.core.network import NetworkState
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.core.runs import Readout
from neuroseq.core.runs import RunHandle
from neuroseq.core.substrates import ArchivePayload
from neuroseq.core.substrates import BaseAdapter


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

    def default_id_assignment(self) -> IdAssignment:
        return IdAssignment.from_registry(self._registry)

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


class FakePortNetwork(PortCalibrations, FakeNetwork):
    """A FakeNetwork whose inputs are named ports: it reads ``ports`` only."""

    def __init__(self, *, ports: tuple[str, ...] = (), **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.ports = ports
        self.port_calibration = {}

    def consumes(self, port: str) -> bool:
        return port in self.ports


class FakeAdapter(BaseAdapter):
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


def spiking_capabilities(
    continuity: StateContinuity = StateContinuity.EPISODIC,
) -> Capabilities:
    """A network driven by excitatory drive that reports spikes."""
    from neuroseq.core.capabilities import InputCapability
    from neuroseq.core.capabilities import InputModality
    from neuroseq.core.capabilities import ObservableCapability
    from neuroseq.core.capabilities import ObservableKind

    return Capabilities(
        inputs=(InputCapability(InputModality.EXCITATORY, "a.u."),),
        observables=(ObservableCapability(ObservableKind.SPIKES, "spikes"),),
        state_continuity=continuity,
    )


def threshold_readout(
    threshold: float, latency_s: float = 0.002
) -> Callable[[CompiledBlock], Readout]:
    """Readout factory of a neuron model with a hard threshold: each input
    channel whose drive reaches ``threshold`` in the block spikes once,
    ``latency_s`` after it first does (times relative to the window start)."""
    import numpy as np

    from neuroseq.core.capabilities import ObservableKind
    from neuroseq.core.compile import window_rows
    from neuroseq.data import SpikeData

    def factory(block: CompiledBlock) -> Readout:
        stim = block.request.stim_arrays[0]
        rows = window_rows(stim, block.request.window_s)
        values = np.asarray(stim.values)[rows]
        indices, times = [], []
        for neuron in range(values.shape[1] if values.ndim == 2 else 0):
            above = np.flatnonzero(values[:, neuron] >= threshold)
            if above.size:
                indices.append(neuron)
                times.append(above[0] * float(stim.dt) + latency_s)
        spikes = SpikeData(
            "spikes", np.array(indices, dtype=np.uint32), np.array(times)
        )
        return Readout(
            [spikes],
            {"spikes": ObservableKind.SPIKES},
            t0_s=float(block.request.window_s[0]),
        )

    return factory
