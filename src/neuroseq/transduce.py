"""Transducers: turn one network's readout into the next block for another
(cross-network control, block based — decision D4). Qt-free."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.links import NeuronMap
from neuroseq.core.neurons import NeuronId
from neuroseq.core.runs import Readout
from neuroseq.data import SpikeData

SPIKE_KINDS = (ObservableKind.SPIKES, ObservableKind.DECONVOLVED_SPIKES)


class Transducer(Protocol):
    def to_block(
        self,
        readout: Readout | None,
        neuron_map: NeuronMap | None,
        dt: float,
        n_samples: int,
        n_channels: int,
    ) -> np.ndarray: ...


@dataclass(frozen=True)
class SpikesToPulses:
    """Each observed spike → a drive pulse on its mapped channel, ``delay_s``
    later (relative to the readout's own window), ``width_s`` long."""

    delay_s: float = 0.005
    width_s: float = 0.005
    amplitude: float = 1.0

    def to_block(
        self,
        readout: Readout | None,
        neuron_map: NeuronMap | None,
        dt: float,
        n_samples: int,
        n_channels: int,
    ) -> np.ndarray:
        block = np.zeros((n_samples, n_channels), dtype=np.float32)
        if readout is None:
            return block
        width = max(1, int(round(self.width_s / dt)))
        for datum in readout.datasets:
            if not isinstance(datum, SpikeData):
                continue
            if readout.kinds.get(datum.name) not in SPIKE_KINDS:
                continue
            for neuron, time in zip(
                np.asarray(datum.spike_indices),
                np.asarray(datum.spike_times),
                strict=True,
            ):
                channel = (
                    neuron_map.target_for(NeuronId(int(neuron)))
                    if neuron_map is not None
                    else NeuronId(int(neuron))
                )
                if channel is None or not 0 <= int(channel) < n_channels:
                    continue
                start = int(round((float(time) + self.delay_s) / dt))
                if 0 <= start < n_samples:
                    block[start : start + width, int(channel)] = self.amplitude
        return block
