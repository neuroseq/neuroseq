"""Template role: the engine's result -> a Readout (pure).

Readouts hold NeuroSeq's datasets (SpikeData, TraceData) and the kind of
each, timed from the block's start; the project stores them in the
network's session group.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.runs import Readout
from neuroseq.data import SpikeData
from neuroseq.data import TraceData

SPIKES = "spikes"
VOLTAGE = "membrane voltage"


def to_readout(result: dict[str, Any], *, t0_s: float, dt_s: float) -> Readout:
    neurons = np.asarray(result["spike_neurons"], dtype=np.uint32)
    times = np.asarray(result["spike_steps"], dtype=np.float64) * dt_s
    trace = np.asarray(result["trace"], dtype=np.float32)
    datasets = [
        SpikeData(SPIKES, neurons, times),
        TraceData(VOLTAGE, trace, np.arange(trace.shape[0]), "mV", dt_s),
    ]
    return Readout(
        datasets,
        {SPIKES: ObservableKind.SPIKES, VOLTAGE: ObservableKind.MEMBRANE_VOLTAGE},
        t0_s=t0_s,
    )
