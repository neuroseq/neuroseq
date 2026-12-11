"""Observation models: what a real rig would see of a model network's run.

A model twin of a biological network (a TWIN link) produces spikes; a
CalciumObservation turns them into the ΔF/F traces and deconvolved spikes
the network's imaging pipeline delivers, so analyses and routines can be
rehearsed on the twin with the data shape they will get from the rig.
Qt-free; not in core because it builds neuroseq.data datasets.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.runs import Readout
from neuroseq.data import SpikeData
from neuroseq.data import TraceData


class ObservationModel(Protocol):
    output_kinds: frozenset[ObservableKind]

    def observe(self, readout: Readout, rng: np.random.Generator) -> Readout: ...


@dataclass(frozen=True)
class CalciumObservation:
    """Spikes → ΔF/F at the imaging frame rate (jGCaMP8m-like kernel: fast
    rise, ``decay_s`` exponential decay, ``amplitude`` ΔF/F per spike) with
    Gaussian noise; spikes become frame-timed deconvolved spikes."""

    frame_rate_hz: float = 30.0
    decay_s: float = 0.3
    rise_s: float = 0.01
    amplitude: float = 0.3
    noise_sd: float = 0.02

    output_kinds = frozenset({ObservableKind.DFF, ObservableKind.DECONVOLVED_SPIKES})

    def observe(self, readout: Readout, rng: np.random.Generator) -> Readout:
        spikes = next(
            (
                d
                for d in readout.datasets
                if isinstance(d, SpikeData)
                and readout.kinds.get(d.name) == ObservableKind.SPIKES
            ),
            None,
        )
        if spikes is None:
            return Readout(t0_s=readout.t0_s, time_scale=readout.time_scale)
        indices = np.asarray(spikes.spike_indices, dtype=np.int64)
        times = np.asarray(spikes.spike_times, dtype=np.float64)
        neurons = np.unique(indices)
        frame = 1.0 / self.frame_rate_hz
        duration = float(times.max()) + 5 * self.decay_s if times.size else frame
        n_frames = max(1, int(np.ceil(duration / frame)))
        t = np.arange(n_frames) * frame
        traces = np.zeros((neurons.size, n_frames))
        for row, neuron in enumerate(neurons):
            for spike in times[indices == neuron]:
                lag = t - spike
                on = lag >= 0
                traces[row, on] += (
                    self.amplitude
                    * (1 - np.exp(-lag[on] / self.rise_s))
                    * np.exp(-lag[on] / self.decay_s)
                )
        traces += rng.normal(0.0, self.noise_sd, traces.shape)
        dff = TraceData("dF/F", traces.astype(np.float32), neurons, "dF/F", frame)
        frame_times = np.floor(times / frame) * frame
        deconvolved = SpikeData(
            "Deconvolved spikes", indices.astype(np.uint32), frame_times
        )
        return Readout(
            [dff, deconvolved],
            {
                dff.name: ObservableKind.DFF,
                deconvolved.name: ObservableKind.DECONVOLVED_SPIKES,
            },
            t0_s=readout.t0_s,
            time_scale=readout.time_scale,
            notes=[*readout.notes, "Observed through a calcium imaging model."],
        )
