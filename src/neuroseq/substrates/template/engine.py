"""Template role: the simulation engine itself (numpy only).

Nothing here imports neuroseq: the helper program (helper/) imports this
module in an interpreter without NeuroSeq. Replace it with calls into your
own simulator or device library.

Leaky integrate-and-fire, forward Euler:
``v += dt / tau * (v_rest - v + drive)``; a neuron crossing the threshold
spikes, is reset and stays there for the refractory period.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def simulate(
    v: np.ndarray,
    refractory_steps: np.ndarray,
    drive_mv: np.ndarray,
    params: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Run ``drive_mv`` (steps x neurons, mV) from the state ``v`` (mV) and
    ``refractory_steps`` (steps left per neuron). Returns the final state,
    the spikes (neuron index, step) and the voltage trace (neurons x steps)."""
    dt = float(params["dt_s"])
    decay = dt / float(params["tau_m_s"])
    v_rest = float(params["v_rest_mv"])
    v_threshold = float(params["v_threshold_mv"])
    v_reset = float(params["v_reset_mv"])
    refractory = int(round(float(params["refractory_s"]) / dt))
    v = np.array(v, dtype=np.float64)
    left = np.array(refractory_steps, dtype=np.int64)
    steps = int(drive_mv.shape[0])
    trace = np.empty((v.size, steps), dtype=np.float32)
    spike_neurons: list[np.ndarray] = []
    spike_steps: list[np.ndarray] = []
    for step in range(steps):
        active = left <= 0
        v[active] += decay * (v_rest - v[active] + drive_mv[step, active])
        fired = np.flatnonzero(active & (v >= v_threshold))
        if fired.size:
            v[fired] = v_reset
            left[fired] = refractory
            spike_neurons.append(fired)
            spike_steps.append(np.full(fired.size, step))
        left[~active] -= 1
        v[~active] = v_reset
        trace[:, step] = v
    return {
        "v": v,
        "refractory_steps": left,
        "spike_neurons": np.concatenate(spike_neurons or [np.zeros(0, np.int64)]),
        "spike_steps": np.concatenate(spike_steps or [np.zeros(0, np.int64)]),
        "trace": trace,
    }
