"""Template role: what the substrate's own tests use.

``assert_conforms()`` runs NeuroSeq's substrate author kit on this adapter;
``canned_backend`` stands in for the engine (or a device) so tests of the
network's logic need neither: it answers every run with the spikes given.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from neuroseq.core.backends import InlineBackend
from neuroseq.substrate_testing import assert_substrate_conforms


def assert_conforms() -> None:
    from neuroseq.substrates.template.adapter import ADAPTER

    assert_substrate_conforms(ADAPTER)


def canned_backend(spikes: list[tuple[int, int]]) -> InlineBackend:
    """A backend answering each run with ``spikes`` ((neuron, step) pairs)
    and a flat voltage, without simulating anything."""

    def execute(job: Any, progress: Any, cancelled: Any) -> dict[str, np.ndarray]:
        steps, n = job.plan.drive_mv.shape
        neurons = np.array([s[0] for s in spikes], dtype=np.int64)
        times = np.array([s[1] for s in spikes], dtype=np.int64)
        return {
            "v": np.asarray(job.v),
            "refractory_steps": np.asarray(job.refractory_steps),
            "spike_neurons": neurons,
            "spike_steps": times,
            "trace": np.full((n, steps), job.params["v_rest_mv"], np.float32),
        }

    return InlineBackend(execute)


def use_backend(network: Any, backend: Any) -> None:
    """Make ``network`` run its blocks on ``backend`` (e.g. canned_backend)."""
    network._runner._backend = backend
