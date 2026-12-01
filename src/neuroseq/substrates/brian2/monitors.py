"""Turning Brian2 monitor contents into NeuroSeq data arrays."""

from __future__ import annotations

import logging

import brian2 as b2
import numpy as np

from neuroseq.utils import get_downsample_factor


def construct_synapse_matrix(
    monitor: b2.StateMonitor, variable: str, max_ram_mb: int
) -> tuple[np.ndarray, np.ndarray]:
    """Constructs n x n x t timeseries of synapse matrices and timestamps from a Brian2 StateMonitor of synapse variables.

    Where n is the largest index of any source or target neuron + 1, and t is the number of timestamps.

    Automatically downsamples the data if it exceeds the maximum RAM limit.
    """
    synapse_group = monitor.source
    values = monitor.variables[variable].get_value().T
    n = int(max(np.max(synapse_group.i), np.max(synapse_group.j)) + 1)
    n_timestamps = int(values.shape[1])
    if n_timestamps == 0:
        return np.array([]), np.array([])
    n_floats = n * n * n_timestamps
    downsample_factor = get_downsample_factor(n_floats, max_ram_mb, bits_per_float=32)
    if downsample_factor > 1:
        logging.info(
            f"Downsampling {n}x{n}x{n_timestamps} matrix by factor {downsample_factor} due to max RAM limit of {max_ram_mb} MB"
        )
    matrix = np.zeros(
        (n, n, values[0, ::downsample_factor].shape[0]),
        dtype=np.float32,
    )
    for i, j, value in zip(
        synapse_group.i,
        synapse_group.j,
        values[:, ::downsample_factor],
        strict=True,
    ):
        matrix[i, j, :] = value
    timestamps = (monitor.t / b2.second)[::downsample_factor]
    return matrix, timestamps
