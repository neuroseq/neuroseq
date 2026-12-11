"""Fingerprint of a loaded project, for the reference-archive compatibility test.

``fingerprint(project)`` reduces a project to plain JSON data: names, shapes
and SHA-256 hashes of every numeric array a user can see. The reference
archives under tests/data/archives/ were written by NeuroSeq before the
substrate-agnostic refactor; their fingerprints are frozen in
v2_expected.json, and tests/test_archive_compat.py checks that the current
code still loads the same content.

This is the one place that knows how to read a project for that purpose.
Later refactor phases change the Project API; they update this module (not
the frozen expectations) unless their handoff lists an intended behaviour
change.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from neuroseq.data import SpikeData
from neuroseq.data import SynapseData
from neuroseq.data import TraceData
from neuroseq.devices.syscon2.biological_network_settings import settings_of
from neuroseq.project import Project
from neuroseq.substrates.biological_network import project_ops as biological_network_ops
from neuroseq.substrates.biological_network.adapter import biological_networks
from neuroseq.substrates.brian2.adapter import brian2_network
from neuroseq.substrates.python_model.adapter import python_model_network


def array_hash(*arrays: Any) -> str:
    """SHA-256 over the dtype, shape and bytes of each array, in order."""
    digest = hashlib.sha256()
    for array in arrays:
        values = np.ascontiguousarray(np.asarray(array))
        digest.update(str(values.dtype).encode())
        digest.update(str(values.shape).encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _dataset(datum: Any) -> dict[str, Any]:
    if isinstance(datum, TraceData):
        return {
            "type": "trace",
            "shape": list(datum.traces.shape),
            "dt": float(datum.dt),
            "units": datum.units,
            "sha256": array_hash(datum.traces, datum.indices),
        }
    if isinstance(datum, SpikeData):
        return {
            "type": "spikes",
            "count": int(len(datum.spike_times)),
            "sha256": array_hash(datum.spike_times, datum.spike_indices),
        }
    if isinstance(datum, SynapseData):
        return {
            "type": "synapse",
            "shape": list(datum.values.shape),
            "sha256": array_hash(datum.values, datum.timestamps),
        }
    raise TypeError(f"Unknown data type {type(datum).__name__}")


def _brian2(project: Project) -> dict[str, Any] | None:
    network = brian2_network(project)
    if network is None:
        return None
    return {
        "sim_time_s": float(network.model.get_sim_time_secs()),
        "checkpoints": list(network.model.checkpoints),
        "defined_neurons": int(network.model.get_defined_neuron_count()),
    }


def fingerprint(project: Project) -> dict[str, Any]:
    python = python_model_network(project)
    stim_arrays = {
        name: {
            "shape": list(stim.values.shape),
            "dt": float(stim.dt),
            "units": stim.units,
            "stim_type": int(stim.stim_type),
            "sha256": array_hash(stim.values),
        }
        for name, stim in sorted(project.stim_arrays.items())
    }
    # Every dataset get_data_names() lists, including Brian2's live
    # "Simulation" view: that is what a user sees after loading.
    datasets: dict[str, Any] = {}
    for data_type in (TraceData, SpikeData, SynapseData):
        for name in project.get_data_names(data_type):
            datum = project.get_data(name, data_type)
            # A listed name can have no data yet (a never-run Brian2
            # monitor); record that as null rather than skipping it.
            datasets[name] = None if datum is None else _dataset(datum)
    groups = {
        name: {
            "duration": float(experiment.duration),
            "datasets": sorted(datum.name for datum in experiment.data),
        }
        for name, experiment in sorted(project.experiments.items())
    }
    cellpose = biological_network_ops.biological_network_state(
        project
    ).cell_segmentation
    return {
        "stim_arrays": stim_arrays,
        "datasets": dict(sorted(datasets.items())),
        "data_groups": groups,
        "brian2": _brian2(project),
        # The external simulate function is a Python-model network now.
        "external_simulate_path": python.source if python else None,
        "external_simulate_params": sorted(python.params) if python else [],
        # Network state (segmentation, videos, SysCon2 settings) is a slice
        # network's since phase 08.
        "biological_networks": len(biological_networks(project)),
        "calcium_videos": [
            {"name": video["name"], "paths": list(video["paths"]), "fps": video["fps"]}
            for video in biological_network_ops.biological_network_state(
                project
            ).calcium_videos
        ],
        "power_luts": {
            str(wavelength): lut.to_serializable()
            for wavelength, lut in sorted(settings_of(project).power_luts.items())
        },
        "syscon_export_settings": (
            None
            if settings_of(project).export_settings is None
            else {
                "laser_wavelength_nm": settings_of(
                    project
                ).export_settings.laser_wavelength_nm,
                "target_power_mw": settings_of(project).export_settings.target_power_mw,
            }
        ),
        "cellpose": (
            None
            if cellpose is None
            else {
                "neurons": int(biological_network_ops.segmentation_cell_count(project)),
                "mapping": {
                    str(k): int(v)
                    for k, v in sorted((cellpose.stimulus_to_roi or {}).items())
                },
                "segmentation_sha256": array_hash(cellpose.label_image),
            }
        ),
    }
