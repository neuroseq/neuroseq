"""Small importable model used to test Python-model integration without plugins."""

from __future__ import annotations

import numpy as np

from neuroseq.data import Data
from neuroseq.data import Experiment
from neuroseq.data import SpikeData
from neuroseq.data import SynapseData
from neuroseq.data import TraceData

SOURCE = "module:tests.python_model_stub"
DEFAULT_PARAMS = {
    "amplitude": {
        "value": 1.0,
        "default": 1.0,
        "type": "float",
        "group": "Model",
    }
}


def simulate(stims_dict, simulation_time, params=None, progress=None) -> Experiment:
    if progress is not None:
        progress(0.0)
    values = np.full(
        (5, max(1, round(simulation_time / 0.001))),
        (params or {}).get("amplitude", 1.0),
        dtype=np.float32,
    )
    data = TraceData("v", values, np.arange(5), "mV", 0.001)
    if progress is not None:
        progress(1.0)
    return Experiment("Test model", simulation_time, [], [data])


def create_project():
    from neuroseq.project import Project
    from neuroseq.stimulation.stim import StimArray
    from neuroseq.stimulation.stim import StimType
    from neuroseq.substrates.python_model.adapter import add_python_model_network

    project = Project()
    add_python_model_network(project, SOURCE, DEFAULT_PARAMS)
    project.add_stim_array(
        StimArray("offset", StimType.External, np.zeros((4000, 5)), "mV", 0.001)
    )
    return project


def simulate_all_data(stims_dict, simulation_time, params=None) -> Experiment:
    """Return each supported data type for GUI import and playback tests."""
    data: list[Data] = [
        TraceData(
            "trace-example",
            np.zeros((32, 2000), dtype=np.float32),
            np.arange(32, dtype=np.uint32),
            "mV",
            simulation_time / 2000,
        ),
        SpikeData(
            "spike-example", np.arange(74) % 32, np.linspace(0, simulation_time, 74)
        ),
        SynapseData(
            "synapse-example",
            np.zeros((32, 32, 100), dtype=np.float32),
            np.linspace(0, simulation_time, 100),
        ),
    ]
    return Experiment("Test model", simulation_time, [], data)
