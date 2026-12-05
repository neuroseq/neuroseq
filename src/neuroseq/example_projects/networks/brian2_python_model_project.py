import numpy as np

from neuroseq.example_projects._registry import register_example_project
from neuroseq.project import Project
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.python_model.adapter import add_python_model_network

#: Neurons of the bundled network (example_models/brian2_external.py).
N_NEURONS = 30


@register_example_project(
    "Brian2 run as a Python model", section="Network", kind="Python models"
)
def brian2_python_model_project() -> Project:
    """A Brian2 E/I network written as a plain ``simulate()`` function.

    Shows how any Python simulator becomes a network: NeuroSeq hands the
    input array "stimulus" to ``neuroseq.example_models.brian2_external``
    and stores the traces, spikes and synapse weights it returns.
    """
    project = Project()
    add_python_model_network(
        project, "neuroseq:brian2_external", {}, "Brian2 as a Python model"
    )
    stim = np.zeros((1000, N_NEURONS), dtype=np.float32)
    for k in range(10):
        stim[100 + 80 * k : 110 + 80 * k, k] = 1e-9  # 10 nS conductance pulses
    project.add_stim_array(
        StimArray(
            name="stimulus",
            stim_type=StimType.Excitation,
            values=stim,
            units="S",
            dt=0.001,
        )
    )
    return project
