"""How runs are stored in a network's session group (review of the
substrate-agnostic phases): cancelled runs, checkpoint restores, undone runs,
rebuilt models and imported models."""

from __future__ import annotations

from typing import Any

import numpy as np

from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.runs import Readout
from neuroseq.data import TraceData
from neuroseq.example_projects.neurons.single_lif_neuron_many_stims import (
    single_lif_neuron_many_stims,
)
from neuroseq.project import Project
from neuroseq.substrates.brian2.adapter import require_brian2_network
from tests.fake_network import FakeNetwork


def _group(project: Project, network_id: str) -> Any:
    return project.experiments[project.session_group_name(network_id)]


def test_a_cancelled_run_records_only_what_was_simulated() -> None:
    project = single_lif_neuron_many_stims()
    network = require_brian2_network(project)
    model = network.model
    run = model.run_simulation

    def half(seconds, stims, report=None, **kwargs):
        run(seconds / 2, stims, report)
        model.cancel_requested = True

    model.run_simulation = half  # type: ignore[method-assign,assignment]
    project.run_network(0.1)
    model.run_simulation = run  # type: ignore[method-assign]
    group = _group(project, network.id)
    assert np.isclose(group.duration, 0.05)
    assert np.allclose(group.runs[-1]["window_s"], [0.0, 0.05])
    project.run_network(0.1)
    windows = [r["window_s"] for r in group.runs]
    assert np.isclose(windows[1][0], windows[0][1])  # no overlap


def test_a_run_after_a_restore_replaces_the_discarded_timeline() -> None:
    project = single_lif_neuron_many_stims()
    network = require_brian2_network(project)
    project.run_network(0.05)
    project.store_checkpoint("cp", network.id)
    project.run_network(0.05)
    project.restore_checkpoint("cp", network.id)
    project.run_network(0.02)
    group = _group(project, network.id)
    assert group.data[0].traces.shape[1] == 700
    assert np.isclose(group.duration, 0.07)
    project.history.undo()  # the restored run, cut included, is one step
    assert _group(project, network.id).data[0].traces.shape[1] == 1000


def test_a_run_after_an_undone_run_stores_the_real_history() -> None:
    project = single_lif_neuron_many_stims()
    network = require_brian2_network(project)
    project.run_network(0.03)
    project.run_network(0.02)
    project.history.undo()
    project.run_network(0.01)
    traces = _group(project, network.id).data[0].traces
    assert traces.shape[1] == 600
    assert np.unique(traces[0, 300:500]).size > 1  # simulated, not held


def _voltage(indices: list[int]):
    def readout(block) -> Readout:
        start, stop = block.request.window_s
        n = max(1, int(round((stop - start) / 0.001)))
        trace = TraceData(
            "v", np.zeros((len(indices), n), np.float32), np.array(indices), "mV", 0.001
        )
        return Readout([trace], {"v": ObservableKind.MEMBRANE_VOLTAGE}, t0_s=start)

    return readout


def test_a_readout_of_other_neurons_goes_to_a_new_group() -> None:
    project = Project()
    network = FakeNetwork(n_neurons=3, name="Model", readout_factory=_voltage([0]))
    network.auto_complete = True
    project.add_network(network, activate=True)
    project.run_network(0.01)
    first = project.session_group_name(network.id)
    network.readout_factory = _voltage([0, 1, 2])  # e.g. the model was rebuilt
    project.run_network(0.01)
    second = project.session_group_name(network.id)
    assert second != first
    second_trace: Any = project.experiments[second].data[0]
    first_trace: Any = project.experiments[first].data[0]
    assert second_trace.traces.shape[0] == 3
    assert first_trace.traces.shape[0] == 1


def test_an_imported_model_brings_its_input_calibration(tmp_path) -> None:
    from neuroseq.core.calibration import ChannelCalibration
    from neuroseq.core.capabilities import InputModality

    source = single_lif_neuron_many_stims()
    imported = require_brian2_network(source)
    imported.port_calibration["I_external"] = ChannelCalibration(
        InputModality.EXCITATORY, "pA", 10.0
    )
    imported.synapse_ram_mb = 123
    target = single_lif_neuron_many_stims()
    network = require_brian2_network(target)
    network.adopt(imported)
    assert network.port_calibration["I_external"].gain == 10.0
    assert network.synapse_ram_mb == 123


def test_undoing_a_conversion_to_au_keeps_other_calibrations() -> None:
    from neuroseq.core.calibration import ChannelCalibration
    from neuroseq.core.capabilities import InputModality

    project = single_lif_neuron_many_stims()
    network = require_brian2_network(project)
    stim = next(name for name, s in project.stim_arrays.items() if s.units != "a.u.")
    project.convert_stim_to_arbitrary(stim, 10.0)
    other = ChannelCalibration(InputModality.INHIBITORY, "nS", 2.0)
    network.set_port_calibration("other_port", other)  # edited meanwhile
    project.history.undo()
    assert stim not in network.port_calibration
    assert network.port_calibration["other_port"] is other
    project.history.redo()
    assert network.port_calibration[stim].gain == 10.0
