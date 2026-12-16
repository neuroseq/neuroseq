"""The Brian2 model as a NeuralNetwork (substrate-agnostic refactor, phase 04)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from neuroseq.core.capabilities import InputModality
from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.extensions import Checkpointable
from neuroseq.core.network import NetworkState
from neuroseq.core.network import NeuralNetwork
from neuroseq.core.substrates import substrate
from neuroseq.data import SpikeData
from neuroseq.data import SynapseData
from neuroseq.data import TraceData
from neuroseq.example_projects import default_project
from neuroseq.example_projects import non_linear
from neuroseq.example_projects import single_lif_neuron
from neuroseq.example_projects import single_lif_neuron_without_stim
from neuroseq.project import Project
from neuroseq.substrates.brian2.adapter import Brian2Network
from neuroseq.substrates.brian2.adapter import add_brian2_network
from neuroseq.substrates.brian2.adapter import brian2_network
from neuroseq.substrates.brian2.adapter import strip_simulation_prefix

EXAMPLES = {
    "default_project": default_project,
    "single_lif_neuron": single_lif_neuron,
    "non_linear": non_linear,
    "single_lif_neuron_without_stim": single_lif_neuron_without_stim,
}


def _network(project: Project) -> Brian2Network:
    network = brian2_network(project)
    assert network is not None
    return network


def _group(project: Project) -> str:
    return project.session_group_name(_network(project).id)


def _stored[T: (TraceData, SpikeData, SynapseData)](
    project: Project, name: str, data_type: type[T]
) -> T:
    group = project.experiments[_group(project)]
    return next(d for d in group.data if d.name == name and isinstance(d, data_type))


@pytest.mark.parametrize("example", sorted(EXAMPLES))
def test_stored_readout_equals_the_monitors(example: str) -> None:
    """What a run stores is exactly what Brian2's monitors recorded (the data
    the pre-refactor live "Simulation" view showed): full-resolution traces,
    spike times as float32, synapse data at the same RAM cap."""
    project = EXAMPLES[example]()
    project.run_network(0.05)
    model = _network(project).model
    for name in model.get_simulation_trace_names():
        live = model.get_simulation_trace_data(name)
        if live is None:
            continue
        stored = _stored(project, strip_simulation_prefix(name), TraceData)
        assert np.array_equal(stored.traces, live.traces)
        assert np.array_equal(stored.indices, live.indices)
        assert stored.dt == pytest.approx(live.dt)
        assert stored.units == live.units
    for name in model.get_simulation_spike_names():
        live_spikes = model.get_simulation_spike_data(name)
        assert live_spikes is not None
        stored_spikes = _stored(project, strip_simulation_prefix(name), SpikeData)
        assert np.array_equal(stored_spikes.spike_times, live_spikes.spike_times)
        assert np.array_equal(stored_spikes.spike_indices, live_spikes.spike_indices)
    for name in model.get_simulation_synapse_names():
        live_synapse = model.get_simulation_synapse_data(
            name, project.max_ram_synapse_plot_matrix
        )
        assert live_synapse is not None
        stored_synapse = _stored(project, strip_simulation_prefix(name), SynapseData)
        assert np.array_equal(stored_synapse.values, live_synapse.values)
        assert np.allclose(stored_synapse.timestamps, live_synapse.timestamps)


def test_two_runs_append_to_one_group_like_one_long_recording() -> None:
    project = default_project()
    project.run_network(0.03)
    project.run_network(0.02)
    model = _network(project).model
    trace_name = model.get_simulation_trace_names()[0]
    live = model.get_simulation_trace_data(trace_name)
    assert live is not None
    stored = _stored(project, strip_simulation_prefix(trace_name), TraceData)
    assert np.array_equal(stored.traces, live.traces)
    group = project.experiments[_group(project)]
    assert group.duration == pytest.approx(0.05)
    assert [run["window_s"] for run in group.runs] == [
        pytest.approx([0.0, 0.03]),
        pytest.approx([0.03, 0.05]),
    ]
    assert group.network_id == _network(project).id
    assert group.kinds[strip_simulation_prefix(trace_name)] == "membrane_voltage"


def test_undoing_a_run_trims_the_group_and_redo_restores_it() -> None:
    project = default_project()
    project.run_network(0.03)
    project.run_network(0.02)
    name = strip_simulation_prefix(
        _network(project).model.get_simulation_trace_names()[0]
    )
    full = _stored(project, name, TraceData).traces.copy()
    project.history.undo()
    after_undo = _stored(project, name, TraceData).traces
    assert after_undo.shape[1] == round(0.03 / 1e-4)
    assert np.array_equal(after_undo, full[:, : after_undo.shape[1]])
    assert len(project.experiments[_group(project)].runs) == 1
    project.history.redo()
    assert np.array_equal(_stored(project, name, TraceData).traces, full)
    project.history.undo()
    project.history.undo()
    assert _group(project) not in project.experiments


def test_restore_overwrites_from_the_checkpoint_and_can_keep_a_copy() -> None:
    project = default_project()
    project.run_network(0.02)
    project.store_checkpoint("start")
    project.run_network(0.02)
    name = strip_simulation_prefix(
        _network(project).model.get_simulation_trace_names()[0]
    )
    before = _stored(project, name, TraceData).traces.copy()
    project.restore_checkpoint("start", keep_copy=True)
    copy_name = f"{_group(project)} (before restore)"
    assert copy_name in project.experiments
    project.run_network(0.01)
    after = _stored(project, name, TraceData).traces
    # The span from the checkpoint on was overwritten; earlier data kept.
    assert np.array_equal(after[:, :200], before[:, :200])
    kept = next(
        d for d in project.experiments[copy_name].data if isinstance(d, TraceData)
    )
    assert np.array_equal(kept.traces, before)


def test_a_new_group_mid_run_is_filled_from_the_start() -> None:
    """Deleting the session group and running again does not invent data
    before the run: the monitors' full history fills the new group."""
    project = default_project()
    project.run_network(0.02)
    del project.experiments[_group(project)]
    project.run_network(0.01)
    name = strip_simulation_prefix(
        _network(project).model.get_simulation_trace_names()[0]
    )
    stored = _stored(project, name, TraceData)
    assert stored.traces.shape[1] == round(0.03 / 1e-4)


def test_capabilities_ports_and_calibration() -> None:
    project = default_project()
    network = _network(project)
    project.compile_run(network.id, 0.01)  # syncs the stim arrays
    capabilities = network.capabilities()
    ports = {c.port: c for c in capabilities.inputs}
    assert set(ports) == {"stimulus"}
    assert ports["stimulus"].modality == InputModality.EXCITATORY
    assert isinstance(network, Checkpointable)
    kinds = {o.kind for o in capabilities.observables}
    assert {ObservableKind.MEMBRANE_VOLTAGE, ObservableKind.SPIKES} <= kinds
    calibration = network.calibration().lookup(InputModality.EXCITATORY, "stimulus")
    assert calibration is not None and calibration.gain == 1.0
    assert calibration.native_unit == project.stim_arrays["stimulus"].units
    assert len(network.neurons()) == network.model.get_defined_neuron_count()
    assert isinstance(network, NeuralNetwork)


def test_compile_errors() -> None:
    project = default_project()
    network = _network(project)
    del project.stim_arrays["stimulus"]
    block = project.compile_run(network.id, 0.01)
    assert "port_without_input" in {i.code for i in block.report.errors}

    project = default_project()
    network = _network(project)
    request = dataclasses.replace(
        project.delivery_request(network.id, 0.1), window_s=(0.5, 0.6)
    )
    block = project.compile_block(network.id, request)
    assert "window_not_at_clock" in {i.code for i in block.report.errors}
    with pytest.raises(ValueError):
        network.submit(block)


def test_only_one_brian2_network_per_project() -> None:
    project = default_project()
    with pytest.raises(ValueError):
        add_brian2_network(project)


def test_network_state_and_registry() -> None:
    project = default_project()
    network = _network(project)
    assert network.state() == NetworkState.READY
    assert substrate("brian2") is not None
    assert project.active_network() is network
    project.run_network(0.01)
    assert network.state() == NetworkState.READY
    assert network.clock_head_s() == pytest.approx(0.01)


def test_cancelled_run_keeps_what_was_simulated() -> None:
    project = default_project()
    network = _network(project)
    model = network.model
    original = model.run_simulation

    def cancel_halfway(seconds, stim_arrays, report=None):
        original(seconds / 2, stim_arrays, report)
        model.cancel_requested = True

    model.run_simulation = cancel_halfway  # type: ignore[method-assign,assignment]
    handle = project.run_network(0.02)
    assert handle.readout is not None
    assert any("Cancelled" in note for note in handle.readout.notes)
    assert project.experiments[_group(project)].data


def test_a_model_says_which_groups_an_input_drives(test_project) -> None:
    """Routines measure the group a probe drives: the readout says which
    group each dataset observes, the network which groups read an input."""
    network = brian2_network(test_project)
    assert network is not None
    driven = network.groups_driven_by("stimulus")
    assert driven and driven == network.groups_driven_by("stimulus_inh")
    assert network.groups_driven_by("not_an_input") == ()
    test_project.run_network(0.01)
    readout = network.harvest(0.0, 0.01)
    assert readout.groups
    assert set(readout.groups.values()) <= set(network.model.neurongroups)
    assert all(
        name in readout.groups
        for name in (d.name for d in readout.datasets if not isinstance(d, SynapseData))
    )


def test_monitors_on_subgroups_report_their_group_and_offset() -> None:
    """A monitor on P[80:100] observes part of P: its readout names P, with
    the subgroup's first index as offset (its indices are local)."""
    from types import SimpleNamespace

    from neuroseq.core.runs import Readout
    from neuroseq.substrates.brian2.adapter import _note_group
    from neuroseq.substrates.brian2.model import B2Model

    model = SimpleNamespace(
        neurongroups={
            "P": {"equations": "dv/dt = I_ext(t, i)/tau : volt"},
            "Pi": {"target": "P", "idxs": (80, 100)},
            "Pi_late": {"target": "Pi", "idxs": (10, 20)},
        },
        _parse_subgroup_idxs=B2Model._parse_subgroup_idxs,
    )
    readout = Readout()
    for stored, source in (("whole", "P"), ("part", "Pi"), ("nested", "Pi_late")):
        monitor = SimpleNamespace(source=SimpleNamespace(name=source))
        _note_group(readout, stored, monitor, model)  # type: ignore[arg-type]
    assert readout.groups == {"whole": "P", "part": "P", "nested": "P"}
    assert readout.group_offsets == {"part": 80, "nested": 90}


def test_input_arrays_the_model_does_not_read_stay_out_of_the_run() -> None:
    """Brian2 takes only the arrays the model reads (its ports); another
    array's name need not be a valid Brian2 name (a routine's own array,
    'stimulus Chip rheobase ...')."""
    from neuroseq.stimulation.stim import StimArray

    project = default_project()
    stim = project.stim_arrays["stimulus"]
    project.add_stim_array(
        StimArray(
            "my extra input",
            stim.stim_type,
            np.zeros_like(stim.values),
            stim.units,
            float(stim.dt),
        )
    )
    handle = project.run_network(0.02)
    assert handle.finished and handle.error is None
    assert _network(project).clock_head_s() == pytest.approx(0.02)
