"""How runs are stored in a network's session group (review of the
substrate-agnostic phases): cancelled runs, checkpoint restores, undone runs,
rebuilt models and imported models."""

from __future__ import annotations

import dataclasses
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
    group = _group(project, network.id)
    traces = group.data[0].traces
    assert traces.shape[1] == 600
    assert np.unique(traces[0, 300:500]).size > 1  # simulated, not held
    assert len(group.runs) == 2  # the earlier run's provenance is kept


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


def test_a_run_stopped_before_its_first_step_records_nothing_simulated() -> None:
    project = single_lif_neuron_many_stims()
    network = require_brian2_network(project)
    project.run_network(0.02)
    model = network.model

    def stop_at_once(seconds, stims, report=None, **kwargs):
        model.cancel_requested = True

    run = model.run_simulation
    model.run_simulation = stop_at_once  # type: ignore[method-assign,assignment]
    project.run_network(0.1)
    model.run_simulation = run  # type: ignore[method-assign]
    group = _group(project, network.id)
    assert np.isclose(group.duration, 0.02)


def test_kinds_of_same_named_data_sets_survive_a_rename() -> None:
    from neuroseq.data import Experiment
    from neuroseq.data import SpikeData

    trace = TraceData("x", np.zeros((1, 4)), np.array([0]), "mV", 0.001)
    spikes = SpikeData("x", np.array([0]), np.array([0.001]))
    project = Project()
    project.add_experiment(
        Experiment("run", 1.0, [0.0, 1.0], [trace, spikes], kinds={"x": "spikes"})
    )
    project.rename_experiment_data("run", trace, "y")
    assert project.experiments["run"].kinds["x"] == "spikes"
    assert "y" not in project.experiments["run"].kinds  # inferred from its type


def test_a_model_imported_without_input_arrays_keeps_our_calibration(tmp_path) -> None:
    from neuroseq.core.calibration import ChannelCalibration
    from neuroseq.core.capabilities import InputModality
    from neuroseq.save_load_options import SaveLoadOptions

    source = single_lif_neuron_many_stims()
    theirs = require_brian2_network(source)
    theirs.port_calibration["I"] = ChannelCalibration(
        InputModality.EXCITATORY, "pA", 5.0
    )
    theirs.port_calibration["J"] = ChannelCalibration(
        InputModality.EXCITATORY, "pA", 7.0
    )
    source.save(tmp_path / "theirs.nseq", SaveLoadOptions(True, True, True, True))
    target = single_lif_neuron_many_stims()
    ours = require_brian2_network(target)
    ours.port_calibration["I"] = ChannelCalibration(InputModality.EXCITATORY, "nA", 2.0)
    # Only the model: our input arrays (and their calibration) stay.
    target.import_project(
        tmp_path / "theirs.nseq", SaveLoadOptions(False, True, False, False)
    )
    assert ours.port_calibration["I"].gain == 2.0
    assert ours.port_calibration["J"].gain == 7.0


def test_an_episodic_network_keeps_its_whole_window() -> None:
    from tests.fake_network import spiking_capabilities

    project = Project()
    network = FakeNetwork(
        n_neurons=2,
        name="Chip",
        capabilities=spiking_capabilities(),  # episodic: its clock stays 0
        readout_factory=_voltage([0, 1]),
        auto_complete=True,
    )
    project.add_network(network, activate=True)
    project.run_network(0.02)
    assert np.isclose(_group(project, network.id).duration, 0.02)


def test_a_restore_drops_the_provenance_of_replaced_runs() -> None:
    project = single_lif_neuron_many_stims()
    network = require_brian2_network(project)
    project.run_network(0.03)
    project.store_checkpoint("cp", network.id)
    project.run_network(0.03)
    project.run_network(0.03)
    project.restore_checkpoint("cp", network.id)
    project.run_network(0.05)  # longer than the gap to the next run
    starts = [round(r["window_s"][0], 6) for r in _group(project, network.id).runs]
    assert starts == [0.0, 0.03]


def test_clock_rounding_is_not_taken_for_a_gap() -> None:
    from neuroseq.core.capabilities import StateContinuity
    from neuroseq.data import SpikeData
    from tests.fake_network import spiking_capabilities

    def spikes(block) -> Readout:
        start, _stop = block.request.window_s
        data = SpikeData("spikes", np.array([0]), np.array([start]))
        return Readout([data], {"spikes": ObservableKind.SPIKES}, t0_s=start)

    class Rounding(FakeNetwork):
        history_calls = 0

        def history_readout(self) -> Readout:
            self.history_calls += 1
            return Readout([], {}, t0_s=0.0)

    network = Rounding(
        n_neurons=1,
        name="Spikes only",
        capabilities=dataclasses.replace(
            spiking_capabilities(StateContinuity.CONTINUOUS), clock_resolution_s=1e-4
        ),
        readout_factory=spikes,
        auto_complete=True,
    )
    project = Project()
    project.add_network(network, activate=True)
    project.run_network(0.01235)
    network._clock += 5e-5  # the simulator rounded up to its step
    project.run_network(0.01)
    assert network.history_calls == 0


def test_runs_record_the_version_of_the_code_that_ran_them() -> None:
    import neuroseq

    project = single_lif_neuron_many_stims()
    network = require_brian2_network(project)
    project.run_network(0.01)
    run = _group(project, network.id).runs[-1]
    assert run["code_version"] == neuroseq.__version__
    assert "adapter_version" not in run
