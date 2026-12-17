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
from neuroseq.project import Project
from tests.fake_network import FakeNetwork


def _group(project: Project, network_id: str) -> Any:
    return project.experiments[project.session_group_name(network_id)]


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
