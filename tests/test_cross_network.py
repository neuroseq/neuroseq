"""Links, field-of-view matching, broadcast, observation and cross-network
control (refactor phase 11)."""

from __future__ import annotations

import numpy as np
import pytest

from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.capabilities import StateContinuity
from neuroseq.core.id_assignment import IdAssignment
from neuroseq.core.links import NeuronMap
from neuroseq.core.neurons import NeuronEntry
from neuroseq.core.neurons import NeuronId
from neuroseq.core.neurons import NeuronLocator
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.core.runs import Readout
from neuroseq.data import SpikeData
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.stimulation.dynamic_input.cross_network import CrossNetworkLoop
from neuroseq.stimulation.dynamic_input.cross_network import LoopSide
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.transduce import SpikesToPulses
from tests.fake_network import FakeNetwork
from tests.fake_network import spiking_capabilities
from tests.fake_network import threshold_readout

ALL = SaveLoadOptions(True, True, True, True)


def _registry(points) -> NeuronRegistry:
    return NeuronRegistry(
        NeuronEntry(
            NeuronId(i), f"ROI {i}", NeuronLocator("cellpose_roi", {"x": x, "y": y})
        )
        for i, (x, y) in enumerate(points)
    )


def test_an_id_assignment_carries_over_a_link() -> None:
    neuron_map = NeuronMap(((NeuronId(0), NeuronId(5)), (NeuronId(1), NeuronId(2))))
    carried = IdAssignment.identity(3).via(neuron_map)
    assert carried.targets == (NeuronId(5), NeuronId(2), None)


def _fake(name: str, threshold: float = 0.5, **kwargs) -> FakeNetwork:
    return FakeNetwork(
        n_neurons=2,
        name=name,
        capabilities=spiking_capabilities(**kwargs),
        auto_complete=True,
        readout_factory=threshold_readout(threshold),
    )


def _project_with_input(*networks: FakeNetwork) -> Project:
    project = Project()
    values = np.zeros((100, 2), np.float32)
    values[10:20, 0] = 1.0
    project.add_stim_array(
        StimArray("input", StimType.Excitation, values, "a.u.", 0.001)
    )
    for network in networks:
        project.add_network(network)
    return project


def test_a_broadcast_ties_its_runs_together() -> None:
    a, b = _fake("A"), _fake("B", continuity=StateContinuity.CONTINUOUS)
    project = _project_with_input(a, b)
    broadcast_id, handles = project.run_broadcast([a.id, b.id], 0.1)
    assert all(h.finished for h in handles)
    for network in (a, b):
        group = project.experiments[project.session_group_name(network.id)]
        assert group.runs[-1]["broadcast_id"] == broadcast_id
        assert group.network_id == network.id


def test_a_broadcast_with_errors_runs_nothing() -> None:
    from neuroseq.core.compile import CompileIssue
    from neuroseq.core.compile import CompileReport
    from neuroseq.core.compile import Severity

    a = _fake("A")
    mute = _fake("Mute")
    mute._compile_native = lambda _request: (  # type: ignore[method-assign,assignment]
        None,
        CompileReport((CompileIssue(Severity.ERROR, "nope", "Cannot run."),)),
    )
    project = _project_with_input(a, mute)
    with pytest.raises(ValueError, match="Mute"):
        project.run_broadcast([a.id, mute.id], 0.1)
    assert not a.submitted


def test_spikes_become_pulses_on_mapped_channels() -> None:
    spikes = SpikeData("spikes", np.array([0, 1], np.uint32), np.array([0.010, 0.020]))
    readout = Readout([spikes], {"spikes": ObservableKind.SPIKES})
    neuron_map = NeuronMap(((NeuronId(0), NeuronId(1)),))
    block = SpikesToPulses(delay_s=0.005, width_s=0.002).to_block(
        readout, neuron_map, 0.001, 50, 2
    )
    assert np.flatnonzero(block[:, 1]).tolist() == [15, 16]
    assert not block[:, 0].any()  # neuron 1 is not mapped


def test_two_networks_drive_each_other_block_by_block() -> None:
    a, b = _fake("Slice"), _fake("Twin")
    project = _project_with_input(a, b)
    project.add_stim_array(
        StimArray(
            "twin input",
            StimType.Excitation,
            np.zeros((1, 2), np.float32),
            "a.u.",
            0.001,
        )
    )
    a.readout_factory = threshold_readout(0.5)
    finished: list[str] = []
    loop = CrossNetworkLoop(
        project,
        LoopSide(a.id, "input", NeuronMap(((NeuronId(0), NeuronId(0)),))),
        LoopSide(b.id, "twin input", NeuronMap(((NeuronId(0), NeuronId(0)),))),
        SpikesToPulses(delay_s=0.005, width_s=0.005),
        block_s=0.05,
        steps=4,
        group="loop",
    )
    loop.on_finished = finished.append
    first = np.zeros((50, 2), np.float32)
    first[5:10, 0] = 1.0
    loop.start(first)
    assert finished == ["Loop finished."]
    assert [len(x.submitted) for x in (a, b)] == [2, 2]
    # Every block was compiled on its own network and stored with provenance.
    assert len(project.experiments["loop (1)"].runs) == 2
    assert len(project.experiments["loop (2)"].runs) == 2
    # Activity went around: each readout had a spike to pass on.
    assert all(
        r is not None and len(r.datasets[0].spike_times) == 1 for r in loop.readouts
    )


def test_a_loop_starts_where_a_continuous_network_is() -> None:
    from neuroseq.core.capabilities import StateContinuity

    a = _fake("Model", continuity=StateContinuity.CONTINUOUS)
    b = _fake("Twin")
    project = _project_with_input(a, b)
    project.add_stim_array(
        StimArray(
            "twin input",
            StimType.Excitation,
            np.zeros((1, 2), np.float32),
            "a.u.",
            0.001,
        )
    )
    a._clock = 1.0  # it has run 1 s already
    loop = CrossNetworkLoop(
        project,
        LoopSide(a.id, "input", NeuronMap(((NeuronId(0), NeuronId(0)),))),
        LoopSide(b.id, "twin input", NeuronMap(((NeuronId(0), NeuronId(0)),))),
        SpikesToPulses(delay_s=0.005, width_s=0.005),
        block_s=0.05,
        steps=1,
        group="loop",
    )
    finished: list[str] = []
    loop.on_finished = finished.append
    loop.start(np.zeros((50, 2), np.float32))
    assert finished == ["Loop finished."]
    assert a.submitted[0].request.window_s[0] == 1.0
