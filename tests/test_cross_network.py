"""Links, field-of-view matching, broadcast, observation and cross-network
control (refactor phase 11)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.capabilities import StateContinuity
from neuroseq.core.id_assignment import IdAssignment
from neuroseq.core.links import LinkKind
from neuroseq.core.links import NeuronMap
from neuroseq.core.neurons import NeuronEntry
from neuroseq.core.neurons import NeuronId
from neuroseq.core.neurons import NeuronLocator
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.core.runs import Readout
from neuroseq.data import SpikeData
from neuroseq.observation import CalciumObservation
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.stimulation.dynamic_input.cross_network import CrossNetworkLoop
from neuroseq.stimulation.dynamic_input.cross_network import LoopSide
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.biological_network.adapter import BiologicalNetwork
from neuroseq.substrates.biological_network.fov_matching import match_fovs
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


def test_links_round_trip_and_go_with_their_network(tmp_path: Path) -> None:
    project = Project()
    first, second = BiologicalNetwork(name="FOV 1"), BiologicalNetwork(name="FOV 2")
    project.add_network(first)
    project.add_network(second)
    link = project.add_link(
        LinkKind.SAME_TISSUE,
        first.id,
        second.id,
        NeuronMap(((NeuronId(0), NeuronId(3)),)),
        note="slice 7",
    )
    with pytest.raises(ValueError):
        project.add_link(LinkKind.TWIN, first.id, first.id)
    project.save(tmp_path / "links.nseq", ALL)
    loaded = Project(tmp_path / "links.nseq")
    assert loaded.links == [link]
    assert loaded.links_of(second.id) == [link]
    loaded.remove_network(first.id)
    assert loaded.links == []


def test_an_id_assignment_carries_over_a_link() -> None:
    neuron_map = NeuronMap(((NeuronId(0), NeuronId(5)), (NeuronId(1), NeuronId(2))))
    carried = IdAssignment.identity(3).via(neuron_map)
    assert carried.targets == (NeuronId(5), NeuronId(2), None)


def test_two_overlapping_fovs_are_matched() -> None:
    rng = np.random.default_rng(1)
    cells = rng.uniform(0, 200, size=(30, 2))
    shift = np.array([37.0, -12.0])
    # FOV 2 sees the first 20 cells shifted, plus 5 cells of its own.
    second = np.vstack([cells[:20] + shift, rng.uniform(300, 400, size=(5, 2))])
    neuron_map = match_fovs(_registry(cells), _registry(second), max_distance_px=3.0)
    assert len(neuron_map.pairs) == 20
    assert all(int(a) == int(b) for a, b in neuron_map.pairs)
    given = match_fovs(_registry(cells), _registry(second), offset_px=(37.0, -12.0))
    assert given == neuron_map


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


def test_calcium_observation_gives_the_biological_network_kinds() -> None:
    spikes = SpikeData(
        "spikes", np.array([0, 0, 1], np.uint32), np.array([0.1, 0.5, 0.2])
    )
    readout = Readout([spikes], {"spikes": ObservableKind.SPIKES}, t0_s=2.0)
    model = CalciumObservation(noise_sd=0.0)
    observed = model.observe(readout, np.random.default_rng(0))
    assert set(observed.kinds.values()) == model.output_kinds
    assert observed.t0_s == 2.0
    dff = observed.datasets[0]
    assert dff.traces.shape[0] == 2 and dff.dt == pytest.approx(1 / 30)
    # The trace rises after each spike and decays again.
    peak = int(np.argmax(dff.traces[0]))
    assert dff.traces[0, peak] > 0.1 and dff.traces[0, -1] < 0.01
    again = model.observe(readout, np.random.default_rng(0))
    np.testing.assert_array_equal(again.datasets[0].traces, dff.traces)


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
