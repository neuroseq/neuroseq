"""Routines run on the active network (UI phase 07)."""

from __future__ import annotations

import pytest

from neuroseq.core.capabilities import StateContinuity
from neuroseq.project import Project
from neuroseq.stimulation.dynamic_input.active_network import rheobase_requires
from neuroseq.stimulation.dynamic_input.active_network import routine_target
from neuroseq.stimulation.dynamic_input.active_network import stdp_requires
from neuroseq.stimulation.dynamic_input.active_network import tuning_requires
from neuroseq.substrates.biological_network.adapter import BiologicalNetwork
from tests.fake_network import FakeNetwork
from tests.fake_network import spiking_capabilities


def test_requirements_say_why_a_network_does_not_qualify() -> None:
    episodic = FakeNetwork(name="Chip", capabilities=spiking_capabilities())
    continuous = FakeNetwork(
        name="Model", capabilities=spiking_capabilities(StateContinuity.CONTINUOUS)
    )
    assert rheobase_requires(episodic) is None
    reason = stdp_requires(episodic)
    assert reason is not None and "episodic" in reason
    assert "membrane voltage" in (stdp_requires(continuous) or "")
    biological_network = BiologicalNetwork(name="Network")
    assert stdp_requires(biological_network) is None
    assert rheobase_requires(biological_network) is None
    assert tuning_requires(biological_network) is not None
    project = Project()
    target = routine_target(project, rheobase_requires)
    assert target.network is None and target.why_not is not None
    project.add_network(biological_network)
    assert (
        routine_target(project, rheobase_requires).text
        == "Network (biological_network, hand-off)"
    )


def test_an_episodic_network_gets_each_routine_block_after_the_last() -> None:
    """An episodic network starts every block from rest and keeps its clock
    at 0: its routine blocks follow one another in the routine's data group
    instead of replacing each other."""
    import numpy as np

    from neuroseq.data import InputData
    from neuroseq.data import SpikeData
    from neuroseq.stimulation.dynamic_input.routine_session import RoutineSession
    from neuroseq.stimulation.stim import StimArray
    from neuroseq.stimulation.stim import StimType
    from tests.fake_network import threshold_readout

    project = Project()
    stim = StimArray(
        "stimulus", StimType.Excitation, np.zeros((5, 4), np.float32), "a.u.", 0.001
    )
    project.add_stim_array(stim)
    chip = FakeNetwork(
        name="Chip",
        capabilities=spiking_capabilities(),
        auto_complete=True,
        readout_factory=threshold_readout(0.5),
    )
    project.add_network(chip, activate=True)
    session = RoutineSession(project, chip.id, group="Chip rheobase")
    starts = []
    for amplitude in (1.0, 2.0, 3.0):
        block = np.zeros((10, 4), np.float32)
        block[2:5, 1] = amplitude
        starts.append(session.queue_block(stim, block))
        handle = session.deliver(label="probe")
        assert handle.finished, handle.error
    assert starts == [0, 10, 20]
    assert chip.clock_head_s() == 0.0
    assert [b.request.window_s[0] for b in chip.submitted] == pytest.approx(
        [0.0, 0.01, 0.02]
    )
    group = project.experiments["Chip rheobase"]
    (delivered,) = [d for d in group.data if isinstance(d, InputData)]
    assert [s.t0_s for s in delivered.segments] == pytest.approx([0.0, 0.01, 0.02])
    assert [float(s.values.max()) for s in delivered.segments] == [1.0, 2.0, 3.0]
    (spikes,) = [d for d in group.data if isinstance(d, SpikeData)]
    assert len(spikes.spike_times) == 3
    assert np.asarray(stim.values).sum() == 0  # the design is unchanged
