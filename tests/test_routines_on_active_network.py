"""Routines run on the active network (UI phase 07)."""

from __future__ import annotations

import pytest

from neuroseq.project import Project
from tests.fake_network import FakeNetwork
from tests.fake_network import spiking_capabilities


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
