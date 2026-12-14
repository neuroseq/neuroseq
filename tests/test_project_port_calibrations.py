"""How the project hands networks their inputs: calibration edits
(Project.set_port_calibrations) and the stim arrays (ReadsStimArrays)."""

from __future__ import annotations

import pytest

from neuroseq.core.calibration import ChannelCalibration
from neuroseq.core.capabilities import InputModality
from neuroseq.project import Project
from tests.fake_network import FakeNetwork
from tests.fake_network import FakePortNetwork


def test_a_port_network_takes_new_calibrations_and_the_project_is_dirty() -> None:
    project = Project()
    network = FakePortNetwork(ports=("stimulus",))
    project.add_network(network)
    project.dirty = False
    calibration = ChannelCalibration(InputModality.CURRENT, "pA", 500.0)
    project.set_port_calibrations(network.id, {"stimulus": calibration})
    assert network.port_calibration == {"stimulus": calibration}
    assert project.dirty


def test_a_network_without_named_inputs_is_refused() -> None:
    project = Project()
    network = FakeNetwork(name="Plain")
    project.add_network(network)
    with pytest.raises(ValueError, match="no named inputs"):
        project.set_port_calibrations(network.id, {})


def test_networks_that_read_stim_arrays_get_them_without_ports() -> None:
    """ReadsStimArrays, not only PortCalibrations: e.g. a chip that drives one
    neuron per input channel learns the channel count."""
    import numpy as np

    from neuroseq.core.extensions import ReadsStimArrays
    from neuroseq.stimulation.stim import StimArray
    from neuroseq.stimulation.stim import StimType

    class Reader(FakeNetwork):
        seen: object = None

        def set_stim_arrays(self, arrays) -> None:
            self.seen = arrays

    project = Project()
    stim = StimArray("drive", StimType.Excitation, np.zeros((4, 3)), "a.u.", 0.01)
    project.add_stim_array(stim)
    network = Reader(name="Reader")
    assert isinstance(network, ReadsStimArrays)
    project.add_network(network)
    assert network.seen is project.stim_arrays
