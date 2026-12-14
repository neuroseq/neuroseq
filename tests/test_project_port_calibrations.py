"""Calibration edits from the window go through Project.set_port_calibrations."""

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
