"""Presentation a substrate gives its networks through SUBSTRATE_GUI
(window title, console names, background-job texts), not the network."""

from __future__ import annotations

from neuroseq.network_gui_registry import substrate_gui_of
from neuroseq.project import Project
from neuroseq.project_workspace import _networks_title
from neuroseq.substrates.brian2.adapter import require_brian2_network
from tests.fake_network import FakeNetwork


def test_a_brian2_model_names_the_window_and_fills_the_console() -> None:
    project = Project()
    project.new_network("brian2")
    network = require_brian2_network(project)
    assert network.model.name
    assert _networks_title(project) == network.model.name
    gui = substrate_gui_of(network)
    assert gui is not None and gui.console_namespace is not None
    names = gui.console_namespace(network)
    assert names["model"] is network.model and "b2" in names
    assert gui.job_texts["running"] == "Simulating Brian2..."


def test_a_network_without_a_substrate_gui_suggests_nothing() -> None:
    project = Project()
    project.add_network(FakeNetwork(name="Fake"))
    assert substrate_gui_of(FakeNetwork()) is None
    assert _networks_title(project) == ""
