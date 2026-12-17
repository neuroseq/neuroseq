"""Presentation a substrate gives its networks through SUBSTRATE_GUI
(window title, console names, background-job texts), not the network."""

from __future__ import annotations

from neuroseq.network_gui_registry import substrate_gui_of
from neuroseq.project import Project
from neuroseq.project_workspace import _networks_title
from tests.fake_network import FakeNetwork


def test_a_network_without_a_substrate_gui_suggests_nothing() -> None:
    project = Project()
    project.add_network(FakeNetwork(name="Fake"))
    assert substrate_gui_of(FakeNetwork()) is None
    assert _networks_title(project) == ""
