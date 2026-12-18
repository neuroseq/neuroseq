"""The data views show the active network's data: switching networks hides
the previous network's data."""

from __future__ import annotations

import pytest
from pytestqt.qtbot import QtBot

from neuroseq.data import Experiment
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.workspace_selection import WorkspaceSelection
from tests.fake_network import FakeNetwork
from tests.fake_network import spiking_capabilities


def _group(name, network_id, make_trace_data, make_spike_data) -> Experiment:
    return Experiment(
        name,
        1.0,
        [0.0],
        [make_trace_data("traces"), make_spike_data("spikes")],
        network_id=network_id,
    )


@pytest.fixture
def two_networks(make_trace_data, make_spike_data):
    project = Project()
    a = FakeNetwork(name="A", capabilities=spiking_capabilities())
    b = FakeNetwork(name="B", capabilities=spiking_capabilities())
    project.add_network(a, activate=True)
    project.add_network(b)
    project.add_experiment(_group("A run", a.id, make_trace_data, make_spike_data))
    project.add_experiment(_group("B run", b.id, make_trace_data, make_spike_data))
    return project, a, b


@pytest.fixture
def gui(qtbot: QtBot, two_networks):
    project, a, b = two_networks
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    widget.update_project(project)
    yield widget, a, b
    widget._close_confirmed = True


def test_switching_networks_shows_only_the_new_networks_data(gui) -> None:
    ws, a, b = gui
    selection = ws.selection
    assert selection.trace == "A run :: traces"
    assert selection.spike == "A run :: spikes"
    ws.run_controller.set_active_network(b.id)
    assert selection.trace == "B run :: traces"
    assert selection.spike == "B run :: spikes"
    assert selection.any_data.startswith("B run :: ")
    # The views and their badges follow.
    assert ws.data_views.badges["trace"].text().endswith("B · fake · imported")
    # Back again, through the Project tree.
    ws.project_tree.make_active(ws.project_tree.require_node(f"network:{a.id}"))
    assert selection.trace == "A run :: traces"


def test_a_network_without_data_shows_nothing_of_the_other_network(
    qtbot: QtBot, gui
) -> None:
    ws, a, _b = gui
    c = FakeNetwork(name="C", capabilities=spiking_capabilities())
    ws.project.add_network(c)
    ws.update_project(ws.project, preserve_dynamic_input=True)
    ws.run_controller.set_active_network(c.id)
    assert ws.selection.trace is None and ws.selection.spike is None
    assert ws.delivered_input_widget.group is None
    assert ws.data_views.badges["trace"].isHidden()


def test_a_data_set_picked_in_the_tree_stays_until_the_next_switch(gui) -> None:
    ws, a, b = gui
    ws.selection.request("trace", "B run :: traces")  # the user's pick
    ws.update_project(ws.project, preserve_dynamic_input=True)
    assert ws.selection.trace == "B run :: traces"
    ws.run_controller.set_active_network(b.id)
    ws.run_controller.set_active_network(a.id)
    assert ws.selection.trace == "A run :: traces"


def test_data_of_no_network_shows_when_the_network_has_none(
    make_trace_data, make_spike_data
) -> None:
    project = Project()
    a = FakeNetwork(name="A", capabilities=spiking_capabilities())
    b = FakeNetwork(name="B", capabilities=spiking_capabilities())
    project.add_network(a, activate=True)
    project.add_network(b)
    project.add_experiment(_group("A run", a.id, make_trace_data, make_spike_data))
    project.add_experiment(_group("Imported", None, make_trace_data, make_spike_data))
    selection = WorkspaceSelection()
    selection.reconcile(project)
    selection.follow_network(project, a.id)
    assert selection.trace == "A run :: traces"
    selection.follow_network(project, b.id)
    assert selection.trace == "Imported :: traces"  # never A's
    # A removed data set is replaced from the shown network too.
    project.add_experiment(_group("B run", b.id, make_trace_data, make_spike_data))
    selection.trace = "gone :: traces"
    selection.reconcile(project, ("trace",))
    assert selection.trace == "B run :: traces"
