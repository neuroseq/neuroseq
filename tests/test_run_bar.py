"""The run bar (UI phase 02): RunBarState (Qt-free) and the RunBar widget."""

from __future__ import annotations

import pytest
from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.run_bar_state import NO_NETWORK
from neuroseq.run_bar_state import NOT_RUNNABLE
from neuroseq.run_bar_state import RunBarState
from neuroseq.substrates.recorded.network import RecordedNetwork
from tests.fake_network import FakeNetwork
from tests.fake_network import spiking_capabilities


# RunBarState ------------------------------------------------------------------
def test_no_network_cannot_run() -> None:
    state = RunBarState.from_project(Project())
    assert state.network_id is None and not state.can_run
    assert state.why_not == NO_NETWORK
    assert state.choices == () and state.clock_text == ""


def test_recorded_networks_are_listed_but_cannot_run() -> None:
    project = Project()
    rig = RecordedNetwork(name="Rig")
    project.add_network(rig)
    state = RunBarState.from_project(project)
    assert state.network_id is None  # never active: blocks cannot run on it
    (choice,) = state.choices
    assert choice.network_id == rig.id and choice.reason == NOT_RUNNABLE
    project.set_active_network(rig.id)
    state = RunBarState.from_project(project)
    assert state.why_not == NOT_RUNNABLE


# RunBar in the workspace ------------------------------------------------------
@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget.close()


def test_picker_changes_the_active_network(gui: ProjectWorkspace) -> None:
    project = Project()
    first = FakeNetwork(name="A", capabilities=spiking_capabilities())
    second = FakeNetwork(name="B", capabilities=spiking_capabilities())
    project.add_network(first)
    project.add_network(second)
    gui.update_project(project)
    bar = gui.run_bar
    assert bar.cmb_network.currentText() == "A (fake)"
    bar.cmb_network.activated.emit(1)
    assert project.active_network_id == second.id
    assert bar.cmb_network.currentText() == "B (fake)"
    assert gui.project_tree.require_node(f"network:{second.id}").bold


def test_menus_are_by_object(gui: ProjectWorkspace) -> None:
    menu_bar = gui.menuBar()
    titles = [a.text().replace("&", "") for a in menu_bar.actions()]
    assert titles == [
        "File",
        "Network",
        "Run",
        "Data",
        "Routines",
        "View",
        "Settings",
        "Tools",
        "Help",
    ]
    run_texts = [a.text().replace("&", "") for a in gui.menu_run.actions()]
    assert run_texts[:3] == ["Run", "Run for…", "Stop"]
    assert gui.run_bar.action_run.shortcut().toString() == "Ctrl+R"
    assert gui.run_bar.action_run_for.shortcut().toString() == "Ctrl+Shift+R"
    assert "Playback" in run_texts and "Run on…" in run_texts


def _all_texts(menu: QtWidgets.QMenu) -> list[str]:
    texts = []
    for action in menu.actions():
        texts.append(action.text().replace("&", ""))
        if action.menu() is not None:
            texts.extend(_all_texts(action.menu()))
    return texts


def block_request_span(network: FakeNetwork) -> tuple[float, float]:
    return tuple(network.submitted[0].request.protocol_span_s)  # type: ignore[return-value]
