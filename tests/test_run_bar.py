"""The run bar (UI phase 02): RunBarState (Qt-free) and the RunBar widget."""

from __future__ import annotations

import numpy as np
import pytest
from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.links import LinkKind
from neuroseq.data import Experiment
from neuroseq.data import TraceData
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.run_bar_state import NO_NETWORK
from neuroseq.run_bar_state import NOT_RUNNABLE
from neuroseq.run_bar_state import RunBarState
from neuroseq.substrates.biological_network.adapter import biological_network
from neuroseq.substrates.recorded.network import RecordedNetwork
from neuroseq.workspace_menus import refresh_network_actions
from tests.fake_network import FakeNetwork
from tests.fake_network import spiking_capabilities
from tests.test_biological_network_adapter import SYSCON_DT
from tests.test_biological_network_adapter import _handoff_run
from tests.test_biological_network_adapter import _pulse_project


# RunBarState ------------------------------------------------------------------
def test_no_network_cannot_run() -> None:
    state = RunBarState.from_project(Project())
    assert state.network_id is None and not state.can_run
    assert state.why_not == NO_NETWORK
    assert state.choices == () and state.clock_text == ""


def test_biological_network_offers_both_modes_and_lists_pending_runs(tmp_path) -> None:
    project = _pulse_project(tmp_path)
    network = biological_network(project)
    assert network is not None
    project.set_active_network(network.id)
    state = RunBarState.from_project(project)
    assert state.modes == (ExecutionMode.DIRECT, ExecutionMode.HANDOFF)
    assert state.mode == ExecutionMode.HANDOFF
    assert not state.checkpointable and state.pending == ()
    _handoff_run(project)
    (pending,) = RunBarState.from_project(project).pending
    assert pending.network_id == network.id
    assert pending.text.startswith("pulses (") and pending.text.endswith(".seq)")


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


def test_mode_switch_changes_the_compiled_block(
    gui: ProjectWorkspace, tmp_path
) -> None:
    project = _pulse_project(tmp_path)
    gui.update_project(project)
    network = biological_network(project)
    assert network is not None
    project.set_active_network(network.id)
    gui.update_project(project)
    bar = gui.run_bar
    assert bar._mode_action.isVisible() or bar.cmb_mode.count() == 2
    assert [bar.cmb_mode.itemText(i) for i in range(2)] == ["direct", "hand-off"]
    assert bar.cmb_mode.currentText() == "hand-off"
    bar.cmb_mode.activated.emit(0)
    assert network.execution_mode == "direct"
    block = project.compile_run(network.id, 800 * SYSCON_DT)
    assert block.execution_mode == ExecutionMode.DIRECT


def test_pending_runs_menu_attaches_a_group(
    gui: ProjectWorkspace, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _pulse_project(tmp_path)
    gui.update_project(project)
    network, _block, _handle = _handoff_run(project)
    trace = TraceData("dF/F", np.zeros((2, 30)), np.array([0, 1]), "dF/F", 1 / 30)
    project.add_experiment(Experiment("recording", 1.0, [], [trace]))
    gui.update_project(project)
    bar = gui.run_bar
    assert bar.btn_pending.text() == "1 pending"
    bar._fill_pending_menu()
    (submenu_action,) = bar.pending_menu.actions()
    attach = submenu_action.menu().actions()[-1]
    assert attach.text() == "Attach a data group…"
    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getItem", lambda *a, **k: ("recording", True)
    )
    attach.trigger()
    assert network.pending_runs() == []
    assert project.experiments["recording"].network_id == network.id
    assert gui.run_bar.state is not None and gui.run_bar.state.pending == ()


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


def test_network_menu_acts_on_the_selected_network(
    gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch, qmessagebox_calls
) -> None:
    from neuroseq.substrates.biological_network.adapter import BiologicalNetwork

    project = Project()
    first = BiologicalNetwork(name="Network A")
    second = BiologicalNetwork(name="Network B")
    project.add_network(first)
    project.add_network(second)
    project.add_link(LinkKind.SAME_TISSUE, first.id, second.id)
    gui.update_project(project)
    gui.selection.set_network_id(second.id)
    refresh_network_actions(gui)
    assert gui.action_make_active.isEnabled()
    gui.action_make_active.trigger()
    assert project.active_network_id == second.id
    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getText", lambda *a, **k: ("Network C", True)
    )
    gui.action_rename_network.trigger()
    assert second.name == "Network C"
    edited: list = []
    monkeypatch.setattr(
        gui, "edit_network", lambda network: edited.append(network.name)
    )
    gui.action_edit_network.trigger()
    assert edited == ["Network C"]
    gui.project_tree.show_links()
    assert qmessagebox_calls[-1]["text"] == "Network A ⇄ Network C · same tissue"
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        lambda *a, **k: QtWidgets.QMessageBox.StandardButton.Yes,
    )
    gui.action_remove_network.trigger()
    assert second.id not in project.networks


def block_request_span(network: FakeNetwork) -> tuple[float, float]:
    return tuple(network.submitted[0].request.protocol_span_s)  # type: ignore[return-value]
