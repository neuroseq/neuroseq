"""The run bar (UI phase 02): RunBarState (Qt-free) and the RunBar widget."""

from __future__ import annotations

import numpy as np
import pytest
from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.links import LinkKind
from neuroseq.data import Experiment
from neuroseq.data import InputData
from neuroseq.data import TraceData
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.run_bar_state import BUSY
from neuroseq.run_bar_state import NO_NETWORK
from neuroseq.run_bar_state import NOT_RUNNABLE
from neuroseq.run_bar_state import RunBarState
from neuroseq.substrates.biological_network.adapter import biological_network
from neuroseq.substrates.brian2.adapter import add_brian2_network
from neuroseq.substrates.recorded.network import RecordedNetwork
from neuroseq.workspace_menus import refresh_network_actions
from tests.fake_network import FakeNetwork
from tests.fake_network import spiking_capabilities
from tests.fake_network import threshold_readout
from tests.test_biological_network_adapter import SYSCON_DT
from tests.test_biological_network_adapter import _handoff_run
from tests.test_biological_network_adapter import _pulse_project
from tests.wait_timeout import WAIT_TIMEOUT_MS


# RunBarState ------------------------------------------------------------------
def test_no_network_cannot_run() -> None:
    state = RunBarState.from_project(Project())
    assert state.network_id is None and not state.can_run
    assert state.why_not == NO_NETWORK
    assert state.choices == () and state.clock_text == ""


def test_brian2_is_checkpointable_and_offers_no_mode_choice() -> None:
    project = Project()
    network = add_brian2_network(project)
    state = RunBarState.from_project(project)
    assert state.network_id == network.id and state.can_run
    assert state.checkpointable
    assert state.modes == () and state.mode == ExecutionMode.DIRECT
    assert state.clock_text == "clock 0 s"
    busy = RunBarState.from_project(project, busy=True)
    assert not busy.can_run and busy.why_not == BUSY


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


def test_set_execution_mode_is_saved_and_refused_for_single_mode_networks(
    tmp_path,
) -> None:
    project = _pulse_project(tmp_path)
    network = biological_network(project)
    assert network is not None
    project.dirty = False
    project.set_execution_mode(network.id, "direct")
    assert network.execution_mode == "direct" and project.dirty
    brian2 = add_brian2_network(project)
    with pytest.raises(ValueError):
        project.set_execution_mode(brian2.id, "handoff")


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


def test_run_on_a_fake_network_runs_the_whole_protocol(
    qtbot: QtBot, gui: ProjectWorkspace, test_project: Project
) -> None:
    gui.update_project(test_project)
    fake = FakeNetwork(
        n_neurons=2,
        name="Chip",
        capabilities=spiking_capabilities(),
        auto_complete=True,
        readout_factory=threshold_readout(0.5),
    )
    gui.project.add_network(fake)
    gui.project.set_active_network(fake.id)
    gui.update_project(gui.project)
    assert gui.run_bar.action_run.isEnabled()
    gui.run_bar.action_run.trigger()  # no duration asked
    qtbot.waitUntil(lambda: len(fake.submitted) == 1, timeout=WAIT_TIMEOUT_MS)
    window = fake.submitted[0].request.window_s
    assert window[1] - window[0] == pytest.approx(
        gui.project.protocol_duration_seconds()
    )
    # From the network's clock, delivering the protocol from its start.
    assert block_request_span(fake) == (
        0.0,
        pytest.approx(gui.project.protocol_duration_seconds()),
    )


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


def test_no_visible_simulation_wording_where_any_network_is_meant(
    gui: ProjectWorkspace,
) -> None:
    texts = [
        t
        for menu in (
            gui.menu_file,
            gui.menu_network,
            gui.menu_run,
            gui.menu_data,
            gui.menu_routines,
        )
        for t in _all_texts(menu)
    ]
    texts += [a.text() for a in gui.run_bar.actions()]
    texts += [a.text() for a in gui.toolbar_file.actions()]
    from neuroseq.example_projects import example_projects

    titles = {name for section in example_projects.values() for name in section}
    assert not [t for t in texts if "simulat" in t.lower() and t not in titles]
    # Brian2-only places may keep it (its Settings page).
    assert _all_texts(gui.menu_settings)[0] == "Settings…"
    dialog = gui.open_settings("Brian2 model")
    form = dialog.page_widgets["Brian2 model"].layout()
    assert (
        form.itemAt(0, form.ItemRole.LabelRole).widget().text() == "Simulation backend"
    )
    dialog.accept()


def test_checkpoint_actions_follow_the_capabilities(gui: ProjectWorkspace) -> None:
    gui.update_project(Project())
    refresh_network_actions(gui)
    assert not gui.action_store_checkpoint.isEnabled()
    add_brian2_network(gui.project)
    refresh_network_actions(gui)
    assert gui.action_store_checkpoint.isEnabled()
    assert gui.action_restore_checkpoint.isEnabled()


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


def test_the_brian2_python_model_example_runs(qtbot: QtBot) -> None:
    from neuroseq.core.runs import RunStatus
    from neuroseq.example_projects import brian2_python_model_project

    project = brian2_python_model_project()
    network = project.active_network()
    assert network is not None and network.substrate == "python_model"
    block = project.compile_run(network.id, 0.05)
    assert block.report.ok, block.report.summary()
    handle = project.submit_block(block)
    qtbot.waitUntil(
        lambda: handle.status not in (RunStatus.PENDING, RunStatus.RUNNING),
        timeout=WAIT_TIMEOUT_MS * 4,
    )
    group = project.experiments[project.session_group_name(network.id)]
    assert {d.name for d in group.data if not isinstance(d, InputData)} == {
        "trace_example",
        "spike_example",
        "heatmap_example",
    }
    # The run stored what it delivered next to its data.
    assert {d.name for d in group.data if isinstance(d, InputData)} == {"stimulus"}


def block_request_span(network: FakeNetwork) -> tuple[float, float]:
    return tuple(network.submitted[0].request.protocol_span_s)  # type: ignore[return-value]
