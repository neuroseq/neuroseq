"""The Project tree widget: selecting, data actions and network actions."""

from __future__ import annotations

import numpy as np
import pytest
from pytestqt.qtbot import QtBot
from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq.data import Experiment
from neuroseq.data import TraceData
from neuroseq.network_gui_registry import add_unavailable_reason
from neuroseq.project import Project
from neuroseq.project_tree import ProjectTree
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.biological_network.adapter import BiologicalNetwork
from neuroseq.workspace_selection import WorkspaceSelection


def _answer_question(monkeypatch: pytest.MonkeyPatch, confirmed: bool) -> None:
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        lambda *args: (
            QtWidgets.QMessageBox.StandardButton.Yes
            if confirmed
            else QtWidgets.QMessageBox.StandardButton.No
        ),
    )


def _answer_text(monkeypatch: pytest.MonkeyPatch, text: str, ok: bool = True) -> None:
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *a, **k: (text, ok))


def _project(test_experiments: list[Experiment]) -> Project:
    project = Project()
    first, second = test_experiments
    project.experiments = {
        "first": first,
        "empty": Experiment("Empty recording", 1.0, [], []),
        "second": second,
    }
    return project


def _tree(qtbot: QtBot, project: Project) -> ProjectTree:
    tree = ProjectTree(WorkspaceSelection())
    qtbot.addWidget(tree)
    tree.set_project(project)
    return tree


def _select(tree: ProjectTree, *node_ids: str) -> None:
    model = tree.view.selectionModel()
    model.clearSelection()
    for node_id in node_ids:
        index = tree.index_of(node_id)
        assert index.isValid(), node_id
        model.select(index, QtCore.QItemSelectionModel.SelectionFlag.Select)


def _dataset_id(project: Project, group: str, index: int) -> str:
    from neuroseq.project_tree_model import dataset_node_id

    return dataset_node_id(group, project.experiments[group].data[index])


@pytest.mark.parametrize("groups", [["first"], ["first", "second"]])
@pytest.mark.parametrize("confirmed", [False, True])
def test_delete_selected_data_groups(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    test_experiments: list[Experiment],
    groups: list[str],
    confirmed: bool,
) -> None:
    project = _project(test_experiments)
    tree = _tree(qtbot, project)
    changed: list[bool] = []
    tree.project_changed.connect(lambda: changed.append(True))
    _answer_question(monkeypatch, confirmed)
    _select(tree, *(f"group:{g}" for g in groups))
    tree.delete_selected()
    if confirmed:
        assert [k for k in project.experiments if k not in groups] == list(
            project.experiments
        )
        assert all(tree.node(f"group:{g}") is None for g in groups)
        assert changed
        project.history.undo()
        assert all(g in project.experiments for g in groups)
    else:
        assert list(project.experiments) == ["first", "empty", "second"]
        assert not changed


def test_deleting_one_data_set_keeps_the_rest_of_the_group_and_inputs(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    test_experiments: list[Experiment],
) -> None:
    """#652: deleting the calcium traces must not delete other data or inputs."""
    project = _project(test_experiments)
    project.add_stim_array(
        StimArray("stim", StimType.Excitation, np.ones((10, 3)), "mW", 0.01)
    )
    traces, spikes = project.experiments["first"].data
    tree = _tree(qtbot, project)
    _answer_question(monkeypatch, True)
    _select(tree, _dataset_id(project, "first", 0))
    tree.delete_selected()

    assert list(project.experiments) == ["first", "empty", "second"]
    assert project.experiments["first"].data == [spikes]
    assert list(project.stim_arrays) == ["stim"]
    assert len(tree.require_node("group:first").children) == 1
    project.history.undo()
    assert project.experiments["first"].data[0] is traces
    assert project.experiments["first"].data[1] is spikes


def test_selecting_a_group_and_its_data_set_deletes_the_group_once(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    test_experiments: list[Experiment],
) -> None:
    project = _project(test_experiments)
    tree = _tree(qtbot, project)
    _answer_question(monkeypatch, True)
    _select(
        tree,
        "group:second",
        _dataset_id(project, "second", 1),
        _dataset_id(project, "first", 1),
    )
    tree.delete_selected()
    assert list(project.experiments) == ["first", "empty"]
    assert len(project.experiments["first"].data) == 1
    assert len(project.history) == 1


def test_rename_and_describe_group_update_project_and_survive_save(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    test_experiments: list[Experiment],
    tmp_path,
) -> None:
    """#654: edits in the tree are written to the project, undoable and saved."""
    project = _project(test_experiments)
    tree = _tree(qtbot, project)

    _answer_text(monkeypatch, "  Calcium  ")
    tree.rename(tree.require_node("group:first"))
    assert list(project.experiments) == ["Calcium", "empty", "second"]
    trace_name = project.experiments["Calcium"].data[0].name
    assert f"Calcium :: {trace_name}" in project.get_data_names(TraceData)

    monkeypatch.setattr(
        QtWidgets.QInputDialog,
        "getMultiLineText",
        lambda *a, **k: ("slice 3", True),
    )
    tree.describe(tree.require_node("group:Calcium"))
    assert project.experiments["Calcium"].description == "slice 3"
    assert "slice 3" in tree.require_node("group:Calcium").tooltip

    datum = project.experiments["Calcium"].data[0]
    _answer_text(monkeypatch, "dF/F")
    tree.rename(tree.require_node(_dataset_id(project, "Calcium", 0)))
    assert datum.name == "dF/F"
    assert project.get_data("Calcium :: dF/F", TraceData) is datum

    path = tmp_path / "renamed.nseq"
    project.save(path, SaveLoadOptions(True, True, False, True))
    loaded = Project(path)
    assert list(loaded.experiments) == ["Calcium", "empty", "second"]
    assert loaded.experiments["Calcium"].description == "slice 3"

    assert len(project.history) == 3
    project.history.undo()
    project.history.undo()
    project.history.undo()
    assert list(project.experiments) == ["first", "empty", "second"]


@pytest.mark.parametrize("bad_name", ["", "second", "Simulation", "a :: b"])
def test_invalid_group_names_are_rejected(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    qmessagebox_calls,
    test_experiments: list[Experiment],
    bad_name: str,
) -> None:
    project = _project(test_experiments)
    tree = _tree(qtbot, project)
    _answer_text(monkeypatch, bad_name)
    tree.rename(tree.require_node("group:first"))
    assert list(project.experiments) == ["first", "empty", "second"]
    assert len(project.history) == 0
    assert any(call["name"] == "warning" for call in qmessagebox_calls)


def test_duplicate_data_set_name_is_rejected(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    make_trace_data,
    test_experiments: list[Experiment],
) -> None:
    project = _project(test_experiments)
    project.experiments["empty"].data = [
        make_trace_data(name="a"),
        make_trace_data(name="b"),
    ]
    tree = _tree(qtbot, project)
    _answer_text(monkeypatch, "a")
    tree.rename(tree.require_node(_dataset_id(project, "empty", 1)))
    assert [d.name for d in project.experiments["empty"].data] == ["a", "b"]
    assert len(project.history) == 0


def test_context_menus_offer_the_node_actions(
    qtbot: QtBot, test_experiments: list[Experiment]
) -> None:
    project = _project(test_experiments)
    tree = _tree(qtbot, project)
    texts = lambda node_id: [  # noqa: E731
        a.text()
        for a in tree.context_menu(tree.require_node(node_id)).actions()
        if a.text()
    ]
    assert texts("group:first") == [
        "Rename…",
        "Edit description…",
        "Attach to network",
        "Delete…",
    ]
    assert texts(_dataset_id(project, "first", 0)) == ["Rename…", "Delete…"]
    assert texts("section:networks") == ["Add network"]


def test_clicking_selects_inputs_data_and_networks(
    qtbot: QtBot, test_experiments: list[Experiment]
) -> None:
    project = _project(test_experiments)
    project.add_stim_array(
        StimArray("a", StimType.Excitation, np.ones((10, 3)), "mW", 0.01)
    )
    project.add_stim_array(
        StimArray("b", StimType.Excitation, np.ones((10, 3)), "mW", 0.01)
    )
    project.add_network(BiologicalNetwork(name="Network A"))
    network = BiologicalNetwork(name="Network B")
    project.add_network(network)
    tree = _tree(qtbot, project)
    selection = tree.selection
    tree.select_node("input:b")
    assert selection.input == "b"
    trace_id = _dataset_id(project, "first", 0)
    tree.select_node(trace_id)
    name = tree.require_node(trace_id).payload["name"]
    assert selection.trace == name and selection.any_data == f"{name} [trace]"
    spike_id = _dataset_id(project, "first", 1)
    tree.select_node(spike_id)
    assert selection.trace == name  # the trace view keeps its data
    assert selection.spike == tree.require_node(spike_id).payload["name"]
    tree.select_node(f"network:{network.id}")
    assert selection.network_id == network.id
    assert project.active_network_id != network.id  # selecting is not activating

    selection.set_lock("input", "busy")
    messages: list[str] = []
    tree.message.connect(messages.append)
    tree.select_node("input:a")
    assert selection.input == "b" and messages == ["busy"]


def test_selection_and_expansion_survive_a_rebuild(
    qtbot: QtBot, test_experiments: list[Experiment]
) -> None:
    project = _project(test_experiments)
    tree = _tree(qtbot, project)
    group = tree.index_of("group:first")
    tree.view.setExpanded(group, True)
    tree.view.setExpanded(tree.index_of("group:second"), False)
    tree.view.setCurrentIndex(tree.index_of(_dataset_id(project, "first", 1)))
    tree.refresh()
    assert tree.view.isExpanded(tree.index_of("group:first"))
    assert not tree.view.isExpanded(tree.index_of("group:second"))
    current = tree.view.currentIndex()
    assert current == tree.index_of(_dataset_id(project, "first", 1))


def test_filter_hides_non_matching_nodes(
    qtbot: QtBot, test_experiments: list[Experiment]
) -> None:
    tree = _tree(qtbot, _project(test_experiments))
    tree.filter_edit.setText("second")
    data = tree.index_of("data_folder:unattached")
    second = tree.index_of("group:second")
    first = tree.index_of("group:first")
    assert not tree.view.isRowHidden(second.row(), data)
    assert tree.view.isRowHidden(first.row(), data)
    tree.filter_edit.clear()
    assert not tree.view.isRowHidden(first.row(), data)


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget.close()


def test_networks_are_added_renamed_activated_and_removed(
    gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    gui.update_project(Project())
    tree = gui.project_tree
    gui.show_networks()
    assert tree.require_node("section:networks").children == []
    brian2 = tree.add_network("brian2")
    assert brian2 is not None
    assert gui.selection.network_id == brian2.id
    # One Brian2 network per project (D6): the menu entry is greyed out.
    assert add_unavailable_reason(gui.project, "brian2") is not None
    menu = tree.context_menu(tree.require_node("section:networks"))
    add_menu = menu.actions()[0].menu()
    labels = {a.text(): a.isEnabled() for a in add_menu.actions()}
    assert labels["Brian2 model"] is False and labels["Biological network…"] is True
    assert tree.add_network("brian2") is None

    _answer_text(monkeypatch, "Network A")
    biological_network = tree.add_network("biological_network")
    assert (
        isinstance(biological_network, BiologicalNetwork)
        and biological_network.name == "Network A"
    )

    node = tree.require_node(f"network:{biological_network.id}")
    _answer_text(monkeypatch, "Network B")
    tree.rename(node)
    assert biological_network.name == "Network B"
    tree.make_active(tree.require_node(f"network:{biological_network.id}"))
    assert gui.project.active_network_id == biological_network.id
    assert tree.require_node(f"network:{biological_network.id}").bold
    index = tree.index_of(f"network:{biological_network.id}")
    assert tree.model.itemFromIndex(index).font().bold()

    _answer_question(monkeypatch, True)
    tree.remove_network(tree.require_node(f"network:{brian2.id}"))
    assert brian2.id not in gui.project.networks
    assert len(tree.require_node("section:networks").children) == 1


def test_double_click_makes_a_network_active(
    gui: ProjectWorkspace, test_experiments: list[Experiment]
) -> None:
    gui.update_project(Project())
    first = BiologicalNetwork(name="Network A")
    second = BiologicalNetwork(name="Network B")
    gui.project.add_network(first)
    gui.project.add_network(second)
    gui.update_project(gui.project)
    tree = gui.project_tree
    tree._on_double_clicked(tree.index_of(f"network:{second.id}"))
    assert gui.project.active_network_id == second.id


def test_biological_network_preparation_is_edited_from_the_tree(
    gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from neuroseq.substrates.biological_network.gui.preparation_dialog import (
        PreparationDialog,
    )

    gui.update_project(Project())
    network = BiologicalNetwork()
    gui.project.add_network(network)
    gui.project_tree.refresh()
    node = gui.project_tree.require_node(f"network:{network.id}")
    edit = next(
        a for a in gui.project_tree.context_menu(node).actions() if a.text() == "Edit…"
    )
    assert edit.isEnabled()

    def accept(dialog: PreparationDialog) -> int:
        dialog.edits["div"].setText("17")
        dialog.edits["opsins"].setText("ChrimsonR, somBiPOLES")
        return 1

    monkeypatch.setattr(PreparationDialog, "exec", accept)
    edit.trigger()
    assert network.biological_network_state.preparation == {
        "div": 17,
        "opsins": ["ChrimsonR", "somBiPOLES"],
    }


def test_attaching_an_unattached_group_moves_it_under_the_network(
    gui: ProjectWorkspace, test_experiments: list[Experiment]
) -> None:
    project = _project(test_experiments)
    network = BiologicalNetwork(name="Network A")
    project.add_network(network)
    gui.update_project(project)
    tree = gui.project_tree
    assert (
        tree.require_node("group:first")
        in tree.require_node("data_folder:unattached").children
    )
    tree.attach(tree.require_node("group:first"), network.id)
    assert project.experiments["first"].network_id == network.id
    folder = tree.require_node(f"data_folder:{network.id}")
    assert [g.label for g in folder.children] == ["first"]
    project.history.undo()
    assert project.experiments["first"].network_id is None


def test_manage_data_shows_the_data_branch(gui: ProjectWorkspace) -> None:
    gui._view_actions[gui.project_tree].setChecked(False)
    gui._set_project_tree_visible(False)
    assert not gui.project_tree.isVisibleTo(gui)
    gui.btn_manage_data_clicked()
    assert gui.project_tree.isVisibleTo(gui)
    assert gui.project_tree.view.currentIndex() == gui.project_tree.index_of(
        "section:data"
    )


def test_new_data_folders_open_expanded(
    qtbot: QtBot, test_experiments: list[Experiment]
) -> None:
    project = Project()
    tree = _tree(qtbot, project)
    project.add_experiment(test_experiments[0])
    tree.refresh()
    assert tree.view.isExpanded(tree.index_of("data_folder:unattached"))


def test_tree_width_and_visibility_are_remembered(qtbot: QtBot) -> None:
    from types import SimpleNamespace

    settings = SimpleNamespace(project_tree_width=300, project_tree_visible=False)
    tree = ProjectTree(WorkspaceSelection())
    content = QtWidgets.QWidget()
    splitter = tree.dock_beside(content, settings)  # type: ignore[arg-type]
    qtbot.addWidget(splitter)
    assert not tree.isVisibleTo(splitter)
    tree.remember_visible(True)
    assert settings.project_tree_visible is True
    splitter.resize(1000, 400)
    tree.setVisible(True)
    splitter.setSizes([400, 600])
    splitter.splitterMoved.emit(400, 1)
    assert settings.project_tree_width == splitter.sizes()[0]


def test_a_routines_network_cannot_be_removed_or_replaced_while_it_runs(
    gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.fake_network import FakeNetwork

    project = Project()
    model = FakeNetwork(n_neurons=2, name="Model")
    project.add_network(model, activate=True)
    gui.update_project(project)
    tree = gui.project_tree
    messages: list[str] = []
    tree.message.connect(messages.append)
    tree.active_lock = lambda: "A routine runs on the active network."

    _answer_question(monkeypatch, True)
    tree.remove_network(tree.require_node(f"network:{model.id}"))
    assert model.id in project.networks
    assert messages == ["A routine runs on the active network."]

    # Adding a network whose add step activates it keeps the active one.
    _answer_text(monkeypatch, "Network A")
    added = tree.add_network("biological_network")
    assert added is not None and project.active_network_id == model.id


def test_removing_the_active_network_activates_a_runnable_one() -> None:
    from neuroseq.substrates.biological_network.adapter import BiologicalNetwork
    from tests.fake_network import FakeNetwork

    project = Project()
    recorded = BiologicalNetwork(name="Imported")
    recorded.set_plugin("stimulator", "")  # cannot run blocks
    project.add_network(recorded)
    model = FakeNetwork(n_neurons=2, name="Model")
    other = FakeNetwork(n_neurons=2, name="Other")
    project.add_network(model, activate=True)
    project.add_network(other)
    project.remove_network(model.id)
    assert project.active_network_id == other.id
    project.remove_network(other.id)
    assert project.active_network_id is None
