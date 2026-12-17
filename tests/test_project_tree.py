"""The Project tree widget: selecting, data actions and network actions."""

from __future__ import annotations

import numpy as np
import pytest
from pytestqt.qtbot import QtBot
from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq.data import Experiment
from neuroseq.data import TraceData
from neuroseq.project import Project
from neuroseq.project_tree import ProjectTree
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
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
