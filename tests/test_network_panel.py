"""The Network panel shows the selected network (UI phase 03)."""

from __future__ import annotations

from typing import Any

import pytest
from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

from neuroseq.network_overview import overview_rows
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.substrates.brian2.adapter import add_brian2_network
from neuroseq.substrates.bss2.adapter import Bss2Network
from neuroseq.substrates.python_model.adapter import add_python_model_network
from neuroseq.substrates.recorded.adapter import RecordedNetwork
from neuroseq.substrates.slice.adapter import SliceNetwork


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget._close_confirmed = True


def _project() -> Project:
    project = Project()
    add_brian2_network(project)
    add_python_model_network(project, "neuroseq:sinus_offset", name="Sinus")
    project.add_network(Bss2Network(name="Chip"))
    project.add_network(SliceNetwork(name="Slice A"))
    project.add_network(RecordedNetwork(name="Rig", source="lab notebook"))
    return project


def test_overview_rows_describe_the_network() -> None:
    project = _project()
    brian2 = project.network_of_kind("brian2")
    assert brian2 is not None
    project.set_active_network(brian2.id)
    rows = dict(overview_rows(project, brian2))
    assert rows["Substrate"] == "brian2"
    assert rows["Active"].startswith("yes")
    assert "Checkpoints" in rows
    rig = project.network_of_kind("recorded")
    assert rig is not None
    assert dict(overview_rows(project, rig))["Runs"] == "cannot run (data only)"


@pytest.mark.parametrize(
    ("kind", "setup_class"),
    [
        ("brian2", "Brian2SetupPanel"),
        ("python_model", "PythonModelSetupPanel"),
        ("bss2", "Bss2SetupPanel"),
        ("slice", "SliceSetupPanel"),
        ("recorded", "RecordedSetupPanel"),
    ],
)
def test_each_kind_of_network_shows_its_panel(
    gui: ProjectWorkspace, kind: str, setup_class: str
) -> None:
    project = _project()
    gui.update_project(project)
    network = project.network_of_kind(kind)
    assert network is not None
    gui.project_tree.select_node(f"network:{network.id}")
    panel = gui.network_panel
    assert panel.network is network
    assert panel.header.text().startswith(network.name)
    assert type(panel.setup_panels[network.id]).__name__ == setup_class
    assert panel.stack.currentWidget() is not panel.empty


def test_removing_the_selected_network_shows_the_empty_state(
    gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _project()
    gui.update_project(project)
    chip = project.network_of_kind("bss2")
    assert chip is not None
    gui.project_tree.select_node(f"network:{chip.id}")
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "question",
        lambda *a, **k: QtWidgets.QMessageBox.StandardButton.Yes,
    )
    gui.project_tree.remove_network(gui.project_tree.require_node(f"network:{chip.id}"))
    assert chip.id not in gui.network_panel.setup_panels
    # The selection falls back to the active network.
    assert gui.network_panel.network is project.active_network()
    gui.update_project(Project())
    assert gui.network_panel.stack.currentWidget() is gui.network_panel.empty
    assert "no network" in gui.network_panel.empty_label.text()


def test_calibration_is_edited_in_the_panel(gui: ProjectWorkspace) -> None:
    from neuroseq.example_projects import default_project

    project = default_project()
    brian2 = project.network_of_kind("brian2")
    assert brian2 is not None
    gui.update_project(project)
    gui.selection.set_network_id(brian2.id)
    editor = gui.network_panel.calibration_editor
    assert editor is not None and editor.table.rowCount() >= 1
    port = editor.table.item(0, 0).text()
    editor.table.item(0, 2).setText("nS")
    editor.table.item(0, 3).setText("2")
    gui.network_panel.apply_calibration()
    assert brian2.port_calibration[port].gain == 2.0  # type: ignore[attr-defined]
    assert project.dirty


def test_python_model_parameters_apply(gui: ProjectWorkspace) -> None:
    from neuroseq.example_models.sinus_offset import DEFAULT_PARAMS

    project = Project()
    network = add_python_model_network(
        project, "neuroseq:sinus_offset", dict(DEFAULT_PARAMS), "Sinus"
    )
    gui.update_project(project)
    gui.selection.set_network_id(network.id)
    panel: Any = gui.network_panel.setup_panels[network.id]
    name = next(iter(panel.params))
    panel.params[name]["value"] = 123
    panel.apply()
    assert network.params[name]["value"] == 123


def test_brian2_setup_lists_the_model(gui: ProjectWorkspace) -> None:
    from neuroseq.example_projects import default_project

    gui.update_project(default_project())
    network = gui.project.network_of_kind("brian2")
    assert network is not None
    gui.selection.set_network_id(network.id)
    panel: Any = gui.network_panel.setup_panels[network.id]
    texts = [
        panel.form.itemAt(i).widget().text()
        for i in range(panel.form.count())
        if isinstance(panel.form.itemAt(i).widget(), QtWidgets.QLabel)
    ]
    assert any("Cee: P" in t or "Cee:" in t for t in texts)
