"""The Network panel shows the selected network (UI phase 03)."""

from __future__ import annotations

from typing import Any

import pytest
from pytestqt.qtbot import QtBot

from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.substrates.python_model.adapter import add_python_model_network


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget._close_confirmed = True


def test_python_model_parameters_apply(gui: ProjectWorkspace) -> None:
    from neuroseq.python_models.sinus_offset import DEFAULT_PARAMS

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
