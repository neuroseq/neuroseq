"""The application remains usable when no plugin provides imaging state."""

import pytest
from pytestqt.qtbot import QtBot

from neuroseq.core import substrates
from neuroseq.detached_panels import build_fresh_spatial_footprint_widget
from neuroseq.project_workspace import ProjectWorkspace
from tests.python_model_stub import create_project


def test_workspace_and_detached_views_work_without_imaging(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(substrates, "imaging_substrate", lambda: None)
    workspace = ProjectWorkspace()
    qtbot.addWidget(workspace)
    project = create_project()
    workspace.load_project(project, new_tab=False)
    workspace.biological_network_views.refresh()
    assert workspace.last_segmentation_import is None
    detached = build_fresh_spatial_footprint_widget(workspace)
    qtbot.addWidget(detached)
    assert workspace.biological_network_views.videos_state() == ((), None)
    project.run_network(0.01)
    assert project.experiments


def test_imaging_import_explains_the_missing_plugin(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    qmessagebox_calls,
) -> None:
    monkeypatch.setattr(substrates, "imaging_substrate", lambda: None)
    workspace = ProjectWorkspace()
    qtbot.addWidget(workspace)
    assert not workspace.biological_network_views.choose_biological_network_for_import(
        "this segmentation"
    )
    assert qmessagebox_calls[-1]["title"] == "Imaging substrate unavailable"
