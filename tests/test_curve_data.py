"""CurveData: a measured relation y(x) (e.g. a strength-duration curve),
kept in a data group like any dataset."""

from __future__ import annotations

import numpy as np
import pytest

from neuroseq.data import CurveData
from neuroseq.data import Experiment
from neuroseq.project import Project
from neuroseq.project_tree_model import build_tree
from neuroseq.project_tree_model import dataset_node_id
from neuroseq.project_tree_model import find_node
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.workspace_selection import any_data_name


def _curve() -> CurveData:
    return CurveData(
        "Strength-duration",
        np.array([0.5, 1.0, 4.0]),
        np.array([1.2, 0.8, 0.5]),
        x_label="Pulse duration",
        x_units="ms",
        y_label="Threshold",
        y_units="a.u.",
    )


def _project_with_curve() -> Project:
    project = Project()
    project.add_experiment(Experiment("Routine", 1.0, [0.0, 1.0], []))
    project.add_results("Routine", [_curve()], "Rheobase routine: done.")
    return project


def test_x_and_y_must_match() -> None:
    with pytest.raises(ValueError, match="same length"):
        CurveData("bad", np.array([1.0, 2.0]), np.array([1.0]))


def test_a_curve_is_saved_and_loaded_with_the_project(tmp_path) -> None:
    project = _project_with_curve()
    path = tmp_path / "curve.nseq"
    project.save(path, SaveLoadOptions(True, True, True, True))
    loaded = Project(path)
    (curve,) = [
        d for d in loaded.experiments["Routine"].data if isinstance(d, CurveData)
    ]
    assert np.array_equal(curve.x, _curve().x) and np.array_equal(curve.y, _curve().y)
    assert (curve.x_label, curve.x_units, curve.y_label, curve.y_units) == (
        "Pulse duration",
        "ms",
        "Threshold",
        "a.u.",
    )
    assert loaded.experiments["Routine"].description == "Rheobase routine: done."


def test_results_replace_a_curve_of_the_same_name_in_one_undo_step() -> None:
    project = _project_with_curve()
    newer = CurveData("Strength-duration", np.array([1.0]), np.array([0.7]))
    project.add_results("Routine", [newer], "Again.")
    group = project.experiments["Routine"]
    curves = [d for d in group.data if isinstance(d, CurveData)]
    assert len(curves) == 1 and curves[0] is newer
    assert group.description == "Rheobase routine: done.\n\nAgain."
    project.history.undo()
    group = project.experiments["Routine"]
    assert group.description == "Rheobase routine: done."
    assert project.max_neurons == 0  # a curve has no neuron axis


@pytest.fixture
def gui(qtbot):
    from neuroseq.project_workspace import ProjectWorkspace

    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget._close_confirmed = True


def test_a_curve_is_listed_and_shown_in_the_all_data_view(gui) -> None:
    gui.update_project(_project_with_curve())
    node = find_node(build_tree(gui.project), dataset_node_id("Routine", _curve()))
    assert node is not None and node.payload["field"] == "any_data"
    assert "3 points" in node.tooltip
    gui._apply_data_selection(any_data_name("Routine :: Strength-duration", CurveData))
    widget = gui.data_widget
    assert widget.stacked_widget.currentWidget() is widget.curve_widget
    assert widget.curve_widget.data is not None
