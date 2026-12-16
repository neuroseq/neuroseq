"""Portable arrays in arbitrary units (a.u.) and per-network calibration
(refactor phase 06)."""

from __future__ import annotations

import pathlib
import shutil
import zipfile
from typing import Any

import numpy as np
import pytest

from neuroseq.core.calibration import ARBITRARY_UNIT
from neuroseq.core.calibration import ChannelCalibration
from neuroseq.core.capabilities import InputModality
from neuroseq.data import TraceData
from neuroseq.example_projects import single_lif_neuron
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.brian2.adapter import require_brian2_network
from neuroseq.substrates.python_model.adapter import add_python_model_network

ARCHIVES = pathlib.Path(__file__).resolve().parent / "data" / "archives"
ALL = SaveLoadOptions(True, True, True, True)
EXC = InputModality.EXCITATORY


def _load_archive(name: str, tmp_path: pathlib.Path) -> Project:
    path = tmp_path / name
    shutil.copyfile(ARCHIVES / name, path)
    return Project(path)


def _resave_as_v2(project: Project, path: pathlib.Path) -> None:
    """Save, then drop the networks' folders and migration marker, so loading
    takes the version-2 path again (as a pre-refactor file would)."""
    project.save(path, ALL)
    with zipfile.ZipFile(path) as zf:
        entries = {i.filename: zf.read(i.filename) for i in zf.infolist()}
    import json

    metadata = json.loads(entries["project_metadata.json"])
    metadata.update(schema_version=2, networks=[], links=[])
    metadata.pop("arbitrary_unit_migration", None)
    entries["project_metadata.json"] = json.dumps(metadata).encode()
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in entries.items():
            if not name.startswith("networks/"):
                zf.writestr(name, data)


def test_stim_arrays_know_whether_they_are_portable() -> None:
    assert StimArray(
        "a", StimType.Excitation, np.zeros((2, 1)), ARBITRARY_UNIT, 0.1
    ).portable
    assert not StimArray("b", StimType.Excitation, np.zeros((2, 1)), "pA", 0.1).portable


def test_files_of_the_earlier_drive_unit_still_load(tmp_path: pathlib.Path) -> None:
    """The arbitrary unit was called "drive" (and its migration marker
    "drive_migration"): such files load as a.u. and are not migrated twice."""
    assert (
        StimArray("a", StimType.Excitation, np.zeros((2, 1)), "drive", 0.1).units
        == ARBITRARY_UNIT
    )
    project = single_lif_neuron()
    project.convert_stim_to_arbitrary("stimulus", 500.0)
    path = tmp_path / "earlier.nseq"
    project.save(path, ALL)
    with zipfile.ZipFile(path) as zf:
        entries = {i.filename: zf.read(i.filename) for i in zf.infolist()}
    import json

    metadata = json.loads(entries["project_metadata.json"])
    metadata["drive_migration"] = metadata.pop("arbitrary_unit_migration")
    entries["project_metadata.json"] = json.dumps(metadata).encode()
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    loaded = Project(path)
    stim = loaded.stim_arrays["stimulus"]
    assert stim.portable
    np.testing.assert_array_equal(stim.values, project.stim_arrays["stimulus"].values)


def test_migration_rescales_currents_and_keeps_simulation_identical(
    tmp_path: pathlib.Path,
) -> None:
    """The pA input (peak 1000) becomes a.u. with gain 1000; running the
    migrated project gives bit-identical traces to the native one."""
    native = single_lif_neuron()
    native.run_network(0.02)

    project = _load_archive("v2_brian2_model_only.nseq", tmp_path)
    stim = project.stim_arrays["stimulus"]
    assert stim.portable
    network = require_brian2_network(project)
    calibration = network.port_calibration["stimulus"]
    assert calibration.native_unit == "pA" and calibration.gain == pytest.approx(1000)
    project.run_network(0.02)

    def trace(p: Project) -> np.ndarray:
        group = p.experiments[p.session_group_name(require_brian2_network(p).id)]
        return next(d for d in group.data if isinstance(d, TraceData)).traces

    assert np.array_equal(trace(project), trace(native))


def test_values_up_to_one_keep_their_numbers(tmp_path: pathlib.Path) -> None:
    project = _load_archive("v2_brian2_simulated.nseq", tmp_path)
    stim = project.stim_arrays["stimulus"]
    assert stim.portable and float(stim.values.max()) == 1.0
    calibration = require_brian2_network(project).port_calibration["stimulus"]
    assert calibration.gain == 1.0 and calibration.native_unit == "1"


def test_negative_values_stay_native(tmp_path: pathlib.Path) -> None:
    project = single_lif_neuron()
    project.stim_arrays["stimulus"].values[0, 0] = -5.0
    _resave_as_v2(project, tmp_path / "neg.nseq")
    loaded = Project(tmp_path / "neg.nseq")
    assert loaded.stim_arrays["stimulus"].units == "pA"
    assert loaded.stim_arrays["stimulus"].values[0, 0] == -5.0


def test_arrays_above_one_that_no_model_reads_stay_native(
    tmp_path: pathlib.Path,
) -> None:
    project = Project()
    project.add_stim_array(
        StimArray("power", StimType.Excitation, np.full((3, 2), 40.0), "mW", 0.1)
    )
    _resave_as_v2(project, tmp_path / "slice.nseq")
    loaded = Project(tmp_path / "slice.nseq")
    assert loaded.stim_arrays["power"].units == "mW"


def test_migration_happens_once(tmp_path: pathlib.Path) -> None:
    project = _load_archive("v2_brian2_model_only.nseq", tmp_path)
    resaved = tmp_path / "again.nseq"
    project.save(resaved, ALL)
    reloaded = Project(resaved)
    assert reloaded.stim_arrays["stimulus"].portable
    np.testing.assert_array_equal(
        reloaded.stim_arrays["stimulus"].values, project.stim_arrays["stimulus"].values
    )
    assert require_brian2_network(reloaded).port_calibration[
        "stimulus"
    ].gain == pytest.approx(1000)


def test_uncalibrated_arbitrary_units_on_a_brian2_input_are_an_error() -> None:
    project = single_lif_neuron()
    stim = project.stim_arrays["stimulus"]
    stim.units = ARBITRARY_UNIT
    stim.values = np.clip(stim.values, 0, 1)
    network = require_brian2_network(project)
    block = project.compile_run(network.id, 0.01)
    assert "uncalibrated_input" in {i.code for i in block.report.errors}
    network.set_port_calibration("stimulus", ChannelCalibration(EXC, "pA", 300.0))
    block = project.compile_run(network.id, 0.01)
    assert block.report.ok
    sent = block.payload.stim_arrays["stimulus"]  # type: ignore[attr-defined]
    assert sent.units == "pA"
    # The block: the protocol's first 10 ms, from the clock (0).
    rows = sent.values.shape[0]
    np.testing.assert_allclose(sent.values, stim.values[:rows] * 300.0, rtol=1e-6)


def test_one_protocol_reaches_each_network_through_its_own_gain() -> None:
    project = single_lif_neuron()
    stim = project.stim_arrays["stimulus"]
    stim.values = np.clip(stim.values / 1000.0, 0, 1)
    stim.units = ARBITRARY_UNIT
    brian2 = require_brian2_network(project)
    brian2.set_port_calibration("stimulus", ChannelCalibration(EXC, "pA", 1000.0))
    python = add_python_model_network(project, "neuroseq:sinus_offset")
    python.set_port_calibration("stimulus", ChannelCalibration(EXC, "mV", 3.0))
    b2_block = project.compile_run(brian2.id, 0.01)
    py_block = project.compile_run(python.id, 0.01)
    b2_plan: Any = b2_block.payload
    py_plan: Any = py_block.payload
    rows = round(0.01 / float(stim.dt))
    expected = np.asarray(stim.values, dtype=np.float64)[:rows]
    np.testing.assert_allclose(
        b2_plan.stim_arrays["stimulus"].values, expected * 1000.0, rtol=1e-6
    )
    # The simulator reads network time: the block ends its array.
    np.testing.assert_allclose(
        py_plan.stims_dict["stimulus"]["array"][-rows:], expected * 3.0, rtol=1e-6
    )
    # Each network stores what it received, in its own units.
    assert b2_block.delivered[0].units == "pA"
    assert py_block.delivered[0].units == "mV"
    np.testing.assert_allclose(
        py_block.delivered[0].values[:, : expected.shape[1]], expected * 3.0, rtol=1e-6
    )


def test_python_models_get_uncalibrated_arbitrary_units_unchanged() -> None:
    project = Project()
    project.add_stim_array(
        StimArray(
            "opsin", StimType.Excitation, np.full((5, 1), 0.5), ARBITRARY_UNIT, 0.01
        )
    )
    network = add_python_model_network(project, "neuroseq:sinus_offset")
    block = project.compile_run(network.id, 0.05)
    sent = block.payload.stims_dict["opsin"]["array"]  # type: ignore[attr-defined]
    np.testing.assert_array_equal(sent[-5:], 0.5)  # in network time: the block last


def test_convert_to_arbitrary_units_is_one_undoable_step() -> None:
    project = single_lif_neuron()
    stim = project.stim_arrays["stimulus"]
    original = stim.values.copy()
    network = require_brian2_network(project)
    project.convert_stim_to_arbitrary("stimulus", 600.0)
    assert stim.portable
    np.testing.assert_allclose(stim.values * 600.0, original, rtol=1e-6)
    assert network.port_calibration["stimulus"].gain == 600.0
    project.history.undo()
    assert stim.units == "pA"
    np.testing.assert_array_equal(stim.values, original)
    assert "stimulus" not in network.port_calibration
    project.history.redo()
    assert stim.portable and network.port_calibration["stimulus"].gain == 600.0
    with pytest.raises(ValueError):
        project.convert_stim_to_arbitrary("stimulus", 2.0)


def test_routines_turn_native_amplitudes_into_arbitrary_units() -> None:
    project = single_lif_neuron()
    project.convert_stim_to_arbitrary("stimulus", 500.0)
    np.testing.assert_allclose(
        project.native_to_arbitrary("stimulus", np.array([250.0, 500.0])), [0.5, 1.0]
    )
    native = single_lif_neuron()
    np.testing.assert_array_equal(
        native.native_to_arbitrary("stimulus", np.array([250.0])), [250.0]
    )


def test_editor_draws_any_value_and_converts(qtbot, monkeypatch) -> None:
    from qtpy import QtWidgets

    from neuroseq.stimulation.stim_editor import StimEditor
    from neuroseq.visualization_support.constrained_pan_zoom_controller import (
        ConstrainedPanZoomController,
    )

    project = single_lif_neuron()
    editor = StimEditor(ConstrainedPanZoomController(), None, QtWidgets.QToolBar())
    qtbot.addWidget(editor)
    editor.set_project(project)
    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getDouble", lambda *a, **k: (500.0, True)
    )
    editor.convert_current_stim_to_arbitrary()
    assert project.stim_arrays["stimulus"].portable
    # a.u. have no fixed range: drawn values are not clamped.
    editor.draw_stim.value1 = -7.0
    assert editor._current_draw_stim_values() == -7.0


def test_calibration_dialog_edits_ports(qtbot) -> None:
    from neuroseq.network_calibration_dialog import NetworkCalibrationDialog

    project = single_lif_neuron()
    project.convert_stim_to_arbitrary("stimulus", 500.0)
    network = require_brian2_network(project)
    dialog = NetworkCalibrationDialog(network, project.stim_arrays)
    qtbot.addWidget(dialog)
    assert dialog.table.rowCount() == 1
    dialog.table.item(0, 3).setText("250")
    dialog.accept()
    assert dialog.calibrations["stimulus"].gain == 250.0
    assert dialog.calibrations["stimulus"].native_unit == "pA"
