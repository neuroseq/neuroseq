"""Biological networks in the UI (UI phase 04): the imaging views follow the
selected slice, imports go to it, and its panel shows its own state."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

import neuroseq.biological_network_views_controller
import neuroseq.project_workspace
from neuroseq.importers.biological_network_target import NEW_BIOLOGICAL_NETWORK
from neuroseq.importers.biological_network_target import BiologicalNetworkTargetCombo
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.segmentation import Segmentation
from neuroseq.substrates.biological_network import project_ops as biological_network_ops
from neuroseq.substrates.biological_network.adapter import BiologicalNetwork
from neuroseq.substrates.brian2.adapter import add_brian2_network


def _cellpose(n_cells: int) -> Segmentation:
    segmentation = np.zeros((32, 32), np.int32)
    for k in range(n_cells):
        segmentation[2 + 5 * k : 5 + 5 * k, 2:5] = k + 1
    return Segmentation(
        Path("fov.png"),
        segmentation,
        np.zeros((32, 32, 3), np.uint8),
        None,
        None,
        np.arange(1, n_cells + 1, dtype=np.int32),
        None,
    )


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget._close_confirmed = True


def _two_slices(gui: ProjectWorkspace) -> tuple[BiologicalNetwork, BiologicalNetwork]:
    project = Project()
    first = BiologicalNetwork(name="Network A")
    second = BiologicalNetwork(name="Network B")
    project.add_network(first)
    project.add_network(second)
    first.biological_network_state.cell_segmentation = _cellpose(2)
    second.biological_network_state.cell_segmentation = _cellpose(4)
    first.biological_network_state.calcium_videos.append(
        {"id": "va", "name": "rec A", "paths": ["/a.tif"], "fps": 30}
    )
    gui.update_project(project)
    return first, second


def _shown_cells(gui: ProjectWorkspace) -> int:
    data = gui.spatial_footprint_widget._state.cell_segmentation
    return 0 if data is None else len(np.unique(data.label_image)) - 1


def test_the_biological_network_views_follow_the_selected_biological_network(
    gui: ProjectWorkspace,
) -> None:
    first, second = _two_slices(gui)
    gui.selection.set_network_id(first.id)
    assert _shown_cells(gui) == 2
    assert gui.spatial_footprint_widget.source_label.text() == "Network A"
    gui.selection.set_network_id(second.id)
    assert _shown_cells(gui) == 4
    assert (
        biological_network_ops.biological_network_state(gui.project).calcium_videos
        == []
    )
    assert gui.spatial_footprint_widget.source_label.text() == "Network B"
    gui.selection.set_network_id(first.id)
    assert [
        v["name"]
        for v in biological_network_ops.biological_network_state(
            gui.project
        ).calcium_videos
    ] == ["rec A"]


def test_the_imaging_views_show_only_for_a_network_with_a_field_of_view(
    gui: ProjectWorkspace,
) -> None:
    first, _second = _two_slices(gui)
    brian2 = add_brian2_network(gui.project)
    gui.update_project(gui.project)
    panel = gui.spatial_footprint_widget
    action = gui._view_actions[panel]
    gui.selection.set_network_id(first.id)
    assert not panel.isHidden() and action.isEnabled()
    gui.selection.set_network_id(brian2.id)
    assert panel.isHidden() and not action.isEnabled()
    # The user's choice is kept for the next network with a field of view.
    assert action.isChecked()
    gui.selection.set_network_id(None)
    assert panel.isHidden()
    gui.selection.set_network_id(first.id)
    assert not panel.isHidden()
    assert panel.source_label.text() == "Network A"
    action.trigger()
    assert panel.isHidden()
    gui.selection.set_network_id(brian2.id)
    gui.selection.set_network_id(first.id)
    assert panel.isHidden() and not action.isChecked()


def test_imported_imaging_selects_its_network_to_show_it(
    gui: ProjectWorkspace,
) -> None:
    brian2 = next(iter(gui.project.networks.values()), None) or add_brian2_network(
        gui.project
    )
    assert not isinstance(brian2, BiologicalNetwork)
    gui.update_project(gui.project)
    gui.selection.set_network_id(brian2.id)
    # As the segmentation and TIFF import handlers do.
    gui._apply_segmentation_import(_cellpose(3))
    gui._auto_show_widget(gui.spatial_footprint_widget)
    network = biological_network_ops.current_network(gui.project)
    assert network is not None and network is not brian2
    assert gui.selection.network_id == network.id
    assert not gui.spatial_footprint_widget.isHidden()


def test_a_segmentation_goes_to_the_selected_biological_network_only(
    gui: ProjectWorkspace,
) -> None:
    first, second = _two_slices(gui)
    gui.selection.set_network_id(second.id)
    gui._apply_segmentation_import(_cellpose(3))
    cells = second.biological_network_state.cell_segmentation
    assert cells is not None and len(np.unique(cells.label_image)) == 4
    first_cells = first.biological_network_state.cell_segmentation
    assert first_cells is not None
    assert len(np.unique(first_cells.label_image)) == 3  # 2 cells + 0


def test_an_ambiguous_biological_network_import_asks_which_biological_network(
    gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = _two_slices(gui)
    brian2 = add_brian2_network(gui.project)
    gui.update_project(gui.project)
    gui.selection.set_network_id(brian2.id)
    asked: list[Any] = []

    def ask(_parent, choices, current, what):
        asked.append((choices, what))
        return second.id

    monkeypatch.setattr(
        neuroseq.biological_network_views_controller,
        "ask_biological_network_target",
        ask,
    )
    assert gui.biological_network_views.choose_biological_network_for_import(
        "this segmentation"
    )
    assert asked[0][0] == [(first.id, "Network A"), (second.id, "Network B")]
    assert biological_network_ops.focused_network_id(gui.project) == second.id
    assert gui.selection.network_id == second.id

    gui.selection.set_network_id(brian2.id)
    monkeypatch.setattr(
        neuroseq.biological_network_views_controller,
        "ask_biological_network_target",
        lambda *a: NEW_BIOLOGICAL_NETWORK,
    )
    parents: list[Any] = []

    def get_text(parent, *a, **k):
        # The real dialog needs a widget as parent (or None).
        assert parent is None or isinstance(parent, QtWidgets.QWidget)
        parents.append(parent)
        return ("Network C", True)

    monkeypatch.setattr(
        "neuroseq.network_gui_registry.QtWidgets.QInputDialog.getText", get_text
    )
    assert gui.biological_network_views.choose_biological_network_for_import(
        "this recording"
    )
    new = gui.project.networks[
        biological_network_ops.focused_network_id(gui.project) or ""
    ]
    assert new.name == "Network C"
    assert parents == [gui]
    monkeypatch.setattr(
        neuroseq.biological_network_views_controller,
        "ask_biological_network_target",
        lambda *a: None,
    )
    gui.selection.set_network_id(brian2.id)
    assert not gui.biological_network_views.choose_biological_network_for_import(
        "this recording"
    )


def test_one_biological_network_needs_no_question(gui: ProjectWorkspace) -> None:
    project = Project()
    project.add_network(BiologicalNetwork(name="Only"))
    add_brian2_network(project)
    gui.update_project(project)
    assert gui.biological_network_views.choose_biological_network_for_import(
        "this segmentation"
    )


def test_biological_network_target_combo_offers_a_new_biological_network(
    qtbot: QtBot,
) -> None:
    combo = BiologicalNetworkTargetCombo(
        [("a", "Network A"), ("b", "Network B")], current="b"
    )
    qtbot.addWidget(combo)
    assert combo.target() == "b"
    combo.setCurrentIndex(combo.count() - 1)
    assert combo.target() == NEW_BIOLOGICAL_NETWORK


def test_the_biological_network_panel_shows_and_edits_its_biological_network(
    gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, _second = _two_slices(gui)
    gui.selection.set_network_id(first.id)
    panel: Any = gui.network_panel.setup_panels[first.id]
    assert "2 ROI(s)" in panel.lbl_segmentation.text()
    assert panel.videos.item(0).text() == "rec A"
    panel.preparation_edits["div"].setText("17")
    panel.preparation_edits["opsins"].setText("ChrimsonR, somBiPOLES")
    panel._preparation_edited()
    assert first.biological_network_state.preparation == {
        "div": 17,
        "opsins": ["ChrimsonR", "somBiPOLES"],
    }
    assert panel.cmb_mode.currentData() == "handoff"
    panel.cmb_mode.activated.emit(1)
    assert first.execution_mode == "direct"
    selected: list[str] = []
    panel.context.select_video = selected.append
    panel._video_clicked(panel.videos.item(0))
    assert selected == ["va"]
    segment: list[bool] = []
    panel.context.segment = lambda: segment.append(True)
    panel.btn_segment.click()
    assert segment == [True]


def test_the_biological_network_panel_edits_how_direct_runs_record(
    gui: ProjectWorkspace,
) -> None:
    """Routines measure a direct block from its recording: how long it is
    recorded, how its traces are extracted and deconvolved is the slice's."""
    first, _second = _two_slices(gui)
    gui.selection.set_network_id(first.id)
    panel: Any = gui.network_panel.setup_panels[first.id]
    defaults = first.direct_options()
    assert panel.spn_tail_s.value() == pytest.approx(defaults["tail_s"])
    assert panel.chk_remove_artefact.isChecked() == defaults["remove_artefact"]
    gui.project.dirty = False
    panel.spn_tail_s.setValue(5.0)
    panel.spn_spike_threshold.setValue(0.3)
    panel.spn_tail_s.editingFinished.emit()
    panel.chk_remove_artefact.setChecked(not defaults["remove_artefact"])
    options = first.direct_options()
    assert options["tail_s"] == pytest.approx(5.0)
    assert options["spike_threshold"] == pytest.approx(0.3)
    assert options["remove_artefact"] is not defaults["remove_artefact"]
    assert options["extraction"] == panel.cmb_extraction.currentData()
    assert gui.project.dirty
    # Saved with the network and shown again.
    panel.refresh()
    assert panel.spn_tail_s.value() == pytest.approx(5.0)


def test_imports_use_the_selected_networks_own_plugins(
    gui: ProjectWorkspace, qmessagebox_calls
) -> None:
    project = Project()
    first = BiologicalNetwork(name="Network A")
    first.set_plugin("segmenter", "")
    first.set_plugin("trace_extractor", "")
    project.add_network(first)
    project.add_network(BiologicalNetwork(name="Network B"))
    gui.update_project(project)
    gui.selection.set_network_id(first.id)
    ops = biological_network_ops
    assert ops.role_plugin(gui.project, "segmenter") is None

    gui.btn_import_segmentation_clicked()
    assert qmessagebox_calls[-1]["text"] == "No segmenter is chosen."
    gui.btn_import_tif_clicked()
    assert qmessagebox_calls[-1]["text"] == "No trace extractor is chosen."

    # The recording options offer only the network's own extractor.
    panel: Any = gui.network_panel.setup_panels[first.id]
    methods = [
        panel.cmb_extraction.itemData(i) for i in range(panel.cmb_extraction.count())
    ]
    assert methods == ["roi_average"]


def test_without_a_biological_network_imports_use_the_default_plugins() -> None:
    project = Project()
    assert biological_network_ops.role_plugin(project, "segmenter").kind == "cellpose"
    assert biological_network_ops.why_role_unavailable(project, "segmenter") is None


def test_the_setup_panel_chooses_each_roles_plugin(gui: ProjectWorkspace) -> None:
    first, _second = _two_slices(gui)
    gui.selection.set_network_id(first.id)
    panel: Any = gui.network_panel.setup_panels[first.id]
    combo = panel.role_combos["stimulator"]
    assert combo.currentData() == "syscon2"
    assert [combo.itemData(i) for i in range(combo.count())][:2] == ["", "syscon2"]
    assert panel.btn_stimulator.isEnabled()

    combo.setCurrentIndex(combo.findData(""))
    combo.activated.emit(combo.currentIndex())
    assert first.plugin_key("stimulator") == ""
    assert gui.project.dirty
    # The panel is rebuilt for the network without a stimulator.
    rebuilt: Any = gui.network_panel.setup_panels[first.id]
    assert rebuilt is not panel
    assert not rebuilt.btn_stimulator.isEnabled()
    assert rebuilt.role_combos["stimulator"].currentData() == ""


def test_a_missing_plugin_shows_why_in_the_setup_panel(gui: ProjectWorkspace) -> None:
    project = Project()
    network = BiologicalNetwork(name="Elsewhere")
    network.set_plugin("segmenter", "labtool")
    project.add_network(network)
    gui.update_project(project)
    gui.selection.set_network_id(network.id)
    panel: Any = gui.network_panel.setup_panels[network.id]
    combo = panel.role_combos["segmenter"]
    assert combo.currentText() == "labtool (unavailable)"
    assert "not installed" in panel.role_reasons["segmenter"].text()
    assert not panel.btn_segment.isEnabled()
