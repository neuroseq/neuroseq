from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from PIL import Image
from pytest import MonkeyPatch
from pytestqt.qtbot import QtBot
from qtpy import QtCore
from qtpy import QtGui
from qtpy import QtWidgets

from neuroseq.aoi_shapes import square_corners
from neuroseq.importers.importer_cellpose import AOIRole
from neuroseq.importers.importer_cellpose import AreasOfInterestConfig
from neuroseq.importers.importer_cellpose import CellposeImportResult
from neuroseq.importers.importer_cellpose import CircleAOI
from neuroseq.importers.importer_cellpose import SquareAOI
from neuroseq.importers.importer_cellpose import clone_aoi_config
from neuroseq.importers.importer_cellpose import resolve_stimulus_to_cellpose_mapping
from neuroseq.importers.importer_suite2p import remap_raw_cellpose_ids
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.utils import neuron_indices_to_colors
from neuroseq.visualization.cell_overlay_widget import STRIPED_CELL_ALPHA
from neuroseq.visualization.cell_overlay_widget import STRIPED_CELL_GREY
from neuroseq.visualization.cell_overlay_widget import STRIPED_CELL_WHITE
from neuroseq.visualization.cell_overlay_widget import CellOverlayWidget
from neuroseq.visualization.cell_overlay_widget import OverlayView
from neuroseq.visualization.spatial_footprint_widget import ACTIVE_STIM_BRIGHTNESS_BOOST
from neuroseq.visualization.spatial_footprint_widget import (
    HOVERED_CELL_BRIGHTNESS_BOOST,
)
from neuroseq.visualization.spatial_footprint_widget import OVERLAY_CELL_OPACITY
from neuroseq.visualization.spatial_footprint_widget import SELECTION_OUTLINE_BLACK
from neuroseq.visualization.spatial_footprint_widget import SELECTION_OUTLINE_RED
from neuroseq.visualization.spatial_footprint_widget import UNSELECTED_CELL_BRIGHTNESS
from neuroseq.visualization.spatial_footprint_widget import SpatialFootprintWidget
from neuroseq.visualization_support.footprint_colors import compose_footprint_overlay
from neuroseq.visualization_support.footprint_colors import footprint_legend
from neuroseq.visualization_support.footprint_colors import footprint_neuron_ids
from neuroseq.visualization_support.spatial_footprint_state import SpatialFootprintState
from tests.wait_timeout import WAIT_TIMEOUT_MS


def _image_values(graphic: Any) -> np.ndarray:
    """Pixels of a fastplotlib ImageGraphic. Its ``data`` is a buffer
    feature holding them in ``.value``; fastplotlib annotates it as an
    ndarray, hence the ``Any``."""
    return np.asarray(graphic.data.value)


def _right_click_event() -> SimpleNamespace:
    """A stand-in pointer event for _cell_selection_pointer_down - only
    its .button is read (pygfx numbering: 1=left, 2=right, 3=middle);
    map_screen_to_world (which would read x/y) is monkeypatched in these
    tests to ignore the event object entirely."""
    return SimpleNamespace(button=2)


def _up_event(time_stamp: float = 0.0) -> SimpleNamespace:
    """A stand-in pointer event for _cell_selection_pointer_up - only

    .time_stamp is read (for double-click detection on a background click);
    map_screen_to_world (which would read x/y) is monkeypatched in these
    tests to ignore the event object entirely."""
    return SimpleNamespace(time_stamp=time_stamp)


def _cellpose_result(
    mapping: dict[int, int] | None = None,
    aoi_config: AreasOfInterestConfig | None = None,
) -> CellposeImportResult:
    segmentation = np.array(
        [
            [0, 0, 1],
            [0, 2, 2],
            [-1, -1, -1],
        ],
        dtype=np.int32,
    )
    return CellposeImportResult(
        image_path=Path("cellpose.png"),
        segmentation_array=segmentation,
        overlay_image=np.zeros((3, 3, 3), dtype=np.uint8),
        trace_data=None,
        spike_data=None,
        original_cellpose_ids=np.array([0, 1, 2], dtype=np.int32),
        stimulus_to_cellpose_mapping=mapping,
        aoi_config=aoi_config,
    )


def _recoloured_overlay(
    background: np.ndarray, segmentation: np.ndarray, result: CellposeImportResult
) -> np.ndarray:
    return compose_footprint_overlay(
        background,
        segmentation,
        footprint_legend(segmentation, result),
        OVERLAY_CELL_OPACITY,
    )


def _cellpose_result_with_unmapped_cells() -> CellposeImportResult:
    """8 segmented cells (ids 0-7): only 5,6,7 are mapped to neurons 0,1,2.
    Ids 0-4 are unmapped stray cells - and crucially, their numbers collide
    with the real neuron indices 0,1,2 (regression for issue: selecting a
    cell hiding it right back because an unrelated unmapped cell happens to
    share its neuron index)."""
    segmentation = -1 * np.ones((2, 16), dtype=np.int32)
    for cellpose_id in range(8):
        segmentation[:, cellpose_id * 2 : cellpose_id * 2 + 2] = cellpose_id
    return CellposeImportResult(
        image_path=Path("cellpose.png"),
        segmentation_array=segmentation,
        overlay_image=np.zeros((2, 16, 3), dtype=np.uint8),
        trace_data=None,
        spike_data=None,
        original_cellpose_ids=np.array(range(8), dtype=np.int32),
        stimulus_to_cellpose_mapping={0: 5, 1: 6, 2: 7},
    )


def test_set_data_populates_overlay_and_clears_on_none(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)

    assert not widget.empty_state_widget.isHidden()
    assert widget.overlay_widget.isHidden()
    assert widget.checkbox_container.isHidden()

    widget.set_data(_cellpose_result())
    assert widget.overlay_widget.segmentation is not None
    assert widget.empty_state_widget.isHidden()
    assert not widget.overlay_widget.isHidden()
    assert not widget.checkbox_container.isHidden()

    widget.set_data(None)
    assert widget.overlay_widget.overlay_image is None
    assert widget.overlay_widget.segmentation is None
    assert not widget.empty_state_widget.isHidden()
    assert widget.overlay_widget.isHidden()
    assert widget.checkbox_container.isHidden()


def _aoi_config(show_shapes: bool = True) -> AreasOfInterestConfig:
    return AreasOfInterestConfig(
        square=SquareAOI(True, AOIRole.PREFERENTIAL, x=0.5, y=0.5, side=1.0),
        circle=CircleAOI(True, AOIRole.EXCLUSION, cx=1.5, cy=1.5, diameter=1.0),
        show_shapes=show_shapes,
        coordinate_mode="pixels",
    )


def _wide_square_aoi_config() -> AreasOfInterestConfig:
    """A square whose body center sits well outside the corner-handle hit
    tolerance, so a click there unambiguously hits the body, not a handle."""
    return AreasOfInterestConfig(
        square=SquareAOI(True, AOIRole.PREFERENTIAL, x=2.0, y=2.0, side=16.0),
        circle=CircleAOI(False, AOIRole.EXCLUSION, cx=1.5, cy=1.5, diameter=1.0),
        show_shapes=True,
        coordinate_mode="pixels",
    )


def test_set_data_shows_persisted_aoi_shapes_as_a_read_only_reference(
    qtbot: QtBot,
) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)

    widget.set_data(_cellpose_result(aoi_config=_aoi_config()))

    overlay_view = widget.overlay_widget.overlay_view
    assert overlay_view._aoi_config == _aoi_config()
    assert overlay_view._aoi_visible
    # shown for reference only - dragging must not be possible here (that's
    # the Cell Segmentation import dialog's job)
    assert not overlay_view.aoi_editable

    widget.set_data(None)
    assert overlay_view._aoi_config is None


def test_set_data_hides_aoi_shapes_when_show_shapes_is_false(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)

    widget.set_data(_cellpose_result(aoi_config=_aoi_config(show_shapes=False)))

    assert not widget.overlay_widget.overlay_view._aoi_visible


def test_set_data_with_no_aoi_config_shows_no_aoi_shapes(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)

    widget.set_data(_cellpose_result())

    assert widget.overlay_widget.overlay_view._aoi_config is None


def test_show_labels_checkbox_toggles_stimulus_id_labels(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result(mapping={0: 0, 1: 1, 2: 2}))
    assert widget.overlay_widget.show_stimulus_ids
    assert not widget.overlay_widget.show_cellpose_ids

    widget.show_labels_checkbox.setChecked(False)

    assert not widget.overlay_widget.show_stimulus_ids
    assert not widget.overlay_widget.show_cellpose_ids  # never toggled on here


def test_show_segmentation_checkbox_toggles_the_segmentation_layer(
    qtbot: QtBot,
) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result())
    segmentation_graphic = widget.overlay_widget.overlay_view._segmentation_graphic
    assert segmentation_graphic is not None
    assert segmentation_graphic.visible

    widget.show_segmentation_checkbox.setChecked(False)

    assert widget.overlay_widget.show_segmentation is False
    assert not segmentation_graphic.visible


def test_show_segmentation_checkbox_reveals_the_stored_background_image(
    qtbot: QtBot,
) -> None:
    """Regression: unchecking "Show segmentation" used to have no visible
    effect, because the composed image (overlay_image) always has cell
    colors baked in and there was nowhere else to fall back to - it must
    now reveal the stored, uncolored background_image instead."""
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    segmentation = np.zeros((8, 8), dtype=np.int32)
    segmentation[:, 4:] = 1
    overlay_image = np.zeros((8, 8, 3), dtype=np.uint8)
    overlay_image[:, :4] = (0, 0, 200)
    overlay_image[:, 4:] = (200, 0, 0)
    background_image = np.full((8, 8, 3), 128, dtype=np.uint8)
    result = CellposeImportResult(
        image_path=Path("cellpose.png"),
        segmentation_array=segmentation,
        overlay_image=overlay_image,
        background_image=background_image,
        trace_data=None,
        spike_data=None,
        original_cellpose_ids=np.array([0, 1], dtype=np.int32),
        stimulus_to_cellpose_mapping={0: 0, 1: 1},
    )
    widget.set_data(result)
    image_graphic = widget.overlay_widget.overlay_view._image_graphic
    assert image_graphic is not None
    before_image = _image_values(image_graphic).copy()
    # The stored overlay is re-blended over the background with the cells'
    # trace colours (#649).
    np.testing.assert_array_equal(
        before_image, _recoloured_overlay(background_image, segmentation, result)
    )

    widget.show_segmentation_checkbox.setChecked(False)

    after_image = _image_values(image_graphic)
    np.testing.assert_array_equal(after_image, background_image)
    assert not np.array_equal(after_image, before_image)


def test_show_segmentation_checkbox_reloads_background_from_disk_when_missing(
    qtbot: QtBot, tmp_path: Path
) -> None:
    """Regression: projects saved before `background_image` existed have
    `None` there even though the original image file may still be reachable
    on disk - the widget must reload it lazily (same fallback the Cell
    Segmentation import dialog already has via
    `CellPoseImporter.restore_from_result`), not just show the colored
    overlay regardless of the checkbox."""
    segmentation = np.zeros((8, 8), dtype=np.int32)
    segmentation[:, 4:] = 1
    overlay_image = np.zeros((8, 8, 3), dtype=np.uint8)
    overlay_image[:, :4] = (0, 0, 200)
    overlay_image[:, 4:] = (200, 0, 0)
    background_image = np.full((8, 8, 3), 128, dtype=np.uint8)
    image_path = tmp_path / "cellpose.png"
    Image.fromarray(background_image).save(image_path)

    result = CellposeImportResult(
        image_path=image_path,
        segmentation_array=segmentation,
        overlay_image=overlay_image,
        background_image=None,  # as an old, pre-existing project would load
        trace_data=None,
        spike_data=None,
        original_cellpose_ids=np.array([0, 1], dtype=np.int32),
        stimulus_to_cellpose_mapping={0: 0, 1: 1},
    )

    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(result)

    assert result.background_image is not None

    image_graphic = widget.overlay_widget.overlay_view._image_graphic
    assert image_graphic is not None
    before_image = _image_values(image_graphic).copy()
    np.testing.assert_array_equal(
        before_image, _recoloured_overlay(background_image, segmentation, result)
    )

    widget.show_segmentation_checkbox.setChecked(False)

    after_image = _image_values(image_graphic)
    np.testing.assert_array_equal(after_image, result.background_image)
    assert not np.array_equal(after_image, before_image)


def test_set_data_leaves_background_image_none_when_file_unreachable(
    qtbot: QtBot,
) -> None:
    """No original file on disk (e.g. `_cellpose_result()`'s placeholder
    path) - the lazy reload must fail silently, not raise."""
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)

    result = _cellpose_result()
    widget.set_data(result)

    assert result.background_image is None


def test_show_shapes_checkbox_toggles_aoi_overlay_live(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result(aoi_config=_aoi_config()))
    assert widget.show_shapes_checkbox.isEnabled()
    assert widget.show_shapes_checkbox.isChecked()
    assert widget.overlay_widget.overlay_view._aoi_visible

    widget.show_shapes_checkbox.setChecked(False)

    assert not widget.overlay_widget.overlay_view._aoi_visible


def test_show_shapes_checkbox_disabled_without_an_aoi_config(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)

    widget.set_data(_cellpose_result())

    assert not widget.show_shapes_checkbox.isEnabled()


def test_import_button_emits_import_requested(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)

    with qtbot.waitSignal(widget.import_requested, timeout=WAIT_TIMEOUT_MS):
        widget.import_button.click()


def test_cell_overlay_resize_keeps_embedded_view_layout_driven(qtbot: QtBot) -> None:
    widget = CellOverlayWidget()
    qtbot.addWidget(widget)
    result = _cellpose_result()

    widget.resize(320, 240)
    widget.set_overlay(
        result.overlay_image,
        result.segmentation_array,
        result.original_cellpose_ids,
        result.stimulus_to_cellpose_mapping,
    )
    qtbot.wait(10)

    assert widget.overlay_view.maximumWidth() > widget.overlay_view.minimumWidth()
    assert widget.overlay_view.maximumHeight() > widget.overlay_view.minimumHeight()


def test_untitled_overlay_widget_has_no_group_box_border(qtbot: QtBot) -> None:
    """Regression: CellOverlayWidget is a QGroupBox, which paints a border
    (and the retro theme styles one in explicitly) even with an empty title.
    Embedded borderless next to the Video tab's canvas (SpatialFootprintWidget
    passes ""), that border showed up as an edge the Video tab doesn't have.
    A widget with a real title (e.g. the patch-clamp import dialog's "Cellpose
    Preview") must still get the normal, visible group box chrome."""
    untitled = CellOverlayWidget("")
    qtbot.addWidget(untitled)
    assert untitled.isFlat()
    assert "border: none" in untitled.styleSheet()

    titled = CellOverlayWidget("Cellpose Preview")
    qtbot.addWidget(titled)
    assert not titled.isFlat()
    assert titled.styleSheet() == ""


def test_untitled_overlay_widget_has_no_bottom_margin(qtbot: QtBot) -> None:
    """Regression: the group box's own layout reserved 10px below its
    content regardless of title - for the untitled, embedded-in-a-tab case
    that stacked on top of the checkbox row's own height, making the Cell
    segmentation tab's bottom bar visibly thicker than the Video tab's fixed
    44px action bar. A titled group box (a real dialog preview) still gets
    that breathing room."""
    untitled = CellOverlayWidget("")
    qtbot.addWidget(untitled)
    layout = untitled.layout()
    assert layout is not None
    assert layout.contentsMargins() == QtCore.QMargins(0, 0, 0, 0)

    titled = CellOverlayWidget("Cellpose Preview")
    qtbot.addWidget(titled)
    titled_layout = titled.layout()
    assert titled_layout is not None
    assert titled_layout.contentsMargins() == QtCore.QMargins(0, 0, 0, 10)


def test_set_overlay_image_swaps_pixels_without_touching_segmentation_or_labels(
    qtbot: QtBot,
) -> None:
    widget = CellOverlayWidget()
    qtbot.addWidget(widget)
    result = _cellpose_result()
    widget.set_overlay(
        result.overlay_image,
        result.segmentation_array,
        result.original_cellpose_ids,
        result.stimulus_to_cellpose_mapping,
    )
    segmentation_graphic = widget.overlay_view._segmentation_graphic
    new_image = np.full_like(result.overlay_image, 200)

    widget.set_overlay_image(new_image)

    image_graphic = widget.overlay_view._image_graphic
    assert image_graphic is not None
    np.testing.assert_array_equal(_image_values(image_graphic), new_image)
    # the segmentation color layer is untouched - same graphic, not rebuilt
    assert widget.overlay_view._segmentation_graphic is segmentation_graphic


def test_set_overlay_image_is_a_noop_with_a_mismatched_shape_or_no_graphic_yet(
    qtbot: QtBot,
) -> None:
    widget = CellOverlayWidget()
    qtbot.addWidget(widget)

    # no overlay set yet - nothing to swap into
    widget.set_overlay_image(np.zeros((3, 3, 3), dtype=np.uint8))
    assert widget.overlay_view._image_graphic is None

    result = _cellpose_result()
    widget.set_overlay(
        result.overlay_image,
        result.segmentation_array,
        result.original_cellpose_ids,
        result.stimulus_to_cellpose_mapping,
    )
    image_graphic = widget.overlay_view._image_graphic
    assert image_graphic is not None
    before = _image_values(image_graphic).copy()

    widget.set_overlay_image(np.zeros((5, 5, 3), dtype=np.uint8))  # wrong shape

    np.testing.assert_array_equal(_image_values(image_graphic), before)


def test_checkbox_row_sits_at_the_bottom_of_the_cell_tab(qtbot: QtBot) -> None:
    """The display-toggle checkboxes are the last thing in the Cell
    segmentation tab, in a bar the same size as the Video tab's bottom
    action bar (Save imaging data.../Remove imaging data) - matching shapes for
    both tabs keeps switching between them from bouncing the panel around."""
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)

    cell_tab = widget.tabs.widget(0)
    assert cell_tab is not None
    cell_tab_layout = cell_tab.layout()
    assert cell_tab_layout is not None
    assert cell_tab_layout.indexOf(widget.checkbox_container) > cell_tab_layout.indexOf(
        widget.empty_state_widget
    )
    assert cell_tab_layout.indexOf(widget.checkbox_container) > cell_tab_layout.indexOf(
        widget.overlay_widget
    )
    assert (
        widget.checkbox_container.height()
        == widget.calcium_video_widget.video_actions_widget.height()
        == 44
    )


def test_checkbox_row_margins_match_the_video_tabs_action_bar(qtbot: QtBot) -> None:
    """The two tabs' bottom bars must look identical, margins included, or
    switching between them still reads as a (smaller) layout shift even once
    their overall sizes match."""
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)

    checkbox_layout = widget.checkbox_container.layout()
    actions_layout = widget.calcium_video_widget.video_actions_widget.layout()
    assert checkbox_layout is not None
    assert actions_layout is not None
    assert checkbox_layout.contentsMargins() == actions_layout.contentsMargins()

    tallest_checkbox_height = max(
        widget.show_labels_checkbox.sizeHint().height(),
        widget.show_segmentation_checkbox.sizeHint().height(),
        widget.show_shapes_checkbox.sizeHint().height(),
    )
    margins = checkbox_layout.contentsMargins()
    available_height = (
        widget.checkbox_container.height() - margins.top() - margins.bottom()
    )
    assert available_height >= tallest_checkbox_height


def test_switching_tabs_does_not_change_the_panels_size_hint(qtbot: QtBot) -> None:
    """Regression: QTabWidget bases its size hint on the current page alone,
    and the checkbox row (visible only on the Cell segmentation tab) isn't
    counted at all while hidden - together these made the whole panel's
    preferred size change on every tab switch, bouncing it around in its
    splitter. Both the size hint and the actual on-screen geometry must stay
    fixed regardless of which tab is showing."""
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result())
    widget.resize(400, 400)
    with qtbot.waitExposed(widget, timeout=WAIT_TIMEOUT_MS):
        widget.show()

    assert widget.tabs.currentIndex() == 0
    size_hint_on_cell_tab = widget.sizeHint()
    min_size_hint_on_cell_tab = widget.minimumSizeHint()
    geometry_on_cell_tab = widget.tabs.geometry()

    widget.tabs.setCurrentIndex(1)
    qtbot.waitUntil(lambda: widget.tabs.currentIndex() == 1, timeout=WAIT_TIMEOUT_MS)

    assert widget.sizeHint() == size_hint_on_cell_tab
    assert widget.minimumSizeHint() == min_size_hint_on_cell_tab
    assert widget.tabs.geometry() == geometry_on_cell_tab


def test_clicking_a_cell_selects_it_and_greys_the_rest(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result(mapping={0: 2, 1: 1, 2: 0}))
    emitted: list[list[Any]] = []
    widget.neuron_greyed_out_changed.connect(lambda *args: emitted.append(list(args)))

    widget.overlay_widget.neuron_clicked.emit(2)

    assert widget._selected_cellpose_ids == {2}
    assert widget._greyed_cellpose_ids == {0, 1}
    # cellpose 0 -> stim 2, cellpose 1 -> stim 1 (mapping inverted)
    assert sorted(emitted) == [[1, True], [2, True]]


def test_clicking_same_cell_twice_deselects_and_shows_everyone_again(
    qtbot: QtBot,
) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result())
    widget.overlay_widget.neuron_clicked.emit(1)
    assert widget._greyed_cellpose_ids == {0, 2}
    emitted: list[list[Any]] = []
    widget.neuron_greyed_out_changed.connect(lambda *args: emitted.append(list(args)))

    widget.overlay_widget.neuron_clicked.emit(1)

    assert widget._selected_cellpose_ids == set()
    assert widget._greyed_cellpose_ids == set()
    assert sorted(emitted) == [[0, False], [2, False]]


def test_selecting_a_second_cell_only_shows_both_selected_cells(
    qtbot: QtBot,
) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result(mapping={0: 0, 1: 1, 2: 2}))
    widget.overlay_widget.neuron_clicked.emit(0)
    assert widget._greyed_cellpose_ids == {1, 2}
    emitted: list[list[Any]] = []
    widget.neuron_greyed_out_changed.connect(lambda *args: emitted.append(list(args)))

    widget.overlay_widget.neuron_clicked.emit(1)

    assert widget._selected_cellpose_ids == {0, 1}
    assert widget._greyed_cellpose_ids == {2}
    assert emitted == [[1, False]]


def test_clear_selection_shows_all_cells_again(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result(mapping={0: 2, 1: 1, 2: 0}))
    widget.overlay_widget.neuron_clicked.emit(2)
    widget.overlay_widget.neuron_clicked.emit(1)
    assert widget._selected_cellpose_ids == {1, 2}
    assert widget._greyed_cellpose_ids == {0}
    emitted: list[list[Any]] = []
    widget.neuron_greyed_out_changed.connect(lambda *args: emitted.append(list(args)))

    widget.clear_selection()

    assert widget._selected_cellpose_ids == set()
    assert widget._greyed_cellpose_ids == set()
    assert emitted == [[2, False]]


def test_clear_selection_button_is_a_noop_with_nothing_selected(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result())
    emitted: list[list[Any]] = []
    widget.neuron_greyed_out_changed.connect(lambda *args: emitted.append(list(args)))

    widget.clear_selection()

    assert emitted == []


def test_identity_mapping_when_none_present(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result(mapping=None))
    emitted: list[list[Any]] = []
    widget.neuron_greyed_out_changed.connect(lambda *args: emitted.append(list(args)))

    widget.overlay_widget.neuron_clicked.emit(2)

    assert sorted(emitted) == [[0, True], [1, True]]


def test_selecting_a_cell_dims_the_other_unselected_cells(qtbot: QtBot) -> None:
    """A cell that becomes hidden from trace/stim is dimmed in this view
    too, to make the selected cell(s) stand out."""
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    segmentation = np.zeros((8, 8), dtype=np.int32)
    segmentation[:, 4:] = 1
    overlay_image = np.zeros((8, 8, 3), dtype=np.uint8)
    overlay_image[:, :4] = (0, 0, 255)
    overlay_image[:, 4:] = (255, 0, 0)
    result = CellposeImportResult(
        image_path=Path("cellpose.png"),
        segmentation_array=segmentation,
        overlay_image=overlay_image,
        trace_data=None,
        spike_data=None,
        original_cellpose_ids=np.array([0, 1], dtype=np.int32),
        stimulus_to_cellpose_mapping={0: 0, 1: 1},
    )
    widget.set_data(result)
    image_graphic = widget.overlay_widget.overlay_view._image_graphic
    assert image_graphic is not None
    before_image = _image_values(image_graphic).copy()

    # select cell 0 - cell 1 becomes hidden from trace/stim, and dimmed here
    widget.overlay_widget.neuron_clicked.emit(0)

    after_image = _image_values(image_graphic)
    np.testing.assert_allclose(
        after_image[result.segmentation_array == 1].astype(np.float32),
        before_image[result.segmentation_array == 1].astype(np.float32)
        * UNSELECTED_CELL_BRIGHTNESS,
        atol=1.0,
    )


def test_clearing_the_selection_restores_full_brightness(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result(mapping={0: 0, 1: 1, 2: 2}))
    image_graphic = widget.overlay_widget.overlay_view._image_graphic
    assert image_graphic is not None
    original_image = _image_values(image_graphic).copy()

    widget.overlay_widget.neuron_clicked.emit(0)
    assert not np.array_equal(_image_values(image_graphic), original_image)

    widget.clear_selection()

    np.testing.assert_array_equal(_image_values(image_graphic), original_image)


def test_selecting_a_previously_hidden_cell_shows_it_again(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result(mapping={0: 0, 1: 1, 2: 2}))
    widget.overlay_widget.neuron_clicked.emit(0)  # select 0, hides 1 and 2
    assert widget._greyed_cellpose_ids == {1, 2}
    emitted: list[list[Any]] = []
    widget.neuron_greyed_out_changed.connect(lambda *args: emitted.append(list(args)))

    widget.overlay_widget.neuron_clicked.emit(1)  # also select 1

    assert widget._selected_cellpose_ids == {0, 1}
    assert widget._greyed_cellpose_ids == {2}
    assert emitted == [[1, False]]


def test_unmapped_cells_link_to_their_fallback_trace_ids() -> None:
    """A cell a partial mapping leaves out links to the fallback neuron id
    its traces and footprint colour get, and never aliases a mapped neuron."""
    result = _cellpose_result_with_unmapped_cells()
    state = SpatialFootprintState()
    state.set_data(result)

    # 5, 6, 7 are the real mapped cells (-> neurons 0, 1, 2)
    assert state._cellpose_to_stim_id(5) == 0
    assert state._cellpose_to_stim_id(6) == 1
    assert state._cellpose_to_stim_id(7) == 2
    linked = [state._cellpose_to_stim_id(cell) for cell in range(8)]
    trace_ids = remap_raw_cellpose_ids(
        np.arange(8), resolve_stimulus_to_cellpose_mapping(result)
    ).tolist()
    assert linked == trace_ids == footprint_neuron_ids(np.arange(8), result).tolist()
    # 0..4 are unmapped strays: their ids must not alias onto neuron 0/1/2
    assert linked[:5] == [5, 6, 7, 3, 4]
    assert len(set(linked)) == len(linked)
    assert state._cellpose_to_stim_id(-1) is None
    for cell, neuron in enumerate(linked):
        assert state._stim_id_to_cellpose_id(neuron) == cell


def test_custom_mapping_links_unmapped_cells_like_their_colours() -> None:
    """Custom mapping {0: 5} on cells 0..5: cell 1 is coloured as neuron 1,
    so hovering neuron 1 must find cell 1 (it used to resolve to nothing)."""
    result = _cellpose_result(mapping={0: 5})
    result.segmentation_array = np.repeat(np.arange(6, dtype=np.int32), 2)[None, :]
    result.original_cellpose_ids = np.arange(6, dtype=np.int32)
    state = SpatialFootprintState()
    state.set_data(result)

    colours = footprint_neuron_ids(np.arange(6), result).tolist()
    assert colours == [5, 1, 2, 3, 4, 0]
    assert [state._cellpose_to_stim_id(cell) for cell in range(6)] == colours
    state.set_hovered_stim_id(0)
    assert state.hovered_cellpose_id == 5
    state.set_hovered_stim_id(1)
    assert state.hovered_cellpose_id == 1


def test_linking_honours_a_linear_offset_mapping() -> None:
    """A Linear mapping is stored as an offset, never as a dict: hover and
    selection must still link a cell to the neuron its traces and colour use."""
    result = _cellpose_result()
    result.mapping_strategy = "Linear"
    result.linear_offset = 1  # cell 1 -> neuron 0, cell 2 -> 1, cell 0 -> 2
    state = SpatialFootprintState()
    state.set_data(result)

    neuron_ids = footprint_neuron_ids(np.arange(3), result).tolist()
    assert neuron_ids == [2, 0, 1]
    assert [state._cellpose_to_stim_id(cell) for cell in range(3)] == neuron_ids
    state.set_hovered_stim_id(0)
    assert state.hovered_cellpose_id == 1
    state.set_active_stim_ids({2})
    assert state.active_cellpose_ids == {0}


def test_hovered_cellpose_id_resolves_via_mapping() -> None:
    state = SpatialFootprintState()
    state.set_data(_cellpose_result(mapping={0: 2, 1: 1, 2: 0}))

    state.set_hovered_stim_id(0)
    assert state.hovered_cellpose_id == 2

    state.set_hovered_stim_id(None)
    assert state.hovered_cellpose_id is None


def test_hovered_cellpose_id_is_identity_when_no_mapping() -> None:
    state = SpatialFootprintState()
    state.set_data(_cellpose_result(mapping=None))

    state.set_hovered_stim_id(1)
    assert state.hovered_cellpose_id == 1


def test_set_hovered_stim_id_is_a_noop_when_unchanged() -> None:
    state = SpatialFootprintState()
    state.set_data(_cellpose_result())
    emitted: list[int | None] = []
    state.hovered_stim_id_changed.connect(lambda: emitted.append(state.hovered_stim_id))

    state.set_hovered_stim_id(1)
    state.set_hovered_stim_id(1)

    assert emitted == [1]


def test_active_cellpose_ids_resolves_via_mapping() -> None:
    state = SpatialFootprintState()
    state.set_data(_cellpose_result(mapping={0: 2, 1: 1, 2: 0}))

    state.set_active_stim_ids({0, 1})

    assert state.active_cellpose_ids == {2, 1}


def test_active_cellpose_ids_resolve_unmapped_stim_ids_to_their_fallback_cells() -> (
    None
):
    state = SpatialFootprintState()
    state.set_data(_cellpose_result_with_unmapped_cells())

    # neuron 0 is mapped cell 5; neuron 5 is the fallback id of stray cell 0
    state.set_active_stim_ids({0, 5})

    assert state.active_cellpose_ids == {5, 0}


def test_set_active_stim_ids_is_a_noop_when_unchanged() -> None:
    state = SpatialFootprintState()
    state.set_data(_cellpose_result())
    emitted = []
    state.active_stim_ids_changed.connect(lambda: emitted.append(state.active_stim_ids))

    state.set_active_stim_ids({1, 2})
    state.set_active_stim_ids({2, 1})  # same set, different order

    assert emitted == [frozenset({1, 2})]


def test_targeted_cellpose_ids_resolves_via_mapping() -> None:
    state = SpatialFootprintState()
    state.set_data(_cellpose_result(mapping={0: 2, 1: 1, 2: 0}))

    state.set_targeted_stim_ids({0, 1})

    assert state.targeted_cellpose_ids == {2, 1}


def test_targeted_stim_ids_cleared_when_data_changes() -> None:
    state = SpatialFootprintState()
    state.set_data(_cellpose_result())
    state.set_targeted_stim_ids({0})
    assert state.targeted_stim_ids == frozenset({0})

    state.set_data(_cellpose_result())

    assert state.targeted_stim_ids == frozenset()


def test_set_targeted_stim_ids_is_a_noop_when_unchanged() -> None:
    state = SpatialFootprintState()
    state.set_data(_cellpose_result())
    emitted = []
    state.targeted_stim_ids_changed.connect(
        lambda: emitted.append(state.targeted_stim_ids)
    )

    state.set_targeted_stim_ids({1, 2})
    state.set_targeted_stim_ids({2, 1})  # same set, different order

    assert emitted == [frozenset({1, 2})]


def test_selecting_a_cell_does_not_hide_it_when_unmapped_cells_collide_with_its_id(
    qtbot: QtBot,
) -> None:
    """Regression: Cellpose finding more cells than are mapped to neurons
    used to hide the very cell the user selected, because an unrelated
    unmapped cell's id happened to equal that neuron's real index (see
    _cellpose_to_stim_id's identity-fallback bug)."""
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result_with_unmapped_cells())
    emitted: list[list[Any]] = []
    widget.neuron_greyed_out_changed.connect(lambda *args: emitted.append(list(args)))

    # select only cellpose cell 7 (-> neuron 2)
    widget.overlay_widget.neuron_clicked.emit(7)

    assert widget._greyed_cellpose_ids == {0, 1, 2, 3, 4, 5, 6}
    # neuron 2 (the selected cell) must never be told it's greyed
    assert [2, True] not in emitted


def test_selected_cell_renders_red_black_ring(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    segmentation = np.zeros((10, 10), dtype=np.int32)
    segmentation[2:8, 2:8] = 1
    overlay_image = np.zeros((10, 10, 3), dtype=np.uint8)
    overlay_image[:, :] = (0, 0, 255)
    result = CellposeImportResult(
        image_path=Path("cellpose.png"),
        segmentation_array=segmentation,
        overlay_image=overlay_image,
        trace_data=None,
        spike_data=None,
        original_cellpose_ids=np.array([0, 1], dtype=np.int32),
        stimulus_to_cellpose_mapping={0: 0, 1: 1},
    )
    widget.set_data(result)
    image_graphic = widget.overlay_widget.overlay_view._image_graphic
    assert image_graphic is not None

    widget.overlay_widget.neuron_clicked.emit(1)

    after_image = _image_values(image_graphic)
    cell_colors = after_image[segmentation == 1][:, :3].astype(np.float32) / 255.0
    assert np.any(
        np.all(np.isclose(cell_colors, SELECTION_OUTLINE_RED, atol=1 / 255), axis=1)
    )
    assert np.any(
        np.all(np.isclose(cell_colors, SELECTION_OUTLINE_BLACK, atol=1 / 255), axis=1)
    )
    # the cell interior is not touched, only its boundary
    assert np.any(
        np.all(np.isclose(cell_colors, np.array([0.0, 0.0, 1.0]), atol=1 / 255), axis=1)
    )


def test_hovering_a_cell_boosts_its_brightness(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    segmentation = np.zeros((8, 8), dtype=np.int32)
    segmentation[:, 4:] = 1
    overlay_image = np.zeros((8, 8, 3), dtype=np.uint8)
    overlay_image[:, :4] = (0, 0, 100)
    overlay_image[:, 4:] = (100, 0, 0)
    result = CellposeImportResult(
        image_path=Path("cellpose.png"),
        segmentation_array=segmentation,
        overlay_image=overlay_image,
        trace_data=None,
        spike_data=None,
        original_cellpose_ids=np.array([0, 1], dtype=np.int32),
        stimulus_to_cellpose_mapping={0: 0, 1: 1},
    )
    widget.set_data(result)
    image_graphic = widget.overlay_widget.overlay_view._image_graphic
    assert image_graphic is not None
    before_image = _image_values(image_graphic).copy()

    widget._state.set_hovered_stim_id(1)  # -> cellpose cell 1

    after_image = _image_values(image_graphic)
    np.testing.assert_allclose(
        after_image[segmentation == 1].astype(np.float32),
        np.clip(
            before_image[segmentation == 1].astype(np.float32)
            * HOVERED_CELL_BRIGHTNESS_BOOST,
            0,
            255,
        ),
        atol=1.0,
    )
    # the other, unhovered cell is untouched
    np.testing.assert_array_equal(
        after_image[segmentation == 0], before_image[segmentation == 0]
    )


def test_hovering_a_dimmed_unselected_cell_restores_full_brightness(
    qtbot: QtBot,
) -> None:
    """A cell that's currently dimmed (hidden from trace/stim) still gets
    boosted to a bright highlight when hovered."""
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    segmentation = np.zeros((8, 8), dtype=np.int32)
    segmentation[:, 4:] = 1
    overlay_image = np.zeros((8, 8, 3), dtype=np.uint8)
    overlay_image[:, :4] = (0, 0, 100)
    overlay_image[:, 4:] = (100, 0, 0)
    result = CellposeImportResult(
        image_path=Path("cellpose.png"),
        segmentation_array=segmentation,
        overlay_image=overlay_image,
        trace_data=None,
        spike_data=None,
        original_cellpose_ids=np.array([0, 1], dtype=np.int32),
        stimulus_to_cellpose_mapping={0: 0, 1: 1},
    )
    widget.set_data(result)
    widget.overlay_widget.neuron_clicked.emit(0)  # selects 0, dims 1
    image_graphic = widget.overlay_widget.overlay_view._image_graphic
    assert image_graphic is not None
    dimmed_image = _image_values(image_graphic).copy()

    widget._state.set_hovered_stim_id(1)  # hover the dimmed cell 1

    hovered_image = _image_values(image_graphic)
    assert not np.array_equal(
        hovered_image[segmentation == 1], dimmed_image[segmentation == 1]
    )


def test_active_stim_id_boosts_the_cell_brightness(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    segmentation = np.zeros((8, 8), dtype=np.int32)
    segmentation[:, 4:] = 1
    overlay_image = np.zeros((8, 8, 3), dtype=np.uint8)
    overlay_image[:, :4] = (0, 0, 100)
    overlay_image[:, 4:] = (100, 0, 0)
    result = CellposeImportResult(
        image_path=Path("cellpose.png"),
        segmentation_array=segmentation,
        overlay_image=overlay_image,
        trace_data=None,
        spike_data=None,
        original_cellpose_ids=np.array([0, 1], dtype=np.int32),
        stimulus_to_cellpose_mapping={0: 0, 1: 1},
    )
    widget.set_data(result)
    image_graphic = widget.overlay_widget.overlay_view._image_graphic
    assert image_graphic is not None
    before_image = _image_values(image_graphic).copy()

    widget._state.set_active_stim_ids({1})  # -> cellpose cell 1

    after_image = _image_values(image_graphic)
    np.testing.assert_allclose(
        after_image[segmentation == 1].astype(np.float32),
        np.clip(
            before_image[segmentation == 1].astype(np.float32)
            * ACTIVE_STIM_BRIGHTNESS_BOOST,
            0,
            255,
        ),
        atol=1.0,
    )
    # the other, non-stimulated cell is untouched
    np.testing.assert_array_equal(
        after_image[segmentation == 0], before_image[segmentation == 0]
    )


def test_show_targets_checkbox_draws_and_hides_crosses(qtbot: QtBot) -> None:
    """Feature (#582): a neuron targeted by the sequence last sent to
    SysCon2 gets a red cross in the Spatial Footprints panel, matching the
    Video tab's existing stimulation-cross idiom; unticking "Show targets"
    hides it without forgetting the target set."""
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    segmentation = np.zeros((8, 8), dtype=np.int32)
    segmentation[:, 4:] = 1
    result = CellposeImportResult(
        image_path=Path("cellpose.png"),
        segmentation_array=segmentation,
        overlay_image=np.zeros((8, 8, 3), dtype=np.uint8),
        trace_data=None,
        spike_data=None,
        original_cellpose_ids=np.array([0, 1], dtype=np.int32),
        stimulus_to_cellpose_mapping={0: 0, 1: 1},
    )
    widget.set_data(result)
    overlay_view = widget.overlay_widget.overlay_view
    assert overlay_view._target_cross_graphic is None

    widget._state.set_targeted_stim_ids({1})  # -> cellpose cell 1

    assert overlay_view._target_cross_graphic is not None
    cross_xy = np.asarray(overlay_view._target_cross_graphic.data.value)[0, :2]
    np.testing.assert_allclose(cross_xy, overlay_view._label_centers[1])

    widget.show_targets_checkbox.setChecked(False)

    assert overlay_view._target_cross_graphic is None

    widget.show_targets_checkbox.setChecked(True)

    assert overlay_view._target_cross_graphic is not None


def test_active_stim_ids_cleared_when_data_changes(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result(mapping={0: 0, 1: 1, 2: 2}))
    widget._state.set_active_stim_ids({0})
    assert widget._state.active_stim_ids == frozenset({0})

    widget.set_data(_cellpose_result(mapping={0: 0, 1: 1, 2: 2}))

    assert widget._state.active_stim_ids == frozenset()


def test_hover_update_does_not_trigger_a_full_overlay_rebuild(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    """A hover can fire at pointer-move frequency - it must only recolor
    the existing image, never pay for set_overlay's legend/label rebuild."""
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result(mapping={0: 0, 1: 1, 2: 2}))

    full_rebuild_calls = 0
    original_set_overlay = widget.overlay_widget.set_overlay

    def _counting_set_overlay(*args: Any, **kwargs: Any) -> None:
        nonlocal full_rebuild_calls
        full_rebuild_calls += 1
        original_set_overlay(*args, **kwargs)

    monkeypatch.setattr(widget.overlay_widget, "set_overlay", _counting_set_overlay)

    widget._state.set_hovered_stim_id(1)

    assert full_rebuild_calls == 0


def test_lasso_selection_adds_cells_and_hides_the_rest(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result(mapping={0: 0, 1: 1, 2: 2}))
    emitted: list[list[Any]] = []
    widget.neuron_greyed_out_changed.connect(lambda *args: emitted.append(list(args)))

    widget.overlay_widget.neuron_lasso_selected.emit([1, 2])

    assert widget._selected_cellpose_ids == {1, 2}
    assert widget._greyed_cellpose_ids == {0}
    assert emitted == [[0, True]]


def test_lasso_selection_grows_when_enclosing_only_new_cells(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result(mapping={0: 0, 1: 1, 2: 2}))
    widget.overlay_widget.neuron_lasso_selected.emit([1])
    assert widget._greyed_cellpose_ids == {0, 2}
    emitted: list[list[Any]] = []
    widget.neuron_greyed_out_changed.connect(lambda *args: emitted.append(list(args)))

    widget.overlay_widget.neuron_lasso_selected.emit([2])

    assert widget._selected_cellpose_ids == {1, 2}
    assert widget._greyed_cellpose_ids == {0}
    assert emitted == [[2, False]]


def test_lasso_selection_toggles_cells_already_selected(qtbot: QtBot) -> None:
    """Regression: a lasso used to be purely additive - enclosing an
    already-selected cell alongside new ones now deselects it instead,
    same as re-clicking it directly would."""
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result(mapping={0: 0, 1: 1, 2: 2}))
    widget.overlay_widget.neuron_lasso_selected.emit([1])
    assert widget._selected_cellpose_ids == {1}

    widget.overlay_widget.neuron_lasso_selected.emit([1, 2])

    assert widget._selected_cellpose_ids == {2}
    assert widget._greyed_cellpose_ids == {0, 1}


def test_overlay_view_lasso_selects_only_enclosed_cells(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    overlay_view.enable_cell_selection = True
    overlay_view.segmentation = np.zeros((10, 10), dtype=np.int32)
    overlay_view._label_centers = {1: (2.0, 2.0), 2: (8.0, 8.0)}
    positions = iter(
        [
            np.array([0.0, 0.0, 0.0]),
            np.array([6.0, 0.0, 0.0]),
            np.array([6.0, 6.0, 0.0]),
            np.array([0.0, 6.0, 0.0]),
        ]
    )
    monkeypatch.setattr(
        overlay_view.subplot,
        "map_screen_to_world",
        lambda ev: next(positions),
    )

    with qtbot.waitSignal(
        overlay_view.neuron_lasso_selected, timeout=WAIT_TIMEOUT_MS
    ) as blocker:
        overlay_view._cell_selection_pointer_down(_right_click_event())
        overlay_view.pointer_move(None)  # crosses tolerance -> becomes a lasso
        overlay_view.pointer_move(None)
        overlay_view.pointer_move(None)
        overlay_view._cell_selection_pointer_up(None)

    assert blocker.args == [[1]]
    assert overlay_view._lasso_points == []
    assert overlay_view._lasso_line is None


def test_overlay_view_lasso_ignores_loop_enclosing_nothing(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    overlay_view.enable_cell_selection = True
    overlay_view.segmentation = np.zeros((10, 10), dtype=np.int32)
    overlay_view._label_centers = {1: (8.0, 8.0)}
    positions = iter(
        [
            np.array([0.0, 0.0, 0.0]),
            np.array([2.0, 0.0, 0.0]),
            np.array([2.0, 2.0, 0.0]),
            np.array([0.0, 2.0, 0.0]),
        ]
    )
    monkeypatch.setattr(
        overlay_view.subplot,
        "map_screen_to_world",
        lambda ev: next(positions),
    )
    emitted: list[list[int]] = []
    overlay_view.neuron_lasso_selected.connect(emitted.append)

    overlay_view._cell_selection_pointer_down(_right_click_event())
    overlay_view.pointer_move(None)
    overlay_view.pointer_move(None)
    overlay_view.pointer_move(None)
    overlay_view._cell_selection_pointer_up(None)
    qtbot.wait(10)

    assert emitted == []


def test_overlay_view_plain_click_does_not_start_a_lasso(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    """A click with no (or minimal) movement stays a plain click/select,
    never a lasso - lasso only kicks in once the drag crosses tolerance."""
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    overlay_view.enable_cell_selection = True
    overlay_view.segmentation = np.array([[1]], dtype=np.int32)
    overlay_view._label_centers = {1: (0.0, 0.0)}
    monkeypatch.setattr(
        overlay_view.subplot,
        "map_screen_to_world",
        lambda ev: np.array([0.0, 0.0, 0.0]),
    )
    lasso_emitted: list[list[int]] = []
    overlay_view.neuron_lasso_selected.connect(lasso_emitted.append)

    with qtbot.waitSignal(
        overlay_view.neuron_clicked, timeout=WAIT_TIMEOUT_MS
    ) as blocker:
        overlay_view._cell_selection_pointer_down(_right_click_event())
        overlay_view._cell_selection_pointer_up(None)

    assert blocker.args == [1]
    assert lasso_emitted == []


def test_overlay_view_renders_striped_cell_colors(qtbot: QtBot) -> None:
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    segmentation = np.ones((8, 8), dtype=np.int32)

    colors = overlay_view._build_segmentation_colors(
        segmentation,
        legend_data=None,
        striped_cell_ids={1},
    )
    cell_colors = colors[segmentation == 1]

    assert np.any(np.all(np.isclose(cell_colors[:, :3], STRIPED_CELL_GREY), axis=1))
    assert np.any(np.all(np.isclose(cell_colors[:, :3], STRIPED_CELL_WHITE), axis=1))
    assert np.allclose(cell_colors[:, 3], STRIPED_CELL_ALPHA)


def test_overlay_view_emits_neuron_clicked_on_plain_click(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    overlay_view.enable_cell_selection = True
    overlay_view.segmentation = np.array(
        [[0, 0, 1], [0, 0, 1], [-1, -1, -1]],
        dtype=np.int32,
    )
    monkeypatch.setattr(
        overlay_view.subplot,
        "map_screen_to_world",
        lambda ev: np.array([2.0, 0.0, 0.0]),
    )

    with qtbot.waitSignal(
        overlay_view.neuron_clicked, timeout=WAIT_TIMEOUT_MS
    ) as blocker:
        overlay_view._cell_selection_pointer_down(_right_click_event())
        overlay_view._cell_selection_pointer_up(None)

    assert blocker.args == [1]


def test_overlay_view_ignores_drag_past_tolerance_with_no_move_event(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    """Releasing far from the down position without any pointer_move in
    between never became a lasso (that transition only happens in
    pointer_move), so it's still treated as an over-tolerance click and
    ignored."""
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    overlay_view.enable_cell_selection = True
    overlay_view.segmentation = np.array([[0, 1]], dtype=np.int32)
    positions = iter(
        [
            np.array([0.0, 0.0, 0.0]),
            np.array([overlay_view._world_tolerance() + 10.0, 0.0, 0.0]),
        ]
    )
    monkeypatch.setattr(
        overlay_view.subplot,
        "map_screen_to_world",
        lambda ev: next(positions),
    )
    emitted: list[int] = []
    overlay_view.neuron_clicked.connect(emitted.append)

    overlay_view._cell_selection_pointer_down(_right_click_event())
    overlay_view._cell_selection_pointer_up(None)
    qtbot.wait(10)

    assert emitted == []


def test_overlay_view_ignores_click_when_selection_disabled(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    overlay_view.segmentation = np.array([[1]], dtype=np.int32)
    monkeypatch.setattr(
        overlay_view.subplot,
        "map_screen_to_world",
        lambda ev: np.array([0.0, 0.0, 0.0]),
    )
    emitted: list[int] = []
    overlay_view.neuron_clicked.connect(emitted.append)

    overlay_view._cell_selection_pointer_down(_right_click_event())
    overlay_view._cell_selection_pointer_up(None)
    qtbot.wait(10)

    assert emitted == []


def test_overlay_view_left_click_selects_right_click_does_not(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    """SpatialFootprintWidget restricts plain-click selection to the left
    button and lasso to the right button - verify the underlying
    OverlayView actually honors that split."""
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    overlay_view.enable_cell_selection = True
    overlay_view.cell_click_button = 1
    overlay_view.cell_lasso_button = 2
    overlay_view.segmentation = np.array([[1]], dtype=np.int32)
    monkeypatch.setattr(
        overlay_view.subplot,
        "map_screen_to_world",
        lambda ev: np.array([0.0, 0.0, 0.0]),
    )
    emitted: list[int] = []
    overlay_view.neuron_clicked.connect(emitted.append)
    right_clicked: list[int] = []
    overlay_view.neuron_right_clicked.connect(right_clicked.append)

    overlay_view._cell_selection_pointer_down(_right_click_event())
    overlay_view._cell_selection_pointer_up(None)
    assert emitted == []  # a plain right click does not select
    assert right_clicked == [1]  # but reports the cell (issue #603)

    overlay_view._cell_selection_pointer_down(SimpleNamespace(button=1))  # left
    overlay_view._cell_selection_pointer_up(None)
    assert emitted == [1]


def test_overlay_view_shift_left_click_without_a_drag_still_just_selects(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    """Shift only matters if the pointer actually moves past tolerance
    (see test_overlay_view_shift_left_drag_lassos) - a plain Shift+left
    click with no drag still selects normally, it doesn't need Shift held
    to do nothing differently."""
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    overlay_view.enable_cell_selection = True
    overlay_view.cell_click_button = 1
    overlay_view.cell_lasso_button = 2
    overlay_view.segmentation = np.array([[1]], dtype=np.int32)
    monkeypatch.setattr(
        overlay_view.subplot,
        "map_screen_to_world",
        lambda ev: np.array([0.0, 0.0, 0.0]),
    )
    emitted: list[int] = []
    overlay_view.neuron_clicked.connect(emitted.append)

    overlay_view._cell_selection_pointer_down(
        SimpleNamespace(button=1, modifiers=("Shift",))
    )
    overlay_view._cell_selection_pointer_up(None)

    assert emitted == [1]


def test_overlay_view_left_drag_past_tolerance_abandons_the_gesture(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    """A left drag never becomes a lasso and never selects either - it's
    left entirely to the camera controller to pan, uninterrupted."""
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    overlay_view.enable_cell_selection = True
    overlay_view.cell_click_button = 1
    overlay_view.cell_lasso_button = 2
    overlay_view.segmentation = np.array([[0, 1]], dtype=np.int32)
    positions = iter(
        [
            np.array([0.0, 0.0, 0.0]),
            np.array([overlay_view._world_tolerance() + 10.0, 0.0, 0.0]),
        ]
    )
    monkeypatch.setattr(
        overlay_view.subplot,
        "map_screen_to_world",
        lambda ev: next(positions),
    )
    lasso_emitted: list[list[int]] = []
    overlay_view.neuron_lasso_selected.connect(lasso_emitted.append)

    overlay_view._cell_selection_pointer_down(SimpleNamespace(button=1))  # left
    overlay_view.pointer_move(None)  # crosses tolerance

    assert overlay_view._cell_click_down_world is None
    assert overlay_view._lasso_points == []
    assert overlay_view.subplot.controller.enabled  # never touched
    assert lasso_emitted == []


def test_overlay_view_shift_left_drag_lassos(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    """Holding Shift turns a left drag into a lasso too, without needing
    the dedicated right-button lasso gesture."""
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    overlay_view.enable_cell_selection = True
    overlay_view.cell_click_button = 1
    overlay_view.cell_lasso_button = 2
    overlay_view.segmentation = np.array([[0, 1]], dtype=np.int32)
    positions = iter(
        [
            np.array([0.0, 0.0, 0.0]),
            np.array([overlay_view._world_tolerance() + 10.0, 0.0, 0.0]),
        ]
    )
    monkeypatch.setattr(
        overlay_view.subplot,
        "map_screen_to_world",
        lambda ev: next(positions),
    )

    overlay_view._cell_selection_pointer_down(
        SimpleNamespace(button=1, modifiers=("Shift",))
    )
    overlay_view.pointer_move(None)  # crosses tolerance

    assert overlay_view._lasso_points != []
    assert not overlay_view.subplot.controller.enabled  # disabled for the lasso drag


def test_spatial_footprint_widget_click_and_lasso_use_different_buttons(
    qtbot: QtBot,
) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)

    assert widget.overlay_widget.overlay_view.cell_click_button == 1
    assert widget.overlay_widget.overlay_view.cell_lasso_button == 2


def test_overlay_view_context_menu_event_does_not_bubble_to_parent(
    qtbot: QtBot,
) -> None:
    """Regression: a right click on the actual cell-drawing canvas used to
    still pop open an ancestor's "Detach panel..." context menu alongside
    starting the lasso. Excluding the canvas from the CustomContextMenu
    target list (gui.py's _install_detach_context_menus) wasn't enough on
    its own - Qt's default policy (NoContextMenu) explicitly *defers an
    unhandled QContextMenuEvent to the parent widget*, so the event still
    reached the ancestor's CustomContextMenu handler. Only PreventContextMenu
    blocks that deferral outright."""
    parent = QtWidgets.QWidget()
    parent.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
    requests: list[QtCore.QPoint] = []
    parent.customContextMenuRequested.connect(requests.append)
    layout = QtWidgets.QVBoxLayout(parent)
    overlay_view = OverlayView(parent)
    layout.addWidget(overlay_view)
    qtbot.addWidget(parent)

    for target in (overlay_view, overlay_view.widget):
        event = QtGui.QContextMenuEvent(
            QtGui.QContextMenuEvent.Reason.Mouse, QtCore.QPoint(1, 1)
        )
        QtWidgets.QApplication.sendEvent(target, event)

    assert requests == []


def test_overlay_view_background_double_click_emits_background_clicked(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    """A single click on empty space is an easy accidental miss while aiming

    for a cell, so background_clicked only fires on the second click of a
    double-click - not the first (issue #535).
    """
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    overlay_view.enable_cell_selection = True
    overlay_view.segmentation = np.array([[-1]], dtype=np.int32)
    monkeypatch.setattr(
        overlay_view.subplot,
        "map_screen_to_world",
        lambda ev: np.array([0.0, 0.0, 0.0]),
    )
    clicked: list[int] = []
    overlay_view.neuron_clicked.connect(clicked.append)
    background_clicks: list[None] = []
    overlay_view.background_clicked.connect(lambda: background_clicks.append(None))

    # First click: no signal yet.
    overlay_view._cell_selection_pointer_down(_right_click_event())
    overlay_view._cell_selection_pointer_up(_up_event(0.0))
    assert background_clicks == []

    # Second click, well within the double-click interval: fires now.
    interval_s = QtWidgets.QApplication.doubleClickInterval() / 1000.0
    overlay_view._cell_selection_pointer_down(_right_click_event())
    overlay_view._cell_selection_pointer_up(_up_event(interval_s / 2))
    assert background_clicks == [None]

    assert clicked == []


def test_overlay_view_background_single_click_does_not_clear_selection(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    overlay_view.enable_cell_selection = True
    overlay_view.segmentation = np.array([[-1]], dtype=np.int32)
    monkeypatch.setattr(
        overlay_view.subplot,
        "map_screen_to_world",
        lambda ev: np.array([0.0, 0.0, 0.0]),
    )
    background_clicks: list[None] = []
    overlay_view.background_clicked.connect(lambda: background_clicks.append(None))

    overlay_view._cell_selection_pointer_down(_right_click_event())
    overlay_view._cell_selection_pointer_up(_up_event(0.0))

    assert background_clicks == []


def test_overlay_view_background_click_outside_double_click_interval_resets(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    overlay_view.enable_cell_selection = True
    overlay_view.segmentation = np.array([[-1]], dtype=np.int32)
    monkeypatch.setattr(
        overlay_view.subplot,
        "map_screen_to_world",
        lambda ev: np.array([0.0, 0.0, 0.0]),
    )
    background_clicks: list[None] = []
    overlay_view.background_clicked.connect(lambda: background_clicks.append(None))

    interval_s = QtWidgets.QApplication.doubleClickInterval() / 1000.0
    overlay_view._cell_selection_pointer_down(_right_click_event())
    overlay_view._cell_selection_pointer_up(_up_event(0.0))
    # Second click arrives too late to count as a double-click...
    overlay_view._cell_selection_pointer_down(_right_click_event())
    overlay_view._cell_selection_pointer_up(_up_event(interval_s * 2))
    assert background_clicks == []
    # ...but it restarts the counter, so a third click right after does count.
    overlay_view._cell_selection_pointer_down(_right_click_event())
    overlay_view._cell_selection_pointer_up(_up_event(interval_s * 2 + interval_s / 2))
    assert background_clicks == [None]


def test_background_click_clears_the_whole_selection(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result(mapping={0: 0, 1: 1, 2: 2}))
    widget.overlay_widget.neuron_clicked.emit(1)
    assert widget._greyed_cellpose_ids == {0, 2}
    emitted: list[list[Any]] = []
    widget.neuron_greyed_out_changed.connect(lambda *args: emitted.append(list(args)))

    widget.overlay_widget.background_clicked.emit()

    assert widget._selected_cellpose_ids == set()
    assert widget._greyed_cellpose_ids == set()
    assert sorted(emitted) == [[0, False], [2, False]]


def test_overlay_view_ignores_aoi_drag_when_not_editable(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    overlay_view.overlay_image = np.zeros((10, 10, 3), dtype=np.uint8)
    config = _aoi_config()
    overlay_view._aoi_config = config
    overlay_view._aoi_visible = True
    overlay_view.aoi_editable = False
    corner = square_corners(config.square)[0]
    monkeypatch.setattr(
        overlay_view.subplot,
        "map_screen_to_world",
        lambda ev: corner,
    )

    overlay_view._aoi_pointer_down(None)

    assert overlay_view._drag_state is None

    overlay_view.aoi_editable = True
    overlay_view._aoi_pointer_down(SimpleNamespace(stop_propagation=lambda: None))

    assert overlay_view._drag_state is not None


def test_overlay_view_body_drag_requires_shift(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    """Plain click-and-drag inside a shape's body must not hijack panning the
    FOV (issue #531) - only Shift+drag starts a body move. Corner/handle hits
    (see test_overlay_view_ignores_aoi_drag_when_not_editable) stay
    always-active regardless of Shift."""
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    overlay_view.overlay_image = np.zeros((20, 20, 3), dtype=np.uint8)
    config = _wide_square_aoi_config()
    overlay_view._aoi_config = config
    overlay_view._aoi_visible = True
    overlay_view.aoi_editable = True
    square = config.square
    # AOI coordinates are world coordinates (show_images_top_down).
    body_world = (square.x + square.side / 2, square.y + square.side / 2)
    monkeypatch.setattr(
        overlay_view.subplot, "map_screen_to_world", lambda ev: body_world
    )

    overlay_view._aoi_pointer_down(
        SimpleNamespace(stop_propagation=lambda: None, modifiers=())
    )
    assert overlay_view._drag_state is None

    overlay_view._aoi_pointer_down(
        SimpleNamespace(stop_propagation=lambda: None, modifiers=("Shift",))
    )
    assert overlay_view._drag_state is not None
    assert overlay_view._drag_state.part == "body"


def test_aoi_undo_redo_noop_with_empty_history(qtbot: QtBot) -> None:
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)

    assert not overlay_view.can_undo_aoi_edit()
    assert not overlay_view.can_redo_aoi_edit()
    assert not overlay_view.undo_aoi_edit()
    assert not overlay_view.redo_aoi_edit()


def test_aoi_click_without_movement_does_not_add_undo_entry(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    overlay_view.overlay_image = np.zeros((20, 20, 3), dtype=np.uint8)
    config = _wide_square_aoi_config()
    overlay_view._aoi_config = config
    overlay_view._aoi_visible = True
    overlay_view.aoi_editable = True
    square = config.square
    # AOI coordinates are world coordinates (show_images_top_down).
    body_world = (square.x + square.side / 2, square.y + square.side / 2)
    monkeypatch.setattr(
        overlay_view.subplot, "map_screen_to_world", lambda ev: body_world
    )

    overlay_view._aoi_pointer_down(
        SimpleNamespace(stop_propagation=lambda: None, modifiers=("Shift",))
    )
    overlay_view._aoi_pointer_up(SimpleNamespace(stop_propagation=lambda: None))

    assert not overlay_view.can_undo_aoi_edit()


def test_aoi_body_drag_can_be_undone_and_redone(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    overlay_view.overlay_image = np.zeros((20, 20, 3), dtype=np.uint8)
    original = _wide_square_aoi_config()
    original_snapshot = clone_aoi_config(original)
    overlay_view._aoi_config = original
    overlay_view._aoi_visible = True
    overlay_view.aoi_editable = True
    square = original.square
    body_world = (square.x + square.side / 2, square.y + square.side / 2)
    moved_world = (body_world[0] + 2.0, body_world[1])

    monkeypatch.setattr(
        overlay_view.subplot, "map_screen_to_world", lambda ev: body_world
    )
    overlay_view._aoi_pointer_down(
        SimpleNamespace(stop_propagation=lambda: None, modifiers=("Shift",))
    )
    assert overlay_view._drag_state is not None

    monkeypatch.setattr(
        overlay_view.subplot, "map_screen_to_world", lambda ev: moved_world
    )
    overlay_view.pointer_move(SimpleNamespace(stop_propagation=lambda: None))
    overlay_view._aoi_pointer_up(SimpleNamespace(stop_propagation=lambda: None))

    assert overlay_view._aoi_config is not None
    assert overlay_view._aoi_config != original_snapshot
    moved_x = overlay_view._aoi_config.square.x
    assert overlay_view.can_undo_aoi_edit()
    assert not overlay_view.can_redo_aoi_edit()

    assert overlay_view.undo_aoi_edit()
    assert overlay_view._aoi_config == original_snapshot
    assert not overlay_view.can_undo_aoi_edit()
    assert overlay_view.can_redo_aoi_edit()

    assert overlay_view.redo_aoi_edit()
    assert overlay_view._aoi_config is not None
    assert overlay_view._aoi_config.square.x == moved_x


def test_aoi_undo_redo_history_resets_on_new_image(
    qtbot: QtBot,
    monkeypatch: MonkeyPatch,
) -> None:
    overlay_view = OverlayView()
    qtbot.addWidget(overlay_view)
    overlay_view.overlay_image = np.zeros((20, 20, 3), dtype=np.uint8)
    original = _wide_square_aoi_config()
    overlay_view._aoi_config = original
    overlay_view._aoi_visible = True
    overlay_view.aoi_editable = True
    square = original.square
    body_world = (square.x + square.side / 2, square.y + square.side / 2)
    moved_world = (body_world[0] + 2.0, body_world[1])
    monkeypatch.setattr(
        overlay_view.subplot, "map_screen_to_world", lambda ev: body_world
    )
    overlay_view._aoi_pointer_down(
        SimpleNamespace(stop_propagation=lambda: None, modifiers=("Shift",))
    )
    monkeypatch.setattr(
        overlay_view.subplot, "map_screen_to_world", lambda ev: moved_world
    )
    overlay_view.pointer_move(SimpleNamespace(stop_propagation=lambda: None))
    overlay_view._aoi_pointer_up(SimpleNamespace(stop_propagation=lambda: None))
    assert overlay_view.can_undo_aoi_edit()

    overlay_view.add_overlay_data(np.zeros((20, 20, 3), dtype=np.uint8), None)

    assert not overlay_view.can_undo_aoi_edit()
    assert not overlay_view.can_redo_aoi_edit()


def test_two_views_sharing_state_stay_in_sync_on_click(qtbot: QtBot) -> None:
    state = SpatialFootprintState()
    view_a = SpatialFootprintWidget(state=state)
    view_b = SpatialFootprintWidget(state=state)
    qtbot.addWidget(view_a)
    qtbot.addWidget(view_b)
    view_a.set_data(_cellpose_result(mapping={0: 0, 1: 1, 2: 2}))

    # data set via one view is visible in the other immediately
    assert view_b._cellpose_data is not None
    assert not view_b.empty_state_widget.isVisible()

    view_a.overlay_widget.neuron_clicked.emit(1)

    assert view_a._greyed_cellpose_ids == {0, 2}
    assert view_b._greyed_cellpose_ids == {0, 2}

    view_b.clear_selection()

    assert view_a._greyed_cellpose_ids == set()


def test_two_views_sharing_state_stay_in_sync_on_lasso(qtbot: QtBot) -> None:
    state = SpatialFootprintState()
    view_a = SpatialFootprintWidget(state=state)
    view_b = SpatialFootprintWidget(state=state)
    qtbot.addWidget(view_a)
    qtbot.addWidget(view_b)
    view_a.set_data(_cellpose_result(mapping={0: 0, 1: 1, 2: 2}))

    view_a.overlay_widget.neuron_lasso_selected.emit([1])

    assert view_a._selected_cellpose_ids == {1}
    assert view_b._selected_cellpose_ids == {1}
    assert view_a._greyed_cellpose_ids == {0, 2}
    assert view_b._greyed_cellpose_ids == {0, 2}


def test_widget_with_no_state_arg_gets_a_private_state(qtbot: QtBot) -> None:
    view_a = SpatialFootprintWidget()
    view_b = SpatialFootprintWidget()
    qtbot.addWidget(view_a)
    qtbot.addWidget(view_b)

    view_a.set_data(_cellpose_result())
    view_a.overlay_widget.neuron_clicked.emit(1)

    assert view_a._greyed_cellpose_ids == {0, 2}
    assert view_b._greyed_cellpose_ids == set()
    assert view_b._cellpose_data is None


def test_close_fully_disconnects_from_shared_state(qtbot: QtBot) -> None:
    """Regression: closing a view left one connection (the signal-to-signal
    forwarding of neuron_greyed_out_changed) still wired to the shared state,
    since disconnecting by re-passing the callable doesn't work for a
    signal-to-signal connection - only disconnecting the exact handle
    .connect() returned does. A stale connection to a closed (and
    eventually garbage-collected) view crashes the next time any other view
    mutates the shared state (see issue: repeated detach/close cycles)."""
    state = SpatialFootprintState()
    view_a = SpatialFootprintWidget(state=state)
    qtbot.addWidget(view_a)
    view_a.set_data(_cellpose_result())
    baseline_data = state.receivers(state.data_changed)
    baseline_selection = state.receivers(state.selection_changed)
    baseline_greyed = state.receivers(state.neuron_greyed_out_changed)

    view_b = SpatialFootprintWidget(state=state)
    assert state.receivers(state.data_changed) == baseline_data + 1
    assert state.receivers(state.selection_changed) == baseline_selection + 1
    assert state.receivers(state.neuron_greyed_out_changed) == baseline_greyed + 1

    view_b.close()

    assert state.receivers(state.data_changed) == baseline_data
    assert state.receivers(state.selection_changed) == baseline_selection
    assert state.receivers(state.neuron_greyed_out_changed) == baseline_greyed


def test_imaging_panel_has_cell_and_video_tabs(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)

    assert [widget.tabs.tabText(i) for i in range(widget.tabs.count())] == [
        "Cell segmentation",
        "Imaging",
    ]
    assert widget.calcium_video_widget.video_actions_widget.height() == 44
    assert widget.calcium_video_widget.remove_button.text() == "Remove imaging data"


def test_video_none_stim_source_disables_stimulation_crosses(qtbot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    video = widget.calcium_video_widget
    video._fps = 10.0
    video.set_stim_arrays(
        {
            "stim": StimArray(
                "stim",
                StimType.Excitation,
                np.ones((3, 1)),
                "mV",
                0.1,
            )
        }
    )

    video.stim_combo.setCurrentText("None")

    assert video._stimulated_cellpose_ids_at(0) == set()


def test_segmentation_legend_colors_match_trace_widget_for_non_zero_ids() -> None:
    """Regression (#548): the overlay used to shift ids so the smallest one
    present became "index 0" before colorizing, while trace_widget colors by
    the raw id directly - the two only agreed by coincidence when the
    smallest visible id happened to be 0. Use ids that don't start at 0 to
    catch that divergence."""
    neuron_ids = np.array([5, 8, 12], dtype=np.int32)
    segmentation = np.array([[5, 8], [12, -1]], dtype=np.int32)

    legend = dict(footprint_legend(segmentation))
    expected = neuron_indices_to_colors(neuron_ids)

    for neuron_id, expected_rgb in zip(neuron_ids, expected, strict=False):
        actual_rgb = np.array(legend[int(neuron_id)]) / 255.0
        assert np.allclose(actual_rgb, expected_rgb[:3], atol=1 / 255)


def test_show_targets_checkbox_sits_left_of_brightness_button(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    layout = widget.checkbox_container.layout()
    assert layout is not None
    order = [
        layout.itemAt(i).widget()
        for i in range(layout.count())
        if layout.itemAt(i).widget() is not None
    ]
    assert order.index(widget.show_targets_checkbox) + 1 == order.index(
        widget.brightness_contrast_button
    )


def _camera(view) -> tuple[float, float, float, float]:
    state = view.subplot.camera.get_state()
    return (*map(float, state["position"][:2]), state["width"], state["height"])


def test_switching_tabs_keeps_zoom_and_pan(qtbot: QtBot) -> None:
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    segmentation = -1 * np.ones((8, 12), dtype=np.int32)
    segmentation[1:3, 1:3] = 0
    widget.set_data(
        CellposeImportResult(
            image_path=Path("cellpose.png"),
            segmentation_array=segmentation,
            overlay_image=np.zeros((8, 12, 3), dtype=np.uint8),
            trace_data=None,
            spike_data=None,
            original_cellpose_ids=np.array([0], dtype=np.int32),
        )
    )
    overlay = widget.overlay_widget.overlay_view
    video = widget.calcium_video_widget
    video.current_frame = np.zeros((8, 12, 3), dtype=np.uint8)
    video._draw_current_frame()
    assert widget.tabs.currentIndex() == 0

    # Zoomed into the cell at the top left of the segmentation...
    overlay.subplot.camera.set_state(
        {"position": (5.0, 3.0, 0.0), "width": 6.0, "height": 4.0}
    )
    widget.tabs.setCurrentIndex(1)
    # ... the Imaging tab shows the same pixels.
    assert _camera(video) == (5.0, 3.0, 6.0, 4.0)

    # A half-resolution live preview: the same part of the field of view.
    video.current_frame = np.zeros((4, 6, 3), dtype=np.uint8)
    video._draw_current_frame()
    video.subplot.camera.set_state(
        {"position": (2.0, 1.0, 0.0), "width": 3.0, "height": 2.0}
    )
    widget.tabs.setCurrentIndex(0)
    assert _camera(overlay) == (4.5, 2.5, 6.0, 4.0)

    # A different aspect ratio is a different field of view: left alone.
    video.current_frame = np.zeros((8, 8, 3), dtype=np.uint8)
    video._draw_current_frame()
    before = _camera(video)
    widget.tabs.setCurrentIndex(1)
    assert _camera(video) == before


def test_right_click_on_a_cell_requests_its_neuron(qtbot: QtBot) -> None:
    """Issue #603: the right-clicked cell is reported as its neuron id."""
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result(mapping={0: 2, 1: 1, 2: 0}))
    with qtbot.waitSignal(
        widget.neuron_focus_requested, timeout=WAIT_TIMEOUT_MS
    ) as blocker:
        widget.overlay_widget.neuron_right_clicked.emit(2)
    assert blocker.args == [0]
    assert widget._selected_cellpose_ids == set()  # nothing selected or hidden


def test_hover_shows_the_cursor_pixel_coordinates(
    qtbot: QtBot, monkeypatch: MonkeyPatch
) -> None:
    """Issue #596: the hover text gives the cursor's pixel position (x right,
    y down from the top left, as in Fiji), on cells and on the background."""
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(_cellpose_result(mapping={0: 2, 1: 1, 2: 0}))
    view = widget.overlay_widget.overlay_view
    position = [np.array([1.0, 1.0, 0.0])]
    monkeypatch.setattr(view.subplot, "map_screen_to_world", lambda ev: position[0])

    view.pointer_move(SimpleNamespace(x=0, y=0, buttons=()))
    assert view.text is not None
    assert view.text.visible
    assert view.text.text == "0\nx 1, y 1"  # cell 2, neuron 0

    position[0] = np.array([0.0, 2.0, 0.0])
    view.pointer_move(SimpleNamespace(x=0, y=0, buttons=()))
    assert view.text.text == "x 0, y 2"  # background


def test_footprint_colors_match_trace_colors_when_cellpose_ids_have_gaps(
    qtbot: QtBot,
) -> None:
    """#649: cells removed (by an area of interest or deleted) leave gaps in
    the Cellpose ids, which the Linear mapping compacts into consecutive
    neuron ids for the traces. Footprints were coloured by Cellpose id and
    traces by neuron id, so every cell after a gap had another colour."""
    segmentation = -1 * np.ones((4, 6), dtype=np.int32)
    segmentation[:, 0:2] = 0
    segmentation[:, 2:4] = 3
    segmentation[:, 4:6] = 7
    background = np.full((4, 6, 3), 100, dtype=np.uint8)
    result = CellposeImportResult(
        image_path=Path("cellpose.png"),
        segmentation_array=segmentation,
        overlay_image=background.copy(),
        background_image=background,
        trace_data=None,
        spike_data=None,
        original_cellpose_ids=np.array([0, 3, 7], dtype=np.int32),
        mapping_strategy="Linear",
        linear_offset=0,
    )
    # What the trace importers give these cells' rows.
    trace_ids = remap_raw_cellpose_ids(
        np.array([0, 3, 7]), resolve_stimulus_to_cellpose_mapping(result)
    )
    assert trace_ids.tolist() == [0, 1, 2]
    trace_colors = neuron_indices_to_colors(trace_ids)[:, :3]

    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(result)

    legend = dict(widget._base_legend)
    for cellpose_id, color in zip([0, 3, 7], trace_colors, strict=True):
        assert np.allclose(np.array(legend[cellpose_id]) / 255, color, atol=1 / 255)
    image = widget._composed_overlay_image()
    for column, color in zip([0, 2, 4], trace_colors, strict=True):
        expected = 0.5 * 100 + 0.5 * np.floor(color * 255)
        assert np.allclose(image[0, column], expected, atol=1)


def test_footprint_colors_follow_custom_mapping(qtbot: QtBot) -> None:
    result = _cellpose_result(mapping={0: 2, 1: 0, 2: 1})
    widget = SpatialFootprintWidget()
    qtbot.addWidget(widget)
    widget.set_data(result)

    legend = dict(widget._base_legend)
    expected = neuron_indices_to_colors(np.array([1, 2, 0]))[:, :3]
    for cellpose_id in range(3):
        assert np.allclose(
            np.array(legend[cellpose_id]) / 255, expected[cellpose_id], atol=1 / 255
        )


def test_linking_falls_back_to_identity_for_an_unresolvable_mapping() -> None:
    """A mapping with duplicate Cellpose ids cannot be applied to traces or
    colours either; linking then treats Cellpose ids as neuron ids, like them."""
    from neuroseq.visualization_support.cellpose_ids import cellpose_to_stim_ids
    from neuroseq.visualization_support.cellpose_ids import stim_id_to_cellpose_id

    result = _cellpose_result(mapping={0: 1, 1: 1})
    assert cellpose_to_stim_ids([0, 1, 2, -1], result) == {0: 0, 1: 1, 2: 2}
    assert footprint_neuron_ids(np.arange(3), result).tolist() == [0, 1, 2]
    assert stim_id_to_cellpose_id(2, result) == 2
    assert stim_id_to_cellpose_id(-1, result) is None
    assert stim_id_to_cellpose_id(None, result) is None
