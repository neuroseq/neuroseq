"""Cellpose data keeps the raw top-left orientation; only the view flips (#601)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from pytestqt.qtbot import QtBot

from neuroseq.devices.syscon2.exporter import generate_syscon2_sequence_text
from neuroseq.io import SEGMENTATION_ORIENTATION
from neuroseq.io import load_from_zip
from neuroseq.processing.cellpose.gui.import_dialog import CUSTOM_AOI_STRATEGY
from neuroseq.processing.cellpose.gui.import_dialog import CellposeImportDialog
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.segmentation import generate_aoi_stimulus_mapping
from neuroseq.substrates.biological_network import project_ops as biological_network_ops
from neuroseq.visualization.calcium_video_widget import CalciumVideoWidget
from neuroseq.visualization.cell_overlay_widget import OverlayView
from neuroseq.visualization.cell_overlay_widget import _pixel_at
from neuroseq.visualization_support.cell_ids import compute_cell_centroids
from tests.test_exporter_syscon2 import _template_header

# Saved and exported by NeuroSeq before #601; see make_fixture.py and
# make_aoi_fixture.py there.
LEGACY = Path(__file__).parent / "data" / "legacy_cellpose_v1"
SAVE_ALL = SaveLoadOptions(True, True, False, True)


def _legacy_project() -> Project:
    return Project(LEGACY / "legacy.nseq")


def test_legacy_project_loads_cellpose_data_in_raw_orientation() -> None:
    result = biological_network_ops.biological_network_state(
        _legacy_project()
    ).cell_segmentation
    assert result is not None
    np.testing.assert_array_equal(result.label_image, np.load(LEGACY / "masks.npy") - 1)
    raw_image = np.asarray(Image.open(LEGACY / "image.png").convert("RGB"))
    np.testing.assert_array_equal(result.background_image, raw_image)
    # The overlay is the image tinted under the masks: background pixels match.
    background = result.label_image < 0
    np.testing.assert_array_equal(
        result.overlay_image[background], raw_image[background]
    )


def test_legacy_project_exports_a_byte_identical_seq() -> None:
    project = _legacy_project()
    seq_text, _ = generate_syscon2_sequence_text(
        project.stim_arrays["stim"],
        biological_network_ops.biological_network_state(project).cell_segmentation,
        template_text=_template_header(),
        spiralling=False,
        stimulation_spots_per_roi=3,
    )
    assert seq_text == (LEGACY / "legacy_export.seq").read_text()


def test_legacy_aoi_mapping_is_reproduced() -> None:
    result = biological_network_ops.biological_network_state(
        _legacy_project()
    ).cell_segmentation
    assert result is not None and result.aoi_config is not None
    ids = np.unique(result.label_image)
    mapping = generate_aoi_stimulus_mapping(
        ids[ids >= 0],
        compute_cell_centroids(result.label_image),
        result.aoi_config,
    )
    legacy = json.loads((LEGACY / "aoi_mapping.json").read_text())
    assert mapping == {int(k): v for k, v in legacy.items()}
    assert result.stimulus_to_roi == mapping


def test_resaving_does_not_flip_again_and_hides_data_from_old_readers(
    tmp_path: Path,
) -> None:
    project = _legacy_project()
    first = tmp_path / "first.nseq"
    project.save(first, SAVE_ALL)
    second = tmp_path / "second.nseq"
    Project(first).save(second, SAVE_ALL)

    reloaded = biological_network_ops.biological_network_state(
        Project(second)
    ).cell_segmentation
    assert reloaded is not None
    np.testing.assert_array_equal(
        reloaded.label_image, np.load(LEGACY / "masks.npy") - 1
    )
    with zipfile.ZipFile(second) as zf:
        names = zf.namelist()
        # The segmentation lives in its biological network's folder only; neither
        # the pre-#601 "cellpose_data" nor a top-level copy is written.
        assert load_from_zip("cellpose_data", zf) == {}
        assert "cellpose_data_v2.json" not in names
        blob = next(n for n in names if n.endswith("/cellpose.zip"))
        with zipfile.ZipFile(io.BytesIO(zf.read(blob))) as inner:
            stored = json.loads(inner.read("cellpose.json"))
    assert stored["cellpose_import"]["orientation"] == SEGMENTATION_ORIENTATION


def test_image_views_flip_the_camera_not_the_data(qtbot: QtBot) -> None:
    overlay = OverlayView()
    qtbot.addWidget(overlay)
    image = np.zeros((6, 10, 3), dtype=np.uint8)
    segmentation = np.full((6, 10), -1, dtype=np.int32)
    segmentation[1:3, 1:4] = 0
    overlay.add_overlay_data(image, segmentation)
    assert overlay.subplot.camera.local.scale_y < 0
    overlay.show_images_top_down()  # idempotent
    assert overlay.subplot.camera.local.scale_y < 0
    # World-space labels are mirrored back so they read upright.
    for graphics in overlay._label_graphics.values():
        for key in ("cells", "stim", "stim_dash"):
            assert graphics[key].world_object.local.scale_y < 0
    # Pixel centres sit at integers: centre the camera on the image itself.
    position = overlay.subplot.camera.get_state()["position"]
    assert tuple(position[:2]) == (4.5, 2.5)

    video = CalciumVideoWidget()
    qtbot.addWidget(video)
    video.current_frame = image
    video._draw_current_frame()
    assert video.subplot.camera.local.scale_y < 0


def test_pointer_positions_round_to_the_nearest_pixel() -> None:
    assert _pixel_at(2.49, 0.51) == (2, 1)
    assert _pixel_at(-0.49, 3.0) == (0, 3)
    assert _pixel_at(-0.51, 0.0) == (-1, 0)


def test_reopened_legacy_aoi_project_keeps_shapes_and_mapping(
    qtbot: QtBot, tmp_path: Path
) -> None:
    """AOI shapes saved through the dialog before #601 come back unchanged.

    AOI coordinates were always stored top-left, like the raw image; only the
    masks were flipped. Reopening the dialog must show the saved shapes over
    the same cells and reproduce the saved mapping, and re-importing and
    re-saving must not move anything or flip the masks again.
    """
    project = Project(LEGACY / "legacy_aoi_dialog.nseq")
    saved = biological_network_ops.biological_network_state(project).cell_segmentation
    assert saved is not None and saved.aoi_config is not None
    masks = np.load(LEGACY / "masks.npy") - 1
    np.testing.assert_array_equal(saved.label_image, masks)
    assert saved.mapping_strategy == CUSTOM_AOI_STRATEGY
    assert saved.stimulus_to_roi == {0: 0, 1: 2, 2: 1}
    square, circle = saved.aoi_config.square, saved.aoi_config.circle
    assert (square.x, square.y, square.side) == (0.0, 0.0, 12.0)
    assert (circle.cx, circle.cy, circle.diameter) == (30.0, 17.0, 12.0)

    dialog = CellposeImportDialog(existing_data=saved)
    qtbot.addWidget(dialog)
    checked = [b.text() for b in dialog.mapping_buttons.buttons() if b.isChecked()]
    assert checked == [CUSTOM_AOI_STRATEGY]
    shown = dialog._current_aoi_config()
    assert shown is not None
    assert (shown.square.x, shown.square.y, shown.square.side) == (0.0, 0.0, 12.0)
    assert (shown.circle.cx, shown.circle.cy, shown.circle.diameter) == (
        30.0,
        17.0,
        12.0,
    )
    # Cell 0 (top left) lies in the preferential square and cell 1 (lower
    # right) in the exclusion circle, exactly as when the shapes were saved.
    assert dialog._compute_aoi_mapping() == saved.stimulus_to_roi

    dialog.import_button.click()
    reimported = dialog.get_imported_data()
    assert reimported is not None
    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", reimported
    )
    resaved = tmp_path / "resaved.nseq"
    project.save(resaved, SAVE_ALL)
    again = biological_network_ops.biological_network_state(
        Project(resaved)
    ).cell_segmentation
    assert again is not None and again.aoi_config is not None
    np.testing.assert_array_equal(again.label_image, masks)
    assert again.stimulus_to_roi == saved.stimulus_to_roi
    assert again.aoi_config.square == saved.aoi_config.square
    assert again.aoi_config.circle == saved.aoi_config.circle
