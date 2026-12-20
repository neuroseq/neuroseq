"""Cellpose data keeps the raw top-left orientation; only the view flips (#601)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pytestqt.qtbot import QtBot

from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.visualization.calcium_video_widget import CalciumVideoWidget
from neuroseq.visualization.cell_overlay_widget import OverlayView
from neuroseq.visualization.cell_overlay_widget import _pixel_at

# Saved and exported by NeuroSeq before #601; see make_fixture.py and
# make_aoi_fixture.py there.
LEGACY = Path(__file__).parent / "data" / "legacy_cellpose_v1"
SAVE_ALL = SaveLoadOptions(True, True, False, True)


def _legacy_project() -> Project:
    return Project(LEGACY / "legacy.nseq")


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
