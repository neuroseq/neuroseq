"""Showing one channel of a movie with interleaved channels (issue #599)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tifffile
from pytestqt.qtbot import QtBot

from neuroseq.substrates.biological_network import project_ops as biological_network_ops
from neuroseq.visualization.calcium_video_widget import CalciumVideoWidget
from tests.wait_timeout import WAIT_TIMEOUT_MS


@pytest.fixture
def two_channel_movie(tmp_path: Path) -> Path:
    # Pages alternate channel 1 and channel 2; each page holds its own index.
    path = tmp_path / "two_channels.tif"
    pages = np.stack([np.full((4, 4), page, dtype=np.uint16) for page in range(6)])
    tifffile.imwrite(path, pages)
    return path


def _shown_page(widget: CalciumVideoWidget) -> int:
    assert widget.current_frame_index is not None
    return int(widget._read_frame(widget.current_frame_index)[0, 0])


def test_one_channel_plays_at_the_channel_frame_rate(
    qtbot: QtBot, two_channel_movie: Path
) -> None:
    widget = CalciumVideoWidget()
    qtbot.addWidget(widget)
    widget.set_video_paths(
        [two_channel_movie],
        10.0,
        warn_if_missing_segmentation=False,
        channels=2,
        shown_channel=2,
    )
    assert widget.frame_count() == 3
    assert widget.channel_combo.currentText() == "Channel 2"
    widget.set_time_ms(150)
    assert _shown_page(widget) == 3

    widget.set_channels(2, 1)
    assert _shown_page(widget) == 2  # same time, other channel
    # Every frame: both channels share each 100 ms frame period.
    widget.set_channels(2, 0)
    assert widget.frame_count() == 6
    widget.set_time_ms(150)
    assert _shown_page(widget) == 3
    widget.set_time_ms(250)
    assert _shown_page(widget) == 5


def test_channel_controls_emit_the_choice(
    qtbot: QtBot, two_channel_movie: Path
) -> None:
    widget = CalciumVideoWidget()
    qtbot.addWidget(widget)
    widget.set_video_paths(
        [two_channel_movie], 10.0, warn_if_missing_segmentation=False
    )
    assert widget.frame_count() == 6
    assert not widget.channel_combo.isEnabled()

    with qtbot.waitSignal(widget.channels_changed, timeout=WAIT_TIMEOUT_MS) as blocker:
        widget.channels_spin.setValue(2)
    assert blocker.args == [2, 1]
    assert widget.frame_count() == 3

    widget.channel_combo.setCurrentIndex(widget.channel_combo.findData(2))
    with qtbot.waitSignal(widget.channels_changed, timeout=WAIT_TIMEOUT_MS) as blocker:
        widget.channel_combo.activated.emit(widget.channel_combo.currentIndex())
    assert blocker.args == [2, 2]
    widget.set_time_ms(0)
    assert _shown_page(widget) == 1


def test_gui_keeps_the_channel_choice_per_video(
    qtbot: QtBot, two_channel_movie: Path, tmp_path: Path
) -> None:
    from neuroseq.project import Project
    from neuroseq.project_workspace import ProjectWorkspace
    from neuroseq.save_load_options import SaveLoadOptions

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    # A TIFF import with two channels shows its functional channel.
    biological_network_ops.add_calcium_video(
        gui.project, [two_channel_movie], 10.0, channels=2, shown_channel=2
    )
    gui.biological_network_views.refresh_videos()
    video = gui.calcium_video_widget
    assert (video._channels, video._shown_channel) == (2, 2)

    video.channel_combo.setCurrentIndex(video.channel_combo.findData(1))
    video.channel_combo.activated.emit(video.channel_combo.currentIndex())
    assert biological_network_ops.calcium_video_channels(gui.project) == (2, 1)

    archive = tmp_path / "channels.nseq"
    gui.project.save(archive, SaveLoadOptions(True, True, False, False))
    assert biological_network_ops.calcium_video_channels(Project(archive)) == (2, 1)
    gui._close_confirmed = True


def test_video_labels_cells_with_their_neuron_ids(qtbot: QtBot, tmp_path: Path) -> None:
    """Issue #596: the video labels each cell with the neuron id its traces
    get; a cell the mapping leaves out shows its fallback id (2 here, which
    no mapped cell uses), as its footprint colour does."""
    from neuroseq.segmentation import Segmentation

    segmentation = -np.ones((4, 4), dtype=np.int32)
    segmentation[0:2, 0:2] = 0
    segmentation[2:4, 2:4] = 1
    segmentation[0, 3] = 2  # not in the mapping: keeps its own id 2
    cellpose = Segmentation(
        image_path=tmp_path / "cells.png",
        label_image=segmentation,
        overlay_image=np.zeros((4, 4, 3), dtype=np.uint8),
        trace_data=None,
        spike_data=None,
        roi_ids=np.array([0, 1, 2], dtype=np.int32),
        stimulus_to_roi={7: 0, 3: 1},
    )
    path = tmp_path / "movie.tif"
    tifffile.imwrite(path, np.zeros((2, 4, 4), dtype=np.uint16))
    widget = CalciumVideoWidget()
    qtbot.addWidget(widget)
    widget.set_cell_segmentation(cellpose)
    widget.set_video_paths([path], 10.0, warn_if_missing_segmentation=False)

    labels = {g.text: tuple(g.offset[:2]) for g in widget._id_label_graphics}
    assert labels == {"7": (0.5, 0.5), "3": (2.5, 2.5), "2": (3.0, 0.0)}
    widget.ids_checkbox.setChecked(False)
    assert widget._id_label_graphics == []
    widget.ids_checkbox.setChecked(True)
    assert len(widget._id_label_graphics) == 3
