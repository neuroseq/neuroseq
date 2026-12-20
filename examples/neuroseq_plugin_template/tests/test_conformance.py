"""The checks NeuroSeq offers every plugin package (neuroseq.plugin_testing)."""

from __future__ import annotations

import numpy as np
from neuroseq_threshold_segmenter.adapter import ADAPTER

from neuroseq.plugin_testing import assert_conforms
from neuroseq.plugin_testing import check_segmenter


def test_the_plugin_fills_its_roles() -> None:
    assert_conforms(ADAPTER)


def test_it_builds_segmentations() -> None:
    check_segmenter(ADAPTER)


def test_it_finds_bright_cells() -> None:
    image = np.zeros((20, 20), np.float32)
    image[2:5, 2:5] = 10
    image[12:16, 10:14] = 10
    assert len(np.unique(ADAPTER.segment(image))) == 3  # background + 2 cells
