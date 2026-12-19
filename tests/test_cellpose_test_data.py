from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from neuroseq.processing.cellpose.importer import CellPoseImporter
from neuroseq.processing.cellpose.test_data import generate_cellpose_test_grid
from neuroseq.processing.cellpose.test_data import save_cellpose_test_data


def test_generate_cellpose_test_grid_default() -> None:
    image_array, label_image = generate_cellpose_test_grid()

    assert image_array.dtype == np.uint8
    assert label_image.dtype == np.int32
    assert image_array.shape == label_image.shape

    unique_ids = np.unique(label_image)
    assert unique_ids[0] == 0
    assert unique_ids[-1] == 100
    assert unique_ids.shape[0] == 101

    first_cell_pixels = np.count_nonzero(label_image == 1)
    assert first_cell_pixels > 0


def test_generate_cellpose_test_grid_spacing() -> None:
    _, label_image = generate_cellpose_test_grid(
        rows=2,
        cols=2,
        radius=10,
        gap=10,
    )

    y1, x1 = np.where(label_image == 1)
    y2, x2 = np.where(label_image == 2)
    y3, x3 = np.where(label_image == 3)

    center_1 = (x1.mean(), y1.mean())
    center_2 = (x2.mean(), y2.mean())
    center_3 = (x3.mean(), y3.mean())

    assert np.isclose(center_2[0] - center_1[0], 30.0)
    assert np.isclose(center_3[1] - center_1[1], 30.0)


def test_generate_cellpose_test_grid_square_size() -> None:
    image_array, label_image = generate_cellpose_test_grid(
        rows=10,
        cols=10,
        radius=10,
        gap=10,
        square_size=1300,
    )

    assert image_array.shape == (1300, 1300)
    assert label_image.shape == (1300, 1300)
    assert label_image.max() == 100
    assert np.unique(label_image).shape[0] == 101


def test_generate_cellpose_test_grid_square_size_preserves_rows_cols() -> None:
    rows = 7
    cols = 13
    _, label_image = generate_cellpose_test_grid(
        rows=rows,
        cols=cols,
        radius=10,
        gap=10,
        square_size=1300,
    )

    assert label_image.shape == (1300, 1300)
    assert label_image.max() == rows * cols
    assert np.unique(label_image).shape[0] == (rows * cols) + 1


def test_generate_cellpose_test_grid_square_size_preserve_radius_gap() -> None:
    radius = 10
    gap = 10
    rows = 10
    cols = 10
    square_size = 1300
    _, label_image = generate_cellpose_test_grid(
        rows=rows,
        cols=cols,
        radius=radius,
        gap=gap,
        square_size=square_size,
        preserve_radius_gap=True,
    )

    y1, x1 = np.where(label_image == 1)
    y2, x2 = np.where(label_image == 2)
    y_down, x_down = np.where(label_image == (cols + 1))
    center_1 = (x1.mean(), y1.mean())
    center_2 = (x2.mean(), y2.mean())
    center_down = (x_down.mean(), y_down.mean())

    assert label_image.shape == (square_size, square_size)
    assert label_image.max() == rows * cols
    assert np.unique(label_image).shape[0] == (rows * cols) + 1
    assert np.isclose(center_2[0] - center_1[0], (2 * radius) + gap)
    assert np.isclose(center_down[1] - center_1[1], (2 * radius) + gap)

    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    expected_pixels = np.count_nonzero((yy**2) + (xx**2) <= radius**2)
    assert np.count_nonzero(label_image == 1) == expected_pixels


def test_generate_cellpose_test_grid_square_size_preserve_radius_auto_gap() -> None:
    rows = 8
    cols = 12
    radius = 10
    square_size = 1300
    expected_gap = min(
        (square_size - (2 * radius * cols)) // (cols - 1),
        (square_size - (2 * radius * rows)) // (rows - 1),
    )
    _, label_image = generate_cellpose_test_grid(
        rows=rows,
        cols=cols,
        radius=radius,
        gap=1,
        square_size=square_size,
        preserve_radius_auto_gap=True,
    )

    y1, x1 = np.where(label_image == 1)
    y2, x2 = np.where(label_image == 2)
    y_down, x_down = np.where(label_image == (cols + 1))
    center_1 = (x1.mean(), y1.mean())
    center_2 = (x2.mean(), y2.mean())
    center_down = (x_down.mean(), y_down.mean())

    assert label_image.shape == (square_size, square_size)
    assert label_image.max() == rows * cols
    assert np.unique(label_image).shape[0] == (rows * cols) + 1
    assert np.isclose(center_2[0] - center_1[0], (2 * radius) + expected_gap)
    assert np.isclose(center_down[1] - center_1[1], (2 * radius) + expected_gap)

    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    expected_pixels = np.count_nonzero((yy**2) + (xx**2) <= radius**2)
    assert np.count_nonzero(label_image == 1) == expected_pixels


def test_generate_cellpose_test_grid_square_size_too_small() -> None:
    with pytest.raises(ValueError, match="square_size is too small"):
        generate_cellpose_test_grid(
            rows=10,
            cols=10,
            radius=10,
            gap=10,
            square_size=10,
        )


def test_generate_cellpose_test_grid_square_size_too_small_for_fixed_geometry() -> None:
    with pytest.raises(ValueError, match="fixed geometry"):
        generate_cellpose_test_grid(
            rows=10,
            cols=10,
            radius=10,
            gap=10,
            square_size=100,
            preserve_radius_gap=True,
        )


def test_generate_cellpose_test_grid_square_size_too_small_for_fixed_radius() -> None:
    with pytest.raises(ValueError, match="fixed radius geometry"):
        generate_cellpose_test_grid(
            rows=10,
            cols=10,
            radius=10,
            gap=10,
            square_size=100,
            preserve_radius_auto_gap=True,
        )


def test_generate_cellpose_test_grid_square_size_exclusive_preserve_modes() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        generate_cellpose_test_grid(
            rows=10,
            cols=10,
            radius=10,
            gap=10,
            square_size=1300,
            preserve_radius_gap=True,
            preserve_radius_auto_gap=True,
        )


def test_save_cellpose_test_data_roundtrip(tmp_path: Path) -> None:
    image_path = tmp_path / "grid.tif"
    returned_image_path, returned_segmentation_path = save_cellpose_test_data(
        image_path,
        rows=3,
        cols=4,
        radius=6,
        gap=4,
    )

    assert returned_image_path == image_path
    assert returned_image_path.exists()
    assert returned_segmentation_path.exists()

    image_array = np.array(Image.open(returned_image_path))
    label_image = np.load(returned_segmentation_path)

    assert image_array.shape == label_image.shape
    assert label_image.max() == 12


def test_saved_cellpose_test_data_imports_with_cellpose_importer(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "grid.tif"
    _, segmentation_path = save_cellpose_test_data(
        image_path,
        rows=10,
        cols=10,
        radius=10,
        gap=10,
    )

    importer = CellPoseImporter()
    importer.load_image_file(str(image_path))
    importer.load_segmentation_file(segmentation_path)
    importer.validate_dimensions()
    importer.generate_overlay()

    assert importer.image_data is not None
    assert importer.segmentation_data is not None
    assert importer.overlay_image is not None
    assert importer.segmentation_data.max() == 99
