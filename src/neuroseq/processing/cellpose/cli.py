"""Command-line options of the Cellpose plugin: generate synthetic Cellpose
test data (an image and its segmentation) instead of starting the GUI."""

from __future__ import annotations

import pathlib
from typing import Any

import click

CLI_OPTIONS = [
    click.option(
        "--generate-cellpose-test-data",
        "test_cellpose_image_path",
        default=None,
        type=click.Path(path_type=pathlib.Path, dir_okay=False, writable=True),
        help=(
            "Generate a synthetic Cellpose test TIFF at this path and matching "
            "segmentation .npy, then exit."
        ),
    ),
    click.option(
        "--cellpose-segmentation-output",
        "test_cellpose_segmentation_path",
        default=None,
        type=click.Path(path_type=pathlib.Path, dir_okay=False, writable=True),
        help=(
            "Optional output path for generated Cellpose segmentation .npy "
            "(requires --generate-cellpose-test-data)."
        ),
    ),
    click.option(
        "--cellpose-grid-rows",
        default=10,
        type=click.IntRange(min=1),
        show_default=True,
        help="Number of target rows in generated Cellpose test data.",
    ),
    click.option(
        "--cellpose-grid-cols",
        default=10,
        type=click.IntRange(min=1),
        show_default=True,
        help="Number of target columns in generated Cellpose test data.",
    ),
    click.option(
        "--cellpose-radius",
        default=10,
        type=click.IntRange(min=1),
        show_default=True,
        help="Circle radius in pixels for generated Cellpose test data.",
    ),
    click.option(
        "--cellpose-gap",
        default=10,
        type=click.IntRange(min=0),
        show_default=True,
        help="Gap in pixels between adjacent circles in generated Cellpose test data.",
    ),
    click.option(
        "--cellpose-square-size",
        default=None,
        type=click.IntRange(min=1),
        help=(
            "Optional square output size in pixels for generated Cellpose test data. "
            "When set, radius and gap are auto-fitted while preserving rows/cols."
        ),
    ),
    click.option(
        "--cellpose-preserve-radius-gap/--cellpose-auto-fit-radius-gap",
        default=False,
        show_default=True,
        help=(
            "When --cellpose-square-size is set, preserve the provided "
            "--cellpose-radius and --cellpose-gap instead of auto-fitting them."
        ),
    ),
    click.option(
        "--cellpose-preserve-radius-auto-gap",
        is_flag=True,
        default=False,
        show_default=True,
        help=(
            "When --cellpose-square-size is set, preserve --cellpose-radius and "
            "auto-fit only --cellpose-gap."
        ),
    ),
]


def handle_cli(options: dict[str, Any]) -> bool:
    """Run the requested task; True when it ran (the app then exits)."""
    if (
        options["test_cellpose_segmentation_path"] is not None
        and options["test_cellpose_image_path"] is None
    ):
        raise click.UsageError(
            "--cellpose-segmentation-output requires --generate-cellpose-test-data"
        )
    if (
        options["cellpose_preserve_radius_gap"]
        and options["cellpose_square_size"] is None
    ):
        raise click.UsageError(
            "--cellpose-preserve-radius-gap requires --cellpose-square-size"
        )
    if (
        options["cellpose_preserve_radius_auto_gap"]
        and options["cellpose_square_size"] is None
    ):
        raise click.UsageError(
            "--cellpose-preserve-radius-auto-gap requires --cellpose-square-size"
        )
    if (
        options["cellpose_preserve_radius_gap"]
        and options["cellpose_preserve_radius_auto_gap"]
    ):
        raise click.UsageError(
            "--cellpose-preserve-radius-gap and --cellpose-preserve-radius-auto-gap "
            "cannot be used together"
        )

    if options.get("test_cellpose_image_path") is not None:
        from neuroseq.processing.cellpose.test_data import save_cellpose_test_data

        image_path, segmentation_path = save_cellpose_test_data(
            options["test_cellpose_image_path"],
            segmentation_path=options["test_cellpose_segmentation_path"],
            rows=options["cellpose_grid_rows"],
            cols=options["cellpose_grid_cols"],
            radius=options["cellpose_radius"],
            gap=options["cellpose_gap"],
            square_size=options["cellpose_square_size"],
            preserve_radius_gap=options["cellpose_preserve_radius_gap"],
            preserve_radius_auto_gap=options["cellpose_preserve_radius_auto_gap"],
        )
        click.echo(
            "Generated Cellpose test data:\n"
            f"- image: {image_path}\n"
            f"- segmentation: {segmentation_path}"
        )
        return True
    return False
