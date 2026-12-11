"""Cell segmentation of a field of view (Qt-free, tool-agnostic)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any
from typing import cast

import numpy as np
import numpy.typing as npt

from neuroseq.core.roles import Segmenter
from neuroseq.data import SpikeData
from neuroseq.data import TraceData


class AOIRole(str, Enum):  # noqa: UP042
    PREFERENTIAL = "preferential"
    EXCLUSION = "exclusion"


@dataclass
class SquareAOI:
    enabled: bool
    role: AOIRole
    x: float
    y: float
    side: float


@dataclass
class CircleAOI:
    enabled: bool
    role: AOIRole
    cx: float
    cy: float
    diameter: float


@dataclass
class AreasOfInterestConfig:
    square: SquareAOI
    circle: CircleAOI
    show_shapes: bool = True
    coordinate_mode: str = "pixels"


@dataclass
class Segmentation:
    """Cells of a field of view, whatever tool found them: the FOV image,
    the label image (ROI id per pixel, -1/0 background as the tool wrote
    it), its coloured overlay, the ROI ids and which ROI each stimulus
    channel (neuron) targets, optional traces/spikes of the ROIs.

    Produced by segmentation plugins and stored in a biological
    network's state; archives keep the historical keys (io.py)."""

    image_path: Path
    label_image: np.ndarray
    overlay_image: np.ndarray
    trace_data: TraceData | None
    spike_data: SpikeData | None
    roi_ids: np.ndarray | None = None
    stimulus_to_roi: dict[int, int] | None = None
    mapping_strategy: str | None = None
    linear_offset: int | None = None
    aoi_config: AreasOfInterestConfig | None = None
    segmentation_path: Path | None = None
    # The raw, uncolored image `overlay_image` was generated from - kept so
    # views can fall back to it (e.g. to make a "hide segmentation colors"
    # toggle actually change anything) without depending on image_path
    # still pointing at a reachable file.
    background_image: np.ndarray | None = None
    # (minimum, maximum) brightness/contrast display window over the 0-255
    # FOV intensity range, set from the Spatial Footprints panel. Display
    # only - None (or the full range) means the FOV is shown unadjusted.
    display_range: tuple[int, int] | None = None


def clone_aoi_config(
    config: AreasOfInterestConfig | None,
) -> AreasOfInterestConfig | None:
    """Return a defensive copy of an AOI configuration."""
    if config is None:
        return None

    return AreasOfInterestConfig(
        square=SquareAOI(
            enabled=bool(config.square.enabled),
            role=AOIRole(config.square.role),
            x=float(config.square.x),
            y=float(config.square.y),
            side=float(config.square.side),
        ),
        circle=CircleAOI(
            enabled=bool(config.circle.enabled),
            role=AOIRole(config.circle.role),
            cx=float(config.circle.cx),
            cy=float(config.circle.cy),
            diameter=float(config.circle.diameter),
        ),
        show_shapes=bool(config.show_shapes),
        coordinate_mode=str(config.coordinate_mode),
    )


def default_aoi_config(image_shape: tuple[int, int]) -> AreasOfInterestConfig:
    """Return the default AOI config centred within the field of view."""
    h, w = image_shape[:2]
    short = min(h, w)
    circle_d = 0.095 * short
    square_s = 0.5 * short
    return AreasOfInterestConfig(
        square=SquareAOI(
            enabled=True,
            role=AOIRole.PREFERENTIAL,
            x=(w - square_s) / 2.0,
            y=(h - square_s) / 2.0,
            side=square_s,
        ),
        circle=CircleAOI(
            enabled=True,
            role=AOIRole.EXCLUSION,
            cx=w / 2.0,
            cy=h / 2.0,
            diameter=circle_d,
        ),
        show_shapes=True,
        coordinate_mode="percent",
    )


def point_in_square(x: float, y: float, sq: SquareAOI) -> bool:
    """Return whether an image-coordinate point lies inside the square."""
    return sq.x <= x <= sq.x + sq.side and sq.y <= y <= sq.y + sq.side


def point_in_circle(x: float, y: float, c: CircleAOI) -> bool:
    """Return whether an image-coordinate point lies inside the circle."""
    radius = c.diameter / 2.0
    return (x - c.cx) ** 2 + (y - c.cy) ** 2 <= radius * radius


def generate_aoi_stimulus_mapping(
    original_ids: np.ndarray | None,
    label_centers: dict[int, tuple[float, float]],
    config: AreasOfInterestConfig,
) -> dict[int, int]:
    """Map ROI IDs to stimulus IDs using AOI role tiers.

    `label_centers` are (column, row) image coordinates, like the AOIs.
    """
    if original_ids is None:
        return {}

    cells: list[tuple[int, float, float]] = []
    for roi_id in original_ids:
        center = label_centers.get(int(roi_id))
        if center is None:
            continue
        cells.append((int(roi_id), float(center[0]), float(center[1])))

    preferential: list[int] = []
    neutral: list[int] = []
    exclusion: list[int] = []

    for roi_id, x, y in cells:
        in_square = config.square.enabled and point_in_square(x, y, config.square)
        in_circle = config.circle.enabled and point_in_circle(x, y, config.circle)

        is_exclusion = (
            config.square.enabled
            and config.square.role == AOIRole.EXCLUSION
            and in_square
        ) or (
            config.circle.enabled
            and config.circle.role == AOIRole.EXCLUSION
            and in_circle
        )
        is_preferential = not is_exclusion and (
            (
                config.square.enabled
                and config.square.role == AOIRole.PREFERENTIAL
                and in_square
            )
            or (
                config.circle.enabled
                and config.circle.role == AOIRole.PREFERENTIAL
                and in_circle
            )
        )

        if is_exclusion:
            exclusion.append(roi_id)
        elif is_preferential:
            preferential.append(roi_id)
        else:
            neutral.append(roi_id)

    preferential.sort()
    neutral.sort()
    exclusion.sort()
    ordered_ids = preferential + neutral + exclusion
    return {stim_id: roi_id for stim_id, roi_id in enumerate(ordered_ids)}


def clone_segmentation(
    result: Segmentation | None,
) -> Segmentation | None:
    """Return a defensive copy of a Segmentation."""
    if result is None:
        return None

    return Segmentation(
        image_path=result.image_path,
        label_image=(
            None
            if result.label_image is None
            else np.array(result.label_image, copy=True)
        ),
        overlay_image=(
            None
            if result.overlay_image is None
            else np.array(result.overlay_image, copy=True)
        ),
        trace_data=result.trace_data,
        spike_data=result.spike_data,
        roi_ids=(
            None if result.roi_ids is None else np.array(result.roi_ids, copy=True)
        ),
        stimulus_to_roi=(
            None if result.stimulus_to_roi is None else dict(result.stimulus_to_roi)
        ),
        mapping_strategy=result.mapping_strategy,
        linear_offset=result.linear_offset,
        aoi_config=clone_aoi_config(result.aoi_config),
        segmentation_path=getattr(result, "segmentation_path", None),
        background_image=(
            None
            if result.background_image is None
            else np.array(result.background_image, copy=True)
        ),
        display_range=getattr(result, "display_range", None),
    )


def generate_linear_stimulus_mapping(
    original_ids: np.ndarray | None, offset: int
) -> dict[int, int]:
    """Map stimulus IDs to ROI IDs starting at the selected offset."""
    if original_ids is None:
        return {}
    ordered_ids = [int(roi_id) for roi_id in original_ids]
    first_ids = [roi_id for roi_id in ordered_ids if roi_id >= offset]
    wrapped_ids = [roi_id for roi_id in ordered_ids if roi_id < offset]
    mapped_ids = first_ids + wrapped_ids
    return {stim_id: roi_id for stim_id, roi_id in enumerate(mapped_ids)}


def resolve_stimulus_to_roi(
    cell_segmentation: Segmentation | None,
) -> dict[int, int] | None:
    """Resolve the mapping actually in effect for the segmentation.

    The "Linear" mapping strategy never materializes a
    `stimulus_to_roi` dict - only its `linear_offset` is stored
    (see `the segmentation import dialog`) - so reading
    `stimulus_to_roi` directly for a Linear import looks
    indistinguishable from "no mapping at all" and gets silently treated as
    pure identity, dropping any nonzero offset. Reconstruct it here instead.
    """
    if cell_segmentation is None:
        return None
    mapping = cell_segmentation.stimulus_to_roi
    if mapping:
        return mapping
    strategy = cell_segmentation.mapping_strategy or "Linear"
    if strategy != "Linear":
        return mapping
    return generate_linear_stimulus_mapping(
        cell_segmentation.roi_ids,
        int(cell_segmentation.linear_offset or 0),
    )


def roi_to_stimulus_permutation(
    stimulus_to_roi: dict[int, int] | None,
) -> dict[int, int]:
    """ROI id -> stimulus (neuron) id for every ROI id the mapping
    moves; every ROI id not in the result keeps its own number.

    The one resolution shared by the trace importers, the footprint colours
    and footprint/video linking, so a cell always means the same neuron.
    Unmapped ROI IDs keep their own number as stimulus ID, unless that
    number is already a mapped stimulus ID (a sparse Custom mapping, or a
    Linear one over ROI IDs with gaps). Those are paired, in sorted
    order, with the mapped ROI IDs that are not themselves stimulus IDs,
    so the mapping extends to a permutation: every ROI ID gets a unique
    stimulus ID, and the result depends only on the ID and the mapping (not
    on which other IDs are present), keeping remaps of subsets consistent.

    Raises ``ValueError`` if two stimulus ids map to the same ROI id.
    """
    if not stimulus_to_roi:
        return {}
    roi_to_stim: dict[int, int] = {}
    duplicate_roi_ids: set[int] = set()
    for stim_id, roi_id in stimulus_to_roi.items():
        stim = int(stim_id)
        roi = int(roi_id)
        if roi in roi_to_stim:
            duplicate_roi_ids.add(roi)
            continue
        roi_to_stim[roi] = stim

    if duplicate_roi_ids:
        duplicate_ids = ", ".join(str(cell_id) for cell_id in sorted(duplicate_roi_ids))
        raise ValueError(f"stimulus_to_roi contains duplicate ROI IDs: {duplicate_ids}")

    stim_ids_in_use = set(roi_to_stim.values())
    displaced_ids = sorted(stim_ids_in_use - roi_to_stim.keys())
    free_ids = sorted(roi_to_stim.keys() - stim_ids_in_use)
    permutation = dict(zip(displaced_ids, free_ids, strict=True))
    permutation.update(roi_to_stim)
    return permutation


def resolve_roi_indices(
    n_neurons_to_import: int,
    stimulus_to_roi: dict[int, int] | None,
) -> npt.NDArray[Any]:
    """
    Resolve row indices (ROI IDs) to stimulus IDs.

    Rows are expected to be ordered by ROI ID 0..N-1; see
    :func:`roi_to_stimulus_permutation` for the resolution.
    """
    if n_neurons_to_import <= 0:
        raise ValueError("n_neurons_to_import must be positive")

    if not stimulus_to_roi:
        return np.arange(n_neurons_to_import, dtype=np.uint32)

    permutation = roi_to_stimulus_permutation(stimulus_to_roi)
    stim_ids = [
        permutation.get(roi_id, roi_id) for roi_id in range(n_neurons_to_import)
    ]
    if len(set(stim_ids)) != len(stim_ids):
        raise ValueError(
            "Resolved input IDs are not unique; check stimulus_to_roi for collisions"
        )
    return np.asarray(stim_ids, dtype=np.uint32)


def remap_raw_roi_ids(
    raw_roi_ids: npt.NDArray[Any],
    stimulus_to_roi: dict[int, int] | None,
) -> npt.NDArray[Any]:
    """
    Resolve stimulus IDs for an array of raw (pre-mapping) ROI ids, e.g. to
    re-derive ``TraceData.indices``/``SpikeData.spike_indices`` after
    ``stimulus_to_roi`` changes, without re-importing from disk.
    """
    raw_roi_ids = np.asarray(raw_roi_ids, dtype=np.uint32)
    if raw_roi_ids.size == 0:
        return raw_roi_ids.copy()

    n = int(raw_roi_ids.max()) + 1
    lookup = resolve_roi_indices(n, stimulus_to_roi)
    return lookup[raw_roi_ids]


def load_background_image(image_path: Path) -> np.ndarray | None:
    """Best-effort reload of the raw (uncolored) field-of-view image at
    ``image_path``, read by the segmentation plugin (``load_image``); None
    when the file is gone, unreadable or no plugin can read it. Backfills
    ``Segmentation.background_image`` of projects saved before it existed."""
    from neuroseq.core.processing import ProcessingRole
    from neuroseq.core.processing import default_tool

    if not Path(image_path).exists():
        return None
    segmenter = default_tool(ProcessingRole.SEGMENTER)
    if segmenter is None:
        return None
    return cast(Segmenter, segmenter).load_image(Path(image_path))


def segmentation_from_masks(
    masks: np.ndarray,
    background: np.ndarray,
    image_path: Path,
    *,
    segmentation_path: Path | None = None,
    opacity: float = 0.5,
) -> Segmentation:
    """A Segmentation from label masks (0 = background, cells 1..N) and the
    image they were drawn on (2D grayscale or RGB): the label image (cells
    0..N-1, -1 background), ROI ids and a coloured overlay. For segmenter
    plugins, whatever tool found the cells."""
    from neuroseq.image_scaling import scale_to_uint8
    from neuroseq.utils import neuron_indices_to_colors

    image = np.asarray(background)
    if image.ndim == 2:
        gray = scale_to_uint8(image)
        rgb = np.stack([gray, gray, gray], axis=-1)
    elif image.ndim == 3 and image.shape[-1] >= 3:
        rgb = scale_to_uint8(image[..., :3])
    else:
        raise ValueError(f"Unsupported background image shape {image.shape}")
    labels = np.asarray(masks).astype(np.int32) - 1
    unique_ids = np.unique(labels)
    roi_ids = unique_ids[unique_ids >= 0]
    overlay = rgb.copy()
    if roi_ids.size:
        colors = (neuron_indices_to_colors(roi_ids)[:, :3] * 255).astype(np.uint8)
        blended = rgb.astype(np.float32)
        for roi, color in zip(roi_ids, colors, strict=True):
            cell = labels == roi
            blended[cell] = (1 - opacity) * rgb[cell] + opacity * color.astype(
                np.float32
            )
        overlay = blended.astype(np.uint8)
    return Segmentation(
        image_path=image_path,
        label_image=labels,
        overlay_image=overlay,
        trace_data=None,
        spike_data=None,
        roi_ids=roi_ids,
        mapping_strategy="Linear",
        linear_offset=0,
        segmentation_path=segmentation_path,
        background_image=np.array(rgb, copy=True),
    )
