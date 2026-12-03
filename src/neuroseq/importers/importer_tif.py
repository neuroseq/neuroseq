"""Suite2p + Cellpose pipeline for raw 2-photon TIFF stacks.

Defaults target jGCaMP8m at 30 Hz with Cellpose-derived ROIs (no Suite2p detection).
The pipeline writes Suite2p's binary cache into a caller-supplied work dir (a
tempdir, by design) and returns arrays in memory — nothing is left on disk.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from neuroseq.segmentation import Segmentation
    from neuroseq.stimulation.stim import StimArray

logger = logging.getLogger(__name__)


# Defaults taken from /mnt/live3/svintila/random/mannheim_data/run_suite2p_FOV6.py
# (jGCaMP8m, 30 Hz, 2-channel Chrimson stimulation recordings).
DEFAULT_FS: float = 30.0
DEFAULT_TAU: float = 0.5
DEFAULT_NEUROPIL_COEFFICIENT: float = 0.7
DEFAULT_BATCH_SIZE: int = 200
DEFAULT_BASELINE: str = "maximin"
DEFAULT_WIN_BASELINE: float = 30.0
DEFAULT_SIG_BASELINE: float = 10.0
DEFAULT_PRCTILE_BASELINE: float = 8.0


@dataclass
class TifPipelineParams:
    fs: float = DEFAULT_FS
    tau: float = DEFAULT_TAU
    nchannels: int = 2
    functional_chan: int = 1  # 1-indexed, matching Suite2p convention
    neuropil_coefficient: float = DEFAULT_NEUROPIL_COEFFICIENT
    diameter: float = 12.0
    batch_size: int = DEFAULT_BATCH_SIZE
    baseline: str = DEFAULT_BASELINE
    win_baseline: float = DEFAULT_WIN_BASELINE
    sig_baseline: float = DEFAULT_SIG_BASELINE
    prctile_baseline: float = DEFAULT_PRCTILE_BASELINE


@dataclass
class TifPipelineResult:
    F: npt.NDArray[Any]
    Fneu: npt.NDArray[Any]
    spks: npt.NDArray[Any]
    stat: npt.NDArray[Any]
    iscell: npt.NDArray[Any]
    ops: dict[str, Any]
    mean_image: npt.NDArray[Any]
    masks: npt.NDArray[Any]
    extra: dict[str, Any] = field(default_factory=dict)


ProgressCallback = Callable[[str, float], None]


class PipelineCancelled(Exception):
    """Raised from a progress callback to abort a running pipeline cleanly."""


def cellpose_result_to_masks(result: Segmentation) -> npt.NDArray[Any]:
    """Convert stored masks back to Cellpose's raw label layout.

    Masks share the TIFFs' pixel coordinates; only Cellpose's 1-based labels
    and zero-valued background need restoring.
    """
    if result.label_image is None:
        raise ValueError("Cellpose segmentation is missing; re-run Cellpose import.")
    seg = np.asarray(result.label_image, dtype=np.int32)
    masks = seg.copy()
    # In CellposeImportResult: background = -1, cells = 0..N-1
    # Suite2p / Cellpose raw layout: background = 0, cells = 1..N
    masks[masks >= 0] += 1
    masks[masks < 0] = 0
    return masks


def _noop_progress(_message: str, _fraction: float) -> None:
    return None


def run_roi_average_pipeline(
    tif_paths: list[Path],
    masks: npt.NDArray[Any],
    params: TifPipelineParams,
    *,
    progress: ProgressCallback | None = None,
    stim_array: StimArray | None = None,
    neuropil: bool = False,
    imaging_start_s: float = 0.0,
    chunk_frames: int | None = None,
) -> TifPipelineResult:
    """Average ROI pixels from the selected channel across ordered TIFFs.

    Both ``(time, channel, y, x)`` stacks and ``(frame, y, x)`` stacks with
    interleaved channels are supported. Channel numbering is 1-based, matching
    the Suite2p acquisition convention used by the dialog.

    Frames are streamed in chunks (see :mod:`neuroseq.importers.roi_traces`), so
    a recording need not fit in memory. With ``neuropil``, ``Fneu`` holds the mean
    of a Suite2p-style annulus around each ROI (otherwise zeros). With
    ``stim_array``, frames lit by its stimulation are interpolated;
    ``imaging_start_s`` is when the first frame was taken on that array's time
    axis (positive if imaging started after the input array's t = 0).
    """
    from neuroseq.importers import roi_traces

    if not tif_paths:
        raise ValueError("tif_paths must contain at least one TIFF file")
    masks = np.asarray(masks)
    if masks.ndim != 2:
        raise ValueError(f"masks must be 2D, got shape {masks.shape}")
    if params.nchannels < 1:
        raise ValueError("nchannels must be at least 1")
    if not 1 <= params.functional_chan <= params.nchannels:
        raise ValueError("functional_chan must be between 1 and nchannels (inclusive)")

    progress = progress or _noop_progress
    labels = np.unique(masks)
    labels = labels[labels != 0]
    if labels.size == 0:
        raise ValueError("masks must contain at least one labelled ROI")

    progress("Preparing ROI masks", 0.0)
    pixel_sets = roi_traces.roi_pixels(masks, labels)
    if neuropil:
        pixel_sets += roi_traces.neuropil_pixels(masks, labels)
    weights = roi_traces.averaging_matrix(pixel_sets, masks.size)
    # Only the pixels some ROI or annulus uses are read out of each frame.
    columns = np.unique(weights.indices)
    weights = weights[:, columns].tocsr()
    n_rois = len(labels)

    def check_layout(layout: roi_traces.TiffLayout) -> None:
        if layout.frame_shape != masks.shape:
            raise ValueError(
                f"masks shape {masks.shape} does not match TIFF frame shape "
                f"{layout.frame_shape}"
            )
        if layout.n_frames == 0:
            raise ValueError(
                f"TIFF {path} contains no frames for functional channel "
                f"{params.functional_chan}"
            )
        layouts.append(layout)

    trace_parts: list[npt.NDArray[Any]] = []
    mean_sum: npt.NDArray[np.float64] | None = None
    mean_count = 0
    for index, path in enumerate(tif_paths):
        progress(f"Reading {path.name}", index / len(tif_paths))
        layouts: list[roi_traces.TiffLayout] = []
        done = 0
        for chunk in roi_traces.iter_functional_chunks(
            path,
            params.nchannels,
            params.functional_chan,
            chunk_frames=chunk_frames or roi_traces.DEFAULT_CHUNK_FRAMES,
            on_layout=check_layout,
        ):
            flat = chunk.reshape(chunk.shape[0], -1)
            used = np.ascontiguousarray(flat[:, columns].T, dtype=np.float32)
            trace_parts.append(np.asarray(weights @ used, dtype=np.float32))
            if index == 0:
                total = flat.sum(axis=0, dtype=np.float64)
                mean_sum = total if mean_sum is None else mean_sum + total
                mean_count += chunk.shape[0]
            done += chunk.shape[0]
            # Reported per chunk so a cancel request is honoured promptly even
            # for large stacks.
            progress(
                f"Averaging ROIs in {path.name}",
                (index + done / layouts[0].n_frames) / len(tif_paths),
            )

    traces = np.concatenate(trace_parts, axis=1)
    F = np.ascontiguousarray(traces[:n_rois])
    Fneu = np.ascontiguousarray(traces[n_rois:]) if neuropil else np.zeros_like(F)
    contaminated_frames = np.array([], dtype=np.int64)
    if stim_array is not None:
        contaminated_frames = stimulation_contaminated_frames(
            stim_array, params.fs, F.shape[1], imaging_start_s=imaging_start_s
        )
        impute_contaminated_frames(F, contaminated_frames)
        if neuropil:
            impute_contaminated_frames(Fneu, contaminated_frames)
    assert mean_sum is not None
    progress("Done", 1.0)
    return TifPipelineResult(
        F=F,
        Fneu=Fneu,
        spks=np.zeros_like(F),
        stat=np.array([], dtype=object),
        iscell=np.ones((len(labels), 2), dtype=np.float32),
        ops={},
        mean_image=(mean_sum / max(mean_count, 1))
        .reshape(masks.shape)
        .astype(np.float32),
        masks=masks,
        extra={
            "pipeline": "roi_average",
            "roi_labels": np.asarray(labels),
            "nchannels": params.nchannels,
            "functional_chan": params.functional_chan,
            "neuropil": neuropil,
            "stimulation_artefact_suppression": stim_array is not None,
            "imaging_start_s": float(imaging_start_s),
            "contaminated_frames": contaminated_frames,
        },
    )


#: Units of electrophysiology inputs (e.g. an imported patch-clamp wave):
#: injected current or voltage does not light the imaging detectors.
ELECTRICAL_UNITS = frozenset({"a", "ma", "ua", "µa", "na", "pa", "v", "mv", "uv", "µv"})
#: An input non-zero in more than this fraction of its samples (e.g. a recorded,
#: noisy current) is not pulsed light stimulation; suppressing against it would
#: replace its whole length of the recording.
MAX_ARTEFACT_ACTIVE_FRACTION = 0.9


def suits_artefact_suppression(stim_array: StimArray) -> bool:
    """Whether ``stim_array`` looks like pulsed (light) stimulation whose frames
    artefact suppression should replace (#567).

    False for electrophysiology inputs (current/voltage units, e.g. a
    patch-clamp input wave) and for inputs that are active most of the time:
    suppressing against those flattens long stretches of the calcium traces,
    for example the whole length of a continuously non-zero recorded current.
    """
    if str(stim_array.units).strip().lower() in ELECTRICAL_UNITS:
        return False
    values = np.asarray(stim_array.values)
    if values.size == 0:
        return False
    active = np.any(values.reshape(values.shape[0], -1) != 0, axis=1)
    return bool(active.any()) and float(active.mean()) <= MAX_ARTEFACT_ACTIVE_FRACTION


def stimulation_contaminated_frames(
    stim_array: StimArray,
    fs: float,
    n_frames: int,
    *,
    imaging_start_s: float = 0.0,
) -> npt.NDArray[np.int64]:
    """Return camera frames whose exposure overlaps non-zero stimulation.

    ``imaging_start_s`` is when frame 0 was taken on the input array's time axis:
    0 when the recording and the input start together, positive when imaging
    started later, negative when it started first."""
    if fs <= 0:
        raise ValueError("fs must be greater than zero")
    if stim_array.dt <= 0:
        raise ValueError("stim_array.dt must be greater than zero")
    values = np.asarray(stim_array.values)
    if values.ndim != 2:
        raise ValueError("stim_array.values must be a 2D array")
    active_samples = np.flatnonzero(np.any(values != 0, axis=1))
    contaminated = np.zeros(n_frames, dtype=bool)
    for sample in active_samples:
        start = float(sample) * float(stim_array.dt) - float(imaging_start_s)
        end = float(sample + 1) * float(stim_array.dt) - float(imaging_start_s)
        if end <= 0:
            continue  # before the first frame
        first_frame = max(0, int(np.floor(start * fs)))
        # nextafter prevents an interval ending exactly on a frame boundary
        # from contaminating the following frame.
        last_frame = min(n_frames - 1, int(np.floor(np.nextafter(end * fs, -np.inf))))
        if first_frame <= last_frame:
            contaminated[first_frame : last_frame + 1] = True
    return np.flatnonzero(contaminated).astype(np.int64)


def impute_contaminated_frames(
    traces: npt.NDArray[Any], contaminated_frames: npt.NDArray[np.int64]
) -> None:
    """Replace each contaminated run with its neighboring clean-value mean.

    Runs at the beginning or end of a recording use their single available
    clean neighbor. A fully contaminated trace cannot be inferred and is left
    unchanged.
    """
    if contaminated_frames.size == 0:
        return
    run_starts = np.r_[0, np.flatnonzero(np.diff(contaminated_frames) > 1) + 1]
    run_ends = np.r_[run_starts[1:] - 1, contaminated_frames.size - 1]
    for start_index, end_index in zip(run_starts, run_ends, strict=True):
        first = int(contaminated_frames[start_index])
        last = int(contaminated_frames[end_index])
        neighbors: list[npt.NDArray[Any]] = []
        if first > 0:
            neighbors.append(traces[:, first - 1])
        if last + 1 < traces.shape[1]:
            neighbors.append(traces[:, last + 1])
        if neighbors:
            traces[:, first : last + 1] = np.mean(neighbors, axis=0)[:, np.newaxis]
