"""Calcium traces of an imaging recording, extracted with the network's cell
segmentation (Qt-free, tool-agnostic).

Used by the closed-loop routines (rheobase, STDP window) to turn each
recorded block into a ΔF/F trace, and its deconvolved spikes, without the
TIFF import dialog: every block reuses the same masks, so neuron IDs stay
those of the stimulation targets. Methods other than the built-in ROI
average, and spike deconvolution, come from trace-extractor plugins
(core.processing, role TRACE_EXTRACTOR).
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import numpy as np

from neuroseq.core.processing import ProcessingRole
from neuroseq.core.processing import default_tool
from neuroseq.core.processing import tool
from neuroseq.core.processing import tools_with_role
from neuroseq.core.roles import Deconvolves
from neuroseq.core.roles import TraceExtractor
from neuroseq.data import SpikeData
from neuroseq.data import TraceData
from neuroseq.importers.importer_tif import DEFAULT_TAU
from neuroseq.importers.importer_tif import ProgressCallback
from neuroseq.importers.importer_tif import TifPipelineParams
from neuroseq.importers.importer_tif import run_roi_average_pipeline
from neuroseq.importers.importer_tif import segmentation_to_masks
from neuroseq.segmentation import remap_raw_roi_ids
from neuroseq.segmentation import resolve_stimulus_to_roi

if TYPE_CHECKING:
    from neuroseq.segmentation import Segmentation
    from neuroseq.stimulation.stim import StimArray

#: The built-in extraction: the mean of each segmented cell's pixels.
ROI_AVERAGE = "roi_average"
#: How a recorded block's fluorescence is extracted: ROI_AVERAGE, or the key
#: of a trace-extractor plugin.
ExtractionMethod = str


def extraction_methods(extractors: Any = None) -> dict[str, str]:
    """Extraction method -> label: the trace-extractor plugins that extract
    recorded blocks (``extraction_label``; ``extractors``: only these, e.g.
    a network's own), then the built-in ROI average."""
    if extractors is None:
        extractors = tools_with_role(ProcessingRole.TRACE_EXTRACTOR)
    methods = {
        plugin.kind: plugin.extraction_label
        for plugin in extractors
        if plugin is not None and str(plugin.extraction_label)
    }
    methods[ROI_AVERAGE] = "ROI average (fast)"
    return methods


DFF_TRACE_NAME = "dF/F"
DFF_UNITS = "dF/F"
SPIKES_NAME = "Deconvolved spikes"
#: OASIS event size (in ΔF/F) counted as a spike by default; a single action
#: potential of jGCaMP8m gives a few tenths.
DEFAULT_SPIKE_THRESHOLD = 0.1


def baseline_frame_count(stim_block: StimArray | None, fs: float) -> int:
    """Frames recorded before the block's first stimulus (its ΔF/F baseline)."""
    if stim_block is None:
        return 0
    active = np.flatnonzero(np.any(np.asarray(stim_block.values) != 0, axis=1))
    if active.size == 0:
        return 0
    return int(np.floor(float(active[0]) * float(stim_block.dt) * fs))


def _baseline(traces: np.ndarray, baseline_frames: int) -> np.ndarray:
    """Per row: the mean of the first ``baseline_frames`` frames, or the 20th
    percentile of the whole trace when there are none."""
    if baseline_frames >= 1:
        return traces[:, : min(baseline_frames, traces.shape[1])].mean(axis=1)
    return np.percentile(traces, 20, axis=1)


def delta_f_over_f(
    traces: np.ndarray,
    baseline_frames: int,
    divisor_traces: np.ndarray | None = None,
) -> np.ndarray:
    """ΔF/F per row: ``(F - F0) / |D0|``. F0 is the baseline of ``traces`` (the
    mean of the first ``baseline_frames`` frames, or the 20th percentile of the
    whole trace when there are none) and D0 the same baseline of
    ``divisor_traces``, by default ``traces`` itself.

    Neuropil-subtracted traces pass the raw fluorescence as ``divisor_traces``: their
    own baseline can be near zero or negative, which would blow ΔF/F up or flip its
    sign. Only the divisor is made positive (and non-zero), so a negative baseline
    (offset-corrected detectors) still subtracts correctly."""
    traces = np.asarray(traces, dtype=np.float64)
    f0 = _baseline(traces, baseline_frames)
    d0 = (
        f0
        if divisor_traces is None
        else _baseline(np.asarray(divisor_traces, dtype=np.float64), baseline_frames)
    )
    scale = np.maximum(np.abs(d0), 1e-9)
    return ((traces - f0[:, np.newaxis]) / scale[:, np.newaxis]).astype(np.float32)


def extract_recording_dff(
    paths: Sequence[str | Path],
    *,
    fps: float,
    saved_channels: Sequence[int],
    functional_channel: int,
    cell_segmentation: Segmentation | None,
    stim_block: StimArray | None = None,
    remove_artefact: bool = True,
    method: ExtractionMethod = ROI_AVERAGE,
    progress: ProgressCallback | None = None,
    on_registered: Callable[[dict], None] | None = None,
) -> TraceData:
    """ΔF/F of every segmented cell in an imaging recording.

    ``saved_channels`` are the channel numbers interleaved in the TIFFs and
    ``functional_channel`` the one carrying the calcium indicator. ``stim_block`` is the
    stimulus delivered during the recording, starting at its first frame: frames lit by
    the stimulation laser are interpolated (unless ``remove_artefact`` is False), and the
    frames before its first stimulus are the ΔF/F baseline.

    ``method`` ROI_AVERAGE averages each cell's pixels; a trace-extractor
    plugin's key runs its ``extract_block`` (e.g. motion correction aligned to
    the image the masks were drawn on, :func:`fov_reference_image`, and
    neuropil correction); ``on_registered`` then gets its registration
    summary. Both are then turned into ΔF/F the same way. ``progress`` is passed to the pipeline, which
    calls it between its stages (raise ``PipelineCancelled`` there to stop it).
    """
    if cell_segmentation is None:
        raise ValueError(
            "Load a cell segmentation of this field of view first: its masks "
            "define the neurons whose calcium traces are measured."
        )
    channels = [int(channel) for channel in saved_channels]
    if functional_channel not in channels:
        raise ValueError(
            f"Channel {functional_channel} was not saved in the recording "
            f"(saved: {', '.join(map(str, channels)) or 'none'})."
        )
    if fps <= 0:
        raise ValueError("The recording has no valid frame rate.")
    masks = segmentation_to_masks(cell_segmentation)
    params = TifPipelineParams(
        fs=fps,
        nchannels=len(channels),
        functional_chan=channels.index(functional_channel) + 1,
    )
    tif_paths = [Path(path) for path in paths]
    if method != ROI_AVERAGE:
        extractor = tool(method)
        if extractor is None or ProcessingRole.TRACE_EXTRACTOR not in extractor.roles:
            raise ValueError(f"Unknown trace extraction method '{method}'.")
        fluorescence, divisor, labels = cast(TraceExtractor, extractor).extract_block(
            tif_paths,
            masks,
            params,
            progress=progress,
            reference_image=fov_reference_image(cell_segmentation),
            stim_block=stim_block if remove_artefact else None,
            on_registered=on_registered,
        )
    else:
        result = run_roi_average_pipeline(
            tif_paths,
            masks,
            params,
            progress=progress,
            stim_array=stim_block if remove_artefact else None,
        )
        fluorescence = result.F
        divisor = None
        labels = result.extra["roi_labels"]
    cell_ids = np.asarray(labels, dtype=np.uint32) - 1
    return TraceData(
        DFF_TRACE_NAME,
        delta_f_over_f(fluorescence, baseline_frame_count(stim_block, fps), divisor),
        remap_raw_roi_ids(cell_ids, resolve_stimulus_to_roi(cell_segmentation)),
        DFF_UNITS,
        1.0 / fps,
        cell_ids,
    )


def fov_reference_image(cell_segmentation: Segmentation) -> np.ndarray | None:
    """The image the segmentation masks were drawn on (e.g. a "Grab FOV" mean TIFF), as
    a 2D float array to register recordings to; None if it is not a readable TIFF."""
    path = Path(cell_segmentation.image_path)
    if path.suffix.lower() not in {".tif", ".tiff"} or not path.is_file():
        return None
    try:
        import tifffile

        image = np.asarray(tifffile.imread(path), dtype=np.float64)
    except Exception:
        return None
    while image.ndim > 2:
        image = image.mean(axis=0)
    return image if image.ndim == 2 else None


def deconvolve_dff(
    trace: TraceData,
    *,
    threshold: float = DEFAULT_SPIKE_THRESHOLD,
    tau: float = DEFAULT_TAU,
    extractor: Any = None,
) -> SpikeData:
    """Spikes of a ΔF/F trace, deconvolved by the trace-extractor plugin
    (``deconvolve``: events in ΔF/F units per frame). Every frame whose event
    reaches ``threshold`` is a spike at that frame's start, so the threshold
    is absolute and a silent cell's noise is not scaled up into spikes.
    ``extractor``: the trace extractor to use (None: the default one)."""
    if extractor is None:
        extractor = default_tool(ProcessingRole.TRACE_EXTRACTOR)
    if not isinstance(extractor, Deconvolves):
        raise RuntimeError("No spike deconvolution is available.")
    events = extractor.deconvolve(
        np.ascontiguousarray(trace.traces, dtype=np.float32),
        tau=float(tau),
        fs=1.0 / float(trace.dt),
    )
    rows, frames = np.nonzero(np.asarray(events) >= threshold)
    order = np.argsort(frames, kind="stable")
    rows, frames = rows[order], frames[order]
    raw_ids = trace.raw_roi_ids[rows] if trace.raw_roi_ids is not None else None
    return SpikeData(
        SPIKES_NAME,
        trace.indices[rows],
        frames.astype(np.float64) * float(trace.dt),
        raw_ids,
    )


def functional_channel_mean(
    paths: Sequence[str | Path],
    *,
    saved_channels: Sequence[int],
    functional_channel: int,
) -> np.ndarray:
    """Mean image of ``functional_channel`` over all frames of a recording.

    The saved channels are interleaved page by page (page ``i`` holds channel
    ``i mod len(saved_channels)``); the mean of a short recording is the
    field-of-view image cell segmentation runs on, in the TIFFs' pixel
    coordinates.
    """
    import tifffile

    channels = [int(channel) for channel in saved_channels]
    if functional_channel not in channels:
        raise ValueError(
            f"Channel {functional_channel} was not saved in the recording "
            f"(saved: {', '.join(map(str, channels)) or 'none'})."
        )
    position = channels.index(functional_channel)
    total: np.ndarray | None = None
    count = 0
    index = 0  # frame number across files, for the channel interleave
    for path in paths:
        # Page by page: a long grab never has to fit in memory at once. Some
        # writers put one frame per page, others several.
        with tifffile.TiffFile(Path(path)) as tif:
            for page in tif.pages:
                data = np.asarray(page.asarray())
                for frame in data if data.ndim == 3 else (data,):
                    if index % len(channels) == position:
                        frame = frame.astype(np.float64)
                        total = frame if total is None else total + frame
                        count += 1
                    index += 1
    if total is None or count == 0:
        raise ValueError("The recording holds no frames of the functional channel.")
    return (total / count).astype(np.float32)
