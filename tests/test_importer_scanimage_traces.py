from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tifffile

from neuroseq.calcium_traces import DFF_UNITS
from neuroseq.calcium_traces import baseline_frame_count
from neuroseq.calcium_traces import delta_f_over_f
from neuroseq.calcium_traces import extract_recording_dff
from neuroseq.segmentation import Segmentation
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType

FPS = 30.0


def _cellpose(mapping: dict[int, int] | None = None) -> Segmentation:
    segmentation = np.full((6, 8), -1, dtype=np.int32)
    segmentation[:3, :4] = 0
    segmentation[3:, 4:] = 1
    return Segmentation(
        image_path=Path("fov.tif"),
        label_image=segmentation,
        overlay_image=np.zeros((6, 8, 3), dtype=np.uint8),
        trace_data=None,
        spike_data=None,
        roi_ids=np.array([0, 1]),
        stimulus_to_roi=mapping,
        mapping_strategy="Custom" if mapping else "Linear",
    )


def _block(onset_s: float, seconds: float, dt: float = 0.001) -> StimArray:
    values = np.zeros((int(seconds / dt), 2))
    values[int(onset_s / dt) : int((onset_s + 0.02) / dt), 1] = 1.0
    return StimArray("Block", StimType.External, values, "", dt)


def test_delta_f_over_f_uses_the_frames_before_the_stimulus() -> None:
    traces = np.array([[100.0, 100.0, 150.0, 200.0]])
    np.testing.assert_allclose(delta_f_over_f(traces, 2), [[0.0, 0.0, 0.5, 1.0]])
    np.testing.assert_allclose(
        delta_f_over_f(np.array([[10.0, 10.0, 10.0, 10.0, 20.0]]), 0)[0, -1], 1.0
    )


def test_delta_f_over_f_divides_by_the_divisor_traces_baseline() -> None:
    """A neuropil-subtracted baseline near zero does not blow ΔF/F up."""
    subtracted = np.array([[0.5, 0.5, 10.5]])
    raw = np.array([[100.0, 100.0, 110.0]])
    dff = delta_f_over_f(subtracted, 2, raw)
    np.testing.assert_allclose(dff, [[0.0, 0.0, 0.1]], atol=1e-6)


def test_delta_f_over_f_of_a_negative_baseline() -> None:
    """Review: only the divisor is made positive (offset-corrected detectors)."""
    np.testing.assert_allclose(
        delta_f_over_f(np.array([[-50.0, -50.0, -25.0]]), 2), [[0.0, 0.0, 0.5]]
    )


def test_baseline_frame_count_stops_at_the_first_stimulus() -> None:
    assert baseline_frame_count(_block(0.5, 1.0), FPS) == 15
    assert baseline_frame_count(None, FPS) == 0


@pytest.mark.parametrize("remove_artefact", [True, False])
def test_suite2p_extraction_subtracts_neuropil_with_the_same_masks(
    tmp_path, monkeypatch, remove_artefact: bool
) -> None:
    from neuroseq.importers.importer_tif import TifPipelineResult

    onset = 0.5
    lit = int(onset * FPS)
    F = np.full((2, 60), 170.0)
    F[1, lit + 1 :] = 240.0  # ROI 2 responds after the pulse
    F[0, lit] = 1000.0  # stimulation light on ROI 1
    Fneu = np.full((2, 60), 100.0)
    calls: dict[str, Any] = {}

    def fake_suite2p(
        paths, masks, params, *, progress, register, reference_image, traces_only
    ):
        calls.update(
            masks=masks,
            fs=params.fs,
            progress=progress,
            register=register,
            reference=reference_image,
            traces_only=traces_only,
        )
        return TifPipelineResult(
            F=F.copy(),
            Fneu=Fneu,
            spks=np.zeros_like(F),
            stat=np.array([]),
            iscell=np.ones((2, 2)),
            ops={},
            mean_image=np.zeros((6, 8)),
            masks=masks,
            extra={"registration": {"reference": "movie", "max_shift_px": 1.5}},
        )

    monkeypatch.setattr(
        "neuroseq.processing.suite2p.pipeline.run_suite2p_pipeline", fake_suite2p
    )
    registered: list[dict] = []
    progress = lambda _message, _fraction: None  # noqa: E731
    trace = extract_recording_dff(
        [tmp_path / "block.tif"],
        fps=FPS,
        saved_channels=[1, 2],
        functional_channel=1,
        cell_segmentation=_cellpose({7: 1, 3: 0}),
        stim_block=_block(onset, 2.0),
        remove_artefact=remove_artefact,
        method="suite2p",
        progress=progress,
        on_registered=registered.append,
    )
    assert calls["fs"] == FPS and calls["progress"] is progress
    # Motion-corrected; fov.tif does not exist, so Suite2p makes its own reference.
    assert calls["register"] is True and calls["reference"] is None
    assert calls["traces_only"] is True  # deconvolved here, not by Suite2p
    assert registered == [{"reference": "movie", "max_shift_px": 1.5}]
    assert set(np.unique(calls["masks"])) == {0, 1, 2}  # the Cellpose masks
    np.testing.assert_array_equal(trace.indices, [3, 7])
    # F - 0.7 Fneu rises from 100 to 170 for ROI 2, relative to the raw F
    # baseline of 170 (not the neuropil-subtracted 100): ΔF/F 70/170.
    assert trace.traces[1, -1] == pytest.approx(70.0 / 170.0)
    if remove_artefact:
        np.testing.assert_allclose(trace.traces[0], 0.0, atol=1e-6)
    else:
        assert trace.traces[0, lit] == pytest.approx(830.0 / 170.0)


def test_fov_reference_image_is_the_segmented_tiff(tmp_path) -> None:
    import dataclasses

    from neuroseq.calcium_traces import fov_reference_image

    path = tmp_path / "fov_mean.tif"
    tifffile.imwrite(path, np.stack([np.full((6, 8), 10), np.full((6, 8), 20)]))
    image = fov_reference_image(dataclasses.replace(_cellpose(), image_path=path))
    assert image is not None and image.shape == (6, 8)
    np.testing.assert_allclose(image, 15.0)
    png = tmp_path / "fov.png"
    png.write_bytes(b"")
    assert fov_reference_image(dataclasses.replace(_cellpose(), image_path=png)) is None
    broken = tmp_path / "broken.tif"
    broken.write_bytes(b"not a tiff")
    assert (
        fov_reference_image(dataclasses.replace(_cellpose(), image_path=broken)) is None
    )


def test_unknown_extraction_method_is_refused(tmp_path) -> None:
    with pytest.raises(ValueError, match="Unknown trace extraction"):
        extract_recording_dff(
            [tmp_path / "block.tif"],
            fps=FPS,
            saved_channels=[1],
            functional_channel=1,
            cell_segmentation=_cellpose(),
            method="fiji",  # type: ignore[arg-type]
        )


def _transients(spike_frames: dict[int, list[int]], n_frames: int = 150) -> np.ndarray:
    """ΔF/F of three cells: 0.4 per spike, decaying with jGCaMP8m's 0.5 s, plus noise."""
    t = np.arange(n_frames) / FPS
    rng = np.random.default_rng(0)
    values = rng.normal(0.0, 0.02, (3, n_frames))
    for row, frames in spike_frames.items():
        for frame in frames:
            onset = frame / FPS
            values[row] += np.where(t >= onset, 0.4 * np.exp(-(t - onset) / 0.5), 0.0)
    return values.astype(np.float32)


def test_deconvolution_finds_the_spikes_of_each_cell() -> None:
    pytest.importorskip("suite2p.extraction")

    from neuroseq.calcium_traces import deconvolve_dff
    from neuroseq.data import TraceData

    trace = TraceData(
        "dF/F",
        _transients({1: [30, 75], 2: [100]}),
        np.array([5, 7, 9]),
        DFF_UNITS,
        1 / FPS,
        np.array([0, 1, 2]),
    )
    spikes = deconvolve_dff(trace)
    np.testing.assert_array_equal(spikes.spike_indices, [7, 7, 9])
    np.testing.assert_allclose(spikes.spike_times, np.array([30, 75, 100]) / FPS)
    np.testing.assert_array_equal(spikes.raw_roi_ids, [1, 1, 2])
    # Noise alone (cell 5) never reaches the threshold; a higher one hides all.
    assert deconvolve_dff(trace, threshold=1.0).spike_indices.size == 0
