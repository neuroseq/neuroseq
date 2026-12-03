"""Unit tests for the raw-TIFF Suite2p pipeline glue code.

The full pipeline calls into Suite2p (heavy + GPU) which we do not exercise
here; we cover the pure-Python pieces and confirm the wrapper passes the right
parameters through.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from neuroseq.importers.importer_tif import TifPipelineParams
from neuroseq.processing.suite2p.pipeline import _masks_to_stat
from neuroseq.processing.suite2p.pipeline import _stat_to_masks


def _make_mask_image(shape=(32, 32)) -> np.ndarray:
    """Three labelled blobs on a background of zeros."""
    masks = np.zeros(shape, dtype=np.int32)
    masks[4:10, 4:10] = 1
    masks[15:20, 12:18] = 2
    masks[22:28, 22:30] = 3
    return masks


def test_masks_to_stat_emits_one_entry_per_cell():
    pytest.importorskip("suite2p.detection")

    masks = _make_mask_image()
    stat = _masks_to_stat(masks, masks.shape[0], masks.shape[1])

    assert len(stat) == 3
    for entry in stat:
        assert {"ypix", "xpix", "npix", "lam", "med"} <= set(entry.keys())
        assert entry["npix"] == len(entry["xpix"])
        assert entry["lam"].shape == entry["xpix"].shape


def _mask_partitions(masks: np.ndarray) -> set[frozenset[tuple[int, int]]]:
    return {
        frozenset(zip(*np.nonzero(masks == label), strict=False))
        for label in np.unique(masks)
        if label != 0
    }


def test_stat_to_masks_round_trips_with_masks_to_stat():
    pytest.importorskip("suite2p.detection")

    masks = _make_mask_image()
    stat = _masks_to_stat(masks, masks.shape[0], masks.shape[1])
    rebuilt = _stat_to_masks(stat, masks.shape[0], masks.shape[1])

    assert _mask_partitions(rebuilt) == _mask_partitions(masks)


def test_tif_pipeline_params_defaults_target_jgcamp8m():
    params = TifPipelineParams()
    assert params.fs == pytest.approx(30.0)
    assert params.tau == pytest.approx(0.5)
    assert params.nchannels == 2
    assert params.functional_chan == 1
    assert params.neuropil_coefficient == pytest.approx(0.7)
    assert params.diameter == pytest.approx(12.0)
    assert params.batch_size == 200
    assert params.baseline == "maximin"


def test_run_suite2p_pipeline_rejects_empty_tif_list():
    # ValueError check fires before suite2p import — no skip needed.
    from neuroseq.processing.suite2p.pipeline import run_suite2p_pipeline

    with pytest.raises(ValueError, match="at least one TIFF"):
        run_suite2p_pipeline([], _make_mask_image(), TifPipelineParams())


def test_run_roi_average_pipeline_extracts_and_concatenates_traces(tmp_path):
    import tifffile

    from neuroseq.importers.importer_tif import run_roi_average_pipeline

    masks = np.array([[1, 1], [0, 2]], dtype=np.int32)
    first = np.array([[[2, 4], [99, 10]], [[6, 8], [99, 14]]], dtype=np.uint16)
    second = np.array([[[10, 12], [99, 18]]], dtype=np.uint16)
    first_path = tmp_path / "first.tif"
    second_path = tmp_path / "second.tif"
    tifffile.imwrite(first_path, first, photometric="minisblack")
    tifffile.imwrite(second_path, second, photometric="minisblack")

    result = run_roi_average_pipeline(
        [first_path, second_path], masks, TifPipelineParams(nchannels=1)
    )

    np.testing.assert_allclose(result.F, [[3, 7, 11], [10, 14, 18]])
    assert result.extra["pipeline"] == "roi_average"


def test_roi_average_suppresses_frames_overlapping_stimulation(tmp_path):
    import tifffile

    from neuroseq.importers.importer_tif import run_roi_average_pipeline
    from neuroseq.stimulation.stim import StimArray
    from neuroseq.stimulation.stim import StimType

    path = tmp_path / "stack.tif"
    stack = np.arange(1, 7, dtype=np.uint16)[:, None, None]
    tifffile.imwrite(path, stack, photometric="minisblack")
    stim = StimArray(
        "laser",
        StimType.Excitation,
        np.array([[0], [1], [0]], dtype=np.float32),
        "mW",
        0.2,
    )

    result = run_roi_average_pipeline(
        [path],
        np.ones((1, 1), dtype=np.int32),
        TifPipelineParams(fs=10, nchannels=1),
        stim_array=stim,
    )

    np.testing.assert_array_equal(result.F, [[1, 2, 3.5, 3.5, 5, 6]])
    np.testing.assert_array_equal(result.extra["contaminated_frames"], [2, 3])
    assert result.extra["stimulation_artefact_suppression"] is True


def test_run_roi_average_pipeline_rejects_mismatched_masks(tmp_path):
    import tifffile

    from neuroseq.importers.importer_tif import run_roi_average_pipeline

    path = tmp_path / "stack.tif"
    tifffile.imwrite(
        path, np.zeros((2, 3, 4), dtype=np.uint8), photometric="minisblack"
    )
    with pytest.raises(ValueError, match="does not match TIFF frame shape"):
        run_roi_average_pipeline(
            [path], np.ones((2, 2), dtype=np.int32), TifPipelineParams(nchannels=1)
        )


def test_run_roi_average_pipeline_validates_inputs(tmp_path):
    import tifffile

    from neuroseq.importers.importer_tif import run_roi_average_pipeline

    valid_masks = np.ones((2, 2), dtype=np.int32)
    path = tmp_path / "stack.tif"
    tifffile.imwrite(path, np.ones((2, 2), dtype=np.uint8))

    with pytest.raises(ValueError, match="at least one TIFF"):
        run_roi_average_pipeline([], valid_masks, TifPipelineParams())
    with pytest.raises(ValueError, match="masks must be 2D"):
        run_roi_average_pipeline(
            [path], np.ones((1, 2, 2)), TifPipelineParams(nchannels=1)
        )
    with pytest.raises(ValueError, match="nchannels must be at least 1"):
        run_roi_average_pipeline([path], valid_masks, TifPipelineParams(nchannels=0))
    with pytest.raises(ValueError, match="functional_chan must be between"):
        run_roi_average_pipeline(
            [path], valid_masks, TifPipelineParams(nchannels=1, functional_chan=2)
        )
    with pytest.raises(ValueError, match="labelled ROI"):
        run_roi_average_pipeline(
            [path], np.zeros((2, 2), dtype=np.int32), TifPipelineParams(nchannels=1)
        )


def test_run_roi_average_pipeline_validates_tiff_layout(tmp_path):
    import tifffile

    from neuroseq.importers.importer_tif import run_roi_average_pipeline

    path = tmp_path / "stack.tif"
    masks = np.ones((2, 2), dtype=np.int32)

    tifffile.imwrite(
        path, np.ones((1, 1, 1, 2, 2), np.uint16), photometric="minisblack"
    )
    with pytest.raises(ValueError, match="must have shape"):
        run_roi_average_pipeline([path], masks, TifPipelineParams(nchannels=1))

    tifffile.imwrite(path, np.ones((1, 2, 2, 2), np.uint16), photometric="minisblack")
    with pytest.raises(ValueError, match="contains 2 channel"):
        run_roi_average_pipeline([path], masks, TifPipelineParams(nchannels=1))

    tifffile.imwrite(path, np.ones((1, 2, 2), np.uint16), photometric="minisblack")
    with pytest.raises(ValueError, match="not divisible by nchannels"):
        run_roi_average_pipeline(
            [path], masks, TifPipelineParams(nchannels=2, functional_chan=2)
        )


def test_run_roi_average_pipeline_accepts_single_2d_image(tmp_path):
    import tifffile

    from neuroseq.importers.importer_tif import run_roi_average_pipeline

    path = tmp_path / "image.tif"
    tifffile.imwrite(path, np.array([[1, 3], [5, 7]], dtype=np.uint8))
    result = run_roi_average_pipeline(
        [path], np.ones((2, 2), dtype=np.int32), TifPipelineParams(nchannels=1)
    )
    np.testing.assert_allclose(result.F, [[4]])


def test_run_roi_average_pipeline_uses_selected_interleaved_channel(tmp_path):
    import tifffile

    from neuroseq.importers.importer_tif import run_roi_average_pipeline

    masks = np.ones((2, 2), dtype=np.int32)
    stack = np.array(
        [
            [[1, 1], [1, 1]],
            [[10, 10], [10, 10]],
            [[2, 2], [2, 2]],
            [[20, 20], [20, 20]],
        ],
        dtype=np.uint16,
    )
    path = tmp_path / "two_channels.tif"
    tifffile.imwrite(path, stack, photometric="minisblack")

    result = run_roi_average_pipeline(
        [path], masks, TifPipelineParams(nchannels=2, functional_chan=2)
    )

    np.testing.assert_allclose(result.F, [[10, 20]])
    assert result.extra["functional_chan"] == 2


def test_run_roi_average_pipeline_uses_channel_axis(tmp_path):
    import tifffile

    from neuroseq.importers.importer_tif import run_roi_average_pipeline

    masks = np.ones((2, 2), dtype=np.int32)
    stack = np.zeros((3, 2, 2, 2), dtype=np.uint16)
    stack[:, 0, :, :] = np.array([1, 2, 3])[:, None, None]
    stack[:, 1, :, :] = np.array([10, 20, 30])[:, None, None]
    path = tmp_path / "channel_axis.tif"
    tifffile.imwrite(path, stack, photometric="minisblack")

    result = run_roi_average_pipeline(
        [path], masks, TifPipelineParams(nchannels=2, functional_chan=2)
    )

    np.testing.assert_allclose(result.F, [[10, 20, 30]])


def test_spatial_import_masks_extract_same_traces_as_direct_cellpose_masks(tmp_path):
    import tifffile

    from neuroseq.importers.importer_tif import cellpose_result_to_masks
    from neuroseq.importers.importer_tif import run_roi_average_pipeline

    raw_masks = np.array([[1, 1], [0, 2], [0, 2]], dtype=np.int32)
    stack = np.array(
        [
            [[2, 4], [0, 10], [0, 14]],
            [[6, 8], [0, 18], [0, 22]],
        ],
        dtype=np.uint16,
    )
    path = tmp_path / "stack.tif"
    tifffile.imwrite(path, stack, photometric="minisblack")
    params = TifPipelineParams(nchannels=1, functional_chan=1)

    direct = run_roi_average_pipeline([path], raw_masks, params)
    spatial_result = MagicMock()
    spatial_result.label_image = raw_masks - 1
    via_spatial_import = run_roi_average_pipeline(
        [path], cellpose_result_to_masks(spatial_result), params
    )

    np.testing.assert_allclose(via_spatial_import.F, direct.F)


def test_run_suite2p_pipeline_accepts_none_masks_but_rejects_bad_ndim(monkeypatch):
    import sys
    import types

    from neuroseq.processing.suite2p.pipeline import run_suite2p_pipeline

    bad_masks = np.zeros((4, 4, 4), dtype=np.int32)
    with pytest.raises(ValueError, match="masks must be 2D"):
        run_suite2p_pipeline(
            [Path("/tmp/nonexistent.tif")], bad_masks, TifPipelineParams()
        )

    def _module(name: str, **attrs) -> types.ModuleType:
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        return mod

    def default_db():
        raise RuntimeError("passed mask validation")

    for name, mod in {
        "suite2p": _module("suite2p", default_db=default_db),
        "suite2p.io": _module("suite2p.io"),
        "suite2p.detection": _module("suite2p.detection"),
        "suite2p.extraction": _module("suite2p.extraction"),
        "suite2p.classification": _module("suite2p.classification"),
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    with pytest.raises(RuntimeError, match="passed mask validation"):
        run_suite2p_pipeline([Path("/tmp/nonexistent.tif")], None, TifPipelineParams())


def test_cellpose_result_to_masks_round_trips_background_and_labels():
    from neuroseq.importers.importer_tif import cellpose_result_to_masks

    seg = np.array(
        [
            [-1, -1, 0, 0],
            [-1, 0, 0, 1],
            [-1, -1, 1, 1],
        ],
        dtype=np.int32,
    )
    result = MagicMock()
    result.label_image = seg

    masks = cellpose_result_to_masks(result)
    # Map 0-based -> 1-based and -1 -> background zero; orientation is kept.
    np.testing.assert_array_equal(
        masks,
        np.array(
            [
                [0, 0, 1, 1],
                [0, 1, 1, 2],
                [0, 0, 2, 2],
            ],
            dtype=np.int32,
        ),
    )


def test_read_segmentation_file_unwraps_cellpose_dict(tmp_path: Path):
    from neuroseq.processing.cellpose.importer import read_segmentation_file

    masks = _make_mask_image()
    seg_path = tmp_path / "image_seg.npy"
    np.save(seg_path, np.array({"masks": masks, "outlines": None}, dtype=object))

    loaded = read_segmentation_file(seg_path)
    np.testing.assert_array_equal(loaded, masks)


def test_read_segmentation_file_accepts_plain_array(tmp_path: Path):
    from neuroseq.processing.cellpose.importer import read_segmentation_file

    masks = _make_mask_image()
    seg_path = tmp_path / "plain.npy"
    np.save(seg_path, masks)

    loaded = read_segmentation_file(seg_path)
    np.testing.assert_array_equal(loaded, masks)


@pytest.mark.parametrize("variant", ["full", "traces_only", "gpu_fails"])
@pytest.mark.parametrize("reference", [None, "matching", "mismatched"])
@pytest.mark.parametrize("register", [False, True])
def test_run_suite2p_pipeline_orchestration(
    monkeypatch, tmp_path: Path, register: bool, reference: str | None, variant: str
):
    """Exercise run_suite2p_pipeline with fully-mocked Suite2p modules.

    Validates the orchestration: db assembly, channel handling, stat building,
    extraction/preprocess/oasis call sequence, and cleanup of the tempdir.
    ``traces_only`` stops after extraction; with ``gpu_fails`` the GPU registration
    fails partway, and the binary is rewritten before registering on the CPU.
    """
    import sys
    import types

    from neuroseq.importers.importer_tif import TifPipelineParams
    from neuroseq.processing.suite2p.pipeline import run_suite2p_pipeline

    Ly, Lx, nframes, n_neurons = 16, 16, 32, 3
    masks = _make_mask_image((Ly, Lx))

    # Fabricate a minimal suite2p surface area.
    def default_db():
        return {"placeholder": 0}

    def default_settings():
        return {
            "extraction": {"neuropil_coefficient": 0.7, "batch_size": 200},
            "registration": {"nonrigid": True},
        }

    registered: list[dict] = []

    conversions: list[int] = []
    closed: list[object] = []

    def registration_wrapper(f_reg, f_reg_chan2, refImg, settings, device):
        if getattr(device, "type", None) == "cuda":
            f_reg.data += 1.0  # shifted some frames in place before failing
            raise RuntimeError("CUDA out of memory")
        # Registered from a freshly converted binary, never a half-shifted one.
        assert not f_reg.data.any()
        registered.append(
            {"f_reg": f_reg, "chan2": f_reg_chan2, "ref": refImg, "settings": settings}
        )
        return {"yoff": np.array([0.0, 3.0]), "xoff": np.array([0.0, 4.0])}

    def get_file_list(db):
        return ["/tmp/x.tif"], np.array([1], dtype=np.int64)

    def init_dbs(db):
        return [
            {
                "reg_file": str(tmp_path / "reg.bin"),
                "reg_file_chan2": str(tmp_path / "reg2.bin"),
                "Ly": Ly,
                "Lx": Lx,
                "nframes": nframes,
            }
        ]

    def tiff_to_binary(dbs, settings, files, files_chan2):
        conversions.append(1)
        return dbs

    class FakeBinaryFile:
        def __init__(self, Ly, Lx, filename, n_frames=None, write=False):
            self.Ly = Ly
            self.Lx = Lx
            self.write = write
            self.data = np.zeros((nframes, Ly, Lx), dtype=np.float32)

        def close(self):
            closed.append(self)

    def assign_overlaps(stat, Ly_, Lx_):
        return stat

    def roi_stats(stat, Ly_, Lx_):
        return stat

    def extraction_wrapper(stat, f_bin, f_reg_chan2, settings, device):
        # Writable only when it is motion-corrected in place.
        assert f_bin.write is register
        F = np.full((n_neurons, nframes), 5.0, dtype=np.float32)
        Fneu = np.full((n_neurons, nframes), 1.0, dtype=np.float32)
        return F, Fneu, None, None

    def preprocess(F, fs, batch_size, device, **kwargs):
        assert variant != "traces_only"
        return F

    def oasis(F, batch_size, tau, fs):
        return np.zeros_like(F)

    class FakeClassfile:
        pass

    def classify(stat, classfile):
        return np.zeros((len(stat), 2), dtype=np.float32)

    # Assemble fake modules (use setattr to keep mypy quiet about attribute
    # assignments on ModuleType for names that resolve to real packages).
    def _module(name: str, **attrs) -> types.ModuleType:
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        return mod

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

    suite2p_mod = _module(
        "suite2p", default_db=default_db, default_settings=default_settings
    )
    s2io_mod = _module(
        "suite2p.io",
        get_file_list=get_file_list,
        init_dbs=init_dbs,
        tiff_to_binary=tiff_to_binary,
        BinaryFile=FakeBinaryFile,
    )
    s2detection_mod = _module(
        "suite2p.detection",
        assign_overlaps=assign_overlaps,
        roi_stats=roi_stats,
    )
    s2extraction_mod = _module(
        "suite2p.extraction",
        extraction_wrapper=extraction_wrapper,
        preprocess=preprocess,
        oasis=oasis,
    )
    s2classification_mod = _module(
        "suite2p.classification",
        classify=classify,
        builtin_classfile=FakeClassfile(),
    )
    torch_mod = _module(
        "torch",
        cuda=_FakeCuda(),
        device=lambda x: f"device:{x}",
        # Distinct dummy so scipy's array-api probe sees a Tensor type that
        # numpy arrays are (correctly) not instances of.
        Tensor=type("Tensor", (), {}),
    )

    monkeypatch.setitem(sys.modules, "suite2p", suite2p_mod)
    monkeypatch.setitem(sys.modules, "suite2p.io", s2io_mod)
    monkeypatch.setitem(sys.modules, "suite2p.detection", s2detection_mod)
    monkeypatch.setitem(sys.modules, "suite2p.extraction", s2extraction_mod)
    monkeypatch.setitem(sys.modules, "suite2p.classification", s2classification_mod)
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(
        sys.modules,
        "suite2p.registration",
        _module("suite2p.registration", registration_wrapper=registration_wrapper),
    )

    if variant == "gpu_fails":
        monkeypatch.setattr(
            "neuroseq.processing.suite2p.pipeline.select_torch_device",
            lambda: (types.SimpleNamespace(type="cuda"), "CUDA"),
        )

    tif = tmp_path / "data" / "stack.tif"
    tif.parent.mkdir()
    tif.write_bytes(b"")

    progress_calls: list[tuple[str, float]] = []
    reference_image = {
        None: None,
        "matching": np.full((Ly, Lx), 7.6),
        "mismatched": np.zeros((Ly + 1, Lx)),
    }[reference]
    result = run_suite2p_pipeline(
        [tif],
        masks,
        TifPipelineParams(nchannels=2),
        progress=lambda msg, frac: progress_calls.append((msg, frac)),
        register=register,
        reference_image=reference_image,
        traces_only=variant == "traces_only",
    )
    retried = register and variant == "gpu_fails"
    assert len(conversions) == (2 if retried else 1)
    assert len(closed) == (2 if retried else 0)  # both channels' binaries
    if retried:
        assert result.extra["compute_device"] == "CPU (GPU fallback)"
    if not register:
        assert registered == [] and "registration" not in result.extra
    else:
        assert len(registered) == 1
        assert registered[0]["chan2"] is not None  # channel 2 follows the shifts
        # A 16 px frame is smaller than one non-rigid block: registered rigidly.
        assert registered[0]["settings"] == {"nonrigid": False}
        if reference == "matching":
            assert registered[0]["ref"].dtype == np.int16
            assert np.all(registered[0]["ref"] == 8)
        else:
            assert registered[0]["ref"] is None
        assert result.extra["registration"] == {
            "reference": "provided" if reference == "matching" else "movie",
            "max_shift_px": 5.0,
        }

    assert result.F.shape == (n_neurons, nframes)
    assert result.Fneu.shape == (n_neurons, nframes)
    assert result.spks.shape == (n_neurons, nframes)
    assert result.mean_image.shape == (Ly, Lx)
    # All Cellpose ROIs were marked as cells.
    assert np.all(result.iscell[:, 0] == 1)
    if variant == "traces_only":
        assert not result.spks.any()
    else:
        # Stat entries got snr/skew/std appended.
        for entry in result.stat:
            assert {"snr", "skew", "std"} <= set(entry.keys())
    # Progress callback was invoked for the pipeline phases.
    assert progress_calls
    assert progress_calls[-1] == ("Done", 1.0)
    # Temp dir cleaned up.
    children = [d for d in tmp_path.iterdir() if d.name.startswith("neuroseq_suite2p_")]
    assert children == []


def test_run_suite2p_pipeline_detects_rois_without_masks(monkeypatch, tmp_path: Path):
    import sys
    import types

    from neuroseq.importers.importer_tif import TifPipelineParams
    from neuroseq.processing.suite2p.pipeline import run_suite2p_pipeline

    Ly, Lx, nframes = 16, 16, 32
    detected_stat = np.array(
        [
            {
                "ypix": np.array([0, 1]),
                "xpix": np.array([0, 1]),
                "lam": np.ones(2, np.float32),
                "med": [0.0, 0.0],
            },
            {
                "ypix": np.array([3, 4]),
                "xpix": np.array([5, 6]),
                "lam": np.ones(2, np.float32),
                "med": [3.5, 5.5],
            },
            {
                "ypix": np.array([8, 9]),
                "xpix": np.array([2, 2]),
                "lam": np.ones(2, np.float32),
                "med": [8.5, 2.0],
            },
        ],
        dtype=object,
    )
    classifier_result = np.array([[1.0, 0.9], [0.0, 0.1], [1.0, 0.8]], dtype=np.float32)
    detection_calls: list[dict[str, Any]] = []

    def default_db():
        return {}

    def default_settings():
        return {
            "detection": {"algorithm": "sparsery"},
            "extraction": {"neuropil_coefficient": 0.7, "batch_size": 200},
        }

    def init_dbs(db):
        return [
            {
                "reg_file": str(tmp_path / "reg.bin"),
                "reg_file_chan2": str(tmp_path / "reg2.bin"),
                "Ly": Ly,
                "Lx": Lx,
                "nframes": nframes,
            }
        ]

    class FakeBinaryFile:
        def __init__(self, Ly, Lx, filename):
            self.Ly = Ly
            self.Lx = Lx
            self.filename = filename
            self.data = np.zeros((nframes, Ly, Lx), dtype=np.float32)

        @property
        def shape(self):
            return self.data.shape

    def detection_wrapper(
        f_reg, diameter, tau, fs, yrange, xrange, settings, classifier_path, device
    ):
        detection_calls.append(
            {
                "f_reg": f_reg,
                "diameter": diameter,
                "tau": tau,
                "fs": fs,
                "yrange": yrange,
                "xrange": xrange,
                "settings": settings,
                "classifier_path": classifier_path,
                "device": device,
            }
        )
        return {}, detected_stat.copy(), None

    def extraction_wrapper(stat, f_bin, f_reg_chan2, settings, device):
        n_neurons = len(stat)
        F = np.full((n_neurons, nframes), 5.0, dtype=np.float32)
        Fneu = np.full((n_neurons, nframes), 1.0, dtype=np.float32)
        return F, Fneu, None, None

    def _module(name: str, **attrs) -> types.ModuleType:
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        return mod

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

    suite2p_mod = _module(
        "suite2p", default_db=default_db, default_settings=default_settings
    )
    s2io_mod = _module(
        "suite2p.io",
        get_file_list=lambda db: ([str(tmp_path / "stack.tif")], np.array([True])),
        init_dbs=init_dbs,
        tiff_to_binary=lambda dbs, *a, **kw: dbs,
        BinaryFile=FakeBinaryFile,
    )
    s2detection_mod = _module(
        "suite2p.detection",
        detection_wrapper=detection_wrapper,
    )
    s2extraction_mod = _module(
        "suite2p.extraction",
        extraction_wrapper=extraction_wrapper,
        preprocess=lambda F, **kw: F,
        oasis=lambda F, **kw: np.zeros_like(F),
    )
    s2classification_mod = _module(
        "suite2p.classification",
        classify=lambda stat, classfile: classifier_result.copy(),
        builtin_classfile=object(),
    )
    torch_mod = _module(
        "torch",
        cuda=_FakeCuda(),
        device=lambda x: f"device:{x}",
        Tensor=type("Tensor", (), {}),
    )

    for name, mod in {
        "suite2p": suite2p_mod,
        "suite2p.io": s2io_mod,
        "suite2p.detection": s2detection_mod,
        "suite2p.extraction": s2extraction_mod,
        "suite2p.classification": s2classification_mod,
        "torch": torch_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    tif = tmp_path / "stack.tif"
    tif.write_bytes(b"")
    params = TifPipelineParams(nchannels=1, diameter=18.5)
    result = run_suite2p_pipeline([tif], None, params)

    assert len(detection_calls) == 1
    assert detection_calls[0]["diameter"] == [18.5, 18.5]
    assert detection_calls[0]["tau"] == params.tau
    assert detection_calls[0]["fs"] == params.fs
    assert detection_calls[0]["yrange"] == [0, Ly]
    assert detection_calls[0]["xrange"] == [0, Lx]
    np.testing.assert_array_equal(result.iscell, classifier_result)
    assert result.extra["diameter"] == pytest.approx(params.diameter)
    assert result.masks.shape == (Ly, Lx)
    assert result.masks.dtype == np.int32
    assert set(np.unique(result.masks)) == {0, 1, 2, 3}
    for idx, entry in enumerate(result.stat, start=1):
        assert np.all(result.masks[entry["ypix"], entry["xpix"]] == idx)


def test_run_suite2p_pipeline_filters_mixed_fov_tiffs(monkeypatch, tmp_path: Path):
    """When the data folder contains TIFFs from other FOVs, only the selected
    files should reach `db["file_list"]`, and `first_files` should be re-anchored
    so each surviving folder still has a True entry."""
    import sys
    import types

    from neuroseq.importers.importer_tif import TifPipelineParams
    from neuroseq.processing.suite2p.pipeline import run_suite2p_pipeline

    Ly, Lx, nframes, n_neurons = 16, 16, 8, 3
    masks = _make_mask_image((Ly, Lx))

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    selected_a = data_dir / "fov1_run1.tif"
    selected_b = data_dir / "fov1_run2.tif"
    other_fov = data_dir / "fov2_run1.tif"
    for p in (selected_a, selected_b, other_fov):
        p.write_bytes(b"")

    # Suite2p sees all three files; first_files marks the first per folder.
    discovered_files = [str(other_fov), str(selected_a), str(selected_b)]
    discovered_first = np.array([True, False, False], dtype=bool)

    captured: dict[str, Any] = {}

    def get_file_list(db):
        return list(discovered_files), discovered_first.copy()

    def init_dbs(db):
        captured["file_list"] = list(db["file_list"])
        captured["first_files"] = np.asarray(db["first_files"]).copy()
        return [
            {
                "reg_file": str(tmp_path / "reg.bin"),
                "reg_file_chan2": str(tmp_path / "reg2.bin"),
                "Ly": Ly,
                "Lx": Lx,
                "nframes": nframes,
            }
        ]

    class FakeBinaryFile:
        def __init__(self, Ly, Lx, filename):
            self.data = np.zeros((nframes, Ly, Lx), dtype=np.float32)

    def extraction_wrapper(stat, f_bin, f_reg_chan2, settings, device):
        F = np.full((n_neurons, nframes), 5.0, dtype=np.float32)
        Fneu = np.full((n_neurons, nframes), 1.0, dtype=np.float32)
        return F, Fneu, None, None

    def _module(name: str, **attrs) -> types.ModuleType:
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        return mod

    suite2p_mod = _module(
        "suite2p",
        default_db=lambda: {},
        default_settings=lambda: {
            "extraction": {"neuropil_coefficient": 0.7, "batch_size": 1},
        },
    )
    s2io_mod = _module(
        "suite2p.io",
        get_file_list=get_file_list,
        init_dbs=init_dbs,
        tiff_to_binary=lambda dbs, *a, **kw: dbs,
        BinaryFile=FakeBinaryFile,
    )
    s2det = _module(
        "suite2p.detection",
        assign_overlaps=lambda s, *a, **kw: s,
        roi_stats=lambda s, *a, **kw: s,
    )
    s2ext = _module(
        "suite2p.extraction",
        extraction_wrapper=extraction_wrapper,
        preprocess=lambda F, **kw: F,
        oasis=lambda F, **kw: np.zeros_like(F),
    )
    s2cls = _module(
        "suite2p.classification",
        classify=lambda stat, classfile: np.zeros((len(stat), 2), dtype=np.float32),
        builtin_classfile=None,
    )
    torch_mod = _module(
        "torch",
        cuda=type("C", (), {"is_available": staticmethod(lambda: False)})(),
        device=lambda x: x,
        Tensor=type("Tensor", (), {}),
    )

    for name, mod in {
        "suite2p": suite2p_mod,
        "suite2p.io": s2io_mod,
        "suite2p.detection": s2det,
        "suite2p.extraction": s2ext,
        "suite2p.classification": s2cls,
        "torch": torch_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    run_suite2p_pipeline(
        [selected_a, selected_b], masks, TifPipelineParams(nchannels=1)
    )

    # Only the two selected files reached Suite2p; the other-FOV TIFF was dropped.
    surviving = {str(Path(p).resolve()) for p in captured["file_list"]}
    assert surviving == {str(selected_a.resolve()), str(selected_b.resolve())}
    # first_files was repaired: the first surviving entry per folder is True.
    first = captured["first_files"]
    assert len(first) == len(captured["file_list"])
    assert bool(first[0]) is True
    # Only one True per folder; both files live in the same folder here.
    assert int(np.count_nonzero(first)) == 1


def test_run_suite2p_pipeline_rejects_mismatched_mask_shape(
    monkeypatch, tmp_path: Path
):
    import sys
    import types

    from neuroseq.importers.importer_tif import TifPipelineParams
    from neuroseq.processing.suite2p.pipeline import run_suite2p_pipeline

    masks = np.zeros((8, 8), dtype=np.int32)

    def _module(name: str, **attrs) -> types.ModuleType:
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        return mod

    suite2p_mod = _module(
        "suite2p",
        default_db=lambda: {},
        default_settings=lambda: {
            "extraction": {"neuropil_coefficient": 0.7, "batch_size": 1},
        },
    )
    s2io_mod = _module(
        "suite2p.io",
        get_file_list=lambda db: ([], np.array([1])),
        init_dbs=lambda db: [
            {
                "reg_file": str(tmp_path / "r.bin"),
                "reg_file_chan2": str(tmp_path / "r2.bin"),
                "Ly": 16,
                "Lx": 16,
                "nframes": 1,
            }
        ],
        tiff_to_binary=lambda dbs, *a, **kw: dbs,
        BinaryFile=type(
            "BF",
            (),
            {
                "__init__": lambda self, **kw: setattr(
                    self, "data", np.zeros((1, 16, 16), dtype=np.float32)
                )
            },
        ),
    )
    s2det = _module(
        "suite2p.detection",
        assign_overlaps=lambda s, *a, **kw: s,
        roi_stats=lambda s, *a, **kw: s,
    )
    s2ext = _module(
        "suite2p.extraction",
        extraction_wrapper=lambda *a, **kw: (None, None, None, None),
        preprocess=lambda **kw: None,
        oasis=lambda **kw: None,
    )
    s2cls = _module(
        "suite2p.classification",
        classify=lambda **kw: None,
        builtin_classfile=None,
    )
    torch_mod = _module(
        "torch",
        cuda=type("C", (), {"is_available": staticmethod(lambda: False)})(),
        device=lambda x: x,
        Tensor=type("Tensor", (), {}),
    )

    for name, mod in {
        "suite2p": suite2p_mod,
        "suite2p.io": s2io_mod,
        "suite2p.detection": s2det,
        "suite2p.extraction": s2ext,
        "suite2p.classification": s2cls,
        "torch": torch_mod,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    tif = tmp_path / "stack.tif"
    tif.write_bytes(b"")
    with pytest.raises(ValueError, match="does not match TIFF shape"):
        run_suite2p_pipeline([tif], masks, TifPipelineParams(nchannels=1))


# ---------- GPU device auto-selection ----------


def _fake_module(name: str, **attrs: Any):
    """Build a stand-in module. Uses ``setattr`` with a variable key so neither
    ruff (no constant-setattr) nor mypy (no attr-defined on ModuleType) complain.
    """
    import types

    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    return mod


def _fake_torch(*, cuda: bool, mps: bool | None):
    """Build a minimal fake ``torch`` module for select_torch_device tests.

    ``mps=None`` omits the ``backends`` attribute entirely (mimics older torch).
    """
    import types

    attrs: dict[str, Any] = {
        "cuda": type("C", (), {"is_available": staticmethod(lambda: cuda)})(),
        "device": lambda x: f"device:{x}",
    }
    if mps is not None:
        attrs["backends"] = types.SimpleNamespace(
            mps=type("M", (), {"is_available": staticmethod(lambda: mps)})()
        )
    return _fake_module("torch", **attrs)


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [
        (True, False, "GPU (CUDA)"),
        (True, True, "GPU (CUDA)"),  # CUDA preferred over MPS
        (False, True, "GPU (Apple MPS)"),
        (False, False, "CPU"),
        (False, None, "CPU"),  # torch without a backends/mps attribute
    ],
)
def test_select_torch_device_prefers_available_gpu(
    monkeypatch, cuda, mps, expected
) -> None:
    import sys

    from neuroseq.processing.suite2p.pipeline import select_torch_device

    monkeypatch.delenv("NEUROSEQ_FORCE_CPU", raising=False)
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=cuda, mps=mps))
    device, label = select_torch_device()
    assert label == expected


def test_select_torch_device_force_cpu_env_overrides_gpu(monkeypatch) -> None:
    import sys

    from neuroseq.processing.suite2p.pipeline import select_torch_device

    monkeypatch.setenv("NEUROSEQ_FORCE_CPU", "1")
    monkeypatch.setitem(sys.modules, "torch", _fake_torch(cuda=True, mps=True))
    device, label = select_torch_device()
    assert label == "CPU (forced)"
    assert device == "device:cpu"


def test_run_with_cpu_fallback_retries_on_cpu(monkeypatch) -> None:
    import sys
    import types

    from neuroseq.processing.suite2p.pipeline import _run_with_cpu_fallback

    # Fake torch whose device objects carry a ``.type`` (as the real ones do).
    torch_mod = _fake_module(
        "torch", device=lambda name: types.SimpleNamespace(type=name)
    )
    monkeypatch.setitem(sys.modules, "torch", torch_mod)

    gpu = types.SimpleNamespace(type="cuda")
    calls: list[str] = []

    def fn(dev):
        calls.append(dev.type)
        if dev.type != "cpu":
            raise RuntimeError("op not implemented on this GPU")
        return "ok"

    result, device, label = _run_with_cpu_fallback(fn, gpu, "GPU (CUDA)")
    assert result == "ok"
    assert device.type == "cpu"
    assert label == "CPU (GPU fallback)"
    assert calls == ["cuda", "cpu"]  # tried GPU, then CPU


def test_run_with_cpu_fallback_reraises_on_cpu_failure(monkeypatch) -> None:
    import sys
    import types

    from neuroseq.processing.suite2p.pipeline import _run_with_cpu_fallback

    # Hide torch so the CPU-reraise path must not import it (regression guard:
    # torch is absent in the conda-forge CI env).
    monkeypatch.setitem(sys.modules, "torch", None)

    cpu = types.SimpleNamespace(type="cpu")

    def fn(dev):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        _run_with_cpu_fallback(fn, cpu, "CPU")


def test_roi_average_pipeline_stops_when_progress_raises_cancelled(tmp_path):
    import tifffile

    from neuroseq.importers.importer_tif import PipelineCancelled
    from neuroseq.importers.importer_tif import TifPipelineParams
    from neuroseq.importers.importer_tif import run_roi_average_pipeline

    path = tmp_path / "a.tif"
    tifffile.imwrite(path, np.ones((4, 4, 4), dtype=np.uint16))
    masks = np.zeros((4, 4), dtype=np.int32)
    masks[0, 0], masks[1, 1] = 1, 2
    calls = []

    def progress(message, fraction):
        calls.append(message)
        if len(calls) > 1:
            raise PipelineCancelled

    with pytest.raises(PipelineCancelled):
        run_roi_average_pipeline(
            [path], masks, TifPipelineParams(nchannels=1), progress=progress
        )
    assert len(calls) == 2


@pytest.mark.parametrize(
    "seg, expected",
    [
        (
            np.array([[-1, 0], [1, -1]], dtype=np.int32),
            np.array([[0, 1], [2, 0]], dtype=np.int32),
        ),
        (
            np.array([[-1, -1], [-1, -1]], dtype=np.int32),
            np.array([[0, 0], [0, 0]], dtype=np.int32),
        ),
    ],
)
def test_cellpose_result_to_masks_round_trip(seg, expected):
    from neuroseq.importers.importer_tif import cellpose_result_to_masks

    fake_result = MagicMock()
    fake_result.label_image = seg
    np.testing.assert_array_equal(cellpose_result_to_masks(fake_result), expected)


def _patch_clamp_current(units: str):
    """A recorded patch-clamp current: noisy, so non-zero in every sample, and
    1.2 s long (shorter than the calcium recording)."""
    from neuroseq.stimulation.stim import StimArray
    from neuroseq.stimulation.stim import StimType

    values = np.random.default_rng(1).normal(-20.0, 2.0, (1200, 1))
    return StimArray("patch", StimType.External, values, units, 0.001)


def test_continuous_input_would_flatten_the_traces_it_covers() -> None:
    """The mechanism of #567: suppressing against a continuously non-zero input
    replaces every frame it covers with one clean value."""
    from neuroseq.importers.importer_tif import impute_contaminated_frames
    from neuroseq.importers.importer_tif import stimulation_contaminated_frames

    traces = np.random.default_rng(2).random((2, 90)).astype(np.float32)
    frames = stimulation_contaminated_frames(_patch_clamp_current(""), 30.0, 90)
    assert frames.tolist() == list(range(36))  # the first 1200 ms
    impute_contaminated_frames(traces, frames)
    assert np.all(traces[:, :36] == traces[:, [36]])


@pytest.mark.parametrize(
    ("values", "units", "expected"),
    [
        ([[0.0], [1.0], [0.0], [0.0]], "mW", True),  # pulsed light
        ([[0.0], [1.0], [0.0], [0.0]], "pA", False),  # electrophysiology
        ([[0.0], [1.0], [0.0], [0.0]], " mV ", False),
        ([[1.0], [1.0], [1.0], [1.0]], "mW", False),  # active all along
        ([[0.0], [0.0]], "nS", False),  # nothing to suppress
        (np.zeros((0, 2)), "mW", False),
    ],
)
def test_suits_artefact_suppression(values, units: str, expected: bool) -> None:
    from neuroseq.importers.importer_tif import suits_artefact_suppression
    from neuroseq.stimulation.stim import StimArray
    from neuroseq.stimulation.stim import StimType

    stim = StimArray("s", StimType.Excitation, np.asarray(values), units, 0.01)
    assert suits_artefact_suppression(stim) is expected
    assert suits_artefact_suppression(_patch_clamp_current("")) is False
