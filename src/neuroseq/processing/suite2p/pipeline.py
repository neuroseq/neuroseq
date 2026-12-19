"""Suite2p's part of the raw-TIFF pipeline: registration, extraction (from
given masks or Suite2p's own detection), neuropil correction, ΔF/F and
OASIS deconvolution (Suite2p processing plugin)."""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from neuroseq.importers.importer_tif import ProgressCallback
from neuroseq.importers.importer_tif import TifPipelineParams
from neuroseq.importers.importer_tif import TifPipelineResult
from neuroseq.importers.importer_tif import _noop_progress

logger = logging.getLogger(__name__)


def select_torch_device() -> tuple[Any, str]:
    """Pick the best available torch device and a short human label.

    Preference order: CUDA GPU > Apple-Silicon MPS GPU > CPU. Set the
    ``NEUROSEQ_FORCE_CPU`` environment variable to force CPU (an escape hatch if
    a GPU backend misbehaves). Returns ``(torch.device, label)``.
    """
    import torch

    if os.environ.get("NEUROSEQ_FORCE_CPU"):
        return torch.device("cpu"), "CPU (forced)"
    if torch.cuda.is_available():
        return torch.device("cuda"), "GPU (CUDA)"
    backends = getattr(torch, "backends", None)
    mps = getattr(backends, "mps", None) if backends is not None else None
    if mps is not None and mps.is_available():
        return torch.device("mps"), "GPU (Apple MPS)"
    return torch.device("cpu"), "CPU"


def _run_with_cpu_fallback(
    fn: Callable[[Any], Any], device: Any, device_label: str
) -> tuple[Any, Any, str]:
    """Run ``fn(device)``; on a GPU runtime error, retry once on CPU.

    Returns ``(result, device, device_label)`` reflecting the device actually
    used, so a GPU that is present but unusable (e.g. an op missing on MPS)
    degrades gracefully to CPU instead of failing the whole import.
    """
    try:
        return fn(device), device, device_label
    except Exception as exc:
        if device.type == "cpu":
            raise
        # Only reached when a GPU attempt failed — torch is guaranteed importable
        # here (the caller already used it to build the GPU device).
        import torch

        logger.warning(
            "GPU compute on %s failed (%s: %s); falling back to CPU.",
            device_label,
            type(exc).__name__,
            exc,
        )
        cpu = torch.device("cpu")
        return fn(cpu), cpu, "CPU (GPU fallback)"


def _masks_to_stat(masks: npt.NDArray[Any], Ly: int, Lx: int) -> npt.NDArray[Any]:
    """Convert a Cellpose label image into a Suite2p `stat` array."""
    from suite2p.detection import assign_overlaps
    from suite2p.detection import roi_stats

    unique_ids = np.unique(masks)
    # masks=0 is background; iterate the rest in order
    cell_ids = unique_ids[unique_ids != 0]
    stat: list[dict[str, Any]] = []
    for cell_id in cell_ids:
        ypix, xpix = np.nonzero(masks == cell_id)
        npix = int(len(xpix))
        stat.append(
            {
                "ypix": ypix,
                "xpix": xpix,
                "npix": npix,
                "lam": np.ones(npix, np.float32),
                "med": [float(np.mean(ypix)), float(np.mean(xpix))],
            }
        )
    stat_arr = np.array(stat)
    stat_arr = roi_stats(stat_arr, Ly, Lx)
    stat_arr = assign_overlaps(stat_arr, Ly, Lx)
    return stat_arr


def _stat_to_masks(stat: npt.NDArray[Any], Ly: int, Lx: int) -> npt.NDArray[Any]:
    """Rebuild a Cellpose-style label image from a Suite2p `stat` array."""
    mask_img = np.zeros((Ly, Lx), dtype=np.int32)
    for idx, entry in enumerate(stat):
        mask_img[entry["ypix"], entry["xpix"]] = idx + 1
    return mask_img


def run_suite2p_pipeline(
    tif_paths: list[Path],
    masks: npt.NDArray[Any] | None,
    params: TifPipelineParams,
    *,
    work_dir: Path | None = None,
    progress: ProgressCallback | None = None,
    register: bool = False,
    reference_image: npt.NDArray[Any] | None = None,
    traces_only: bool = False,
) -> TifPipelineResult:
    """Run TIFF → Suite2p binary → trace extraction → OASIS deconvolution.

    With ``traces_only`` the pipeline stops after extracting F and Fneu: no
    SNR/skew, baseline correction, OASIS or ROI classification (``spks`` is all
    zeros and every ROI is a cell), for callers that deconvolve themselves.

    With ``register``, the binary is first motion-corrected in place by Suite2p's
    rigid + non-rigid registration, aligned to ``reference_image`` (e.g. the image
    the masks were drawn on) when it has the movie's shape, else to a reference
    Suite2p computes from the movie. ``extra["registration"]`` then reports which
    reference was used and the largest rigid shift, in pixels.

    `masks` is an optional 2D integer label image (Cellpose output,
    0 = background). If `masks` is None, ROIs are detected automatically using
    Suite2p's own `sparsery` algorithm; `params.diameter` sets the expected
    cell size in pixels. A temporary directory is created under `work_dir`
    (or system tempdir) for Suite2p's binary cache and is removed before
    returning.
    """
    if not tif_paths:
        raise ValueError("tif_paths must contain at least one TIFF file")
    if masks is not None and masks.ndim != 2:
        raise ValueError(f"masks must be 2D, got shape {masks.shape}")

    import suite2p
    import suite2p.classification as s2cls
    import suite2p.detection as s2detect
    import suite2p.extraction as s2ext
    import suite2p.io as s2io

    progress = progress or _noop_progress
    progress("Preparing work directory", 0.0)

    # Deduplicate parent directories while preserving order — Suite2p scans
    # each directory in data_path for matching TIFFs.
    seen: set[str] = set()
    data_paths: list[str] = []
    for p in tif_paths:
        parent = str(p.parent)
        if parent not in seen:
            seen.add(parent)
            data_paths.append(parent)

    tmp_root = Path(tempfile.mkdtemp(prefix="neuroseq_suite2p_", dir=work_dir))
    try:
        db = {
            **suite2p.default_db(),
            "data_path": data_paths,
            "save_path0": str(tmp_root),
            "fast_disk": str(tmp_root),
            "nchannels": int(params.nchannels),
            "functional_chan": int(params.functional_chan),
            "look_one_level_down": False,
        }
        # get_file_list returns the file list plus a numpy `first_files` mask
        # that downstream Suite2p code calls .sum() on — building those by hand
        # breaks tiff_to_binary.
        file_list, first_files = s2io.get_file_list(db)
        # Suite2p scans the full directory; restrict to only the user-selected
        # files so that other TIFFs in the same folder (e.g. different-FOV
        # acquisitions with mismatched dimensions) are not included.
        selected = {str(p.resolve()) for p in tif_paths}
        keep = np.array(
            [str(Path(f).resolve()) in selected for f in file_list], dtype=bool
        )
        if keep.any():
            file_list = [f for f, k in zip(file_list, keep, strict=True) if k]
            first_files = first_files[keep]
            # Ensure the first kept file in each folder is still marked True so
            # frames_per_folder is sized correctly inside tiff_to_binary.
            seen_folders: set[str] = set()
            for i, f in enumerate(file_list):
                folder = str(Path(f).parent)
                if folder not in seen_folders:
                    first_files[i] = True
                    seen_folders.add(folder)
        db["file_list"] = file_list
        db["first_files"] = first_files

        defaults = suite2p.default_settings()
        settings = {
            **defaults,
            "fs": float(params.fs),
            "tau": float(params.tau),
            "extraction": {
                **defaults["extraction"],
                "neuropil_coefficient": float(params.neuropil_coefficient),
                "batch_size": int(params.batch_size),
            },
            "dcnv_preprocess": {
                "baseline": params.baseline,
                "win_baseline": float(params.win_baseline),
                "sig_baseline": float(params.sig_baseline),
                "prctile_baseline": float(params.prctile_baseline),
            },
        }

        device, device_label = select_torch_device()
        logger.info("Suite2p pipeline using %s (device=%s)", device_label, device)
        progress(f"Running suite2p on {device_label}", 0.05)
        if getattr(device, "type", None) == "cpu":
            from neuroseq.gpu import torch_gpu_status

            _, gpu_msg = torch_gpu_status()
            logger.warning("Suite2p on CPU. %s", gpu_msg.replace("\n", " "))

        def convert_to_binary() -> dict[str, Any]:
            dbs = s2io.init_dbs(db)
            plane_db = dbs[0]
            with contextlib.ExitStack() as stack:
                files = [stack.enter_context(open(plane_db["reg_file"], "wb"))]
                files_chan2 = []
                if params.nchannels >= 2:
                    files_chan2 = [
                        stack.enter_context(open(plane_db["reg_file_chan2"], "wb"))
                    ]
                dbs = s2io.tiff_to_binary(dbs, settings, files, files_chan2)
            return dbs[0]

        progress("Converting TIFF to binary", 0.1)
        plane_db = convert_to_binary()
        Ly, Lx, nframes = (
            int(plane_db["Ly"]),
            int(plane_db["Lx"]),
            int(plane_db["nframes"]),
        )
        logger.info("Suite2p binary written: %d frames %dx%d", nframes, Ly, Lx)

        if masks is not None and masks.shape != (Ly, Lx):
            raise ValueError(
                f"masks shape {masks.shape} does not match TIFF shape ({Ly}, {Lx})"
            )

        # Registration motion-corrects the binary in place, so it must be writable.
        writable: dict[str, Any] = (
            {"n_frames": nframes, "write": True} if register else {}
        )

        def open_binaries() -> tuple[Any, Any]:
            f_bin = s2io.BinaryFile(
                Ly=Ly, Lx=Lx, filename=plane_db["reg_file"], **writable
            )
            f_bin_chan2 = None
            if params.nchannels >= 2:
                f_bin_chan2 = s2io.BinaryFile(
                    Ly=Ly, Lx=Lx, filename=plane_db["reg_file_chan2"], **writable
                )
            return f_bin, f_bin_chan2

        f_bin, f_bin_chan2 = open_binaries()

        registration: dict[str, Any] | None = None
        if register:
            import suite2p.registration as s2reg

            ref = None
            if reference_image is not None:
                if np.shape(reference_image) == (Ly, Lx):
                    ref = np.clip(
                        np.rint(np.asarray(reference_image, dtype=np.float64)),
                        np.iinfo(np.int16).min,
                        np.iinfo(np.int16).max,
                    ).astype(np.int16)
                else:
                    logger.warning(
                        "Reference image %s does not match the movie (%d, %d); "
                        "registering to the movie's own reference",
                        np.shape(reference_image),
                        Ly,
                        Lx,
                    )
            reg_settings = dict(settings["registration"])
            # Non-rigid registration needs more than one block across the frame
            # (Suite2p fails on a single one); small frames are registered rigidly.
            if min(Ly, Lx) <= max(reg_settings.get("block_size", (128, 128))):
                reg_settings["nonrigid"] = False
            progress(f"Motion-correcting with Suite2p ({device_label})", 0.2)
            try:
                reg_outputs = s2reg.registration_wrapper(
                    f_bin,
                    f_reg_chan2=f_bin_chan2,
                    refImg=ref,
                    settings=reg_settings,
                    device=device,
                )
            except Exception as exc:
                if getattr(device, "type", None) == "cpu":
                    raise
                # Registration shifts the binary in place, so frames a failed GPU
                # run already shifted must not be shifted again: rewrite the
                # binary from the TIFFs before retrying on the CPU.
                import torch

                logger.warning(
                    "Suite2p registration on %s failed (%s: %s); re-reading the "
                    "movie and registering on CPU.",
                    device_label,
                    type(exc).__name__,
                    exc,
                )
                for binary in (f_bin, f_bin_chan2):
                    if binary is not None:
                        binary.close()
                plane_db = convert_to_binary()
                f_bin, f_bin_chan2 = open_binaries()
                device, device_label = torch.device("cpu"), "CPU (GPU fallback)"
                progress(f"Motion-correcting with Suite2p ({device_label})", 0.2)
                reg_outputs = s2reg.registration_wrapper(
                    f_bin,
                    f_reg_chan2=f_bin_chan2,
                    refImg=ref,
                    settings=reg_settings,
                    device=device,
                )
            shifts = np.hypot(
                np.asarray(reg_outputs["yoff"], dtype=np.float64),
                np.asarray(reg_outputs["xoff"], dtype=np.float64),
            )
            registration = {
                "reference": "provided" if ref is not None else "movie",
                "max_shift_px": float(shifts.max()) if shifts.size else 0.0,
            }

        progress("Computing mean projection", 0.3)
        mean_image = f_bin.data.mean(axis=0).astype(np.float32)

        if masks is not None:
            progress("Building Suite2p stat from Cellpose masks", 0.4)
            stat = _masks_to_stat(masks, Ly, Lx)
            masks_out = np.asarray(masks)
        else:
            progress(f"Detecting ROIs with Suite2p ({device_label})", 0.4)
            _new_settings, stat, _redcell = s2detect.detection_wrapper(
                f_bin,
                diameter=[float(params.diameter), float(params.diameter)],
                tau=float(params.tau),
                fs=float(params.fs),
                yrange=[0, Ly],
                xrange=[0, Lx],
                settings=defaults["detection"],
                classifier_path=s2cls.builtin_classfile,
                device=device,
            )
            masks_out = _stat_to_masks(stat, Ly, Lx)

        progress(f"Extracting fluorescence traces ({device_label})", 0.5)
        (F, Fneu, F_chan2, Fneu_chan2), device, device_label = _run_with_cpu_fallback(
            lambda dev: s2ext.extraction_wrapper(
                stat,
                f_bin,
                f_reg_chan2=f_bin_chan2,
                settings=settings["extraction"],
                device=dev,
            ),
            device,
            device_label,
        )

        extra: dict[str, Any] = {"compute_device": device_label}
        if registration is not None:
            extra["registration"] = registration
        if masks is None:
            extra["diameter"] = params.diameter
        if params.nchannels >= 2:
            extra["F_chan2"] = F_chan2
            extra["Fneu_chan2"] = Fneu_chan2

        if traces_only:
            progress("Done", 1.0)
            return TifPipelineResult(
                F=np.asarray(F),
                Fneu=np.asarray(Fneu),
                spks=np.zeros(np.shape(F), dtype=np.float32),
                stat=stat,
                iscell=np.column_stack([np.ones(len(stat)), np.ones(len(stat))]),
                ops={**settings, **plane_db},
                mean_image=mean_image,
                masks=masks_out,
                extra=extra,
            )

        progress("Computing per-cell SNR/skew/std", 0.7)
        try:
            from scipy.stats import skew as scipy_skew
        except ImportError:  # scipy is a hard dep; defensive only
            scipy_skew = None

        dF = F - settings["extraction"]["neuropil_coefficient"] * Fneu
        diff_var = np.diff(dF, axis=1).var(axis=1)
        dF_var = dF.var(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            snr = 1 - 0.5 * np.where(dF_var > 0, diff_var / dF_var, 0.0)
        sk = scipy_skew(dF, axis=1) if scipy_skew is not None else np.zeros(len(stat))
        sd = dF.std(axis=1)
        for k, s in enumerate(stat):
            s["snr"] = float(snr[k])
            s["skew"] = float(sk[k])
            s["std"] = float(sd[k])

        progress(f"Baseline correction + OASIS deconvolution ({device_label})", 0.8)
        dF_preproc, device, device_label = _run_with_cpu_fallback(
            lambda dev: s2ext.preprocess(
                F=dF.copy(),
                fs=settings["fs"],
                batch_size=settings["extraction"]["batch_size"],
                device=dev,
                **settings["dcnv_preprocess"],
            ),
            device,
            device_label,
        )
        spks = s2ext.oasis(
            F=dF_preproc,
            batch_size=settings["extraction"]["batch_size"],
            tau=settings["tau"],
            fs=settings["fs"],
        )

        progress("Classifying ROIs", 0.95)
        iscell = s2cls.classify(stat=stat, classfile=s2cls.builtin_classfile)
        if masks is not None:
            # All ROIs come from Cellpose — accept them all.
            iscell[:, 0] = 1

        extra["compute_device"] = device_label
        progress("Done", 1.0)

        return TifPipelineResult(
            F=np.asarray(F),
            Fneu=np.asarray(Fneu),
            spks=np.asarray(spks),
            stat=stat,
            iscell=np.asarray(iscell),
            ops={**settings, **plane_db},
            mean_image=mean_image,
            masks=masks_out,
            extra=extra,
        )
    finally:
        # Suite2p caches can be tens of GB — never leave them behind.
        with contextlib.suppress(OSError):
            shutil.rmtree(tmp_root, ignore_errors=True)
        # Defensive: ensure tempdir is gone even on Windows-style file locks.
        if os.path.exists(tmp_root):
            logger.warning("Suite2p tempdir %s could not be removed", tmp_root)
