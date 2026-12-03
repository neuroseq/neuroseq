from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image
from PIL import ImageSequence

from neuroseq.data import SpikeData
from neuroseq.data import TraceData
from neuroseq.image_scaling import scale_to_uint8
from neuroseq.segmentation import AreasOfInterestConfig
from neuroseq.segmentation import Segmentation
from neuroseq.segmentation import clone_aoi_config
from neuroseq.utils import neuron_indices_to_colors

logger = logging.getLogger(__name__)


def load_background_image(image_path: Path) -> np.ndarray | None:
    """Best-effort reload of the raw (uncolored) image at `image_path`.

    Used to backfill `CellposeImportResult.background_image` for projects
    saved before that field existed, so a "Show segmentation" toggle has a
    genuine raw background to fall back to instead of always showing the
    colored overlay - the same fallback `CellPoseImporter.restore_from_result`
    already relies on. Returns `None` if the file no longer exists or fails
    to load, rather than raising.
    """
    if not image_path.exists():
        return None
    importer = CellPoseImporter()
    try:
        importer.load_image_file(image_path)
    except ValueError:
        return None
    return importer.image_data


def _load_suite2p_segmentation(stat_data: np.ndarray, stat_path: Path) -> np.ndarray:
    # experimental support - not rigourously tested or tested in our tests.
    """Load suite2p stat.npy format and convert to segmentation mask."""
    # Check if this looks like suite2p stat.npy format
    if not (stat_data.dtype == object and len(stat_data) > 0):
        raise ValueError(
            "Array of dict format not supported for segmentation (not suite2p)"
        )

    first_roi = stat_data[0]
    if not isinstance(first_roi, dict) or "ypix" not in first_roi:
        raise ValueError(
            "Array of dict format not supported for segmentation (not suite2p)"
        )

    # Look for corresponding iscell.npy file
    iscell_path = stat_path.parent / "iscell.npy"
    if not iscell_path.exists():
        raise ValueError(
            "Suite2p stat.npy detected but iscell.npy not found in same directory"
        )

    iscell_data = np.load(iscell_path)
    if iscell_data.shape[0] != len(stat_data):
        raise ValueError("Mismatch between stat.npy and iscell.npy lengths")

    # Determine image dimensions from ROI coordinates
    all_ypix = []
    all_xpix = []
    for roi in stat_data:
        all_ypix.extend(roi["ypix"])
        all_xpix.extend(roi["xpix"])

    image_height = max(all_ypix) + 1
    image_width = max(all_xpix) + 1

    # Create segmentation mask
    seg_mask = np.zeros((image_height, image_width), dtype=np.int32)
    cell_id = 1  # Start with 1-based IDs; background stays 0

    for i, roi in enumerate(stat_data):
        # Only include cells that are marked as real (iscell == 1)
        if iscell_data[i, 0] == 1:
            ypix = roi["ypix"]
            xpix = roi["xpix"]
            seg_mask[ypix, xpix] = cell_id
            cell_id += 1

    n_cells = cell_id
    n_total_rois = len(stat_data)
    n_real_cells = np.sum(iscell_data[:, 0] == 1)

    logger.info(
        "Loaded suite2p segmentation: %s, %d cells from %d ROIs (%d real)",
        seg_mask.shape,
        n_cells,
        n_total_rois,
        n_real_cells,
    )

    return seg_mask


def read_segmentation_file(path: Path) -> np.ndarray:
    """Load a raw label image from CSV or NPY.

    Accepts a Cellpose ``_seg.npy`` dict (its ``masks``), a Suite2p
    ``stat.npy`` (with ``iscell.npy`` beside it) or a plain numeric array.
    Labels are returned as stored (0 background, cells from 1); no shift.
    """
    if path.suffix.lower() != ".npy":
        return np.loadtxt(path, delimiter=",", dtype=np.int32)

    loaded = np.load(path, allow_pickle=True)

    # cellpose dict format
    if isinstance(loaded, np.ndarray) and loaded.dtype == object:
        if loaded.ndim == 0:
            dict_data = loaded.item()
            if isinstance(dict_data, dict) and "masks" in dict_data:
                return np.asarray(dict_data["masks"], dtype=np.int32)
            raise ValueError(f"Could not find 'masks' key in {path}")

        # suite2p stat.npy format
        return _load_suite2p_segmentation(loaded, path)

    # plain numeric array
    return np.asarray(loaded, dtype=np.int32)


class CellPoseImporter:
    """Handles loading and processing of Cellpose segmentation data."""

    def __init__(self) -> None:
        self.logger = logging.getLogger(__name__)
        self.image_data: np.ndarray | None = None
        self.segmentation_data: np.ndarray | None = None
        self.overlay_image: np.ndarray | None = None
        self.trace_data: TraceData | None = None
        self.spike_data: SpikeData | None = None
        self._neuron_ids: np.ndarray | None = None
        self._neuron_colors: np.ndarray | None = None
        self._original_cellpose_ids: np.ndarray | None = None
        self._csv_background_zero = False

    def load_image_file(
        self,
        filename: str | Path,
    ) -> None:
        """load PNG or TIFF image file. TIFF stacks use mean projection."""
        path = Path(filename)
        suffix = path.suffix.lower()
        try:
            with Image.open(path) as pil_image:
                if suffix in {".tif", ".tiff"}:
                    self.image_data = self._load_tiff_with_strategy(pil_image)
                else:
                    self.image_data = self._pil_to_rgb_array(pil_image)

            self.logger.info("Loaded image data: %s", self.image_data.shape)
        except Exception as exc:
            self.logger.exception("Error loading image file")
            raise ValueError(f"Could not load {filename}: {exc}") from exc

    @staticmethod
    def _pil_to_rgb_array(image: Image.Image) -> np.ndarray:
        """Return RGB numpy array for a PIL image."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        return np.array(image)

    def _load_tiff_with_strategy(self, image: Image.Image) -> np.ndarray:
        """Project a TIFF stack with mean projection, then normalize to display range."""
        frames = []
        all_8bit = True
        for frame in ImageSequence.Iterator(image):
            all_8bit = all_8bit and np.asarray(frame).dtype == np.uint8
            frames.append(self._frame_to_rgb_float(frame))

        if not frames:
            raise ValueError("TIF file contains no frames")

        first_shape = frames[0].shape
        for i, frame in enumerate(frames):
            if frame.shape != first_shape:
                raise ValueError(
                    f"Frame {i} has shape {frame.shape}, expected {first_shape}"
                )

        frame_stack = np.stack(frames, axis=0)
        result = np.mean(frame_stack, axis=0)
        if all_8bit:
            # Already on the 0-255 display scale, kept as a PNG is (and as
            # brightness_contrast.to_8bit keeps it), so a brightness window chosen
            # on it applies to the same values.
            return np.clip(np.rint(result), 0, 255).astype(np.uint8)
        return self._scale_float_image_to_uint8(result)

    def _frame_to_rgb_float(self, frame: Image.Image) -> np.ndarray:
        """Return frame data as float32 RGB array preserving raw intensities."""
        raw_array = np.asarray(frame)
        array = raw_array.astype(np.float32)

        if array.ndim == 2:
            array = array[:, :, np.newaxis]

        channels = array.shape[2]
        if channels == 1:
            array = np.repeat(array, 3, axis=2)
        elif channels == 2:
            array = np.concatenate([array, array[:, :, :1]], axis=2)
        elif channels > 3:
            array = array[:, :, :3]

        return array

    @staticmethod
    def _scale_float_image_to_uint8(image_array: np.ndarray) -> np.ndarray:
        """Scale a float RGB array onto uint8, ignoring the most extreme pixels so
        a few hot pixels do not darken the whole image (see image_scaling)."""
        return scale_to_uint8(image_array)

    def load_segmentation_file(self, filename: str | Path) -> None:
        """Load segmentation file saved as CSV or NPY."""
        path = Path(filename)
        try:
            if path.suffix.lower() == ".csv":
                segmentation = self._read_csv_segmentation(path)
                segmentation = self._validate_csv_segmentation(segmentation)
                self.segmentation_data = self._shift_to_zero_based(segmentation)
                self._csv_background_zero = False

                unique_ids = np.unique(self.segmentation_data)
                self._original_cellpose_ids = unique_ids[unique_ids >= 0]

                self.logger.info(
                    "Loaded CSV segmentation: %s (shifted to 0-based IDs, background is -1)",
                    self.segmentation_data.shape,
                )
            else:
                segmentation = read_segmentation_file(path)
                segmentation = self._validate_segmentation(segmentation)
                self.segmentation_data = self._shift_to_zero_based(segmentation)
                self._csv_background_zero = False

                unique_ids = np.unique(self.segmentation_data)
                self._original_cellpose_ids = unique_ids[unique_ids >= 0]

                self.logger.info(
                    "Loaded segmentation from %s: %s (shifted to 0-based IDs, background is -1)",
                    path.suffix.lower(),
                    self.segmentation_data.shape,
                )
        except Exception as exc:
            self.logger.exception("Error loading segmentation file")
            raise ValueError(f"Could not load {filename}: {exc}") from exc

    def set_trace_data(self, trace_data: TraceData) -> None:
        self._validate_trace_data(trace_data)
        self.trace_data = trace_data

    def set_spike_data(self, spike_data: SpikeData) -> None:
        self._validate_spike_data(spike_data)
        self.spike_data = spike_data

    def validate_dimensions(self) -> None:
        """check if image and segmentation dimensions match."""
        if self.image_data is None or self.segmentation_data is None:
            raise ValueError("Both image and segmentation data must be loaded first")

        if (
            self.image_data.shape[0] != self.segmentation_data.shape[0]
            or self.image_data.shape[1] != self.segmentation_data.shape[1]
        ):  # Sometimes this error occurs but then reselecting the right file would get
            # "The truth value of an array with more than one element is ambigous ... Use a.any() or a.all()
            # it is a bit tricky to manage and avoid stale state without confusing the user this wya, therefore we wipe

            raise ValueError(
                f"Image dimensions {self.image_data.shape[:2]} do not match "
                f"segmentation dimensions {self.segmentation_data.shape}"
            )

    def generate_overlay(self, opacity: float = 0.5) -> None:
        """Generate color overlay image using neuron colormap.

        Opacity parameter exists to make tests more certain/easier. There were issues with different color transforms/
        implementations, so doing it this way lets us test colors exactly for an exact match between the legend and the
        overlay itself.

        Args:
            opacity: Opacity for cell overlays (0.0 = transparent, 1.0 = full opacity)
        """
        if self.image_data is None or self.segmentation_data is None:
            raise ValueError("Both image and segmentation data must be loaded first")

        self._refresh_neuron_colors()

        if self._neuron_ids is not None and self._neuron_colors is not None:
            self.overlay_image = self.image_data.copy().astype(np.float32)

            for i, seg_id in enumerate(self._neuron_ids):
                mask = self.segmentation_data == seg_id
                cell_color = self._neuron_colors[i].astype(np.float32)
                self.overlay_image[mask] = (1 - opacity) * self.image_data[
                    mask
                ] + opacity * cell_color

            self.overlay_image = self.overlay_image.astype(np.uint8)
        else:
            self.overlay_image = self.image_data.copy()
            self._neuron_ids = None
            self._neuron_colors = None

    def get_info(self) -> dict[str, Any]:
        """Get information about loaded data."""
        if self.image_data is None or self.segmentation_data is None:
            return {}

        unique_ids = np.unique(self.segmentation_data)
        if self._csv_background_zero:
            n_background = np.sum(self.segmentation_data == 0)
            n_neurons = len(unique_ids[unique_ids > 0])
        else:
            n_background = np.sum(self.segmentation_data < 0)
            n_neurons = len(unique_ids[unique_ids >= 0])

        info = {
            "image_shape": self.image_data.shape,
            "segmentation_shape": self.segmentation_data.shape,
            "unique_ids": list(unique_ids),
            "background_pixels": n_background,
            "n_neurons": n_neurons,
        }

        if n_neurons > 0:
            if self._csv_background_zero:
                info["neuron_id_range"] = (
                    unique_ids[unique_ids > 0].min(),
                    unique_ids[unique_ids > 0].max(),
                )
            else:
                info["neuron_id_range"] = (
                    unique_ids[unique_ids >= 0].min(),
                    unique_ids[unique_ids >= 0].max(),
                )
        if self.trace_data is not None:
            info["trace_neurons"] = self.trace_data.traces.shape[0]
            info["trace_timepoints"] = self.trace_data.traces.shape[1]
        if self.spike_data is not None:
            info["spike_events"] = self.spike_data.spike_indices.shape[0]

        return info

    def get_legend_data(self) -> list[tuple[int, tuple[int, int, int]]]:
        """Get legend data with cell ID and RGB color tuples."""
        if self.segmentation_data is None:
            return []

        if self._neuron_ids is None or self._neuron_colors is None:
            return []

        legend_data: list[tuple[int, tuple[int, int, int]]] = []
        for seg_id, color in zip(self._neuron_ids, self._neuron_colors, strict=True):
            rgb = (int(color[0]), int(color[1]), int(color[2]))
            legend_data.append((int(seg_id), rgb))

        return legend_data

    def create_result(
        self,
        image_path: Path,
        stimulus_to_roi: dict[int, int] | None = None,
        *,
        mapping_strategy: str = "Linear",
        linear_offset: int = 0,
        aoi_config: AreasOfInterestConfig | None = None,
        segmentation_path: Path | None = None,
    ) -> Segmentation:
        """Create import result after successful processing."""
        if self.segmentation_data is None or self.overlay_image is None:
            raise ValueError("Data must be processed before creating result")

        return Segmentation(
            image_path=image_path,
            label_image=self.segmentation_data,
            overlay_image=self.overlay_image,
            trace_data=self.trace_data,
            spike_data=self.spike_data,
            roi_ids=self._original_cellpose_ids,
            stimulus_to_roi=stimulus_to_roi,
            mapping_strategy=mapping_strategy,
            linear_offset=linear_offset,
            aoi_config=clone_aoi_config(aoi_config),
            segmentation_path=segmentation_path,
            background_image=(
                None
                if self.image_data is None
                else np.array(self.image_data, copy=True)
            ),
        )

    def restore_from_result(self, result: Segmentation) -> None:
        """Restore importer state from a previously saved result."""
        self.trace_data = result.trace_data
        self.spike_data = result.spike_data
        self._original_cellpose_ids = result.roi_ids
        self.segmentation_data = (
            None
            if result.label_image is None
            else np.array(result.label_image, copy=True)
        )
        self.overlay_image = (
            None
            if result.overlay_image is None
            else np.array(result.overlay_image, copy=True)
        )

        # Attempt to reload the original image; fall back to the stored raw
        # background, then the (colored) overlay, if unavailable.
        self.image_data = None
        if result.image_path.exists():
            try:
                self.load_image_file(result.image_path)
            except ValueError:
                self.logger.warning(
                    "Could not reload original image at %s; using stored overlay instead",
                    result.image_path,
                )
        if self.image_data is None and result.background_image is not None:
            self.image_data = np.array(result.background_image, copy=True)
        if self.image_data is None and self.overlay_image is not None:
            self.image_data = np.array(self.overlay_image, copy=True)

        self._refresh_neuron_colors()

    def _compute_neuron_colors(self, neuron_indices: np.ndarray | None) -> np.ndarray:
        if neuron_indices is None or neuron_indices.size == 0:
            return np.zeros((0, 3), dtype=np.uint8)

        # neuron_indices are already 0-based, so use them directly
        colors_rgba_float = neuron_indices_to_colors(neuron_indices)
        return (colors_rgba_float[:, :3] * 255).astype(
            np.uint8
        )  # convert from decimal to RGB int8 integers

    def _refresh_neuron_colors(self) -> None:
        """Recompute neuron IDs/colors based on the current segmentation data."""
        if self.segmentation_data is None:
            self._neuron_ids = None
            self._neuron_colors = None
            return

        unique_ids = np.unique(self.segmentation_data)
        if self._csv_background_zero:
            neuron_ids = unique_ids[unique_ids > 0]
        else:
            neuron_ids = unique_ids[unique_ids >= 0]  # treat negatives as background
        if neuron_ids.size == 0:
            self._neuron_ids = None
            self._neuron_colors = None
            return

        self._neuron_ids = neuron_ids
        if self._csv_background_zero:
            color_indices = neuron_ids - neuron_ids.min()
        else:
            color_indices = neuron_ids
        self._neuron_colors = self._compute_neuron_colors(color_indices)

    @staticmethod
    def _read_csv_segmentation(path: Path) -> np.ndarray:
        return np.loadtxt(path, delimiter=",", dtype=np.int32)

    @staticmethod
    def _validate_csv_segmentation(segmentation: np.ndarray) -> np.ndarray:
        seg = np.asarray(segmentation, dtype=np.int32)
        if seg.ndim != 2:
            raise ValueError(f"Expected 2D array, got {seg.ndim}D array")
        if np.any(seg < 0):
            raise ValueError("Segmentation data contains negative values")
        if not np.isfinite(seg).all():
            raise ValueError("Segmentation data contains non-finite values")
        return seg

    @staticmethod
    def _validate_trace_data(trace_data: TraceData) -> None:
        if trace_data.traces.ndim != 2:
            raise ValueError("TraceData.traces must be 2D")
        if trace_data.traces.shape[0] == 0 or trace_data.traces.shape[1] == 0:
            raise ValueError(
                "TraceData.traces must contain at least one neuron and one timepoint"
            )
        if trace_data.dt <= 0:
            raise ValueError("TraceData.dt must be positive")

    @staticmethod
    def _validate_spike_data(spike_data: SpikeData) -> None:
        if spike_data.spike_indices.ndim != 1 or spike_data.spike_times.ndim != 1:
            raise ValueError("SpikeData arrays must be 1D")
        if spike_data.spike_indices.shape[0] != spike_data.spike_times.shape[0]:
            raise ValueError(
                "SpikeData indices and times must have matching lengths - one set of times per"
            )
        if spike_data.spike_indices.shape[0] == 0:
            raise ValueError("SpikeData must contain at least one spike data point")
        if np.any(spike_data.spike_indices < 0):
            raise ValueError("Spike indices must be non-negative")
        if np.any(spike_data.spike_times < 0):
            raise ValueError("Spike times must be non-negative")

    @staticmethod
    def _validate_segmentation(segmentation: np.ndarray) -> np.ndarray:
        seg = np.asarray(segmentation, dtype=np.int32)

        if seg.ndim != 2:
            raise ValueError(f"Expected 2D array, got {seg.ndim}D array")

        if np.any(seg < -1):
            raise ValueError(
                "Segmentation data contains values below -1 after shifting"
            )

        if not np.isfinite(seg).all():
            raise ValueError("Segmentation data contains non-finite values")

        return seg

    @staticmethod
    def _shift_to_zero_based(segmentation: np.ndarray) -> np.ndarray:
        """Convert 1-based cell IDs to 0-based, set background to -1."""
        seg = np.array(segmentation, copy=True, dtype=np.int32)
        seg[seg >= 0] -= 1
        return seg


def _load_seg_file_background_image(path: Path) -> npt.NDArray[Any] | None:
    """Best-effort: recover the image a Cellpose `_seg.npy` was segmented on.

    Cellpose sometimes embeds it directly (an "img" key); other versions
    only store a "filename" pointing at the image file on disk (e.g. a Fiji
    Z-projection saved before segmenting) -- try the embedded image first,
    then fall back to loading from that referenced path. Returns None if
    neither is available/loadable, so the caller can fall back to its own
    computed background image instead.
    """
    try:
        loaded = np.load(path, allow_pickle=True)
    except Exception:
        return None
    if not (
        isinstance(loaded, np.ndarray) and loaded.dtype == object and loaded.ndim == 0
    ):
        return None
    data = loaded.item()
    if not isinstance(data, dict):
        return None
    img = data.get("img")
    if img is not None:
        try:
            return np.asarray(img)
        except Exception:
            pass
    filename = data.get("filename")
    if filename:
        try:
            import tifffile

            return np.asarray(tifffile.imread(str(filename)))
        except Exception:
            return None
    return None


def _prepare_background_rgb(image: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Scale a 2D grayscale or 3D RGB(A) image into a uint8 (H, W, 3) array."""
    image = np.asarray(image)
    if image.ndim == 2:
        gray = CellPoseImporter._scale_float_image_to_uint8(image)
        return np.stack([gray, gray, gray], axis=-1)
    if image.ndim == 3 and image.shape[-1] >= 3:
        return CellPoseImporter._scale_float_image_to_uint8(image[..., :3])
    raise ValueError(f"Unsupported background image shape {image.shape}")


def segmentation_from_masks(
    masks: np.ndarray,
    background: np.ndarray,
    image_path: Path,
    *,
    segmentation_path: Path | None = None,
) -> Segmentation:
    """Wrap label masks (0 = background, cells 1..N) and the image they were
    drawn on as a Segmentation, with its coloured overlay."""
    importer = CellPoseImporter()
    importer.image_data = _prepare_background_rgb(background)
    importer.segmentation_data = np.asarray(masks).astype(np.int32) - 1
    unique_ids = np.unique(importer.segmentation_data)
    importer._original_cellpose_ids = unique_ids[unique_ids >= 0]
    importer.generate_overlay()
    return importer.create_result(
        image_path=image_path,
        segmentation_path=segmentation_path,
    )
