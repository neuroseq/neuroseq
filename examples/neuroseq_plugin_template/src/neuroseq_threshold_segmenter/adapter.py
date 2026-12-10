"""A cell segmenter as a NeuroSeq plugin (role: segmenter).

The adapter is the only thing NeuroSeq talks to. It subclasses
BaseProcessingPlugin, names its key, the name shown in the UI and the roles
it fills, and provides the members neuroseq.core.roles lists for those roles
(Segmenter: read_segmentation, segmentation_from_masks, load_image;
segmentation_background has a default on the base class).
Replace the threshold logic with calls into your own tool.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from neuroseq.core.processing import BaseProcessingPlugin
from neuroseq.core.processing import ProcessingRole
from neuroseq.segmentation import Segmentation
from neuroseq.segmentation import segmentation_from_masks


class ThresholdSegmenter(BaseProcessingPlugin):
    key = "threshold"
    display_name = "Threshold (example)"
    version = "1"
    roles = frozenset({ProcessingRole.SEGMENTER})

    # Segmenter role --------------------------------------------------------
    def read_segmentation(self, path: Any) -> np.ndarray:
        """The label masks a segmentation file holds (here: a .npy array,
        0 = background, cells 1..N)."""
        return np.load(Path(path))

    def segmentation_from_masks(
        self, masks: Any, background: Any, image_path: Any, *, segmentation_path=None
    ) -> Segmentation:
        """Masks + the image they were drawn on -> a Segmentation (NeuroSeq's
        shared builder colours the overlay)."""
        return segmentation_from_masks(
            masks, background, Path(image_path), segmentation_path=segmentation_path
        )

    def load_image(self, path: Any) -> np.ndarray | None:
        """A field-of-view image as a 2D array (stacks: their mean)."""
        from PIL import Image
        from PIL import ImageSequence

        try:
            with Image.open(Path(path)) as image:
                frames = [
                    np.asarray(frame, dtype=np.float32)
                    for frame in ImageSequence.Iterator(image)
                ]
        except OSError:
            return None
        stack = np.stack(frames)
        if stack.ndim == 4:  # RGB frames: their luminance
            stack = stack[..., :3].mean(axis=-1)
        return stack.mean(axis=0)

    # The tool itself (not part of the role contract) -------------------------
    def segment(self, image: np.ndarray, threshold: float | None = None) -> np.ndarray:
        """Label masks of the connected regions brighter than ``threshold``
        (default: mean + 1 standard deviation)."""
        from scipy import ndimage

        image = np.asarray(image, dtype=np.float32)
        if threshold is None:
            threshold = float(image.mean() + image.std())
        labels, _count = ndimage.label(image > threshold)
        return labels.astype(np.int32)


#: What NeuroSeq loads (the entry point names it).
ADAPTER = ThresholdSegmenter()
