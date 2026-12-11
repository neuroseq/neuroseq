"""Cellpose as a processing plugin: the SEGMENTER of fields of view.

Reads Cellpose segmentations (and images) into a neuroseq.segmentation.
Segmentation, runs Cellpose on a field-of-view image (importer.py) and
offers the import dialog (gui/).
"""

from __future__ import annotations

from typing import Any

from neuroseq.core.processing import BaseProcessingPlugin
from neuroseq.core.processing import ProcessingRole

KEY = "cellpose"


class CellposeAdapter(BaseProcessingPlugin):
    key = KEY
    display_name = "Cellpose"
    version = "1"
    roles = frozenset({ProcessingRole.SEGMENTER})

    def read_segmentation(self, path: Any) -> Any:
        """The label masks of a segmentation file (Cellpose _seg.npy, ...)."""
        from neuroseq.processing.cellpose.importer import read_segmentation_file

        return read_segmentation_file(path)

    def segmentation_background(self, path: Any) -> Any:
        """The image a segmentation file was made on, if it can be found."""
        from neuroseq.processing.cellpose.importer import (
            _load_seg_file_background_image,
        )

        return _load_seg_file_background_image(path)

    def segmentation_from_masks(
        self, masks: Any, background: Any, image_path: Any, *, segmentation_path=None
    ) -> Any:
        from neuroseq.processing.cellpose.importer import segmentation_from_masks

        return segmentation_from_masks(
            masks, background, image_path, segmentation_path=segmentation_path
        )

    def load_image(self, path: Any) -> Any:
        """A field-of-view image (PNG, or the mean of a TIFF stack) as an
        array; None when it cannot be read."""
        from neuroseq.processing.cellpose.importer import load_background_image

        return load_background_image(path)


ADAPTER = CellposeAdapter()
