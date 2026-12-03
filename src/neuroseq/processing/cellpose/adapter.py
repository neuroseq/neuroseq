"""Cellpose as a processing plugin: the SEGMENTER of fields of view.

Reads Cellpose segmentations (and images) into a neuroseq.segmentation.
Segmentation, runs Cellpose on a field-of-view image (importer.py) and
offers the import dialog (gui/).
"""

from __future__ import annotations

from typing import Any

from neuroseq.core.processing import ProcessingRole

KEY = "cellpose"


class CellposeAdapter:
    key = KEY
    display_name = "Cellpose"
    version = "1"
    roles = frozenset({ProcessingRole.SEGMENTER})

    def load_image(self, path: Any) -> Any:
        """A field-of-view image (PNG, or the mean of a TIFF stack) as an
        array; None when it cannot be read."""
        from neuroseq.processing.cellpose.importer import load_background_image

        return load_background_image(path)


ADAPTER = CellposeAdapter()
