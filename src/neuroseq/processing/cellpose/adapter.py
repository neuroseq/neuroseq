"""Cellpose as a processing plugin: the SEGMENTER of fields of view.

Reads Cellpose segmentations (and images) into a neuroseq.segmentation.
Segmentation, runs Cellpose on a field-of-view image (importer.py) and
offers the import dialog (gui/).
"""

from __future__ import annotations

from neuroseq.core.processing import ProcessingRole

KEY = "cellpose"


class CellposeAdapter:
    key = KEY
    display_name = "Cellpose"
    version = "1"
    roles = frozenset({ProcessingRole.SEGMENTER})


ADAPTER = CellposeAdapter()
