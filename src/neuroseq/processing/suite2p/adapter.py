"""Suite2p as a processing plugin: the TRACE_EXTRACTOR of imaging movies.

Imports Suite2p output folders (importer.py) and runs Suite2p's
registration/extraction/deconvolution on raw TIFF stacks (pipeline.py),
with its import dialog in gui/.
"""

from __future__ import annotations

from neuroseq.core.processing import ProcessingRole

KEY = "suite2p"


class Suite2pAdapter:
    key = KEY
    display_name = "Suite2p"
    version = "1"
    roles = frozenset({ProcessingRole.TRACE_EXTRACTOR})


ADAPTER = Suite2pAdapter()
