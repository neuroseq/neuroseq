"""Suite2p as a processing plugin: the TRACE_EXTRACTOR of imaging movies.

Imports Suite2p output folders (importer.py) and runs Suite2p's
registration/extraction/deconvolution on raw TIFF stacks (pipeline.py),
with its import dialog in gui/.
"""

from __future__ import annotations

from typing import Any

from neuroseq.core.processing import BaseProcessingPlugin
from neuroseq.core.processing import ProcessingRole

KEY = "suite2p"


class Suite2pAdapter(BaseProcessingPlugin):
    key = KEY
    display_name = "Suite2p"
    version = "1"
    roles = frozenset({ProcessingRole.TRACE_EXTRACTOR})
    #: Label of its block extraction method (calcium_traces).
    extraction_label = "Suite2p (motion-corrected, neuropil-corrected)"

    def extract_block(
        self,
        tif_paths: Any,
        masks: Any,
        params: Any,
        *,
        progress: Any = None,
        reference_image: Any = None,
        stim_block: Any = None,
        on_registered: Any = None,
    ) -> tuple[Any, Any, Any]:
        """(fluorescence, ΔF/F divisor, ROI labels) of a recorded block:
        Suite2p registration aligned to ``reference_image``, extraction with
        the given masks, F - neuropil coefficient x Fneu; frames lit by the
        stimulation in ``stim_block`` are interpolated; ΔF/F is relative to
        the raw F's baseline."""
        import numpy as np

        from neuroseq.importers.importer_tif import impute_contaminated_frames
        from neuroseq.importers.importer_tif import stimulation_contaminated_frames
        from neuroseq.processing.suite2p.pipeline import run_suite2p_pipeline

        result = run_suite2p_pipeline(
            tif_paths,
            masks,
            params,
            progress=progress,
            register=True,
            reference_image=reference_image,
            traces_only=True,
        )
        if on_registered is not None and "registration" in result.extra:
            on_registered(result.extra["registration"])
        raw = np.asarray(result.F, dtype=np.float64)
        fluorescence = raw - float(params.neuropil_coefficient) * np.asarray(
            result.Fneu, dtype=np.float64
        )
        if stim_block is not None:
            contaminated = stimulation_contaminated_frames(
                stim_block, float(params.fs), fluorescence.shape[1]
            )
            impute_contaminated_frames(fluorescence, contaminated)
            impute_contaminated_frames(raw, contaminated)
        # Suite2p's ROIs are the mask labels in increasing order.
        labels = np.unique(masks)
        return fluorescence, raw, labels[labels != 0]

    def deconvolve(self, traces: Any, *, tau: float, fs: float) -> Any:
        """OASIS events (ΔF/F units) of baseline-corrected traces; Suite2p's
        sliding-window baseline, meant for long recordings, is skipped."""
        from suite2p.extraction import dcnv

        return dcnv.oasis(F=traces, batch_size=200, tau=tau, fs=fs)


ADAPTER = Suite2pAdapter()
