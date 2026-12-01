"""Cellpose segmentation → the slice network's neurons."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from neuroseq.core.neurons import NeuronEntry
from neuroseq.core.neurons import NeuronId
from neuroseq.core.neurons import NeuronLocator
from neuroseq.core.neurons import NeuronRegistry

if TYPE_CHECKING:
    from neuroseq.importers.importer_cellpose import CellposeImportResult

LOCATOR_KIND = "cellpose_roi"


def cellpose_neuron_count(cellpose_data: CellposeImportResult | None) -> int:
    """Neuron/stimulus-index-space count implied by ``cellpose_data`` alone.

    Before a stimulus-to-Cellpose mapping is chosen, every segmented ROI is
    assumed to become its own neuron (1:1), so the full segmentation count
    applies. Once a mapping picks a subset of ROIs to actually be neurons
    (e.g. "Custom with areas of interest"), the neuron/stimulus index space
    is the mapping's size, not the total number of segmented ROIs - the rest
    of the segmentation is only ever addressed by Cellpose id, never by
    neuron index, so counting it here would inflate every neuron-indexed
    plot (trace/stim/spike) with empty rows the mapping deliberately dropped.
    """
    if cellpose_data is None:
        return 0
    if cellpose_data.stimulus_to_cellpose_mapping is not None:
        return len(cellpose_data.stimulus_to_cellpose_mapping)
    if cellpose_data.original_cellpose_ids is not None:
        return int(np.asarray(cellpose_data.original_cellpose_ids).size)
    if cellpose_data.segmentation_array is None:
        return 0
    unique_ids = np.unique(cellpose_data.segmentation_array)
    return int(np.sum(unique_ids >= 0))


def _roi_ids(cellpose_data: CellposeImportResult, n: int) -> list[int | None]:
    """Cellpose id of each neuron index (None where nothing is mapped)."""
    from neuroseq.importers.importer_cellpose import (
        resolve_stimulus_to_cellpose_mapping,
    )

    mapping = resolve_stimulus_to_cellpose_mapping(cellpose_data)
    if mapping:
        return [
            int(mapping[i]) if mapping.get(i) is not None else None for i in range(n)
        ]
    if cellpose_data.original_cellpose_ids is not None:
        return [int(i) for i in np.asarray(cellpose_data.original_cellpose_ids)[:n]]
    if cellpose_data.segmentation_array is None:
        return [None] * n
    ids = np.unique(cellpose_data.segmentation_array)
    return [int(i) for i in ids[ids >= 0][:n]]


def _centroids(segmentation: np.ndarray | None) -> dict[int, tuple[float, float]]:
    """(x, y) pixel centroid of each positive label."""
    if segmentation is None:
        return {}
    labels = np.asarray(segmentation)
    if labels.ndim != 2 or labels.size == 0:
        return {}
    flat = labels.ravel().astype(np.int64)
    positive = flat > 0
    if not positive.any():
        return {}
    ys, xs = np.divmod(np.flatnonzero(positive), labels.shape[1])
    ids = flat[positive]
    counts = np.bincount(ids)
    sum_x = np.bincount(ids, weights=xs)
    sum_y = np.bincount(ids, weights=ys)
    present = np.flatnonzero(counts)
    return {
        int(i): (float(sum_x[i] / counts[i]), float(sum_y[i] / counts[i]))
        for i in present
    }


def registry_from_cellpose(
    cellpose_data: CellposeImportResult | None,
) -> NeuronRegistry:
    """One neuron per stimulus index; locator ``{"roi", "x", "y"}`` (the
    Cellpose id and its centroid in pixels; missing where not mapped)."""
    n = cellpose_neuron_count(cellpose_data)
    if cellpose_data is None or n == 0:
        return NeuronRegistry()
    try:
        rois = _roi_ids(cellpose_data, n)
        centroids = _centroids(cellpose_data.segmentation_array)
    except (TypeError, ValueError):
        # Incomplete segmentation (e.g. from an old archive): indices only.
        rois, centroids = [], {}
    rois += [None] * (n - len(rois))
    entries = []
    for index, roi in enumerate(rois):
        data: dict[str, object] = {"index": index}
        if roi is not None:
            data["roi"] = roi
            if roi in centroids:
                data["x"], data["y"] = centroids[roi]
        entries.append(
            NeuronEntry(
                NeuronId(index),
                f"ROI {roi if roi is not None else '?'}",
                NeuronLocator(LOCATOR_KIND, data),
            )
        )
    return NeuronRegistry(entries)
