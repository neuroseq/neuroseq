"""Match the cells of two fields of view of one slice (a SAME_TISSUE link).

Cells are compared by their centroids in pixels (the biological network registry's
locators). The offset between the two FOVs comes from the caller (e.g.
ScanImage stage positions) or is estimated as the displacement most cell
pairs agree on; cells are then paired, nearest first, within a distance.
"""

from __future__ import annotations

import numpy as np

from neuroseq.core.links import NeuronMap
from neuroseq.core.neurons import NeuronId
from neuroseq.core.neurons import NeuronRegistry


def _centroids(registry: NeuronRegistry) -> tuple[list[NeuronId], np.ndarray]:
    ids, points = [], []
    for entry in registry:
        data = entry.locator.data
        if "x" in data and "y" in data:
            ids.append(entry.id)
            points.append((float(data["x"]), float(data["y"])))
    return ids, np.asarray(points, dtype=np.float64).reshape(-1, 2)


def estimate_offset(
    a: np.ndarray, b: np.ndarray, tolerance_px: float
) -> tuple[float, float]:
    """The shift d with b ≈ a + d that the most cell pairs agree on."""
    if len(a) == 0 or len(b) == 0:
        return 0.0, 0.0
    candidates = (b[None, :, :] - a[:, None, :]).reshape(-1, 2)
    best, best_count = np.zeros(2), -1
    for shift in candidates:
        moved = a + shift
        distances = np.linalg.norm(moved[:, None, :] - b[None, :, :], axis=2)
        count = int(np.count_nonzero(distances.min(axis=1) <= tolerance_px))
        if count > best_count:
            best, best_count = shift, count
    # Refine with the mean displacement of the agreeing pairs.
    moved = a + best
    distances = np.linalg.norm(moved[:, None, :] - b[None, :, :], axis=2)
    nearest = distances.argmin(axis=1)
    agree = distances[np.arange(len(a)), nearest] <= tolerance_px
    if agree.any():
        best = (b[nearest[agree]] - a[agree]).mean(axis=0)
    return float(best[0]), float(best[1])


def match_fovs(
    first: NeuronRegistry,
    second: NeuronRegistry,
    *,
    offset_px: tuple[float, float] | None = None,
    max_distance_px: float = 5.0,
) -> NeuronMap:
    """Pairs (cell of ``first``, cell of ``second``) seen in both FOVs."""
    ids_a, a = _centroids(first)
    ids_b, b = _centroids(second)
    if len(a) == 0 or len(b) == 0:
        return NeuronMap()
    shift = (
        np.asarray(offset_px, dtype=np.float64)
        if offset_px is not None
        else np.asarray(estimate_offset(a, b, max_distance_px))
    )
    distances = np.linalg.norm((a + shift)[:, None, :] - b[None, :, :], axis=2)
    pairs: list[tuple[NeuronId, NeuronId]] = []
    used_a: set[int] = set()
    used_b: set[int] = set()
    for flat in np.argsort(distances, axis=None):
        i, j = np.unravel_index(flat, distances.shape)
        if distances[i, j] > max_distance_px:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(int(i))
        used_b.add(int(j))
        pairs.append((ids_a[int(i)], ids_b[int(j)]))
    return NeuronMap(tuple(sorted(pairs)))
