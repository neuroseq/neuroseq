"""Template role: how a network is saved and loaded (Qt-free).

The manifest (JSON) holds the kind, schema, config, port calibration and
clock; arrays go into blobs. Bump SCHEMA when the layout changes and keep
reading the older ones (``migrate``, ``read_state``), so saved projects stay
readable: schema 2 renamed the clock "clock_s" to "clock_head_s".
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np

from neuroseq.core.substrates import ArchivePayload
from neuroseq.substrates.template import KIND

SCHEMA = 2
STATE_BLOB = "state.npz"
CHECKPOINTS_BLOB = "checkpoints.npz"


def _npz(arrays: dict[str, np.ndarray]) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)  # type: ignore[arg-type]  # numpy stub: **kwds
    return buffer.getvalue()


def _arrays(blob: bytes) -> dict[str, np.ndarray]:
    with np.load(io.BytesIO(blob)) as loaded:
        return {key: loaded[key] for key in loaded.files}


def to_payload(network: Any, *, include_state: bool) -> ArchivePayload:
    manifest: dict[str, Any] = {
        "kind": KIND,
        "schema": SCHEMA,
        "config": network.config.to_dict(),
        "ports": network.port_calibration_dict(),
        "clock_head_s": network.clock_head_s() if include_state else 0.0,
        "checkpoints": list(network.checkpoints()) if include_state else [],
    }
    blobs: dict[str, bytes] = {}
    if include_state:
        state = network.state_arrays()
        blobs[STATE_BLOB] = _npz(state)
        saved = network.saved_checkpoints()
        if saved:
            blobs[CHECKPOINTS_BLOB] = _npz(
                {
                    f"{index}_{key}": value
                    for index, name in enumerate(network.checkpoints())
                    for key, value in saved[name].items()
                }
            )
    return ArchivePayload(manifest, blobs)


def migrate(manifest: dict[str, Any]) -> dict[str, Any]:
    """A manifest of an older schema, brought to SCHEMA."""
    if int(manifest.get("schema", 1)) < 2 and "clock_s" in manifest:
        manifest["clock_head_s"] = manifest.pop("clock_s")
    manifest["schema"] = SCHEMA
    return manifest


def _current_keys(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """State arrays saved before schema 2 call the clock "clock_s"."""
    if "clock_s" in arrays and "clock_head_s" not in arrays:
        arrays["clock_head_s"] = arrays.pop("clock_s")
    return arrays


def read_state(payload: ArchivePayload) -> tuple[dict, dict[str, dict]]:
    """(state arrays, checkpoints) saved in ``payload`` (empty if none)."""
    state = (
        _current_keys(_arrays(payload.blobs[STATE_BLOB]))
        if STATE_BLOB in payload.blobs
        else {}
    )
    checkpoints: dict[str, dict] = {}
    if CHECKPOINTS_BLOB in payload.blobs:
        arrays = _arrays(payload.blobs[CHECKPOINTS_BLOB])
        for index, name in enumerate(payload.manifest.get("checkpoints", [])):
            prefix = f"{index}_"
            checkpoints[str(name)] = _current_keys(
                {
                    key[len(prefix) :]: value
                    for key, value in arrays.items()
                    if key.startswith(prefix)
                }
            )
    return state, checkpoints
