"""Template role: how a network is saved and loaded (Qt-free).

The manifest (JSON) holds the kind, adapter version, schema, config, port
calibration and clock; arrays go into blobs. Bump SCHEMA when the layout
changes and keep reading the older ones (``migrate``), so saved projects
stay readable.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np

from neuroseq.core.substrates import ArchivePayload
from neuroseq.substrates.template import KIND
from neuroseq.substrates.template import VERSION

SCHEMA = 1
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
        "adapter_version": VERSION,
        "schema": SCHEMA,
        "config": network.config.to_dict(),
        "ports": network.port_calibration_dict(),
        "clock_s": network.clock_s() if include_state else 0.0,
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
    """Manifests of older schemas, brought to SCHEMA (none yet)."""
    return manifest


def read_state(payload: ArchivePayload) -> tuple[dict, dict[str, dict]]:
    """(state arrays, checkpoints) saved in ``payload`` (empty if none)."""
    state = _arrays(payload.blobs[STATE_BLOB]) if STATE_BLOB in payload.blobs else {}
    checkpoints: dict[str, dict] = {}
    if CHECKPOINTS_BLOB in payload.blobs:
        arrays = _arrays(payload.blobs[CHECKPOINTS_BLOB])
        for index, name in enumerate(payload.manifest.get("checkpoints", [])):
            prefix = f"{index}_"
            checkpoints[str(name)] = {
                key[len(prefix) :]: value
                for key, value in arrays.items()
                if key.startswith(prefix)
            }
    return state, checkpoints
