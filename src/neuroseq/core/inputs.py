"""What a network delivered for one block, in its own units.

The project's input arrays are a substrate-free DESIGN (protocols, often in
a.u.); a run records what it actually delivered next to its traces and
spikes. A network reports that per block (BaseNetwork.delivered_input):
one DeliveredInput per input it used, block-local (row 0 is the block's
start), already in the network's native units.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from neuroseq.core.calibration import ARBITRARY_UNIT
from neuroseq.core.calibration import Calibration
from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import modality_for_stim_type
from neuroseq.core.id_assignment import IdAssignment


@dataclass(frozen=True)
class DeliveredInput:
    #: The input (port) it went to; the name of its InputData in the group.
    port: str
    #: Block-local values, rows x channels (float32), in ``units``.
    values: NDArray[np.float32]
    units: str
    dt: float
    #: The neuron each channel drove (None: unbound, not delivered).
    channel_neurons: tuple[int | None, ...]
    #: The design (protocol) it came from, and a hash of its delivered values.
    protocol: str = ""
    protocol_hash: str = ""
    #: Native units per design unit (1.0 when the design was already native).
    gain: float = 1.0
    #: The design's stimulus type (excitation, inhibition, external): how
    #: it is drawn.
    stim_type: int = 1

    @property
    def duration_s(self) -> float:
        return float(self.values.shape[0]) * float(self.dt)


def values_hash(values: np.ndarray) -> str:
    """Content hash of an array (dtype, shape and bytes): equal blocks
    are stored once."""
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def generic_delivered_input(
    stim_arrays: Sequence[Any],
    rows: Mapping[str, slice],
    capabilities: Capabilities,
    calibration: Calibration,
    id_assignment: IdAssignment,
) -> tuple[DeliveredInput, ...]:
    """Every array the network uses, a.u. converted through its calibration
    (an uncalibrated a.u. array stays in a.u.), channels mapped by the
    assignment. ``rows`` gives each array's block rows."""
    delivered = []
    for stim in stim_arrays:
        modality = modality_for_stim_type(int(stim.stim_type))
        port = str(stim.name)
        if capabilities.input_for(modality, port) is None:
            continue
        values = np.asarray(stim.values, dtype=np.float32)[rows[port]]
        if values.ndim == 1:
            values = values[:, None]
        units = str(stim.units)
        gain = 1.0
        if units == ARBITRARY_UNIT:
            channel = calibration.lookup(modality, port)
            if channel is not None:
                values = channel.to_native(values)
                units = channel.native_unit
                gain = float(channel.gain)
        neurons = tuple(
            None
            if id_assignment.neuron_for(c) is None
            else int(id_assignment.neuron_for(c))  # type: ignore[arg-type]
            for c in range(values.shape[1])
        )
        values = np.ascontiguousarray(values, dtype=np.float32)
        delivered.append(
            DeliveredInput(
                port,
                values,
                units,
                float(stim.dt),
                neurons,
                protocol=port,
                protocol_hash=values_hash(values),
                gain=gain,
                stim_type=int(stim.stim_type),
            )
        )
    return tuple(delivered)
