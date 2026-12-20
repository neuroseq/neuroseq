"""Run a closed-loop routine's blocks on any network of the project (Qt-free).

A routine (rheobase, ...) builds each block in memory and hands it to a
:class:`RoutineSession`, which delivers it from the network's clock: it
compiles it for the network, submits it through the project (so the
readout, and the input delivered, land in the routine run's data group with
provenance) and returns the run handle. The project's input arrays (the
protocol design) are never written. What
the routine measures comes from the readout, by observable kind, never from
the substrate's name.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from neuroseq.core.calibration import PortCalibrations
from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.capabilities import StateContinuity
from neuroseq.core.capabilities import modality_for_stim_type
from neuroseq.core.compile import BlockRequest
from neuroseq.core.compile import CompileIssue
from neuroseq.core.extensions import DrivesGroups
from neuroseq.core.network import NeuralNetwork
from neuroseq.core.runs import Readout
from neuroseq.core.runs import RunHandle
from neuroseq.data import SpikeData
from neuroseq.data import SynapseData
from neuroseq.data import TraceData
from neuroseq.stimulation.dynamic_input.dynamic_input_measurement import DFF_UNITS
from neuroseq.stimulation.dynamic_input.dynamic_input_measurement import (
    measure_calcium_spike_count,
)
from neuroseq.stimulation.stim import StimArray

if TYPE_CHECKING:
    from neuroseq.project import Project

#: Observables a spike-counting routine can measure from.
SPIKE_KINDS = (ObservableKind.SPIKES, ObservableKind.DECONVOLVED_SPIKES)


def spike_response_requirement(capabilities: Capabilities) -> str | None:
    """Why a network cannot serve a spike-counting routine, or None."""
    if not capabilities.controllable:
        return "The network takes no input blocks."
    if any(capabilities.observable(kind) is not None for kind in SPIKE_KINDS):
        return None
    if capabilities.observable(ObservableKind.MEMBRANE_VOLTAGE) is not None:
        return None
    return "The network reports neither spikes nor membrane voltage."


def unit_hint(network: NeuralNetwork, stim_type: int) -> str:
    """What 1 a.u. means on ``network`` for a stim array of ``stim_type``,
    e.g. "1 a.u. = 500 i_offset" (empty when the network has no calibration)."""
    modality = modality_for_stim_type(int(stim_type))
    calibration = network.calibration().lookup(modality, None)
    if calibration is None:
        return ""
    return f"1 a.u. = {calibration.gain:g} {calibration.native_unit}"


class RoutineSession:
    """One routine run on one network: every block's readout goes to ``group``."""

    def __init__(self, project: Project, network_id: str, *, group: str) -> None:
        self.project = project
        self.network_id = network_id
        self.group = group
        self.handle: RunHandle | None = None
        #: Warnings of the last compiled block (the routine logs them).
        self.warnings: list[CompileIssue] = []
        self._warned: set[str] = set()
        #: The block queue_block took, until deliver() runs it.
        self._pending: tuple[Any, np.ndarray] | None = None
        #: End of the last block delivered (episodic networks, see next_start_s).
        self._next_start_s = 0.0

    @property
    def network(self) -> NeuralNetwork:
        return self.project.network(self.network_id)

    def queue_block(self, stim: Any, block: np.ndarray) -> int:
        """Take the routine's next block (rows x channels, in ``stim``'s units
        and dt; ``stim`` is the input array the routine designs for) and
        return the sample, on the run's time axis, where it will start: the
        network's clock. deliver() runs it."""
        dt = float(stim.dt)
        self._pending = (stim, np.asarray(block, dtype=np.float32))
        return int(round(self.next_start_s() / dt))

    def next_start_s(self) -> float:
        """Where the next block goes on the run's time axis: the network's
        clock. An episodic network starts every block from rest (its clock
        may stay at 0), so its blocks follow one another in the routine's
        data group instead of replacing each other."""
        clock = float(self.network.clock_head_s())
        if self.network.capabilities().state_continuity == StateContinuity.EPISODIC:
            return max(clock, self._next_start_s)
        return clock

    def deliver(self, *, label: str = "") -> RunHandle:
        """Compile and submit the queued block from the network's clock (a
        block of its own: the project's input arrays are not changed). Other
        inputs the network reads get zeros. A block with compile errors
        returns a failed handle with the report."""
        if self._pending is None:
            raise RuntimeError("No block is queued.")
        stim, values = self._pending
        self._pending = None
        return self._submit(stim, values, label)

    def run_idle(self, stim: Any, seconds: float, *, label: str = "") -> RunHandle:
        """Run ``seconds`` with no input (e.g. to read a baseline)."""
        dt = float(stim.dt)
        rows = max(1, int(round(float(seconds) / dt)))
        width = max(1, int(np.asarray(stim.values).shape[1]))
        return self._submit(stim, np.zeros((rows, width), np.float32), label)

    def _submit(self, stim: Any, values: np.ndarray, label: str) -> RunHandle:
        network = self.network
        dt = float(stim.dt)
        width = max(values.shape[1], network.default_id_assignment().n_channels)
        if values.shape[1] < width:
            values = np.pad(values, ((0, 0), (0, width - values.shape[1])))
        arrays = [StimArray(stim.name, stim.stim_type, values, stim.units, dt)]
        # Networks reading several inputs (ports of a model) get all they
        # read; only the routine's carries the block.
        for name, other in self.project.stim_arrays.items():
            if (
                name != stim.name
                and isinstance(network, PortCalibrations)
                and network.consumes(name)
            ):
                zeros = np.zeros(
                    (
                        int(round(values.shape[0] * dt / float(other.dt))),
                        max(int(np.asarray(other.values).shape[1]), width),
                    ),
                    np.float32,
                )
                arrays.append(
                    StimArray(name, other.stim_type, zeros, other.units, other.dt)
                )
        return self.submit_inputs(arrays, label=label)

    def submit_inputs(
        self, arrays: Sequence[StimArray], *, label: str = ""
    ) -> RunHandle:
        """Deliver coordinated block-local inputs in one run.

        Each input keeps its own timestep and channel count. All inputs
        must have the same duration; omitted project inputs receive zeros.
        Designs are left untouched and actual delivery is stored by Project.
        """
        if not arrays:
            raise ValueError("A routine block needs at least one input.")
        arrays = list(arrays)
        names = [array.name for array in arrays]
        if len(set(names)) != len(names):
            raise ValueError("Routine inputs must have distinct names.")
        duration = len(arrays[0].values) * float(arrays[0].dt)
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Routine input duration must be positive and finite.")
        for array in arrays:
            if not np.isfinite(array.dt) or array.dt <= 0:
                raise ValueError("Routine input timesteps must be positive and finite.")
            if not np.isclose(
                len(array.values) * array.dt, duration, rtol=0, atol=1e-9
            ):
                raise ValueError("Routine inputs must have the same duration.")
        network = self.network
        for name, other in self.project.stim_arrays.items():
            if (
                name in names
                or not isinstance(network, PortCalibrations)
                or not network.consumes(name)
            ):
                continue
            rows = duration / float(other.dt)
            if not np.isclose(rows, round(rows), rtol=0, atol=1e-7):
                raise ValueError(f"Block duration does not align with input '{name}'.")
            arrays.append(
                StimArray(
                    name,
                    other.stim_type,
                    np.zeros((int(round(rows)), other.values.shape[1]), np.float32),
                    other.units,
                    other.dt,
                )
            )
        start = self.next_start_s()
        self._next_start_s = start + duration
        request = BlockRequest(
            tuple(arrays),
            (start, start + duration),
            network.default_id_assignment(),
            label,
            (0.0, duration),
        )
        block = self.project.compile_block(self.network_id, request)
        new = [i for i in block.report.warnings if i.code not in self._warned]
        self._warned.update(i.code for i in new)
        self.warnings = new
        if not block.report.ok:
            self.handle = RunHandle.failed(block.report.summary())
            return self.handle
        self.handle = self.project.submit_block(
            block,
            accepted_issue_codes=[i.code for i in block.report.warnings],
            group=self.group,
        )
        return self.handle

    def driven_groups(self, stim_name: str) -> tuple[str, ...]:
        """The network's neuron groups the input ``stim_name`` drives (empty
        when the network has no groups or does not say)."""
        if not isinstance(self.network, DrivesGroups):
            return ()
        return tuple(self.network.groups_driven_by(stim_name))

    def cancel(self) -> None:
        if self.handle is not None and not self.handle.finished:
            self.handle.cancel()


def observable_kind(readout: Readout, datum: Any) -> ObservableKind | None:
    """What ``datum`` of ``readout`` observes: as the readout says, else
    inferred from the data (imported recordings may not say)."""
    name = str(getattr(datum, "name", ""))
    kind = readout.kinds.get(name)
    if kind is not None:
        return ObservableKind(kind)
    if isinstance(datum, SpikeData):
        return ObservableKind.SPIKES
    if isinstance(datum, SynapseData):
        return ObservableKind.SYNAPTIC_WEIGHT
    if isinstance(datum, TraceData):
        units = (datum.units or "").strip().lower()
        if units in ("mv", "v", "volt"):
            return ObservableKind.MEMBRANE_VOLTAGE
        if units in DFF_UNITS:
            return ObservableKind.DFF
    return None


def _holds(datum: Any, neuron: int) -> bool:
    """Whether a dataset has data of ``neuron`` (a trace row, or spikes)."""
    indices = getattr(datum, "indices", None)
    if indices is None:
        indices = getattr(datum, "spike_indices", None)
    return indices is not None and bool(np.any(np.asarray(indices) == int(neuron)))


def _of_kind(
    readout: Readout,
    kinds: Sequence[ObservableKind],
    cls: type,
    neuron: int | None = None,
    groups: Sequence[str] = (),
) -> Any:
    """The dataset of one of ``kinds``. When several qualify (a model
    monitoring several groups): those observing the ``groups`` the probe
    drives come first, and among them the one holding ``neuron``."""
    found = [
        datum
        for datum in readout.datasets
        if isinstance(datum, cls) and observable_kind(readout, datum) in kinds
    ]
    if groups:
        driven = [
            datum
            for datum in found
            if readout.groups.get(str(getattr(datum, "name", ""))) in groups
        ]
        found = driven or found
    if neuron is not None:
        for datum in found:
            if _holds(datum, readout_neuron(readout, datum, neuron)):
                return datum
    return found[0] if found else None


def readout_neuron(readout: Readout, datum: Any, neuron: int) -> int:
    """``neuron`` (an index within its group) as an index of ``datum``,
    which may record only part of the group (see Readout.group_offsets)."""
    offset = readout.group_offsets.get(str(getattr(datum, "name", "")), 0)
    return int(neuron) - int(offset)


def readout_dataset(
    readout: Readout | None,
    kinds: Sequence[ObservableKind],
    cls: type,
    neuron: int | None = None,
    groups: Sequence[str] = (),
) -> Any:
    """The dataset of ``readout`` of one of ``kinds``, preferring those of
    the driven ``groups`` and the one holding ``neuron`` (None if none)."""
    return None if readout is None else _of_kind(readout, kinds, cls, neuron, groups)


def readout_observes(readout: Readout | None, kind: ObservableKind) -> bool:
    return readout is not None and any(
        observable_kind(readout, datum) == kind for datum in readout.datasets
    )


def readout_spike_count(
    readout: Readout | None,
    neuron: int,
    onset_s: float,
    window_ms: float,
    *,
    threshold_mv: float = 0.0,
    groups: Sequence[str] = (),
) -> int | None:
    """Spikes of ``neuron`` within ``window_ms`` after ``onset_s`` (protocol
    time). From spike datasets when the readout has them, else counted as
    upward threshold crossings of a membrane-voltage trace (in mV). None when
    the readout holds neither."""
    if readout is None:
        return None
    onset = float(onset_s) - float(readout.t0_s)
    spikes = _of_kind(readout, SPIKE_KINDS, SpikeData, neuron, groups)
    if spikes is not None:
        local = readout_neuron(readout, spikes, neuron)
        return measure_calcium_spike_count(spikes, local, onset, window_ms)
    trace = _of_kind(
        readout, (ObservableKind.MEMBRANE_VOLTAGE,), TraceData, neuron, groups
    )
    if trace is None:
        return None
    rows = np.flatnonzero(
        np.asarray(trace.indices) == readout_neuron(readout, trace, neuron)
    )
    if rows.size == 0:
        return None
    values = np.asarray(trace.traces[rows[0]], dtype=np.float64)
    volts = trace.units in ("V", "volt")
    threshold = threshold_mv / 1000.0 if volts else threshold_mv
    dt = float(trace.dt)
    first = max(0, int(np.floor(onset / dt)))
    last = min(values.size, int(np.ceil((onset + window_ms / 1000.0) / dt)) + 1)
    segment = values[first:last]
    above = segment >= threshold
    return int(np.count_nonzero(above[1:] & ~above[:-1]))
