"""Run a closed-loop routine's blocks on any network of the project (Qt-free).

A routine (rheobase, ...) writes a block into its input array and hands the
block's sample range to a :class:`RoutineSession`, which compiles it for the
chosen network, submits it through the project (so the readout lands in the
routine run's data group with provenance) and returns the run handle. What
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

    @property
    def network(self) -> NeuralNetwork:
        return self.project.network(self.network_id)

    def window(self, stim_name: str, start: int, stop: int) -> tuple[float, float]:
        """Protocol-time window that delivers samples ``[start, stop)``.

        An EPISODIC network runs just the block (it starts from rest); a
        CONTINUOUS one runs from its clock, so the time since its last block
        (the recovery) is part of the run."""
        dt = float(self.project.stim_arrays[stim_name].dt)
        begin, end = start * dt, stop * dt
        capabilities = self.network.capabilities()
        if capabilities.state_continuity == StateContinuity.CONTINUOUS:
            begin = min(begin, float(self.network.clock_head_s()))
        return begin, end

    def submit(
        self, stim_name: str, start: int, stop: int, *, label: str = ""
    ) -> RunHandle:
        """Compile and submit samples ``[start, stop)`` of ``stim_name``. A
        block with compile errors returns a failed handle with the report."""
        network = self.network
        self.project.pad_stim_arrays_to_neuron_count(len(network.neurons()))
        window = self.window(stim_name, start, stop)
        # Networks reading several input arrays (ports of a model) get all
        # they read; the routine's array comes first.
        others = [
            name
            for name in self.project.stim_arrays
            if name != stim_name
            and isinstance(network, PortCalibrations)
            and network.consumes(name)
        ]
        block = self.project.compile_block(
            self.network_id, window, [stim_name, *others], label
        )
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

    def start_sample(self, stim_name: str, sample: int) -> int:
        """Where the routine's first block may go: a network that keeps its
        state cannot run before its clock, so not before it."""
        if self.network.capabilities().state_continuity != StateContinuity.CONTINUOUS:
            return int(sample)
        dt = float(self.project.stim_arrays[stim_name].dt)
        clock_sample = int(np.ceil(float(self.network.clock_head_s()) / dt - 1e-9))
        return max(int(sample), clock_sample)

    def driven_groups(self, stim_name: str) -> tuple[str, ...]:
        """The network's neuron groups the input ``stim_name`` drives (empty
        when the network has no groups or does not say)."""
        if not isinstance(self.network, DrivesGroups):
            return ()
        return tuple(self.network.groups_driven_by(stim_name))

    def run_next(self, stim_name: str, seconds: float, *, label: str = "") -> RunHandle:
        """Run the next ``seconds`` of ``stim_name`` from the network's clock
        (continuous networks: a routine appends a block, then runs it)."""
        dt = float(self.project.stim_arrays[stim_name].dt)
        start = int(round(float(self.network.clock_head_s()) / dt))
        stop = start + max(1, int(round(float(seconds) / dt)))
        return self.submit(stim_name, start, stop, label=label)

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
