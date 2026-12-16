"""A Python model (``simulate(stims_dict, simulation_time, params)``) as a network.

Optional simulator protocol (duck-typed, on the object ``get_simulator()``
returns):

- ``simulated_time_seconds`` -- the model keeps state between runs; its
  value is the network clock (otherwise the clock is the total time run so
  far, so runs are stored one after the other);
- ``observable_kinds() -> {dataset name: ObservableKind}``;
- ``migrate_network(network, project)`` -- adjust a loaded project (falls
  back to the older ``migrate_project(project)``);
- ``describe() -> dict``.

Template role: the network (see substrates/template).
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any

from neuroseq.core.backends import ExecutorBackend
from neuroseq.core.calibration import ARBITRARY_UNIT
from neuroseq.core.calibration import Calibration
from neuroseq.core.calibration import ChannelCalibration
from neuroseq.core.calibration import PortCalibrations
from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.capabilities import InputCapability
from neuroseq.core.capabilities import InputModality
from neuroseq.core.capabilities import ObservableCapability
from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.capabilities import StateContinuity
from neuroseq.core.capabilities import modality_for_stim_type
from neuroseq.core.compile import BlockRequest
from neuroseq.core.compile import CompiledBlock
from neuroseq.core.compile import CompileIssue
from neuroseq.core.compile import CompileReport
from neuroseq.core.compile import Severity
from neuroseq.core.compile import StimArrayLike
from neuroseq.core.compile import block_rows
from neuroseq.core.compile import seconds_to_samples
from neuroseq.core.network import BaseNetwork
from neuroseq.core.network import NetworkState
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.core.runs import Readout
from neuroseq.core.runs import RunHandle
from neuroseq.core.runs import SynchronousExecutor
from neuroseq.core.runs import TaskExecutor
from neuroseq.core.structure import NetworkStructure
from neuroseq.data import Experiment
from neuroseq.data import SpikeData
from neuroseq.data import TraceData
from neuroseq.substrates.python_model.loading import params_flat
from neuroseq.substrates.python_model.loading import resolve

if TYPE_CHECKING:
    from neuroseq.project import Project

from neuroseq.substrates.python_model import KIND
from neuroseq.substrates.python_model.backend import SimulateJob
from neuroseq.substrates.python_model.backend import simulate_block

logger = logging.getLogger(__name__)


def default_name(source: str) -> str:
    if source.startswith("neuroseq:"):
        return f"Python model ({source.split(':', 1)[1]})"
    return f"Python model ({source.rsplit('/', 1)[-1]})"


@dataclass
class PythonRunPlan:
    stims_dict: dict[str, dict[str, Any]]
    seconds: float
    t0_s: float


class PythonModelNetwork(PortCalibrations, BaseNetwork):
    substrate = KIND

    def __init__(
        self,
        source: str,
        params: Mapping[str, Mapping[str, Any]] | None = None,
        *,
        executor: TaskExecutor | None = None,
        network_id: str | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(
            network_id=network_id,
            name=name or default_name(source),
            state=NetworkState.READY,
        )
        self.source = source
        self.params: dict[str, dict[str, Any]] = {
            name: dict(entry)
            for name, entry in copy.deepcopy(dict(params or {})).items()
        }
        self.simulator: Any = None
        self.simulate_function: Callable[..., Any] | None = None
        self.stim_arrays: Mapping[str, StimArrayLike] = {}
        #: Runs blocks on the app's background job (set_executor).
        self._backend = ExecutorBackend(
            simulate_block, executor or SynchronousExecutor()
        )
        #: Seconds run so far; the clock of models without their own.
        self.time_run_s = 0.0
        #: a.u. -> native per stims_dict key; uncalibrated a.u. pass through.
        self.port_calibration: dict[str, ChannelCalibration] = {}
        self.uncalibrated_arbitrary = ChannelCalibration(
            InputModality.CURRENT, ARBITRARY_UNIT, 1.0
        )
        self.reload()

    # source ---------------------------------------------------------------
    def structure(self) -> NetworkStructure:
        """The simulator's own ``structure(neurons)`` when it offers one
        (optional hook), else the neurons."""
        neurons = self.neurons()
        hook = getattr(self.simulator, "structure", None)
        if callable(hook):
            reported = hook(neurons)
            if isinstance(reported, NetworkStructure):
                return reported
        return NetworkStructure(neurons)

    def reload(self) -> None:
        """(Re)resolve the source; a failure faults the network with the reason."""
        try:
            self.simulator, self.simulate_function = resolve(self.source)
        except Exception as exc:
            logger.warning("Could not load Python model %r: %s", self.source, exc)
            self.simulator, self.simulate_function = None, None
            self._fault(f"Could not load {self.source}: {exc}")
            return
        if self.state() in (NetworkState.FAULTED, NetworkState.DEFINED):
            self._set_state(NetworkState.READY)

    def _prepare_native(self) -> RunHandle:
        """Load the source again if it failed (a fault from loading clears
        once the file is fixed)."""
        if self.simulator is not None:
            return RunHandle.done()
        try:
            self.simulator, self.simulate_function = resolve(self.source)
        except Exception as exc:
            return RunHandle.failed(f"Could not load {self.source}: {exc}")
        return RunHandle.done()

    def params_flat(self) -> dict[str, object]:
        return params_flat(self.params)

    def set_executor(self, executor: TaskExecutor) -> None:
        self._backend.set_executor(executor)

    def migrate(self, project: Project) -> None:
        """Let the simulator adjust a just-loaded project (e.g. old stim units)."""
        hook = getattr(self.simulator, "migrate_network", None)
        if callable(hook):
            hook(self, project)
            return
        hook = getattr(self.simulator, "migrate_project", None)
        if callable(hook):
            hook(project)

    # descriptive API ----------------------------------------------------------
    def _keeps_state(self) -> bool:
        return self.simulator is not None and hasattr(
            self.simulator, "simulated_time_seconds"
        )

    def clock_head_s(self) -> float:
        if self._keeps_state():
            return float(self.simulator.simulated_time_seconds)
        return float(self.time_run_s)

    def neurons(self) -> NeuronRegistry:
        count = getattr(self.simulator, "neuron_count", None)
        n = int(count()) if callable(count) else 0
        if n == 0 and self.stim_arrays:
            n = max(int(stim.values.shape[1]) for stim in self.stim_arrays.values())
        return NeuronRegistry.range(n, KIND)

    def capabilities(self) -> Capabilities:
        inputs = tuple(
            InputCapability(
                modality_for_stim_type(int(stim.stim_type)),
                self.port_native_unit(name, stim),
                port=name,
            )
            for name, stim in self.stim_arrays.items()
        )
        kinds = self._declared_kinds()
        observables = tuple(
            ObservableCapability(kind, "") for kind in sorted(set(kinds.values()))
        ) or (ObservableCapability(ObservableKind.OTHER, ""),)
        return Capabilities(
            inputs=inputs,
            observables=observables,
            state_continuity=(
                StateContinuity.CONTINUOUS
                if self._keeps_state()
                else StateContinuity.EPISODIC
            ),
            execution_modes=frozenset({ExecutionMode.DIRECT}),
            simulated=True,
            # A run longer than the protocol repeats it (periodic input).
            input_extension="tile",
        )

    def _declared_kinds(self) -> dict[str, ObservableKind]:
        declared = getattr(self.simulator, "observable_kinds", None)
        if not callable(declared):
            return {}
        return {str(k): ObservableKind(v) for k, v in dict(declared()).items()}

    def calibration(self) -> Calibration:
        return self.calibration_for_ports(dict(self.stim_arrays))

    def consumes(self, stim_name: str) -> bool:
        """A Python model receives every stim array."""
        return True

    def describe(self) -> dict[str, Any]:
        extra = getattr(self.simulator, "describe", None)
        return {
            **super().describe(),
            "source": self.source,
            "params": self.params_flat(),
            **({"simulator": extra()} if callable(extra) else {}),
        }

    # compile / submit -----------------------------------------------------------
    def _compile_native(self, request: BlockRequest) -> tuple[object, CompileReport]:
        issues: list[CompileIssue] = []
        if self.simulate_function is None:
            issues.append(
                CompileIssue(
                    Severity.ERROR,
                    "model_not_loaded",
                    self.fault_message or f"{self.source} is not loaded.",
                )
            )
        start, stop = request.window_s
        dts = [float(stim.dt) for stim in request.stim_arrays]
        tolerance = min(dts) / 2 if dts else 1e-9
        clock = self.clock_head_s()
        if abs(start - clock) > tolerance:
            issues.append(
                CompileIssue(
                    Severity.ERROR,
                    "window_not_at_clock",
                    f"The block starts at {start:g} s, but the model is at "
                    f"{clock:g} s; a run continues where the last one ended.",
                )
            )
        plan = PythonRunPlan(
            stims_dict={
                stim.name: {
                    "array": _network_time(
                        (self.native_values(stim.name, stim) or (stim.values, ""))[0]
                        if stim.units == ARBITRARY_UNIT
                        else stim.values,
                        block_rows(stim, request),
                        seconds_to_samples(clock, float(stim.dt)),
                    ),
                    "dt": stim.dt,
                }
                for stim in request.stim_arrays
            },
            seconds=max(0.0, stop - start),
            t0_s=clock,
        )
        return plan, CompileReport(tuple(issues))

    def _submit_native(self, block: CompiledBlock) -> RunHandle:
        plan = block.payload
        assert isinstance(plan, PythonRunPlan)
        simulate = self.simulate_function
        assert simulate is not None
        # Taken now, on the network's thread: the run happens elsewhere.
        job = SimulateJob(simulate, plan, self.params_flat())

        def to_readout(result: object) -> Readout:
            if not isinstance(result, Experiment):
                raise TypeError(
                    f"simulate() returned {type(result).__name__}, not an Experiment."
                )
            self.time_run_s += plan.seconds
            return self._readout(result, plan.t0_s)

        return self._backend.run(job, to_readout)

    def _readout(self, experiment: Experiment, t0: float) -> Readout:
        declared = self._declared_kinds()
        kinds: dict[str, ObservableKind] = {}
        for datum in experiment.data:
            if datum.name in declared:
                kinds[datum.name] = declared[datum.name]
            elif isinstance(datum, SpikeData):
                kinds[datum.name] = ObservableKind.SPIKES
            elif isinstance(datum, TraceData) and datum.units == "mV":
                kinds[datum.name] = ObservableKind.MEMBRANE_VOLTAGE
        notes = [f"The model named its data group '{experiment.name}'."]
        return Readout(list(experiment.data), kinds, t0, notes=notes)


def _network_time(values: Any, rows: slice, lead: int) -> Any:
    """A block-local array as the simulator reads it: in network time,
    zeros before the clock (``lead`` rows), then the block."""
    import numpy as np

    block = np.asarray(values)[rows]
    if block.ndim == 1:
        block = block[:, None]
    timed = np.zeros((lead + block.shape[0], *block.shape[1:]), dtype=block.dtype)
    timed[lead:] = block
    return timed
