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
"""

from __future__ import annotations

import copy
import json
import logging
import threading
from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from neuroseq.background_jobs import SimulationCancelledError
from neuroseq.core.binding import Binding
from neuroseq.core.calibration import DRIVE_UNIT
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
from neuroseq.core.network import BaseNetwork
from neuroseq.core.network import NetworkState
from neuroseq.core.network import NeuralNetwork
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.core.runs import Readout
from neuroseq.core.runs import RunHandle
from neuroseq.core.runs import SynchronousExecutor
from neuroseq.core.runs import TaskExecutor
from neuroseq.core.structure import NetworkStructure
from neuroseq.core.substrates import ArchivePayload
from neuroseq.core.substrates import LegacyNetwork
from neuroseq.core.substrates import register_substrate
from neuroseq.data import Experiment
from neuroseq.data import SpikeData
from neuroseq.data import TraceData
from neuroseq.substrates.python_model.loading import accepts_progress
from neuroseq.substrates.python_model.loading import params_flat
from neuroseq.substrates.python_model.loading import resolve

if TYPE_CHECKING:
    from neuroseq.project import Project

KIND = "python_model"
VERSION = "1"
logger = logging.getLogger(__name__)

_CANCELLED = object()


@dataclass
class PythonRunPlan:
    stims_dict: dict[str, dict[str, Any]]
    seconds: float
    t0_s: float


class PythonModelNetwork(PortCalibrations, BaseNetwork):
    substrate = KIND
    adapter_version = VERSION
    #: Texts of the workspace's background job while it runs a block.
    job_texts = {
        "preparing": "Simulating...",
        "running": "Simulating...",
        "failure_title": "External Simulation error",
        "failure_prefix": "Could not run external simulation:",
    }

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
        self._executor = executor or SynchronousExecutor()
        #: Seconds run so far; the clock of models without their own.
        self.time_run_s = 0.0
        #: Drive -> native per stims_dict key; uncalibrated drive passes through.
        self.port_calibration: dict[str, ChannelCalibration] = {}
        self.uncalibrated_drive = ChannelCalibration(
            InputModality.CURRENT, DRIVE_UNIT, 1.0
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

    def params_flat(self) -> dict[str, object]:
        return params_flat(self.params)

    def set_executor(self, executor: TaskExecutor) -> None:
        self._executor = executor

    def migrate(self, project: Project) -> None:
        """Let the simulator adjust a just-loaded project (ELiSe kinetics)."""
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

    def clock_s(self) -> float:
        if self._keeps_state():
            return float(self.simulator.simulated_time_seconds)
        return float(self.time_run_s)

    def input_extension(self) -> str:
        """Stim arrays are tiled (repeated) to the run's end, as before."""
        return "tile"

    def neurons(self) -> NeuronRegistry:
        count = getattr(self.simulator, "neuron_count", None)
        n = int(count()) if callable(count) else 0
        if n == 0 and self.stim_arrays:
            n = max(int(stim.values.shape[1]) for stim in self.stim_arrays.values())
        return NeuronRegistry.range(n, KIND)

    def default_binding(self) -> Binding:
        return Binding.identity(len(self.neurons()))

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
    def _port_of(self, stim: StimArrayLike) -> str | None:
        return stim.name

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
        clock = self.clock_s()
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
                    "array": (self.native_values(stim.name, stim) or (stim.values, ""))[
                        0
                    ]
                    if stim.units == DRIVE_UNIT
                    else stim.values,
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
        cancel_event = threading.Event()
        handle = RunHandle(canceller=cancel_event.set)
        handle._running()
        params = self.params_flat()
        with_progress = accepts_progress(simulate)

        def task(report: Callable[[float], None]) -> object:
            def progress(fraction: float) -> None:
                if cancel_event.is_set():
                    raise SimulationCancelledError("user cancelled")
                report(float(fraction))

            try:
                if with_progress:
                    return simulate(
                        plan.stims_dict, plan.seconds, params=params, progress=progress
                    )
                return simulate(plan.stims_dict, plan.seconds, params=params)
            except SimulationCancelledError:
                return _CANCELLED

        def on_done(result: object) -> None:
            if result is _CANCELLED:
                handle._cancelled()
                return
            if not isinstance(result, Experiment):
                handle._fail(
                    f"simulate() returned {type(result).__name__}, not an Experiment."
                )
                return
            self.time_run_s += plan.seconds
            handle._finish(self._readout(result, plan.t0_s))

        self._executor.run(
            task, on_done=on_done, on_failed=handle._fail, cancel=cancel_event.set
        )
        return handle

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


def _json_default(value: object) -> object:
    """numpy scalars/arrays in parameters as plain JSON values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value).__name__} is not JSON serialisable")


def default_name(source: str) -> str:
    if source.startswith("neuroseq:"):
        return f"Python model ({source.split(':', 1)[1]})"
    return f"Python model ({source.rsplit('/', 1)[-1]})"


class PythonModelAdapter:
    kind = KIND
    display_name = "Python model"
    version = VERSION
    max_per_project: int | None = None
    SCHEMA = 1

    def read_v2_archive(
        self,
        zf: Any,
        metadata: Mapping[str, Any],
        entries: list[dict],
        report: Any = None,
        **_options: Any,
    ) -> list[LegacyNetwork]:
        """A version-2 archive's external simulate function as a network
        (before the refactor it took precedence over the Brian2 model)."""
        source = metadata.get("external_simulate_path")
        if not source:
            return []
        network = self.create(
            {"source": source, "params": metadata.get("external_simulate_params", {})},
            name=default_name(str(source)),
        )
        return [LegacyNetwork(network, activate=True)]

    def write_v2_archive(
        self,
        network: PythonModelNetwork,
        zf: Any,
        metadata: dict[str, Any],
        include_state: bool,
    ) -> None:
        """The version-2 keys, so an older NeuroSeq still finds the model
        (remove after one release of schema 3)."""
        metadata["external_simulate_path"] = network.source
        if network.params:
            metadata["external_simulate_params"] = network.params

    def default_config(self) -> dict[str, Any]:
        return {"source": "", "params": {}}

    def create(
        self, config: Mapping[str, Any], *, name: str, network_id: str | None = None
    ) -> PythonModelNetwork:
        return PythonModelNetwork(
            str(config["source"]),
            config.get("params") or {},
            name=name,
            network_id=network_id,
        )

    def to_archive(
        self, network: NeuralNetwork, *, include_state: bool = True
    ) -> ArchivePayload:
        assert isinstance(network, PythonModelNetwork)
        manifest = {
            "kind": KIND,
            "adapter_version": VERSION,
            "schema": self.SCHEMA,
            "source": network.source,
            "time_run_s": network.time_run_s,
            "ports": network.port_calibration_dict(),
        }
        params = json.dumps(network.params, default=_json_default).encode()
        return ArchivePayload(manifest, {"params.json": params})

    def from_archive(
        self,
        payload: ArchivePayload,
        *,
        network_id: str,
        name: str,
        report: Callable[[int], None] | None = None,
    ) -> PythonModelNetwork:
        params = json.loads(payload.blobs.get("params.json", b"{}").decode())
        network = PythonModelNetwork(
            str(payload.manifest["source"]), params, network_id=network_id, name=name
        )
        network.time_run_s = float(payload.manifest.get("time_run_s", 0.0))
        network.load_port_calibration(payload.manifest.get("ports", {}))
        return network


ADAPTER = PythonModelAdapter()
register_substrate(ADAPTER)


def add_python_model_network(
    project: Project,
    source: str,
    params: Mapping[str, Mapping[str, Any]] | None = None,
    name: str | None = None,
    *,
    activate: bool = False,
) -> PythonModelNetwork:
    """``project.new_network("python_model", ...)``, typed; named after its
    source by default."""
    network = project.new_network(
        KIND,
        {"source": source, "params": params or {}},
        name=name or default_name(source),
        activate=activate,
    )
    assert isinstance(network, PythonModelNetwork)
    return network


def python_model_network(project: Project) -> PythonModelNetwork | None:
    """The project's (first) Python-model network, if any."""
    for network in project.networks.values():
        if isinstance(network, PythonModelNetwork):
            return network
    return None


def require_python_model_network(project: Project) -> PythonModelNetwork:
    """The project's (first) Python-model network; ValueError if none."""
    network = python_model_network(project)
    if network is None:
        raise ValueError("The project has no Python model.")
    return network
