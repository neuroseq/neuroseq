"""The Brian2 model as a NeuralNetwork.

A project holds at most one Brian2 network (decision D6 of the
substrate-agnostic refactor). Stim arrays reach the model by NAME: every
``<name>(t, i)`` in the model's equations is an input port fed by the stim
array of that name, exactly as before the refactor.
"""

from __future__ import annotations

import io
import logging
import pickle
import re
import zipfile
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any

import brian2 as b2
import numpy as np

from neuroseq.core.backends import ExecutorBackend
from neuroseq.core.calibration import ARBITRARY_UNIT
from neuroseq.core.calibration import Calibration
from neuroseq.core.calibration import ChannelCalibration
from neuroseq.core.calibration import PortCalibrations
from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.capabilities import InputCapability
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
from neuroseq.core.neurons import NeuronEntry
from neuroseq.core.neurons import NeuronId
from neuroseq.core.neurons import NeuronLocator
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.core.runs import Readout
from neuroseq.core.runs import RunHandle
from neuroseq.core.runs import SynchronousExecutor
from neuroseq.core.runs import TaskExecutor
from neuroseq.core.structure import ConnectivitySource
from neuroseq.core.structure import NetworkStructure
from neuroseq.core.substrates import ArchivePayload
from neuroseq.core.substrates import BaseAdapter
from neuroseq.core.substrates import LegacyNetwork
from neuroseq.core.substrates import register_substrate
from neuroseq.data import SpikeData
from neuroseq.data import SynapseData
from neuroseq.data import TraceData
from neuroseq.io import append_to_zip
from neuroseq.io import load_from_zip
from neuroseq.stimulation.stim import StimArray
from neuroseq.substrates.brian2.model import B2Model
from neuroseq.substrates.brian2.runtime import apply_codegen_target
from neuroseq.substrates.brian2.runtime import init_brian2_logging

if TYPE_CHECKING:
    from neuroseq.project import Project

logger = logging.getLogger(__name__)

KIND = "brian2"
VERSION = "1"
DEFAULT_NAME = "Brian2 model"
#: The pickled simulation state of a version-2 archive.
V2_STATE_FILE = "b2_stored_state.pkl"
#: Brian2 code generation targets the settings offer.
CODEGEN_TARGETS = ("numpy", "cython")
DEFAULT_CODEGEN_TARGET = "numpy"
#: Prefix B2Model puts on its monitor data names; never part of stored names.
SIMULATION_PREFIX = "Simulation :: "
#: Synapse readouts keep the plot RAM cap: they are dense n x n x T matrices.
DEFAULT_SYNAPSE_RAM_MB = 256
LARGE_READOUT_BYTES = 500 * 1024 * 1024

_PORT_CALL = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*t\s*,\s*i\s*\)")


def strip_simulation_prefix(name: str) -> str:
    return (
        name[len(SIMULATION_PREFIX) :] if name.startswith(SIMULATION_PREFIX) else name
    )


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def referenced_ports(model: B2Model) -> set[str]:
    """Names used as ``name(t, i)`` anywhere in the model's equations."""
    texts = list(_strings(model.neurongroups)) + list(_strings(model.synapses))
    return {match.group(1) for text in texts for match in _PORT_CALL.finditer(text)}


def _note_group(readout: Readout, stored: str, monitor: Any, model: B2Model) -> None:
    """Record which neuron group a monitor's dataset observes. A monitor on
    a subgroup observes part of its target group: that group, with the
    subgroup's first index as offset (the monitor's indices are local)."""
    group = getattr(getattr(monitor, "source", None), "name", None)
    if not group:
        return
    group, offset = str(group), 0
    seen: set[str] = set()
    while group not in seen:
        seen.add(group)
        spec = model.neurongroups.get(group) or {}
        target = spec.get("target") if isinstance(spec, Mapping) else None
        if not target:
            break
        try:
            start, _stop = model._parse_subgroup_idxs(spec.get("idxs"))
        except Exception:
            break
        group, offset = str(target), offset + int(start)
    readout.groups[stored] = group
    if offset:
        readout.group_offsets[stored] = offset


@dataclass
class Brian2RunPlan:
    duration_s: float
    stim_arrays: dict[str, Any]
    t0_s: float


class Brian2Network(PortCalibrations, BaseNetwork):
    substrate = KIND
    adapter_version = VERSION
    #: Texts of the workspace's background job while it runs a block.
    job_texts = {
        "preparing": "Preparing Brian2 simulation…",
        "running": "Simulating Brian2...",
    }

    def __init__(
        self,
        model: B2Model | None = None,
        *,
        executor: TaskExecutor | None = None,
        network_id: str | None = None,
        name: str = DEFAULT_NAME,
    ) -> None:
        super().__init__(network_id=network_id, name=name, state=NetworkState.READY)
        self.model = model if model is not None else B2Model()
        #: Runs blocks on the app's background job (set_executor). The model
        #: may be replaced, so the backend reaches it through self.
        self._backend = ExecutorBackend(
            self._simulate,
            executor or SynchronousExecutor(),
            request_cancel=lambda: self.model.request_cancel(),
        )
        #: Stim arrays known to the project, for port modalities/units. Set
        #: by the project before compile/capability queries.
        self.stim_arrays: Mapping[str, StimArrayLike] = {}
        self.synapse_ram_mb = DEFAULT_SYNAPSE_RAM_MB
        #: a.u. -> native units per input port (Brian2 needs real units).
        self.port_calibration: dict[str, ChannelCalibration] = {}

    # model ----------------------------------------------------------------
    @property
    def title_hint(self) -> str:
        """The model's name, for window and tab titles."""
        return str(getattr(self.model, "name", "") or "")

    def adopt(self, other: Brian2Network) -> None:
        """Take over ``other``'s model (importing another project's model),
        with what its input arrays need: its ports' calibrations (over ours)
        and its synapse memory budget."""
        self.replace_model(other.model)
        self.port_calibration = {**self.port_calibration, **other.port_calibration}
        self.synapse_ram_mb = other.synapse_ram_mb

    def replace_model(self, model: B2Model) -> None:
        """Swap in an edited model (model editor); keeps id, name and state."""
        self.model = model
        if self.state() == NetworkState.FAULTED:
            self._set_state(NetworkState.READY)

    def set_executor(self, executor: TaskExecutor) -> None:
        self._backend.set_executor(executor)

    def has_state(self) -> bool:
        return bool(self.model.has_simulation_data())

    # descriptive API --------------------------------------------------------
    def neurons(self) -> NeuronRegistry:
        n = int(self.model.get_defined_neuron_count())
        sizes = self._group_sizes()
        entries = []
        for i in range(n):
            groups = sorted(g for g, size in sizes.items() if size > i)
            entries.append(
                NeuronEntry(
                    NeuronId(i),
                    f"N{i}",
                    NeuronLocator(KIND, {"index": i, "groups": groups}),
                )
            )
        return NeuronRegistry(entries)

    def structure(self) -> NetworkStructure:
        """Populations from the neuron groups (subgroups by their index
        range), positions when the groups define x and y, and the synapses'
        connectivity once the network has been built (a run)."""
        neurons = self.neurons()
        n = len(neurons)
        groups: dict[str, tuple[NeuronId, ...]] = {}
        for name, group in self.model.neurongroups.items():
            idxs = group.get("idxs")
            if idxs is not None:
                start, stop = int(idxs[0]), int(idxs[1])
            else:
                start, stop = 0, self._group_sizes().get(name, 0)
            groups[name] = tuple(NeuronId(i) for i in range(start, min(stop, n)))
        return NetworkStructure(
            neurons,
            positions=self._positions(n),
            position_unit="m",
            connectivity=ConnectivitySource(
                static=lambda: self._connectivity(n),
                over_time=self._synapse_dataset(),
                unit=self._synapse_variable() or "connected",
            ),
            groups=groups,
        )

    def _built_objects(self) -> list[Any]:
        return list(getattr(self.model.network, "objects", []))

    def _positions(self, n: int) -> Any:
        """(n, 2) x/y of the built neuron groups, if they define both."""
        for obj in self._built_objects():
            variables = getattr(obj, "variables", {})
            if (
                isinstance(obj, b2.NeuronGroup)
                and "x" in variables
                and "y" in variables
            ):
                x = np.asarray(obj.x[:] / b2.meter, dtype=float)
                y = np.asarray(obj.y[:] / b2.meter, dtype=float)
                if len(x) == n:
                    return np.column_stack([x, y])
        return None

    def _synapse_variable(self) -> str | None:
        for spec in self.model.monitors.values():
            if spec.get("source") in self.model.synapses and spec.get("variable"):
                return str(spec["variable"])
        return None

    def _synapse_dataset(self) -> str | None:
        """The name runs give the synapse data set (weights over time)."""
        for spec in self.model.monitors.values():
            if spec.get("source") in self.model.synapses:
                return f"{spec['source']} / {spec.get('variable', '')}"
        return None

    def _connectivity(self, n: int) -> Any:
        """Summed weights (or connection counts) of the built synapses, in
        global neuron indices; None before the network is built."""
        synapses = [o for o in self._built_objects() if isinstance(o, b2.Synapses)]
        if not synapses or n == 0:
            return None
        variable = self._synapse_variable()
        matrix = np.zeros((n, n), dtype=np.float32)
        for syn in synapses:
            i = np.asarray(syn.i[:]) + int(getattr(syn.source, "start", 0))
            j = np.asarray(syn.j[:]) + int(getattr(syn.target, "start", 0))
            if variable is not None and variable in syn.variables:
                values = np.asarray(syn.variables[variable].get_value(), dtype=float)
            else:
                values = np.ones(len(i))
            keep = (i < n) & (j < n)
            np.add.at(matrix, (i[keep], j[keep]), values[keep])
        return matrix

    def _group_sizes(self) -> dict[str, int]:
        """Sizes of the FULL neuron groups (subgroups skipped), as counted
        by B2Model.get_defined_neuron_count."""
        sizes = {}
        for name, group in self.model.neurongroups.items():
            if "idxs" in group:
                continue
            try:
                sizes[name] = int(group.get("neuronnumber", 0))
            except (TypeError, ValueError):
                continue
        return sizes

    def ports(self) -> dict[str, StimArrayLike | None]:
        return {
            port: self.stim_arrays.get(port)
            for port in sorted(referenced_ports(self.model))
        }

    def capabilities(self) -> Capabilities:
        inputs = []
        for port, stim in self.ports().items():
            if stim is None:
                continue
            inputs.append(
                InputCapability(
                    modality_for_stim_type(int(stim.stim_type)),
                    self.port_native_unit(port, stim),
                    port=port,
                )
            )
        return Capabilities(
            inputs=tuple(inputs),
            observables=tuple(self._observables()),
            state_continuity=StateContinuity.CONTINUOUS,
            time_scale=1.0,
            execution_modes=frozenset({ExecutionMode.DIRECT}),
            checkpointable=True,
            simulated=True,
        )

    def _observables(self) -> Iterable[ObservableCapability]:
        seen: set[ObservableKind] = set()
        for spec in self.model.monitors.values():
            kind = ObservableKind.OTHER
            unit = ""
            monitor_type = spec.get("type")
            source = spec.get("source")
            if monitor_type == "SpikeMonitor":
                kind, unit = ObservableKind.SPIKES, "spike"
            elif monitor_type == "StateMonitor":
                variable = str(spec.get("variable") or "")
                if source in self.model.synapses:
                    kind = ObservableKind.SYNAPTIC_WEIGHT
                elif variable.lower().startswith("v"):
                    kind, unit = ObservableKind.MEMBRANE_VOLTAGE, "mV"
                elif variable.lower().startswith("i"):
                    kind = ObservableKind.CURRENT
            if kind not in seen:
                seen.add(kind)
                yield ObservableCapability(kind, unit)

    def calibration(self) -> Calibration:
        return self.calibration_for_ports(
            {port: stim for port, stim in self.ports().items() if stim is not None}
        )

    def groups_driven_by(self, stim_name: str) -> tuple[str, ...]:
        """The neuron groups whose equations read the input ``stim_name``
        (``stim_name(t, i)``): its input channel i drives their neuron i."""
        return tuple(
            sorted(
                name
                for name, spec in self.model.neurongroups.items()
                if any(
                    match.group(1) == stim_name
                    for text in _strings(spec)
                    for match in _PORT_CALL.finditer(text)
                )
            )
        )

    def set_stim_arrays(self, arrays: Mapping[str, StimArrayLike]) -> None:
        """The project's stim arrays: port units and modalities come from them."""
        self.stim_arrays = arrays

    def consumes(self, stim_name: str) -> bool:
        """Whether the model reads the stim array ``stim_name``."""
        return stim_name in referenced_ports(self.model)

    def clock_s(self) -> float:
        return float(self.model.get_sim_time_secs())

    @property
    def clock_resolution_s(self) -> float:
        """The simulation time step: the clock may round a run's end up by
        up to one step."""
        return float(b2.defaultclock.dt / b2.second)

    def checkpoints(self) -> tuple[str, ...]:
        return tuple(self.model.checkpoints)

    def checkpoint(self, name: str) -> None:
        self.model.store(name)

    def restore(self, name: str) -> None:
        self.model.restore(name)

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            "neuron_groups": self._group_sizes(),
            "synapses": sorted(self.model.synapses),
            "monitors": sorted(self.model.monitors),
            "ports": sorted(self.ports()),
            "checkpoints": list(self.model.checkpoints),
        }

    # LLM read access ------------------------------------------------------------
    _INSPECTED_MODEL_KEYS = (
        "parameters",
        "parameter_descriptions",
        "neurongroups",
        "synapses",
        "monitors",
        "initials",
        "seed",
        "checkpoints",
        "must_be_rebuilt",
    )

    def inspection_tree(self) -> dict[str, Any]:
        """The model definition the LLM may browse (llm/read_access.py)."""
        return {key: getattr(self.model, key) for key in self._INSPECTED_MODEL_KEYS}

    def runtime_state(self) -> Any:
        """Current Brian2 network state (read only when no job is running)."""
        return self.model.network.get_states()

    @staticmethod
    def inspection_value(value: Any) -> Any:
        """Brian2 objects as plain data for browsing."""
        if isinstance(value, b2.TimedArray):
            return {"values": value.values, "dt": value.dt}
        return value

    @staticmethod
    def inspection_units(value: Any) -> str | None:
        return str(value.dim) if isinstance(value, b2.Quantity) else None

    def console_namespace(self) -> dict[str, Any]:
        return {"b2": b2, "model": self.model}

    # compile / submit -------------------------------------------------------
    def _compile_native(self, request: BlockRequest) -> tuple[object, CompileReport]:
        issues: list[CompileIssue] = []
        names = {stim.name for stim in request.stim_arrays}
        for port in sorted(referenced_ports(self.model) - names):
            issues.append(
                CompileIssue(
                    Severity.ERROR,
                    "port_without_input",
                    f"The model uses '{port}(t, i)', but there is no stim array "
                    f"named '{port}'.",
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
        estimate = self._estimated_readout_bytes(stop - start)
        if estimate > LARGE_READOUT_BYTES:
            issues.append(
                CompileIssue(
                    Severity.WARNING,
                    "large_readout",
                    f"This run records about {estimate / 2**20:.0f} MB of data.",
                )
            )
        stim_arrays: dict[str, Any] = {}
        ports = referenced_ports(self.model)
        for stim in request.stim_arrays:
            native = self.native_values(stim.name, stim)
            if native is None:
                if stim.name in ports:
                    issues.append(
                        CompileIssue(
                            Severity.ERROR,
                            "uncalibrated_input",
                            f"'{stim.name}' is in a.u., but the model's "
                            f"'{stim.name}' input has no calibration: set its "
                            "native unit and gain (Network calibration).",
                            stim.name,
                        )
                    )
                continue
            if stim.units == ARBITRARY_UNIT:
                values, unit = native
                stim = StimArray(stim.name, stim.stim_type, values, unit, stim.dt)
            stim_arrays[stim.name] = stim
        plan = Brian2RunPlan(
            duration_s=max(0.0, stop - clock),
            stim_arrays=stim_arrays,
            t0_s=clock,
        )
        return plan, CompileReport(tuple(issues))

    def _estimated_readout_bytes(self, seconds: float) -> int:
        total = 0
        for spec in self.model.monitors.values():
            if spec.get("type") != "StateMonitor":
                continue
            n = self._group_sizes().get(str(spec.get("source")), 0)
            dt = spec.get("dt")
            dt_s = float(dt / b2.second) if isinstance(dt, b2.Quantity) else 1e-4
            total += int(n * seconds / max(dt_s, 1e-9) * 4)
        return total

    def _submit_native(self, block: CompiledBlock) -> RunHandle:
        plan = block.payload
        assert isinstance(plan, Brian2RunPlan)

        def to_readout(_result: object) -> Readout:
            try:
                readout = self.harvest(plan.t0_s, self.clock_s())
            except Exception as exc:  # pragma: no cover - defensive
                raise RuntimeError(
                    f"Reading the simulation results failed: {exc}"
                ) from exc
            if self.model.cancel_requested:
                # Keep what was simulated before Cancel, as the live view did.
                readout.notes.append(f"Cancelled at {self.clock_s():g} s.")
            return readout

        return self._backend.run(plan, to_readout)

    def _simulate(
        self,
        plan: Brian2RunPlan,
        progress: Callable[[float], None],
        cancelled: Callable[[], bool],
    ) -> None:
        """Run a block; Cancel stops the model (request_cancel) and the run
        keeps what was simulated."""

        def report(
            elapsed: object, completed: object, start: object, duration: object
        ) -> None:
            progress(float(completed))  # type: ignore[arg-type]

        self.model.run_simulation(plan.duration_s, plan.stim_arrays, report)

    # readout ------------------------------------------------------------------
    def harvest(self, t0: float, t1: float) -> Readout:
        """Monitor data in [t0, t1), timed from t0, at full resolution
        (synapse matrices keep the RAM cap)."""
        readout = Readout(t0_s=t0)
        model = self.model
        if model.network is None:
            return readout
        eps = 1e-9
        for name in model.get_simulation_trace_names():
            monitor = model.trace_name_to_monitor[name]
            times = np.asarray(monitor.t / b2.second, dtype=np.float64)
            data = model.get_simulation_trace_data(name)
            if data is None:
                readout.notes.append(
                    f"'{strip_simulation_prefix(name)}' has no samples yet."
                )
                continue
            keep = np.flatnonzero((times >= t0 - eps) & (times < t1 - eps))
            if keep.size == 0:
                continue
            stored = strip_simulation_prefix(name)
            _note_group(readout, stored, monitor, model)
            readout.datasets.append(
                TraceData(
                    stored,
                    np.ascontiguousarray(data.traces[:, keep[0] : keep[-1] + 1]),
                    data.indices,
                    data.units,
                    data.dt,
                )
            )
            readout.kinds[stored] = (
                ObservableKind.MEMBRANE_VOLTAGE
                if data.units == "mV"
                else ObservableKind.OTHER
            )
        for name in model.get_simulation_spike_names():
            spikes = model.get_simulation_spike_data(name)
            if spikes is None:
                continue
            monitor = model.spike_name_to_monitor[name]
            times = np.asarray(monitor.t / b2.second, dtype=np.float64)
            in_window = (times >= t0 - eps) & (times < t1 - eps)
            stored = strip_simulation_prefix(name)
            _note_group(readout, stored, monitor, model)
            readout.datasets.append(
                SpikeData(
                    stored,
                    np.asarray(spikes.spike_indices)[in_window],
                    times[in_window] - t0,
                )
            )
            readout.kinds[stored] = ObservableKind.SPIKES
        for name in model.get_simulation_synapse_names():
            synapse = model.get_simulation_synapse_data(name, self.synapse_ram_mb)
            if synapse is None or synapse.values.size == 0:
                continue
            timestamps = np.asarray(synapse.timestamps, dtype=np.float64)
            in_window = (timestamps >= t0 - eps) & (timestamps < t1 - eps)
            stored = strip_simulation_prefix(name)
            n_full = self._synapse_samples(name)
            if n_full and timestamps.size < n_full:
                readout.notes.append(
                    f"Synapse data '{stored}' downsampled to stay within "
                    f"{self.synapse_ram_mb} MB."
                )
            readout.datasets.append(
                SynapseData(
                    stored,
                    synapse.values[:, :, in_window],
                    (timestamps[in_window] - t0).astype(np.float32),
                )
            )
            readout.kinds[stored] = ObservableKind.SYNAPTIC_WEIGHT
        return readout

    def _synapse_samples(self, name: str) -> int:
        monitor = self.model.synapse_name_to_monitor.get(name)
        return 0 if monitor is None else int(len(monitor.t))

    def history_readout(self) -> Readout:
        """Everything the monitors hold, from t = 0 (fills a new session group
        without inventing data before the current run)."""
        return self.harvest(0.0, self.clock_s())


class Brian2Adapter(BaseAdapter):
    kind = KIND
    display_name = "Brian2 model"
    #: A blank "New project" starts with an empty Brian2 model.
    in_new_projects = True
    version = VERSION
    max_per_project: int | None = 1

    # App-level settings (GuiSettings.substrate_settings["brian2"]) --------
    def on_app_start(self) -> None:
        init_brian2_logging()

    def load_settings(
        self, stored: Mapping[str, Any] | None, config: Mapping[str, Any]
    ) -> dict[str, Any]:
        """The stored settings, cleaned; config files written before the
        settings moved per substrate kept the target in "brian2_backend"."""
        values = dict(stored) if isinstance(stored, Mapping) else {}
        if "codegen_target" not in values and "brian2_backend" in config:
            values["codegen_target"] = config["brian2_backend"]
        target = values.get("codegen_target", DEFAULT_CODEGEN_TARGET)
        if target not in CODEGEN_TARGETS:
            logger.warning(
                "Invalid Brian2 backend %r in the settings; using %s.",
                target,
                DEFAULT_CODEGEN_TARGET,
            )
            target = DEFAULT_CODEGEN_TARGET
        values["codegen_target"] = target
        return values

    def apply_settings(self, values: Mapping[str, Any]) -> None:
        target = values.get("codegen_target", DEFAULT_CODEGEN_TARGET)
        apply_codegen_target(
            target if target in CODEGEN_TARGETS else DEFAULT_CODEGEN_TARGET
        )

    def default_config(self) -> dict[str, Any]:
        return {}

    def create(
        self, config: Mapping[str, Any], *, name: str, network_id: str | None = None
    ) -> Brian2Network:
        model = (
            B2Model.from_dict(dict(config["model"]), {})
            if config.get("model")
            else B2Model()
        )
        return Brian2Network(model, name=name, network_id=network_id)

    # Archive schema 3: one folder per network ----------------------------------
    #: Version of this adapter's manifest layout.
    SCHEMA = 1

    def to_archive(
        self, network: NeuralNetwork, *, include_state: bool = True
    ) -> ArchivePayload:
        """The model as "model.json" + .npy blobs (written by the project
        archive's own JSON codec), and its stored state when included."""
        assert isinstance(network, Brian2Network)
        model_dict, stored_state = self.save_v2(network, include_state)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as memory:
            append_to_zip(model_dict, "model", memory)
        with zipfile.ZipFile(buffer) as memory:
            blobs = {name: memory.read(name) for name in memory.namelist()}
        if stored_state is not None:
            blobs["stored_state.pkl"] = stored_state
        manifest = {
            "kind": KIND,
            "adapter_version": VERSION,
            "schema": self.SCHEMA,
            "has_state": stored_state is not None,
            "synapse_ram_mb": network.synapse_ram_mb,
            "ports": network.port_calibration_dict(),
        }
        return ArchivePayload(manifest, blobs)

    def from_archive(
        self,
        payload: ArchivePayload,
        *,
        network_id: str,
        name: str,
        report: Any = None,
    ) -> Brian2Network:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as memory:
            for blob_name, data in payload.blobs.items():
                if blob_name != "stored_state.pkl":
                    memory.writestr(blob_name, data)
        with zipfile.ZipFile(buffer) as memory:
            model_dict = load_from_zip("model", memory)
        state_bytes = payload.blobs.get("stored_state.pkl")
        stored_state = pickle.loads(state_bytes) if state_bytes else {}
        network = self.load_v2(
            model_dict, stored_state, report, network_id=network_id, name=name
        )
        network.synapse_ram_mb = int(
            payload.manifest.get("synapse_ram_mb", DEFAULT_SYNAPSE_RAM_MB)
        )
        network.load_port_calibration(payload.manifest.get("ports", {}))
        return network

    # Version-2 archive layout ("b2_model" + "b2_stored_state.pkl") ------------
    def read_v2_archive(
        self,
        zf: zipfile.ZipFile,
        metadata: Mapping[str, Any],
        entries: list[dict],
        report: Any = None,
        *,
        include_state: bool = True,
        require_model: bool = True,
    ) -> list[LegacyNetwork]:
        """The Brian2 network of a version-2 archive (also read from newer
        archives, which keep a version-2 copy, to import another project's
        model). ``require_model``: skip the empty model every pre-refactor
        project carried."""
        model_data = load_from_zip("b2_model", zf)
        if not model_data:
            return []
        has_state = V2_STATE_FILE in zf.namelist()
        state = (
            pickle.loads(zf.read(V2_STATE_FILE)) if has_state and include_state else {}
        )
        entry = next((e for e in entries if e.get("kind") == KIND), None)
        if (
            require_model
            and entry is None
            and not self.v2_defines_model(model_data, has_state)
        ):
            return []
        network = self.load_v2(
            model_data,
            state,
            report,
            network_id=entry.get("id") if entry else None,
            name=str(entry.get("name")) if entry else DEFAULT_NAME,
        )
        # Pre-refactor archives showed the monitors as a live "Simulation"
        # view; their data is stored once, as a normal data group.
        return [
            LegacyNetwork(
                network, store_history=entry is None and network.clock_s() > 0
            )
        ]

    def load_v2(
        self,
        model_data: dict[str, Any],
        stored_state: dict[str, Any],
        report: Any = None,
        *,
        network_id: str | None = None,
        name: str = DEFAULT_NAME,
    ) -> Brian2Network:
        model = B2Model.from_dict(model_data, stored_state, report)
        return Brian2Network(model, network_id=network_id, name=name)

    @staticmethod
    def v2_defines_model(model_data: Mapping[str, Any], has_state: bool) -> bool:
        """Whether a v2 archive's b2_model is a real model, not the empty one
        every pre-refactor project carried."""
        objects = model_data.get("objects") or {}
        return has_state or bool(objects.get("neurongroups"))

    def save_v2(
        self, network: Brian2Network, include_state: bool
    ) -> tuple[dict[str, Any], bytes | None]:
        """(b2_model dict, pickled stored state or None) as v2 archives hold them."""
        from neuroseq.utils import save_store_name

        model = network.model
        include_state = include_state and model.has_simulation_data()
        model_dict = model.to_dict(include_state)
        if not include_state:
            return model_dict, None
        model.network.store(save_store_name)
        stored_state = model.network._stored_state
        try:
            return model_dict, pickle.dumps(stored_state, protocol=4)
        finally:
            # The save checkpoint only belongs in the file; keeping it in the
            # live network would let a later copy restore this stale state.
            stored_state.pop(save_store_name, None)


ADAPTER = Brian2Adapter()
register_substrate(ADAPTER)


def add_brian2_network(
    project: Project,
    name: str = DEFAULT_NAME,
    model: B2Model | None = None,
    *,
    activate: bool = False,
) -> Brian2Network:
    """Give ``project`` its Brian2 network (at most one per project), typed.

    Same as ``project.new_network("brian2", ...)``, but also takes an already
    built ``model`` (the model editor's), which a config dict cannot carry."""
    if model is None:
        network = project.new_network(KIND, name=name, activate=activate)
        assert isinstance(network, Brian2Network)
        return network
    network = Brian2Network(model, name=name)
    project.add_network(network, activate=activate)
    return network


def brian2_network(project: Project) -> Brian2Network | None:
    """The project's Brian2 network, if it has one."""
    for network in project.networks.values():
        if isinstance(network, Brian2Network):
            return network
    return None


def require_brian2_network(project: Project) -> Brian2Network:
    """The project's Brian2 network; ValueError if it has none."""
    network = brian2_network(project)
    if network is None:
        raise ValueError("The project has no Brian2 model.")
    return network
