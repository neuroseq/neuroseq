"""Template role: the network (what NeuroSeq asks of it; no I/O here).

The required description (neurons, capabilities, calibration) and the
three native steps, each delegating: compile.py builds the plan,
backend.py runs it, readout.py turns the result into datasets. Optional
members are overridden only where this network has something to say: its
clock, checkpoints (it says checkpointable), structure, describe, the
background executor, and the opt-in features it offers: named input ports
(PortCalibrations) and browsing its definition (Inspectable).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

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
from neuroseq.core.compile import CompileReport
from neuroseq.core.compile import StimArrayLike
from neuroseq.core.network import BaseNetwork
from neuroseq.core.network import NetworkState
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.core.runs import Readout
from neuroseq.core.runs import RunHandle
from neuroseq.core.runs import TaskExecutor
from neuroseq.core.structure import NetworkStructure
from neuroseq.substrates.template import KIND
from neuroseq.substrates.template import VERSION
from neuroseq.substrates.template.backend import Job
from neuroseq.substrates.template.backend import TemplateRunner
from neuroseq.substrates.template.compile import NATIVE_UNIT
from neuroseq.substrates.template.compile import SIGNS
from neuroseq.substrates.template.compile import TemplatePlan
from neuroseq.substrates.template.compile import compile_plan
from neuroseq.substrates.template.config import TemplateConfig
from neuroseq.substrates.template.readout import to_readout

#: Neurons are drawn on a line, this far apart (structure()).
SPACING_UM = 20.0


class TemplateNetwork(PortCalibrations, BaseNetwork):
    substrate = KIND
    adapter_version = VERSION
    job_texts = {"running": "Simulating the template network…"}

    def __init__(
        self,
        config: TemplateConfig | None = None,
        *,
        network_id: str | None = None,
        name: str = "Template network",
        executor: TaskExecutor | None = None,
    ) -> None:
        super().__init__(network_id=network_id, name=name)
        self.config = config or TemplateConfig()
        #: Input ports: the project's arrays this network reads (by name).
        self.stim_arrays: Mapping[str, StimArrayLike] = {}
        self.port_calibration: dict[str, ChannelCalibration] = {}
        #: An a.u. input without its own calibration: mv_per_au mV per a.u.
        self.uncalibrated_arbitrary = ChannelCalibration(
            InputModality.EXCITATORY, NATIVE_UNIT, self.config.mv_per_au
        )
        self._runner = TemplateRunner(self.config.backend, executor, self._helper_lost)
        self._clock = 0.0
        self._v, self._refractory = self._rest()
        self._checkpoints: dict[str, dict[str, np.ndarray]] = {}
        problems = self.config.problems()
        if problems:
            self._fault("; ".join(problems))

    # required description ---------------------------------------------------
    def neurons(self) -> NeuronRegistry:
        return NeuronRegistry.range(self.config.n_neurons, KIND)

    def capabilities(self) -> Capabilities:
        inputs = tuple(
            InputCapability(
                modality_for_stim_type(int(stim.stim_type)),
                self.port_native_unit(name, stim),
                port=name,
            )
            for name, stim in self.stim_arrays.items()
            if self.consumes(name)
        )
        return Capabilities(
            inputs=inputs,
            observables=(
                ObservableCapability(ObservableKind.SPIKES, "spike"),
                ObservableCapability(
                    ObservableKind.MEMBRANE_VOLTAGE,
                    "mV",
                    sample_dt_s=self.config.dt_s,
                ),
            ),
            state_continuity=StateContinuity.CONTINUOUS,
            execution_modes=frozenset({ExecutionMode.DIRECT}),
            checkpointable=True,
            simulated=True,
        )

    def calibration(self) -> Calibration:
        return self.calibration_for_ports(
            {
                name: stim
                for name, stim in self.stim_arrays.items()
                if self.consumes(name)
            }
        )

    # named input ports (PortCalibrations) ---------------------------------------
    def consumes(self, port: str) -> bool:
        stim = self.stim_arrays.get(port)
        return stim is not None and modality_for_stim_type(int(stim.stim_type)) in SIGNS

    def set_stim_arrays(self, arrays: Mapping[str, StimArrayLike]) -> None:
        self.stim_arrays = arrays

    # optional members ---------------------------------------------------------------
    def clock_s(self) -> float:
        return self._clock

    @property
    def clock_resolution_s(self) -> float:
        return self.config.dt_s

    def structure(self) -> NetworkStructure:
        n = self.config.n_neurons
        positions = np.column_stack([np.arange(n) * SPACING_UM * 1e-6, np.zeros(n)])
        return NetworkStructure(self.neurons(), positions=positions, position_unit="m")

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "config": self.config.to_dict()}

    def set_executor(self, executor: TaskExecutor) -> None:
        self._runner.set_executor(executor)

    def checkpoints(self) -> tuple[str, ...]:
        return tuple(self._checkpoints)

    def checkpoint(self, name: str) -> None:
        self._checkpoints[name] = self.state_arrays()

    def restore(self, name: str) -> None:
        self.load_state_arrays(self._checkpoints[name])

    # browsing its definition (Inspectable) ------------------------------------------
    def inspection_tree(self) -> dict[str, Any]:
        return {"config": self.config.to_dict(), "clock_s": self._clock}

    @staticmethod
    def inspection_value(value: Any) -> Any:
        return value.tolist() if isinstance(value, np.ndarray) else value

    @staticmethod
    def inspection_units(value: Any) -> str | None:
        return None

    # state ----------------------------------------------------------------------------
    def _rest(self) -> tuple[np.ndarray, np.ndarray]:
        n = self.config.n_neurons
        return np.full(n, self.config.v_rest_mv), np.zeros(n, dtype=np.int64)

    def state_arrays(self) -> dict[str, np.ndarray]:
        return {
            "v": self._v.copy(),
            "refractory_steps": self._refractory.copy(),
            "clock_s": np.array(self._clock),
        }

    def load_state_arrays(self, arrays: Mapping[str, np.ndarray]) -> None:
        self._v = np.asarray(arrays["v"], dtype=np.float64).copy()
        self._refractory = np.asarray(arrays["refractory_steps"], dtype=np.int64).copy()
        self._clock = float(arrays["clock_s"])

    def saved_checkpoints(self) -> dict[str, dict[str, np.ndarray]]:
        return dict(self._checkpoints)

    def load_checkpoints(self, saved: Mapping[str, Mapping[str, np.ndarray]]) -> None:
        self._checkpoints = {name: dict(arrays) for name, arrays in saved.items()}

    # native steps ------------------------------------------------------------------------
    def _prepare_native(self) -> RunHandle:
        problems = self.config.problems()
        if problems:
            return RunHandle.failed("; ".join(problems))
        return self._runner.start()

    def _helper_lost(self, reason: str | None) -> None:
        """The helper process ended: a crash faults the network; a stop on
        purpose (a cancelled run) leaves it to be prepared again."""
        if reason is not None:
            self._fault(reason)
        elif self.state() == NetworkState.READY:
            self._set_state(NetworkState.DEFINED)

    def _compile_native(self, request: BlockRequest) -> tuple[object, CompileReport]:
        return compile_plan(
            request,
            n_neurons=self.config.n_neurons,
            dt_s=self.config.dt_s,
            clock_s=self._clock,
            native=self._native,
        )

    def _native(self, stim: Any) -> tuple[np.ndarray, str] | None:
        if stim.units != ARBITRARY_UNIT:
            return np.asarray(stim.values), str(stim.units)
        return self.native_values(stim.name, stim)

    def _submit_native(self, block: CompiledBlock) -> RunHandle:
        plan = block.payload
        assert isinstance(plan, TemplatePlan)
        job = Job(plan, self._v, self._refractory, self._params())

        def finish(result: dict[str, Any]) -> Readout:
            self._v = np.asarray(result["v"], dtype=np.float64)
            self._refractory = np.asarray(result["refractory_steps"], dtype=np.int64)
            self._clock = plan.t0_s + plan.seconds
            return to_readout(result, t0_s=plan.t0_s, dt_s=plan.dt_s)

        return self._runner.run(job, finish)

    def _params(self) -> dict[str, Any]:
        config = self.config
        return {
            "dt_s": config.dt_s,
            "tau_m_s": config.tau_m_s,
            "v_rest_mv": config.v_rest_mv,
            "v_threshold_mv": config.v_threshold_mv,
            "v_reset_mv": config.v_reset_mv,
            "refractory_s": config.refractory_s,
        }
