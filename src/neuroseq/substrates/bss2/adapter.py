"""The BrainScaleS-2 chip as a NeuralNetwork.

The chip runs each block from a fresh state (EPISODIC), 1000x faster than
biology by default; readouts are stored in biological time. Inputs are
constant currents (``i_offset``) or virtual spike sources (synaptic
weight); one or two neurons' membrane voltage can be read per run.

The network talks to the application-level Bss2Session (one helper
process shared by all project tabs); the workspace attaches it.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import replace
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from neuroseq.core.binding import Binding
from neuroseq.core.calibration import DRIVE_UNIT
from neuroseq.core.calibration import Calibration
from neuroseq.core.calibration import ChannelCalibration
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
from neuroseq.core.compile import window_rows
from neuroseq.core.network import BaseNetwork
from neuroseq.core.network import NetworkState
from neuroseq.core.network import NeuralNetwork
from neuroseq.core.neurons import NeuronEntry
from neuroseq.core.neurons import NeuronId
from neuroseq.core.neurons import NeuronLocator
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.core.runs import Readout
from neuroseq.core.runs import RunHandle
from neuroseq.core.substrates import ArchivePayload
from neuroseq.core.substrates import register_substrate
from neuroseq.device_control import bss2_protocol as bp
from neuroseq.device_control.bss2_connection import STATE_CONNECTED

if TYPE_CHECKING:
    from neuroseq.project import Project

KIND = "bss2"
VERSION = "1"
DEFAULT_NAME = "BrainScaleS-2"
#: Drive 1 = the settings' full scale (i_offset max / spike weight).
FULL_SCALE_VALUE = 1.0
logger = logging.getLogger(__name__)

_CHANNEL_MODALITIES = (InputModality.EXCITATORY, InputModality.CURRENT)


@dataclass
class Bss2Plan:
    plan: Any
    arguments: dict[str, Any]
    settings: bp.Bss2Settings
    t0_s: float
    stim_dt: float
    label: str
    bin_trace: bool


class Bss2Network(BaseNetwork):
    substrate = KIND
    adapter_version = VERSION

    def __init__(
        self,
        settings: bp.Bss2Settings | None = None,
        *,
        network_id: str | None = None,
        name: str = DEFAULT_NAME,
    ) -> None:
        super().__init__(network_id=network_id, name=name, state=NetworkState.READY)
        #: The network's configuration (input mode, scale, speed-up, probed
        #: neuron, ...). Credentials are never part of it.
        self.settings = settings or bp.Bss2Settings()
        #: Bin the probed voltage to the stim array's time step (routines do;
        #: the chip samples ~30x finer than a block needs).
        self.bin_trace = False
        self._session: Any = None
        self._handles: dict[str, tuple[RunHandle, Bss2Plan]] = {}

    # session ------------------------------------------------------------------
    def attach_session(self, session: Any) -> None:
        """Use the application's Bss2Session (signals run_finished/run_failed/
        run_progress, ``run(request_id, arguments)``, ``state``, ``busy``)."""
        if session is self._session:
            return
        if self._session is not None:
            for signal, slot in self._session_slots():
                signal.disconnect(slot)
        self._session = session
        if session is not None:
            for signal, slot in self._session_slots():
                signal.connect(slot)

    def _session_slots(self) -> list[tuple[Any, Callable[..., None]]]:
        session = self._session
        return [
            (session.run_finished, self._on_run_finished),
            (session.run_failed, self._on_run_failed),
            (session.run_progress, self._on_run_progress),
        ]

    def unavailable(self) -> str | None:
        """Why a block cannot run now, or None."""
        if self._session is None or self._session.state != STATE_CONNECTED:
            return "Connect to BrainScaleS-2 first (Stimulation setup > BrainScaleS-2)."
        if self._handles or self._session.busy:
            return "BrainScaleS-2 is still running another delivery."
        return None

    # descriptive API ---------------------------------------------------------------
    def _native_unit(self) -> str:
        return "weight" if self.settings.input_mode == bp.INPUT_SPIKES else "i_offset"

    def _full_scale(self) -> float:
        if self.settings.input_mode == bp.INPUT_SPIKES:
            return float(self.settings.spike_weight)
        return float(self.settings.i_offset_max)

    def neurons(self) -> NeuronRegistry:
        return NeuronRegistry(
            NeuronEntry(NeuronId(i), f"N{i}", NeuronLocator(KIND, {"chip_neuron": i}))
            for i in range(int(self.settings.max_neurons))
        )

    def default_binding(self) -> Binding:
        return Binding.identity(int(self.settings.max_neurons))

    def capabilities(self) -> Capabilities:
        unit = self._native_unit()
        return Capabilities(
            inputs=tuple(InputCapability(m, unit) for m in _CHANNEL_MODALITIES),
            observables=(
                ObservableCapability(ObservableKind.SPIKES, "spike"),
                ObservableCapability(
                    ObservableKind.MEMBRANE_VOLTAGE, "a.u.", max_concurrent=1
                ),
            ),
            state_continuity=StateContinuity.EPISODIC,
            time_scale=1.0 / float(self.settings.speedup),
            execution_modes=frozenset({ExecutionMode.DIRECT}),
            typical_block_latency_s=2.0,
            notes=(
                "Inputs are constant currents or spike sources; arbitrary current "
                "waveforms are not possible.",
            ),
        )

    def calibration(self) -> Calibration:
        """Drive 1 is the full scale. Arrays in other units are taken, as
        before, as fractions of full scale (see compile)."""
        calibration = Calibration()
        unit = self._native_unit()
        for modality in _CHANNEL_MODALITIES:
            calibration = calibration.with_default(
                (modality, None), ChannelCalibration(modality, unit, self._full_scale())
            )
        return calibration

    def _port_of(self, stim: StimArrayLike) -> str | None:
        return stim.name

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "settings": self.settings.to_dict()}

    # compile / submit -----------------------------------------------------------------
    def _calibration_for_checks(self, request: BlockRequest) -> Calibration:
        """Arrays in their own units are accepted (as fractions of full
        scale, see _compile_native), so the generic native-unit check gets
        an identity per array."""
        identity = Calibration()
        for stim in request.stim_arrays:
            modality = modality_for_stim_type(int(stim.stim_type))
            identity = identity.with_default(
                (modality, stim.name),
                ChannelCalibration(modality, str(stim.units), 1.0),
            )
        return identity

    def _compile_native(self, request: BlockRequest) -> tuple[object, CompileReport]:
        issues: list[CompileIssue] = []
        usable = [
            stim
            for stim in request.stim_arrays
            if modality_for_stim_type(int(stim.stim_type)) in _CHANNEL_MODALITIES
        ]
        if not usable:
            return None, CompileReport(
                (
                    CompileIssue(
                        Severity.ERROR, "no_usable_input", "No input array to deliver."
                    ),
                )
            )
        stim = usable[0]
        if len(usable) > 1:
            issues.append(
                CompileIssue(
                    Severity.INFO,
                    "bss2_one_array",
                    f"BrainScaleS-2 runs one input array per block; using '{stim.name}'.",
                    stim.name,
                )
            )
        settings = self.settings
        if stim.units == DRIVE_UNIT:
            settings = replace(settings, value_at_max=FULL_SCALE_VALUE)
        else:
            issues.append(
                CompileIssue(
                    Severity.WARNING,
                    "native_units_as_fraction",
                    f"'{stim.name}' is in {stim.units!r}; its values are used as "
                    "fractions of full scale. Convert it to drive (0-1) to say so.",
                    stim.name,
                )
            )
        rows = window_rows(stim, request.window_s)
        values = np.asarray(stim.values)[rows]
        plan: bp.Plan
        try:
            if settings.input_mode == bp.INPUT_SPIKES:
                plan = bp.plan_spikes_from_stim(values, float(stim.dt), settings)
            else:
                plan = bp.plan_constant_current(values, float(stim.dt), settings)
            arguments = bp.build_run_arguments(plan, settings)
        except ValueError as exc:
            return None, CompileReport(
                (
                    *issues,
                    CompileIssue(Severity.ERROR, "bss2_plan", str(exc), stim.name),
                )
            )
        issues.extend(
            CompileIssue(Severity.WARNING, "bss2_mapping", str(w), stim.name)
            for w in plan.warnings
        )
        payload = Bss2Plan(
            plan=plan,
            arguments=arguments,
            settings=settings,
            t0_s=float(request.window_s[0]),
            stim_dt=float(stim.dt),
            label=request.label or stim.name,
            bin_trace=self.bin_trace,
        )
        return payload, CompileReport(tuple(issues))

    def _submit_native(self, block: CompiledBlock) -> RunHandle:
        plan = block.payload
        assert isinstance(plan, Bss2Plan)
        reason = self.unavailable()
        if reason is not None:
            return RunHandle.failed(reason)
        request_id = uuid.uuid4().hex
        handle = RunHandle(canceller=lambda: self._forget(request_id))
        if not self._session.run(request_id, plan.arguments):
            return RunHandle.failed("BrainScaleS-2 is busy or no longer connected.")
        handle._running()
        handle._report_progress(
            f"Running a {plan.plan.duration_s:g} s block on BrainScaleS-2 "
            f"({plan.plan.n_segments} segment(s))…"
        )
        self._handles[request_id] = (handle, plan)
        return handle

    def request_id_of(self, handle: RunHandle) -> str | None:
        """The helper request a running handle waits for."""
        return next(
            (rid for rid, (h, _plan) in self._handles.items() if h is handle), None
        )

    def _forget(self, request_id: str) -> None:
        """Cancel: the short hardware run is not interrupted (that would kill
        the shared helper); its result is ignored."""
        entry = self._handles.pop(request_id, None)
        if entry is not None:
            entry[0]._cancelled()

    def _on_run_progress(self, message: str) -> None:
        for handle, _plan in self._handles.values():
            handle._report_progress(message)

    def _on_run_finished(self, request_id: str, result: object) -> None:
        entry = self._handles.pop(request_id, None)
        if entry is None:
            return
        handle, plan = entry
        try:
            if not isinstance(result, dict):
                raise ValueError("The helper returned no result.")
            readback = bp.decode_run_result(
                result, plan.settings.speedup, label=f"BSS-2 {plan.label}"
            )
        except Exception as exc:
            logger.exception("Could not decode the BrainScaleS-2 readback")
            handle._fail(f"The run finished, but its data could not be read: {exc}")
            return
        datasets: list[Any] = [readback.spikes]
        kinds = {readback.spikes.name: ObservableKind.SPIKES}
        if readback.trace is not None:
            trace = readback.trace
            if plan.bin_trace:
                trace = bp.bin_average_trace(trace, plan.stim_dt)
            datasets.append(trace)
            kinds[trace.name] = ObservableKind.MEMBRANE_VOLTAGE
        notes = [str(w) for w in plan.plan.warnings]
        readout = Readout(
            datasets,
            kinds,
            plan.t0_s,
            time_scale=1.0 / float(plan.settings.speedup),
            notes=notes,
        )
        handle._finish(readout)

    def _on_run_failed(self, request_id: str, message: str) -> None:
        entry = self._handles.pop(request_id, None)
        if entry is not None:
            entry[0]._fail(message)


class Bss2Adapter:
    kind = KIND
    display_name = "BrainScaleS-2"
    version = VERSION
    max_per_project: int | None = None
    SCHEMA = 1

    def load_settings(
        self, stored: Mapping[str, Any] | None, config: Mapping[str, Any]
    ) -> dict[str, Any]:
        """The connection settings (``Bss2Settings.to_dict()``); config files
        written before the settings moved per substrate kept them in
        "bss2_settings"."""
        if isinstance(stored, Mapping):
            return dict(stored)
        legacy = config.get("bss2_settings")
        return dict(legacy) if isinstance(legacy, Mapping) else {}

    def default_config(self) -> dict[str, Any]:
        return bp.Bss2Settings().to_dict()

    def create(
        self, config: Mapping[str, Any], *, name: str, network_id: str | None = None
    ) -> Bss2Network:
        return Bss2Network(
            bp.Bss2Settings.from_dict(config), name=name, network_id=network_id
        )

    def to_archive(
        self, network: NeuralNetwork, *, include_state: bool = True
    ) -> ArchivePayload:
        assert isinstance(network, Bss2Network)
        return ArchivePayload(
            {
                "kind": KIND,
                "adapter_version": VERSION,
                "schema": self.SCHEMA,
                "settings": network.settings.to_dict(),
            }
        )

    def from_archive(
        self,
        payload: ArchivePayload,
        *,
        network_id: str,
        name: str,
        report: Callable[[int], None] | None = None,
    ) -> Bss2Network:
        return self.create(
            payload.manifest.get("settings", {}), name=name, network_id=network_id
        )


ADAPTER = Bss2Adapter()
register_substrate(ADAPTER)


def bss2_network(project: Project) -> Bss2Network | None:
    for network in project.networks.values():
        if isinstance(network, Bss2Network):
            return network
    return None


def ensure_bss2_network(
    project: Project, settings: bp.Bss2Settings | None = None
) -> Bss2Network:
    """The project's BrainScaleS-2 network, added on first use."""
    network = bss2_network(project)
    if network is None:
        added = project.new_network(
            KIND, settings.to_dict() if settings is not None else None
        )
        assert isinstance(added, Bss2Network)
        network = added
    elif settings is not None:
        network.settings = settings
    return network
