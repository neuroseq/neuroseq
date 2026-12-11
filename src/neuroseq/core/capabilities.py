"""What a network can be driven with, what can be observed, and how it behaves."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from neuroseq.core.neurons import NeuronId


class InputModality(StrEnum):
    EXCITATORY = "excitatory"
    INHIBITORY = "inhibitory"
    CURRENT = "current"
    SPIKE_SOURCE = "spike_source"


_MODALITY_BY_STIM_TYPE = {
    1: InputModality.EXCITATORY,  # StimType.Excitation
    2: InputModality.INHIBITORY,  # StimType.Inhibition
    3: InputModality.CURRENT,  # StimType.External
}


def modality_for_stim_type(stim_type: int) -> InputModality:
    """Modality of a StimType value (takes the int so core needs no stimulation import)."""
    try:
        return _MODALITY_BY_STIM_TYPE[int(stim_type)]
    except KeyError:
        raise ValueError(f"Unknown stim type {stim_type!r}") from None


class ObservableKind(StrEnum):
    MEMBRANE_VOLTAGE = "membrane_voltage"
    CURRENT = "current"
    FLUORESCENCE = "fluorescence"
    DFF = "dff"
    DECONVOLVED_SPIKES = "deconvolved_spikes"
    SPIKES = "spikes"
    SYNAPTIC_WEIGHT = "synaptic_weight"
    OTHER = "other"


class StateContinuity(StrEnum):
    CONTINUOUS = "continuous"
    EPISODIC = "episodic"


class ExecutionMode(StrEnum):
    DIRECT = "direct"
    HANDOFF = "handoff"
    NONE = "none"


def _neurons_to_list(neurons: frozenset[NeuronId] | None) -> list[int] | None:
    return None if neurons is None else sorted(int(n) for n in neurons)


def _neurons_from_list(values: Any) -> frozenset[NeuronId] | None:
    return None if values is None else frozenset(NeuronId(int(v)) for v in values)


@dataclass(frozen=True)
class InputCapability:
    modality: InputModality
    native_unit: str
    neurons: frozenset[NeuronId] | None = None
    min_pulse_s: float = 0.0
    port: str | None = None
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "modality": str(self.modality),
            "native_unit": self.native_unit,
            "neurons": _neurons_to_list(self.neurons),
            "min_pulse_s": self.min_pulse_s,
            "port": self.port,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> InputCapability:
        return cls(
            InputModality(payload["modality"]),
            str(payload["native_unit"]),
            _neurons_from_list(payload.get("neurons")),
            float(payload.get("min_pulse_s", 0.0)),
            payload.get("port"),
            tuple(payload.get("notes", ())),
        )


@dataclass(frozen=True)
class ObservableCapability:
    kind: ObservableKind
    unit: str
    neurons: frozenset[NeuronId] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": str(self.kind),
            "unit": self.unit,
            "neurons": _neurons_to_list(self.neurons),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ObservableCapability:
        return cls(
            ObservableKind(payload["kind"]),
            str(payload["unit"]),
            _neurons_from_list(payload.get("neurons")),
        )


@dataclass(frozen=True)
class Capabilities:
    inputs: tuple[InputCapability, ...] = ()
    observables: tuple[ObservableCapability, ...] = ()
    state_continuity: StateContinuity = StateContinuity.CONTINUOUS
    execution_modes: frozenset[ExecutionMode] = frozenset({ExecutionMode.DIRECT})
    notes: tuple[str, ...] = ()
    #: The network computes its responses (a model), so its data is
    #: simulated rather than delivered to or recorded from a preparation.
    simulated: bool = False
    #: The network reads arrays that are not in a.u. itself (for example as
    #: fractions of its full scale), so the generic unit check skips them.
    checks_units_itself: bool = False
    #: How the project extends input arrays for a run past their end
    #: ("pad", "tile"); None: pad continuous networks, else nothing.
    input_extension: str | None = None
    #: The step its clock moves in: a run may end up to one step late
    #: (None: not fixed).
    clock_resolution_s: float | None = None

    @property
    def runnable(self) -> bool:
        """The network can run blocks (some execution mode besides NONE)."""
        return bool(self.execution_modes - {ExecutionMode.NONE})

    @property
    def controllable(self) -> bool:
        return bool(self.inputs) and self.runnable

    def input_for(
        self, modality: InputModality, port: str | None = None
    ) -> InputCapability | None:
        """The input of ``modality`` (and ``port`` when given, else any port)."""
        for capability in self.inputs:
            if capability.modality == modality and (
                port is None or capability.port is None or capability.port == port
            ):
                return capability
        return None

    def observable(self, kind: ObservableKind) -> ObservableCapability | None:
        for capability in self.observables:
            if capability.kind == kind:
                return capability
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputs": [c.to_dict() for c in self.inputs],
            "observables": [c.to_dict() for c in self.observables],
            "state_continuity": str(self.state_continuity),
            "execution_modes": sorted(str(m) for m in self.execution_modes),
            "notes": list(self.notes),
            "simulated": self.simulated,
            "checks_units_itself": self.checks_units_itself,
            "input_extension": self.input_extension,
            "clock_resolution_s": self.clock_resolution_s,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Capabilities:
        return cls(
            tuple(InputCapability.from_dict(c) for c in payload.get("inputs", ())),
            tuple(
                ObservableCapability.from_dict(c)
                for c in payload.get("observables", ())
            ),
            StateContinuity(payload.get("state_continuity", "continuous")),
            frozenset(
                ExecutionMode(m) for m in payload.get("execution_modes", ("direct",))
            ),
            tuple(payload.get("notes", ())),
            bool(payload.get("simulated", False)),
            bool(payload.get("checks_units_itself", False)),
            payload.get("input_extension"),
            payload.get("clock_resolution_s"),
        )
