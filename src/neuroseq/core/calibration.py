"""Arbitrary units (a.u.) to native units, per network input."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from numpy.typing import NDArray

from neuroseq.core.capabilities import InputModality
from neuroseq.core.capabilities import modality_for_stim_type
from neuroseq.core.neurons import NeuronId

#: StimArray.units of a portable array: values in arbitrary units (a.u.),
#: which each network turns into its native units through its calibration
#: (any range and sign: a negative current is a negative value).
ARBITRARY_UNIT = "a.u."
#: Earlier names of ARBITRARY_UNIT, read from older project files.
LEGACY_ARBITRARY_UNITS = frozenset({"drive"})


def normalized_unit(units: Any) -> Any:
    """``units`` with a legacy name of the arbitrary unit replaced."""
    if isinstance(units, str) and units in LEGACY_ARBITRARY_UNITS:
        return ARBITRARY_UNIT
    return units


#: (modality, port). Port None means "any input of this modality". Ports
#: matter because one network can have several inputs of one modality with
#: different native units (simulator: one port per TimedArray name).
InputKey = tuple[InputModality, str | None]


@dataclass(frozen=True)
class ChannelCalibration:
    modality: InputModality
    native_unit: str
    gain: float
    offset: float = 0.0
    native_min: float | None = None
    native_max: float | None = None

    def to_native(self, values: ArrayLike) -> NDArray[np.float32]:
        return (self.offset + self.gain * np.asarray(values, dtype=np.float64)).astype(
            np.float32
        )

    def from_native(self, native: ArrayLike) -> NDArray[np.float32]:
        if self.gain == 0:
            raise ValueError("A calibration with gain 0 cannot be inverted.")
        return (
            (np.asarray(native, dtype=np.float64) - self.offset) / self.gain
        ).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "modality": str(self.modality),
            "native_unit": self.native_unit,
            "gain": self.gain,
            "offset": self.offset,
            "native_min": self.native_min,
            "native_max": self.native_max,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ChannelCalibration:
        return cls(
            InputModality(payload["modality"]),
            str(payload["native_unit"]),
            float(payload["gain"]),
            float(payload.get("offset", 0.0)),
            payload.get("native_min"),
            payload.get("native_max"),
        )


def _key_to_str(key: InputKey) -> str:
    return f"{key[0]}|{key[1] or ''}"


def _key_from_str(text: str) -> InputKey:
    modality, _, port = text.partition("|")
    return InputModality(modality), (port or None)


@dataclass(frozen=True)
class Calibration:
    defaults: Mapping[InputKey, ChannelCalibration] = field(default_factory=dict)
    per_neuron: Mapping[tuple[InputKey, NeuronId], ChannelCalibration] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "defaults", MappingProxyType(dict(self.defaults)))
        object.__setattr__(self, "per_neuron", MappingProxyType(dict(self.per_neuron)))

    def __hash__(self) -> int:
        return hash((tuple(self.defaults.items()), tuple(self.per_neuron.items())))

    def lookup(
        self,
        modality: InputModality,
        port: str | None,
        neuron_id: NeuronId | None = None,
    ) -> ChannelCalibration | None:
        """Most specific calibration: port+neuron, port, neuron, modality."""
        candidates: list[tuple[InputKey, NeuronId | None]] = []
        if port is not None:
            candidates += [((modality, port), neuron_id), ((modality, port), None)]
        candidates += [((modality, None), neuron_id), ((modality, None), None)]
        for key, neuron in candidates:
            if neuron is not None:
                found = self.per_neuron.get((key, neuron))
            else:
                found = self.defaults.get(key)
            if found is not None:
                return found
        return None

    def with_default(
        self, key: InputKey, calibration: ChannelCalibration
    ) -> Calibration:
        return Calibration({**self.defaults, key: calibration}, self.per_neuron)

    def with_neuron(
        self, key: InputKey, neuron_id: NeuronId, calibration: ChannelCalibration
    ) -> Calibration:
        return Calibration(
            self.defaults, {**self.per_neuron, (key, neuron_id): calibration}
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "defaults": {_key_to_str(k): c.to_dict() for k, c in self.defaults.items()},
            "per_neuron": {
                f"{_key_to_str(k)}|{int(n)}": c.to_dict()
                for (k, n), c in self.per_neuron.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Calibration:
        defaults = {
            _key_from_str(k): ChannelCalibration.from_dict(c)
            for k, c in payload.get("defaults", {}).items()
        }
        per_neuron = {}
        for text, c in payload.get("per_neuron", {}).items():
            key_text, _, neuron = text.rpartition("|")
            per_neuron[(_key_from_str(key_text), NeuronId(int(neuron)))] = (
                ChannelCalibration.from_dict(c)
            )
        return cls(defaults, per_neuron)


class PortCalibrations:
    """Mixin for networks whose inputs are named ports (one per stim array
    name: simulator TimedArrays, Python-model stims_dict keys).

    ``port_calibration`` maps a port to its ChannelCalibration (saved with
    the network). An a.u. (portable) array on an uncalibrated port uses
    ``uncalibrated_arbitrary``: None makes compiling report the port; a
    ChannelCalibration passes it through that way. ``stim_arrays`` are the
    project's arrays by name (``set_stim_arrays``): a port's modality and
    units come from the array of its name.
    """

    port_calibration: dict[str, ChannelCalibration]
    uncalibrated_arbitrary: ChannelCalibration | None = None
    stim_arrays: Mapping[str, Any] = MappingProxyType({})

    def set_stim_arrays(self, arrays: Mapping[str, Any]) -> None:
        """The project's stim arrays (it passes them when the network is
        added, when they change, after loading and before a run)."""
        self.stim_arrays = arrays

    def consumes(self, port: str) -> bool:
        """Whether the network reads the input array named ``port``
        (default: every array; override when it reads only some)."""
        return True

    def set_port_calibration(self, port: str, calibration: ChannelCalibration) -> None:
        self.port_calibration[port] = calibration

    def port_native_unit(self, port: str, stim: Any) -> str:
        """The native unit the port feeds into the substrate."""
        if stim.units != ARBITRARY_UNIT:
            return str(stim.units)
        calibration = self.port_calibration.get(port)
        if calibration is not None:
            return calibration.native_unit
        if self.uncalibrated_arbitrary is not None:
            return self.uncalibrated_arbitrary.native_unit
        return ARBITRARY_UNIT

    def calibration_for_ports(self, ports: Mapping[str, Any]) -> Calibration:
        """Calibration covering ``ports`` (name -> stim array)."""
        calibration = Calibration()
        for port, stim in ports.items():
            modality = modality_for_stim_type(int(stim.stim_type))
            stored = self.port_calibration.get(port)
            if stim.units != ARBITRARY_UNIT:
                # A native array: identity in its own units (not portable).
                cal = ChannelCalibration(modality, str(stim.units), 1.0)
            elif stored is not None:
                cal = ChannelCalibration(
                    modality,
                    stored.native_unit,
                    stored.gain,
                    stored.offset,
                    stored.native_min,
                    stored.native_max,
                )
            elif self.uncalibrated_arbitrary is not None:
                cal = ChannelCalibration(
                    modality,
                    self.uncalibrated_arbitrary.native_unit,
                    self.uncalibrated_arbitrary.gain,
                )
            else:
                continue
            calibration = calibration.with_default((modality, port), cal)
        return calibration

    def native_values(
        self, port: str, stim: Any
    ) -> tuple[NDArray[np.float32], str] | None:
        """(values, unit) the substrate receives for ``stim`` on ``port``;
        None for an a.u. array on an uncalibrated port."""
        values = np.asarray(stim.values, dtype=np.float32)
        if stim.units != ARBITRARY_UNIT:
            return values, str(stim.units)
        calibration = self.port_calibration.get(port) or self.uncalibrated_arbitrary
        if calibration is None:
            return None
        return calibration.to_native(values), calibration.native_unit

    def port_calibration_dict(self) -> dict[str, Any]:
        return {port: cal.to_dict() for port, cal in self.port_calibration.items()}

    def load_port_calibration(self, payload: Mapping[str, Any]) -> None:
        self.port_calibration = {
            str(port): ChannelCalibration.from_dict(cal)
            for port, cal in payload.items()
        }
