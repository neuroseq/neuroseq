"""Drive (0 to 1) to native units, per network input."""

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
from neuroseq.core.neurons import NeuronId

#: StimArray.units of a portable array: values are drive in [0, 1].
DRIVE_UNIT = "drive"

#: (modality, port). Port None means "any input of this modality". Ports
#: matter because one network can have several inputs of one modality with
#: different native units (Brian2: one port per TimedArray name).
InputKey = tuple[InputModality, str | None]


@dataclass(frozen=True)
class ChannelCalibration:
    modality: InputModality
    native_unit: str
    gain: float
    offset: float = 0.0
    native_min: float | None = None
    native_max: float | None = None

    def to_native(self, drive: ArrayLike) -> NDArray[np.float32]:
        return (self.offset + self.gain * np.asarray(drive, dtype=np.float64)).astype(
            np.float32
        )

    def to_drive(self, native: ArrayLike) -> NDArray[np.float32]:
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
