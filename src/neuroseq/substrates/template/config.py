"""Template role: the network's settings (Qt-free).

One dataclass with defaults, a lenient reader for saved or user-given
values, and ``problems()`` listing what is invalid. Secrets (tokens,
passwords) never go here: they would be saved with the project.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: How blocks run (backend.py): in the calling thread, on the app's
#: background job, or in a separate helper process (helper/).
BACKENDS = ("inline", "executor", "helper")


@dataclass
class TemplateConfig:
    n_neurons: int = 10
    tau_m_s: float = 0.02
    v_rest_mv: float = -65.0
    v_threshold_mv: float = -50.0
    v_reset_mv: float = -65.0
    refractory_s: float = 0.002
    #: Simulation time step (also the time step of the recorded voltage).
    dt_s: float = 1e-4
    #: The drive 1 a.u. of input is, in mV (default calibration of an input).
    mv_per_au: float = 20.0
    backend: str = "executor"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> TemplateConfig:
        """Known keys of ``values`` with a usable type; defaults for the rest."""
        config = cls()
        for item in dataclasses.fields(cls):
            if item.name not in values:
                continue
            default = getattr(config, item.name)
            try:
                setattr(config, item.name, type(default)(values[item.name]))
            except (TypeError, ValueError):
                continue
        return config

    def problems(self) -> list[str]:
        found = []
        if self.n_neurons < 1:
            found.append("n_neurons must be at least 1")
        if self.tau_m_s <= 0 or self.dt_s <= 0:
            found.append("tau_m_s and dt_s must be positive")
        if self.v_threshold_mv <= self.v_reset_mv:
            found.append("v_threshold_mv must be above v_reset_mv")
        if self.refractory_s < 0:
            found.append("refractory_s must not be negative")
        if self.backend not in BACKENDS:
            found.append(f"backend must be one of {', '.join(BACKENDS)}")
        return found
