"""Template role: a block request -> the native plan + a compile report (pure).

The shared compile (BaseNetwork.compile) has already checked the window,
the channels and the units it can; this adds what only this substrate
knows. Keep it free of I/O so it is tested without the engine or Qt.

Units: an a.u. array becomes mV through its port's calibration; an array
in mV is used as it is; any other unit is refused rather than misread.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from neuroseq.core.calibration import ARBITRARY_UNIT
from neuroseq.core.capabilities import InputModality
from neuroseq.core.capabilities import modality_for_stim_type
from neuroseq.core.compile import BlockRequest
from neuroseq.core.compile import CompileIssue
from neuroseq.core.compile import CompileReport
from neuroseq.core.compile import Severity

#: The unit the engine takes its drive in.
NATIVE_UNIT = "mV"
#: Input modalities it reads, with their sign.
SIGNS = {
    InputModality.EXCITATORY: 1.0,
    InputModality.CURRENT: 1.0,
    InputModality.INHIBITORY: -1.0,
}


@dataclass(frozen=True)
class TemplatePlan:
    #: Drive per engine step and neuron (steps x neurons), in mV.
    drive_mv: np.ndarray
    t0_s: float
    dt_s: float

    @property
    def seconds(self) -> float:
        return float(self.drive_mv.shape[0]) * self.dt_s


def compile_plan(
    request: BlockRequest,
    *,
    n_neurons: int,
    dt_s: float,
    clock_head_s: float,
    native: Callable[[Any], tuple[np.ndarray, str] | None],
) -> tuple[TemplatePlan | None, CompileReport]:
    """The plan of ``request``; ``native(stim)`` gives an array's values in
    its native unit (None: an a.u. array without a calibration)."""
    issues: list[CompileIssue] = []
    start, stop = request.window_s
    if abs(start - clock_head_s) > dt_s / 2:
        issues.append(
            CompileIssue(
                Severity.ERROR,
                "window_not_at_clock",
                f"The block starts at {start:g} s, but the network is at "
                f"{clock_head_s:g} s; a run continues where the last one ended.",
            )
        )
    steps = max(0, int(round((stop - start) / dt_s)))
    drive = np.zeros((steps, n_neurons), dtype=np.float64)
    # The arrays are block-local: row 0 is the block's start.
    times = np.arange(steps) * dt_s
    for stim in request.stim_arrays:
        modality = modality_for_stim_type(int(stim.stim_type))
        if modality not in SIGNS:
            continue
        values = native(stim)
        if values is None:
            issues.append(
                CompileIssue(
                    Severity.ERROR,
                    "uncalibrated_input",
                    f"'{stim.name}' is in a.u., but its input has no calibration.",
                    stim.name,
                )
            )
            continue
        array, unit = values
        if unit != NATIVE_UNIT:
            issues.append(
                CompileIssue(
                    Severity.ERROR,
                    "template_units",
                    f"'{stim.name}' is in {unit!r}; this network takes "
                    f"{ARBITRARY_UNIT} or {NATIVE_UNIT}.",
                    stim.name,
                )
            )
            continue
        array = np.asarray(array, dtype=np.float64)
        if array.ndim == 1:
            array = array[:, None]
        rows = np.floor(times / float(stim.dt) + 1e-9).astype(np.int64)
        inside = rows < array.shape[0]
        for channel in range(array.shape[1]):
            neuron = request.id_assignment.neuron_for(channel)
            if neuron is None or not 0 <= int(neuron) < n_neurons:
                continue
            drive[inside, int(neuron)] += SIGNS[modality] * array[rows[inside], channel]
    if any(issue.severity == Severity.ERROR for issue in issues):
        return None, CompileReport(tuple(issues))
    return TemplatePlan(drive, float(start), dt_s), CompileReport(tuple(issues))
