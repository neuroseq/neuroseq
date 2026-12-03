"""Turning substrate-free input into a block a network can run, with a report."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from enum import StrEnum
from typing import Any
from typing import Protocol

import numpy as np

from neuroseq.core.calibration import DRIVE_UNIT
from neuroseq.core.calibration import Calibration
from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.capabilities import modality_for_stim_type
from neuroseq.core.id_assignment import IdAssignment

# Same tolerances as neuroseq.stimulation.stim_timing (core may not import it;
# tests/test_core_compile.py checks the two agree).
_SAMPLE_POSITION_ABS_TOLERANCE = 1e-9
_SAMPLE_POSITION_REL_TOLERANCE = 1e-12


def seconds_to_samples(seconds: float, dt: float) -> int:
    """Nearest sample count, rounding half UP within float tolerance.

    Matches stim_timing.seconds_to_samples_nearest exactly. Never use
    round(): it rounds ties to even.
    """
    if not dt > 0:
        raise ValueError(f"dt must be positive, got {dt!r}")
    position = max(0.0, float(seconds)) / float(dt) + 0.5
    tolerance = _SAMPLE_POSITION_ABS_TOLERANCE + _SAMPLE_POSITION_REL_TOLERANCE * abs(
        position
    )
    return int(math.floor(position + tolerance))


class StimArrayLike(Protocol):
    """The parts of neuroseq.stimulation.stim.StimArray core relies on."""

    name: str
    stim_type: Any
    values: Any
    units: str
    dt: float


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class CompileIssue:
    severity: Severity
    code: str
    message: str
    stim_array: str | None = None
    channels: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": str(self.severity),
            "code": self.code,
            "message": self.message,
            "stim_array": self.stim_array,
            "channels": list(self.channels),
        }


@dataclass(frozen=True)
class CompileReport:
    issues: tuple[CompileIssue, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def errors(self) -> tuple[CompileIssue, ...]:
        return tuple(i for i in self.issues if i.severity == Severity.ERROR)

    @property
    def warnings(self) -> tuple[CompileIssue, ...]:
        return tuple(i for i in self.issues if i.severity == Severity.WARNING)

    @property
    def infos(self) -> tuple[CompileIssue, ...]:
        return tuple(i for i in self.issues if i.severity == Severity.INFO)

    def merged(self, other: CompileReport) -> CompileReport:
        return CompileReport(self.issues + other.issues)

    def summary(self) -> str:
        if not self.issues:
            return "No issues."
        lines = []
        for title, issues in (
            ("Errors", self.errors),
            ("Warnings", self.warnings),
            ("Notes", self.infos),
        ):
            if issues:
                lines.append(f"{title}:")
                lines.extend(f"  - {issue.message}" for issue in issues)
        return "\n".join(lines)


@dataclass(frozen=True)
class BlockRequest:
    """Substrate-free description of one block to deliver."""

    stim_arrays: tuple[StimArrayLike, ...]
    window_s: tuple[float, float]
    id_assignment: IdAssignment = field(default_factory=IdAssignment)
    label: str = ""


@dataclass
class CompiledBlock:
    request: BlockRequest
    network_id: str
    report: CompileReport
    content_hash: str
    payload: object = None
    #: How the block will run: DIRECT, or HANDOFF (a person runs the files
    #: compile wrote and the recording is imported later).
    execution_mode: ExecutionMode = ExecutionMode.DIRECT


def window_rows(stim: StimArrayLike, window_s: tuple[float, float]) -> slice:
    """Rows of ``stim`` covering the protocol-time window, from its own dt."""
    start = seconds_to_samples(window_s[0], float(stim.dt))
    stop = seconds_to_samples(window_s[1], float(stim.dt))
    return slice(start, max(start, stop))


def block_content_hash(request: BlockRequest) -> str:
    digest = hashlib.sha256()
    digest.update(repr(tuple(float(t) for t in request.window_s)).encode())
    digest.update(repr(request.id_assignment.to_dict()["targets"]).encode())
    for stim in sorted(request.stim_arrays, key=lambda s: s.name):
        values = np.ascontiguousarray(
            np.asarray(stim.values)[window_rows(stim, request.window_s)]
        )
        for part in (
            stim.name,
            str(int(stim.stim_type)),
            stim.units,
            repr(float(stim.dt)),
        ):
            digest.update(part.encode())
            digest.update(b"\0")
        digest.update(str(values.dtype).encode())
        digest.update(str(values.shape).encode())
        digest.update(values.tobytes())
    return digest.hexdigest()


def _duration(stim: StimArrayLike) -> float:
    return float(np.asarray(stim.values).shape[0]) * float(stim.dt)


def generic_checks(
    request: BlockRequest,
    capabilities: Capabilities,
    calibration: Calibration,
    port_of: Callable[[StimArrayLike], str | None] = lambda _stim: None,
) -> CompileReport:
    """Substrate-independent checks every adapter runs before its own."""
    issues: list[CompileIssue] = []
    arrays = request.stim_arrays
    start, stop = request.window_s
    if stop < start:
        issues.append(
            CompileIssue(
                Severity.ERROR,
                "window_outside_protocol",
                f"The block window ends ({stop:g} s) before it starts ({start:g} s).",
            )
        )
    if len({float(s.dt) for s in arrays}) > 1:
        issues.append(
            CompileIssue(
                Severity.INFO, "dt_mixed", "The stim arrays use different time steps."
            )
        )
    if arrays:
        longest = max(_duration(s) for s in arrays)
        tolerance = min(float(s.dt) for s in arrays) / 2
        if start < -tolerance or stop > longest + tolerance:
            issues.append(
                CompileIssue(
                    Severity.ERROR,
                    "window_outside_protocol",
                    f"The block window {start:g}-{stop:g} s lies outside the "
                    f"protocol (0-{longest:g} s).",
                )
            )
    ignored = 0
    for stim in arrays:
        modality = modality_for_stim_type(int(stim.stim_type))
        port = port_of(stim)
        if capabilities.input_for(modality, port) is None:
            ignored += 1
            issues.append(
                CompileIssue(
                    Severity.INFO,
                    "stim_array_ignored",
                    f"'{stim.name}' ({modality} input) is not used by this network.",
                    stim.name,
                )
            )
            continue
        values = np.asarray(stim.values)[window_rows(stim, request.window_s)]
        if stim.units == DRIVE_UNIT:
            if values.size and (np.nanmin(values) < 0 or np.nanmax(values) > 1):
                issues.append(
                    CompileIssue(
                        Severity.ERROR,
                        "drive_out_of_range",
                        f"'{stim.name}' has drive values outside 0-1.",
                        stim.name,
                    )
                )
        else:
            cal = calibration.lookup(modality, port)
            if cal is not None and cal.native_unit != stim.units:
                issues.append(
                    CompileIssue(
                        Severity.ERROR,
                        "native_unit_mismatch",
                        f"'{stim.name}' is in {stim.units!r}, but this network's "
                        f"{modality} input takes {cal.native_unit!r}.",
                        stim.name,
                    )
                )
        if values.ndim == 2 and values.size:
            active = np.flatnonzero(np.any(values != 0, axis=0))
            unbound = tuple(
                int(c)
                for c in active
                if request.id_assignment.neuron_for(int(c)) is None
            )
            if unbound:
                issues.append(
                    CompileIssue(
                        Severity.WARNING,
                        "channel_unbound",
                        f"'{stim.name}' drives {len(unbound)} channel(s) that are "
                        "not bound to a neuron of this network; they are skipped.",
                        stim.name,
                        unbound,
                    )
                )
    if arrays and ignored == len(arrays):
        # A warning, not an error: a model may run free (Brian2 always could).
        issues.append(
            CompileIssue(
                Severity.WARNING,
                "no_usable_input",
                "None of the stim arrays can drive this network.",
            )
        )
    if not capabilities.observables:
        issues.append(
            CompileIssue(
                Severity.WARNING,
                "nothing_observable",
                "This network records nothing, so the run returns no data.",
            )
        )
    return CompileReport(tuple(issues))
