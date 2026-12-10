"""SysCon2/HOLO4D as a biological network's stimulator (Qt-free): checks a block
against the exporter and writes its holographic sequence."""

from __future__ import annotations

import pathlib
import re
import tempfile
from dataclasses import dataclass
from typing import Any

import numpy as np

from neuroseq.core.calibration import ARBITRARY_UNIT
from neuroseq.core.calibration import normalized_unit
from neuroseq.core.compile import BlockRequest
from neuroseq.core.compile import CompileIssue
from neuroseq.core.compile import CompileReport
from neuroseq.core.compile import Severity
from neuroseq.core.compile import window_rows
from neuroseq.devices.syscon2.biological_network_settings import settings_of
from neuroseq.devices.syscon2.export_service import SysconExportError
from neuroseq.devices.syscon2.export_service import SysconExportResult
from neuroseq.devices.syscon2.export_service import SysconExportSettings
from neuroseq.devices.syscon2.export_service import default_export_directory
from neuroseq.devices.syscon2.export_service import default_export_settings
from neuroseq.devices.syscon2.export_service import export_stim_array
from neuroseq.devices.syscon2.export_service import slice_stim_array
from neuroseq.stimulation.stim import StimArray

#: Where a network state remembers its export folder (device_folders).
EXPORT_FOLDER = "syscon_export"
#: The native unit of a SysCon2 input: laser power on the sample.
POWER_UNIT = "mW"


def target_power_mw(settings: SysconExportSettings | None) -> float:
    """What 1 a.u. is on SysCon2: the export settings' target power."""
    return float(getattr(settings, "target_power_mw", 1.0) or 1.0)


def as_intensity(
    stim: StimArray, target_mw: float
) -> tuple[StimArray | None, list[CompileIssue]]:
    """``stim`` as the exporter reads it: intensities, 1 = the target power.

    The exporter never looks at units, so an array in mW is divided by the
    target power here; other units cannot be delivered. Values above the
    target power are reported, because the exporter clips them to it.
    """
    units = normalized_unit(stim.units)
    if units == ARBITRARY_UNIT:
        values = np.asarray(stim.values, dtype=np.float32)
    elif units == POWER_UNIT:
        values = (np.asarray(stim.values, dtype=np.float64) / target_mw).astype(
            np.float32
        )
    else:
        return None, [
            CompileIssue(
                Severity.ERROR,
                "syscon2_units",
                f"'{stim.name}' is in {stim.units!r}; SysCon2 takes a.u. "
                f"(1 a.u. = the target power, {target_mw:g} mW) or mW.",
                stim.name,
            )
        ]
    issues = []
    peak = float(values.max()) if values.size else 0.0
    if peak > 1.0 + 1e-6:
        issues.append(
            CompileIssue(
                Severity.WARNING,
                "above_target_power",
                f"'{stim.name}' asks for up to {peak * target_mw:g} mW, but SysCon2 "
                f"delivers at most the target power ({target_mw:g} mW).",
                stim.name,
            )
        )
    intensity = StimArray(stim.name, stim.stim_type, values, ARBITRARY_UNIT, stim.dt)
    return intensity, issues


@dataclass(frozen=True)
class Syscon2Block:
    """A checked block: the window of one stim array and its export options."""

    stim: StimArray
    settings: SysconExportSettings
    window_s: tuple[float, float]
    label: str

    @property
    def duration_s(self) -> float:
        return float(self.stim.values.shape[0]) * float(self.stim.dt)


def _export(
    state: Any, block: Syscon2Block, folder: pathlib.Path, name: str
) -> tuple[SysconExportResult, list[str]]:
    warnings: list[str] = []

    def collect(found: list[str]) -> bool:
        warnings.extend(found)
        return True

    result = export_stim_array(
        state,
        block.stim,
        block.settings,
        folder,
        name,
        confirm_warnings=collect,
        require_mapped_targets=True,
    )
    return result, warnings


def check_block(
    state: Any, request: BlockRequest, stim: StimArray
) -> tuple[Syscon2Block | None, CompileReport]:
    """The block, and the exporter's errors/warnings as compile issues (a dry
    run into a temporary folder)."""
    issues: list[CompileIssue] = []
    rows = window_rows(stim, request.window_s)
    settings = settings_of(state).export_settings
    if settings is None:
        settings = default_export_settings(state)
        issues.append(
            CompileIssue(
                Severity.INFO,
                "default_export_settings",
                "No SysCon2 export settings yet; using the defaults.",
                stim.name,
            )
        )
    try:
        windowed = slice_stim_array(stim, rows.start, rows.stop)
    except SysconExportError as exc:
        issues.append(
            CompileIssue(Severity.ERROR, "syscon2_export", str(exc), stim.name)
        )
        return None, CompileReport(tuple(issues))
    intensity, unit_issues = as_intensity(windowed, target_power_mw(settings))
    issues += unit_issues
    if intensity is None:
        return None, CompileReport(tuple(issues))
    windowed = intensity
    block = Syscon2Block(
        windowed, settings, request.window_s, request.label or stim.name
    )
    with tempfile.TemporaryDirectory(
        prefix="neuroseq_biological_network_check_"
    ) as folder:
        try:
            _result, warnings = _export(state, block, pathlib.Path(folder), "check")
        except (SysconExportError, ValueError) as exc:
            issues.append(
                CompileIssue(Severity.ERROR, "syscon2_export", str(exc), stim.name)
            )
            return None, CompileReport(tuple(issues))
    issues += [
        CompileIssue(Severity.WARNING, "syscon2_sanity", warning, stim.name)
        for warning in warnings
    ]
    return block, CompileReport(tuple(issues))


def safe_file_stem(text: str) -> str:
    """``text`` as a file name stem SysCon2's Windows PC accepts."""
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", text).strip(" .")
    return stem or "block"


def run_folder(state: Any, network_name: str) -> pathlib.Path:
    """Where a network's blocks are written: the network's SysCon2 export
    folder (or the default one), one subfolder per network."""
    stored = state.device_folders.get(EXPORT_FOLDER, "")
    base = pathlib.Path(stored) if stored else default_export_directory()
    return base / safe_file_stem(network_name)


def write_block(
    state: Any, block: Syscon2Block, folder: pathlib.Path, name: str
) -> SysconExportResult:
    """Write the block's .seq, overview and stimulus sidecar (warnings were
    accepted at compile time)."""
    folder.mkdir(parents=True, exist_ok=True)
    result, _warnings = _export(state, block, folder, safe_file_stem(name))
    return result
