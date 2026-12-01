"""SysCon2/HOLO4D holography as the slice network's actuator (Qt-free).

Blocks are checked and written with the existing exporter
(export/syscon2_export_service.export_stim_array), unchanged: the slice
state carries everything it reads from a project (segmentation, power
LUTs, the .seq template). Its sanity warnings become CompileIssues.
"""

from __future__ import annotations

import pathlib
import re
import tempfile
from dataclasses import dataclass
from typing import Any

from neuroseq.core.compile import BlockRequest
from neuroseq.core.compile import CompileIssue
from neuroseq.core.compile import CompileReport
from neuroseq.core.compile import Severity
from neuroseq.core.compile import window_rows
from neuroseq.export.syscon2_export_service import SysconExportError
from neuroseq.export.syscon2_export_service import SysconExportResult
from neuroseq.export.syscon2_export_service import SysconExportSettings
from neuroseq.export.syscon2_export_service import default_export_directory
from neuroseq.export.syscon2_export_service import default_export_settings
from neuroseq.export.syscon2_export_service import export_stim_array
from neuroseq.export.syscon2_export_service import slice_stim_array
from neuroseq.stimulation.stim import StimArray
from neuroseq.substrates.slice.state import SliceState


@dataclass(frozen=True)
class SliceBlock:
    """A checked block: the window of one stim array and its export options."""

    stim: StimArray
    settings: SysconExportSettings
    window_s: tuple[float, float]
    label: str

    @property
    def duration_s(self) -> float:
        return float(self.stim.values.shape[0]) * float(self.stim.dt)


def _export(
    state: SliceState, block: SliceBlock, folder: pathlib.Path, name: str
) -> tuple[SysconExportResult, list[str]]:
    warnings: list[str] = []

    def collect(found: list[str]) -> bool:
        warnings.extend(found)
        return True

    result = export_stim_array(
        state,  # type: ignore[arg-type]  # reads what a project offers
        block.stim,
        block.settings,
        folder,
        name,
        confirm_warnings=collect,
        require_mapped_targets=True,
    )
    return result, warnings


def check_block(
    state: SliceState, request: BlockRequest
) -> tuple[SliceBlock | None, CompileReport]:
    """The block, and the exporter's errors/warnings as compile issues (a dry
    run into a temporary folder)."""
    issues: list[CompileIssue] = []
    stims = [s for s in request.stim_arrays if isinstance(s, StimArray)]
    if len(stims) != 1:
        return None, CompileReport(
            (
                CompileIssue(
                    Severity.ERROR,
                    "one_input_array",
                    "A slice network delivers one input array per block.",
                ),
            )
        )
    stim = stims[0]
    rows = window_rows(stim, request.window_s)
    settings = state.syscon_export_settings
    if settings is None:
        settings = default_export_settings(state)  # type: ignore[arg-type]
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
    block = SliceBlock(windowed, settings, request.window_s, request.label or stim.name)
    with tempfile.TemporaryDirectory(prefix="neuroseq_slice_check_") as folder:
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


def run_folder(state: SliceState, network_name: str) -> pathlib.Path:
    """Where this network's blocks are written: the project's SysCon2 export
    folder (or the default one), one subfolder per network."""
    stored = state.device_folders.get("syscon_export", "")
    base = pathlib.Path(stored) if stored else default_export_directory()
    return base / safe_file_stem(network_name)


def write_block(
    state: SliceState, block: SliceBlock, folder: pathlib.Path, name: str
) -> SysconExportResult:
    """Write the block's .seq, overview and stimulus sidecar (warnings were
    accepted at compile time)."""
    folder.mkdir(parents=True, exist_ok=True)
    result, _warnings = _export(state, block, folder, safe_file_stem(name))
    return result


def recording_payload_datasets(payload: Any) -> tuple[Any, Any]:
    """(ΔF/F trace, deconvolved spikes) of a recorded block's payload."""
    if not isinstance(payload, dict):
        return None, None
    return payload.get("block_trace"), payload.get("block_spikes")
