"""What a slice field of view knows: segmentation, movies, rig settings."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from typing import Any


@dataclass
class SliceState:
    """State of one slice field of view (Qt-free).

    Field names match the Project properties that expose the active slice
    network's state (``project.cellpose_data`` and so on).
    """

    cell_segmentation: Any = None  # CellposeImportResult | None
    #: Each video: {"id", "name", "paths", "fps"} plus "run_id" for a ScanImage
    #: recording, whose index lives in imaging_acquisitions.
    calcium_videos: list[dict] = field(default_factory=list)
    selected_calcium_video_id: str | None = None
    imaging_acquisitions: list[dict] = field(default_factory=list)
    power_luts: dict[int, Any] = field(default_factory=dict)  # wavelength -> PowerLut
    syscon_export_settings: Any = None  # SysconExportSettings | None
    syscon2_export_template_text: str | None = None
    #: Folders last used by device workflows, by purpose.
    device_folders: dict[str, str] = field(default_factory=dict)
    #: Biological metadata: slice id, DIV, indicator, opsin(s), FOV, notes.
    preparation: dict[str, Any] = field(default_factory=dict)
    #: How Run delivers blocks: "handoff" (write the .seq; a person runs it and
    #: the recording is imported) or "direct" (SysCon2 + ScanImage).
    execution_mode: str = "handoff"
    #: Recording options of direct runs (see BlockRecording).
    direct_options: dict[str, Any] = field(default_factory=dict)
    #: Protocol time up to which blocks were delivered.
    clock_s: float = 0.0
    #: Handed-off blocks whose recording has not been imported yet.
    pending_runs: list[dict] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not (
            self.cell_segmentation is not None
            or self.calcium_videos
            or self.imaging_acquisitions
            or self.power_luts
            or self.syscon_export_settings is not None
            or self.syscon2_export_template_text is not None
            or self.device_folders
            or self.preparation
            or self.pending_runs
        )


#: Names of the SliceState fields Project exposes as properties.
PROJECT_FIELDS = (
    "cell_segmentation",
    "calcium_videos",
    "selected_calcium_video_id",
    "imaging_acquisitions",
    "power_luts",
    "syscon_export_settings",
    "syscon2_export_template_text",
    "device_folders",
)


def _json_clean(value: Any) -> Any:
    """Plain JSON values (numpy scalars/arrays become numbers/lists)."""
    import json

    import numpy as np

    def default(obj: object) -> object:
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    return json.loads(json.dumps(value, default=default))


def state_to_metadata(state: SliceState) -> dict[str, Any]:
    """The JSON part of ``state`` (everything but the segmentation), keyed
    like the version-2 project metadata so both formats share this code."""
    from neuroseq.export.syscon2_export_service import export_settings_to_dict

    metadata: dict[str, Any] = {}
    if state.power_luts:
        metadata["power_luts"] = {
            str(wavelength_nm): lut.to_serializable()
            for wavelength_nm, lut in state.power_luts.items()
        }
    if state.calcium_videos:
        metadata["calcium_videos"] = state.calcium_videos
        metadata["selected_calcium_video_id"] = state.selected_calcium_video_id
    if state.imaging_acquisitions:
        metadata["imaging_acquisitions"] = state.imaging_acquisitions
    if state.syscon_export_settings is not None:
        metadata["syscon_export_settings"] = export_settings_to_dict(
            state.syscon_export_settings
        )
    if state.device_folders:
        metadata["device_folders"] = state.device_folders
    if state.syscon2_export_template_text is not None:
        metadata["syscon2_export_template_text"] = state.syscon2_export_template_text
    if state.preparation:
        metadata["preparation"] = state.preparation
    if state.execution_mode != "handoff":
        metadata["execution_mode"] = state.execution_mode
    if state.direct_options:
        metadata["direct_options"] = state.direct_options
    if state.clock_s:
        metadata["clock_s"] = state.clock_s
    if state.pending_runs:
        metadata["pending_runs"] = state.pending_runs
    return _json_clean(metadata)


#: Keys of state_to_metadata only slice networks know (not version 2).
NETWORK_ONLY_KEYS = (
    "preparation",
    "execution_mode",
    "direct_options",
    "clock_s",
    "pending_runs",
)


#: Acquisitions still in one of these states when saved were cut short.
_UNFINISHED_ACQUISITION = frozenset(
    {"requested", "starting", "recording", "waiting_for_first_frame"}
)


def state_from_metadata(metadata: dict[str, Any]) -> SliceState:
    """Inverse of :func:`state_to_metadata` (version-2 project metadata too,
    except the pre-multi-video single-video keys, which Project migrates)."""
    from neuroseq.export.power_lut import PowerLut
    from neuroseq.export.syscon2_export_service import export_settings_from_dict
    from neuroseq.importers.importer_scanimage import compact_index

    state = SliceState()
    state.power_luts = {
        int(wavelength): PowerLut.from_serializable(payload)
        for wavelength, payload in metadata.get("power_luts", {}).items()
    }
    if "syscon_export_settings" in metadata:
        state.syscon_export_settings = export_settings_from_dict(
            metadata["syscon_export_settings"]
        )
    state.device_folders = dict(metadata.get("device_folders", {}))
    state.syscon2_export_template_text = metadata.get("syscon2_export_template_text")
    state.imaging_acquisitions = list(metadata.get("imaging_acquisitions", []))
    for acquisition in state.imaging_acquisitions:
        if "recording" in acquisition:
            acquisition["recording"] = compact_index(acquisition["recording"])
        if acquisition.get("status") in _UNFINISHED_ACQUISITION:
            acquisition["status"] = "interrupted"
    if "calcium_videos" in metadata:
        state.calcium_videos = list(metadata["calcium_videos"])
        for video in state.calcium_videos:
            if "index" in video:
                video["index"] = compact_index(video["index"])
        state.selected_calcium_video_id = metadata.get("selected_calcium_video_id")
    state.preparation = dict(metadata.get("preparation", {}))
    state.execution_mode = str(metadata.get("execution_mode", "handoff"))
    state.direct_options = dict(metadata.get("direct_options", {}))
    state.clock_s = float(metadata.get("clock_s", 0.0))
    state.pending_runs = list(metadata.get("pending_runs", []))
    return state
