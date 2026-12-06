"""What a biological network knows: segmentation, movies, plugin settings.

Generic: the plugins filling its four roles (stimulator, imager, segmenter,
trace extractor; see roles.py) are named by key and keep their own settings
in ``plugin_settings[key]``, which only they read and write."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from typing import Any


@dataclass
class BiologicalNetworkState:
    """State of one biological network (Qt-free).

    Field names match the Project properties that expose the active biological
    network's state (``project.cellpose_data`` and so on).
    """

    cell_segmentation: Any = None  # CellposeImportResult | None
    #: Each video: {"id", "name", "paths", "fps"} plus "run_id" for a ScanImage
    #: recording, whose index lives in imaging_acquisitions.
    calcium_videos: list[dict] = field(default_factory=list)
    selected_calcium_video_id: str | None = None
    imaging_acquisitions: list[dict] = field(default_factory=list)
    #: Folders last used by device workflows, by purpose.
    device_folders: dict[str, str] = field(default_factory=dict)
    #: Biological metadata: preparation id, DIV, indicator, opsin(s), FOV, notes.
    preparation: dict[str, Any] = field(default_factory=dict)
    #: How Run delivers blocks: "handoff" (write the stimulator's files; a
    #: person runs them and the recording is imported) or "direct" (the
    #: stimulator delivers, the imager records).
    execution_mode: str = "handoff"
    #: Recording options of direct runs (see BlockRecording).
    direct_options: dict[str, Any] = field(default_factory=dict)
    #: Protocol time up to which blocks were delivered.
    clock_s: float = 0.0
    #: Handed-off blocks whose recording has not been imported yet.
    pending_runs: list[dict] = field(default_factory=list)
    #: The plugin of each role, by registry key ("": none; None: not chosen
    #: yet, a new network takes the default; see roles.py).
    stimulator: str | None = None
    imager: str | None = None
    segmenter: str | None = None
    trace_extractor: str | None = None
    #: Each plugin's own settings for this network, by plugin key.
    plugin_settings: dict[str, Any] = field(default_factory=dict)
    #: Saved keys no available plugin claimed (its plugin is missing on this
    #: computer): written back unchanged so saving does not drop them.
    unclaimed_metadata: dict[str, Any] = field(default_factory=dict)

    def is_empty(self) -> bool:
        return not (
            self.cell_segmentation is not None
            or self.calcium_videos
            or self.imaging_acquisitions
            or any(
                not getattr(settings, "is_empty", lambda: False)()
                for settings in self.plugin_settings.values()
            )
            or self.device_folders
            or self.preparation
            or self.pending_runs
            or self.unclaimed_metadata
        )


#: Names of the BiologicalNetworkState fields Project exposes as properties.
PROJECT_FIELDS = (
    "cell_segmentation",
    "calcium_videos",
    "selected_calcium_video_id",
    "imaging_acquisitions",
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


def state_to_metadata(state: BiologicalNetworkState) -> dict[str, Any]:
    """The JSON part of ``state`` (everything but the segmentation), keyed
    like the version-2 project metadata so both formats share this code."""
    from neuroseq.substrates.biological_network.roles import ROLES
    from neuroseq.substrates.biological_network.roles import all_plugins

    # Unclaimed keys first: a plugin that is available again writes its own.
    metadata: dict[str, Any] = dict(state.unclaimed_metadata)
    for plugin in all_plugins():
        to_metadata = getattr(plugin, "state_to_metadata", None)
        if callable(to_metadata) and plugin.key in state.plugin_settings:
            metadata.update(to_metadata(state.plugin_settings[plugin.key]))
    if state.calcium_videos:
        metadata["calcium_videos"] = state.calcium_videos
        metadata["selected_calcium_video_id"] = state.selected_calcium_video_id
    if state.imaging_acquisitions:
        metadata["imaging_acquisitions"] = state.imaging_acquisitions
    if state.device_folders:
        metadata["device_folders"] = state.device_folders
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
    chosen = {r: getattr(state, r) for r in ROLES if getattr(state, r) is not None}
    if chosen:
        metadata["roles"] = chosen
    return _json_clean(metadata)


#: Keys of state_to_metadata only biological networks know (not version 2).
NETWORK_ONLY_KEYS = (
    "preparation",
    "execution_mode",
    "direct_options",
    "clock_s",
    "pending_runs",
    "roles",
)


#: Acquisitions still in one of these states when saved were cut short.
_UNFINISHED_ACQUISITION = frozenset(
    {"requested", "starting", "recording", "waiting_for_first_frame"}
)


#: Keys state_to_metadata writes itself (not a device's).
_NETWORK_KEYS = frozenset(
    {
        "calcium_videos",
        "selected_calcium_video_id",
        "imaging_acquisitions",
        "device_folders",
        *NETWORK_ONLY_KEYS,
        # Written before the four roles (read into them).
        "stimulator",
        "imager",
    }
)


def state_from_metadata(
    metadata: dict[str, Any], *, keep_unclaimed: bool = False, saved: bool = False
) -> BiologicalNetworkState:
    """Inverse of :func:`state_to_metadata` (version-2 project metadata too,
    except the pre-multi-video single-video keys, which Project migrates).

    ``keep_unclaimed``: ``metadata`` is one network's state, so keys neither
    the network nor an available device writes belong to a device missing on
    this computer; keep them (not for version-2 project metadata, which
    holds the whole project's keys).

    ``saved``: ``metadata`` was read from a file; one written before the four
    roles keeps its old meaning (the first plugin of each role). Otherwise
    (a new network's config) roles not named take the defaults."""
    from neuroseq.substrates.biological_network.roles import ROLES
    from neuroseq.substrates.biological_network.roles import all_plugins
    from neuroseq.substrates.biological_network.roles import plugin_of

    state = BiologicalNetworkState()
    saved_roles = metadata.get("roles")
    if isinstance(saved_roles, dict):
        for role in ROLES:
            if role in saved_roles:
                setattr(state, role, str(saved_roles[role]))
    elif saved:
        # Saved before the four roles: a stimulator and an imager key, where
        # "" meant the first available device, and the first segmenter and
        # trace extractor were used. Keep that meaning (not the user's
        # defaults for new networks).
        from neuroseq.substrates.biological_network.roles import first_plugin_key

        for role in ROLES:
            old_key = (
                str(metadata.get(role, "")) if role in ("stimulator", "imager") else ""
            )
            setattr(state, role, old_key or first_plugin_key(role) or None)
    for plugin in all_plugins():
        from_metadata = getattr(plugin, "state_from_metadata", None)
        if callable(from_metadata):
            settings = from_metadata(metadata)
            if settings is not None:
                state.plugin_settings[plugin.key] = settings
    if keep_unclaimed:
        claimed = set(_NETWORK_KEYS)
        for plugin in all_plugins():
            # A device claims the keys it writes; one with no settings here
            # claims the keys it would read (none were saved, or all empty).
            claims = getattr(plugin, "state_metadata_keys", None)
            if callable(claims):
                claimed.update(claims())
            elif plugin.key in state.plugin_settings:
                to_metadata = getattr(plugin, "state_to_metadata", None)
                if callable(to_metadata):
                    claimed.update(to_metadata(state.plugin_settings[plugin.key]))
        state.unclaimed_metadata = {
            key: value for key, value in metadata.items() if key not in claimed
        }
    state.device_folders = dict(metadata.get("device_folders", {}))
    imager = plugin_of(state, "imager")
    compact_index = getattr(imager, "compact_index", None) or (lambda index: index)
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
    if "slice_id" in state.preparation:
        # Saved before the rename to biological networks.
        state.preparation.setdefault(
            "preparation_id", state.preparation.pop("slice_id")
        )
    state.execution_mode = str(metadata.get("execution_mode", "handoff"))
    state.direct_options = dict(metadata.get("direct_options", {}))
    state.clock_s = float(metadata.get("clock_s", 0.0))
    state.pending_runs = list(metadata.get("pending_runs", []))
    return state
