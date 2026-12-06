"""What a project does with its biological networks: the current biological network, its
state, calcium videos, imaging acquisitions, the cell segmentation and the
neuron mapping derived from it (Qt-free).

Formerly Project methods; they take the project as first argument and use
only its generic API (networks, data groups, input arrays, undo history).
Shared code reaches this module through core.substrates.imaging_ops()
(the biological network adapter's ops) and never imports it.
"""

from __future__ import annotations

import pathlib
import uuid
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import Any

from neuroseq.core.network import NeuralNetwork
from neuroseq.core.substrates import imaging_substrate
from neuroseq.data import SpikeData
from neuroseq.data import TraceData
from neuroseq.data_names import unique_name
from neuroseq.segmentation import Segmentation
from neuroseq.segmentation import remap_raw_roi_ids
from neuroseq.segmentation import resolve_stimulus_to_roi
from neuroseq.substrates.biological_network import roles
from neuroseq.substrates.biological_network.actuator import imager_of
from neuroseq.substrates.biological_network.registry import (
    segmentation_cell_count as cells_in,
)
from neuroseq.substrates.biological_network.state import BiologicalNetworkState
from neuroseq.substrates.biological_network.state import state_from_metadata

if TYPE_CHECKING:
    from neuroseq.project import Project

#: Where a project keeps its biological network data outside biological networks
#: (Project.substrate_state).
KIND = "biological_network"


@dataclass
class _ProjectBiologicalNetworkData:
    #: The biological network biological network operations act on (the selected one).
    focused_id: str | None = None
    #: Network state without a biological network yet; becomes one once it holds
    #: something (attach_network).
    detached: BiologicalNetworkState = field(default_factory=BiologicalNetworkState)
    #: True while an archive is read (writes go to the detached state).
    loading: bool = False
    #: The segmentation an archive saved with its data (until finish_load).
    legacy_segmentation: Any = None


def _data(project: Project) -> _ProjectBiologicalNetworkData:
    return project.substrate_state.setdefault(KIND, _ProjectBiologicalNetworkData())


@dataclass(frozen=True)
class CalciumVideoSpec:
    """A calcium imaging movie to add with imported data (see
    add_experiments_with_videos); the fields are those of
    add_calcium_video."""

    paths: Sequence[pathlib.Path]
    fps: float | None
    name: str | None = None
    run_id: str | None = None
    channels: int = 1
    shown_channel: int = 1


def focus_biological_network(project: Project, network_id: str | None) -> None:
    """Make ``network_id`` the biological network that biological network operations without
    an explicit network act on (the GUI: the one selected in the Project
    tree). Ignored unless it is a biological network."""
    network = project.networks.get(network_id or "")
    if network is not None and hasattr(network, "biological_network_state"):
        _data(project).focused_id = network.id


def current_network(project: Project) -> NeuralNetwork | None:
    """The focused biological network, else the active one if it is a biological network
    network, else the first biological network."""
    for candidate in (_data(project).focused_id, project.active_network_id):
        network = project.networks.get(candidate or "")
        if network is not None and hasattr(network, "biological_network_state"):
            return network
    return next(
        (
            n
            for n in project.networks.values()
            if hasattr(n, "biological_network_state")
        ),
        None,
    )


def biological_network_state(
    project: Project, network_id: str | None = None
) -> BiologicalNetworkState:
    """The network state (segmentation, imaging, delivery settings) of the
    biological network ``network_id``, or of the current one (see
    _current_biological_network).

    Without a biological network the state is kept on the project; once it
    holds anything (e.g. a caller appended a video to the list it got),
    it becomes a new biological network."""
    if network_id is not None:
        return project.networks[network_id].biological_network_state  # type: ignore[attr-defined]
    network = current_network(project)
    if network is not None:
        return network.biological_network_state  # type: ignore[attr-defined]
    if not _data(project).loading and not _data(project).detached.is_empty():
        network = attach_network(project)
        if network is not None:
            return network.biological_network_state  # type: ignore[attr-defined]
    return _data(project).detached


def set_biological_network_field(
    project: Project, name: str, value: Any, network_id: str | None = None
) -> None:
    """Set one field of a biological network's state (see biological_network_state)."""
    if _data(project).loading:
        setattr(_data(project).detached, name, value)
        return
    state = biological_network_state(project, network_id)
    setattr(state, name, value)
    if state is _data(project).detached and not state.is_empty():
        attach_network(project)


def attach_network(project: Project) -> NeuralNetwork | None:
    """Turn the project's detached network state into a biological network.

    Implicit, so it neither becomes the active network nor touches the
    undo history; the change that filled the state marked the project
    dirty already."""
    adapter = imaging_substrate()
    if adapter is None:
        return None
    base = getattr(adapter, "default_network_name", adapter.display_name)
    network = adapter.create(
        {}, name=unique_name(base, (n.name for n in project.networks.values()))
    )
    network.biological_network_state = _data(project).detached  # type: ignore[attr-defined]
    # Its roles are chosen now (and saved), not left to later defaults.
    roles.fill_defaults(network.biological_network_state)  # type: ignore[attr-defined]
    _data(project).detached = BiologicalNetworkState()
    project.networks[network.id] = network
    return network


def adopt_legacy_state(project: Project) -> None:
    """After loading: flat (version-2 style) network state becomes a biological
    network unless the archive had biological networks (then it duplicates
    theirs)."""
    if current_network(project) is not None or _data(project).detached.is_empty():
        # Nothing to adopt: start clean (the roles read from an old file's
        # metadata must not reach a network created later).
        _data(project).detached = BiologicalNetworkState()
    else:
        attach_network(project)


def video_additions_tracker(
    project: Project,
) -> Callable[[], tuple[Callable[[], None], Callable[[], None]]]:
    """Track calcium videos added from now on, for undo/redo.

    Call the result after the additions; it returns ``(remove, re_add)``:
    ``remove`` takes the added videos out again (selecting what was
    selected before, if still there), ``re_add`` puts the same entries
    back and selects what was selected after. Videos added or removed
    by other means in between are left alone.
    """
    ids_before = {
        video["id"] for video in biological_network_state(project).calcium_videos
    }
    selected_before = biological_network_state(project).selected_calcium_video_id

    def finish() -> tuple[Callable[[], None], Callable[[], None]]:
        added = [
            v
            for v in biological_network_state(project).calcium_videos
            if v["id"] not in ids_before
        ]
        added_ids = {video["id"] for video in added}
        selected_after = biological_network_state(project).selected_calcium_video_id

        def remove() -> None:
            set_biological_network_field(
                project,
                "calcium_videos",
                [
                    v
                    for v in biological_network_state(project).calcium_videos
                    if v["id"] not in added_ids
                ],
            )
            ids = {
                video["id"]
                for video in biological_network_state(project).calcium_videos
            }
            if biological_network_state(project).selected_calcium_video_id not in ids:
                set_biological_network_field(
                    project,
                    "selected_calcium_video_id",
                    (
                        selected_before
                        if selected_before in ids
                        else (
                            biological_network_state(project).calcium_videos[-1]["id"]
                            if ids
                            else None
                        )
                    ),
                )

        def re_add() -> None:
            present = {
                video["id"]
                for video in biological_network_state(project).calcium_videos
            }
            biological_network_state(project).calcium_videos.extend(
                v for v in added if v["id"] not in present
            )
            if selected_after in {
                v["id"] for v in biological_network_state(project).calcium_videos
            }:
                set_biological_network_field(
                    project, "selected_calcium_video_id", selected_after
                )

        return remove, re_add

    return finish


def set_device_folder(
    project: Project, purpose: str, folder: str, *, mark_dirty: bool = True
) -> None:
    """Remember the folder this project's ``purpose`` workflow used last.

    With ``mark_dirty=False`` (a mere convenience, e.g. the start folder of
    file dialogs) the folder is saved with the project's next save but does
    not by itself ask to save."""
    if biological_network_state(project).device_folders.get(purpose) == folder:
        return
    biological_network_state(project).device_folders[purpose] = folder
    if mark_dirty:
        project.mark_dirty()


def selected_calcium_video(project: Project) -> dict | None:
    return next(
        (
            video
            for video in biological_network_state(project).calcium_videos
            if video["id"]
            == biological_network_state(project).selected_calcium_video_id
        ),
        None,
    )


def calcium_video_paths(project: Project) -> list[pathlib.Path]:
    video = selected_calcium_video(project)
    return [pathlib.Path(p) for p in video["paths"]] if video else []


def calcium_video_fps(project: Project) -> float | None:
    video = selected_calcium_video(project)
    return video["fps"] if video else None


def calcium_video_channels(project: Project) -> tuple[int, int]:
    """Interleaved channels of the selected video and the one shown
    (counted from 1, 0 for every frame)."""
    video = selected_calcium_video(project)
    if video is None:
        return 1, 1
    return int(video.get("channels", 1)), int(video.get("shown_channel", 1))


def set_calcium_video_channels(
    project: Project, channels: int, shown_channel: int
) -> None:
    video = selected_calcium_video(project)
    if video is None:
        return
    if (video.get("channels", 1), video.get("shown_channel", 1)) == (
        channels,
        shown_channel,
    ):
        return
    video["channels"] = int(channels)
    video["shown_channel"] = int(shown_channel)
    project.mark_dirty()


def calcium_recording_index(project: Project) -> dict | None:
    video = selected_calcium_video(project)
    if video is None:
        return None
    if "index" in video:
        return video["index"]
    return acquisition_recording(project, video.get("run_id"))


def imaging_acquisition(project: Project, run_id: str) -> dict | None:
    """The record of ScanImage run ``run_id`` (a copy), or None."""
    record = _find_acquisition(project, run_id)
    return None if record is None else dict(record)


def _find_acquisition(project: Project, run_id: str) -> dict | None:
    return next(
        (
            record
            for record in biological_network_state(project).imaging_acquisitions
            if record.get("run_id") == run_id
        ),
        None,
    )


def add_imaging_acquisition(project: Project, record: dict) -> None:
    """Record a ScanImage acquisition (keyed by its ``run_id``)."""
    biological_network_state(project).imaging_acquisitions.append(record)
    project.mark_dirty()


def update_imaging_acquisition(
    project: Project, run_id: str, changes: dict, remove: tuple[str, ...] = ()
) -> bool:
    """Set ``changes`` on, and drop the ``remove`` keys from, the record of
    ``run_id``; marks the project dirty if that changed anything. Returns
    False when there is no such record (e.g. the project was replaced)."""
    record = _find_acquisition(project, run_id)
    if record is None:
        return False
    changed = any(record.get(key, object()) != value for key, value in changes.items())
    changed |= any(key in record for key in remove)
    record.update(changes)
    for key in remove:
        record.pop(key, None)
    if changed:
        project.mark_dirty()
    return True


def acquisition_recording(project: Project, run_id: str | None) -> dict | None:
    if run_id is None:
        return None
    return next(
        (
            record["recording"]
            for record in biological_network_state(project).imaging_acquisitions
            if record.get("run_id") == run_id and "recording" in record
        ),
        None,
    )


def add_calcium_video(
    project: Project,
    paths: list[pathlib.Path],
    fps: float | None,
    name: str | None = None,
    run_id: str | None = None,
    channels: int = 1,
    shown_channel: int = 1,
) -> dict:
    """Add a video and select it; returns the new entry.

    Not recorded in the undo history by itself; to add a video together
    with its imported data as one undoable step, pass a
    :class:`CalciumVideoSpec` to :meth:`add_experiments`."""
    base = name or (pathlib.Path(paths[0]).stem if paths else "Imaging")
    unique = unique_name(
        base,
        (video["name"] for video in biological_network_state(project).calcium_videos),
    )
    video: dict = {
        "id": uuid.uuid4().hex,
        "name": unique,
        "paths": [str(path) for path in paths],
        "fps": float(fps) if fps is not None else None,
    }
    if channels > 1:
        video["channels"] = int(channels)
        video["shown_channel"] = int(shown_channel)
    if run_id is not None:
        video["run_id"] = run_id
    biological_network_state(project).calcium_videos.append(video)
    set_biological_network_field(project, "selected_calcium_video_id", video["id"])
    project.mark_dirty()
    return video


def add_calcium_video_specs(
    project: Project, specs: Sequence[CalciumVideoSpec]
) -> None:
    for spec in specs:
        add_calcium_video(
            project,
            list(spec.paths),
            spec.fps,
            name=spec.name,
            run_id=spec.run_id,
            channels=spec.channels,
            shown_channel=spec.shown_channel,
        )


def relocate_calcium_video(
    project: Project, video_id: str | None, chosen: pathlib.Path
) -> list[pathlib.Path]:
    """Point a video (the selected one by default) at its files' new place.

    ``chosen`` is the new location of one of the video's files; the other
    files are looked for by name in its folder, and a file found in neither
    place keeps its old path. Returns the paths still missing. Raises
    ``ValueError`` if ``chosen`` is not named like any file of a video made
    of several files (a single-file video takes any name).
    """
    video_id = video_id or biological_network_state(project).selected_calcium_video_id
    video = next(
        (
            v
            for v in biological_network_state(project).calcium_videos
            if v["id"] == video_id
        ),
        None,
    )
    if video is None:
        raise ValueError("No imaging data to relocate")
    chosen = pathlib.Path(chosen)
    old_paths = [pathlib.Path(p) for p in video["paths"]]
    if len(old_paths) == 1:
        new_paths = [chosen]
    else:
        if chosen.name not in {path.name for path in old_paths}:
            raise ValueError(
                f"{chosen.name} is not one of this imaging data's files: "
                + ", ".join(path.name for path in old_paths)
            )
        new_paths = []
        for old in old_paths:
            candidate = chosen.parent / old.name
            keep_old = not candidate.is_file() and old.is_file()
            new_paths.append(old if keep_old else candidate)
    if new_paths != old_paths:
        video["paths"] = [str(path) for path in new_paths]
        index = video.get("index")
        if isinstance(index, dict) and len(index.get("paths", [])) == len(new_paths):
            index["paths"] = list(video["paths"])
        project.mark_dirty()
    return [path for path in new_paths if not path.is_file()]


def select_calcium_video(project: Project, video_id: str | None) -> None:
    if video_id != biological_network_state(project).selected_calcium_video_id:
        set_biological_network_field(project, "selected_calcium_video_id", video_id)
        project.mark_dirty()


def remove_calcium_video(project: Project, video_id: str | None = None) -> None:
    """Remove a video (the selected one by default); select the last left."""
    video_id = video_id or biological_network_state(project).selected_calcium_video_id
    set_biological_network_field(
        project,
        "calcium_videos",
        [
            v
            for v in biological_network_state(project).calcium_videos
            if v["id"] != video_id
        ],
    )
    if biological_network_state(project).selected_calcium_video_id == video_id:
        set_biological_network_field(
            project,
            "selected_calcium_video_id",
            (
                biological_network_state(project).calcium_videos[-1]["id"]
                if biological_network_state(project).calcium_videos
                else None
            ),
        )
    project.mark_dirty()


def load_single_calcium_video(project: Project, meta: dict) -> None:
    # Projects saved before multiple videos stored a single selected one.
    index = meta.get("calcium_scanimage_index")
    recording = acquisition_recording(project, (index or {}).get("run_id"))
    if recording is None and index is not None and "frames" in index:
        imager = imager_of(biological_network_state(project))
        compact = getattr(imager, "compact_index", None)
        recording = compact(index) if callable(compact) else index
    paths = meta.get("calcium_video_paths") or (recording or {}).get("paths", [])
    if not paths:
        return
    fps = meta.get("calcium_video_fps", (recording or {}).get("fps"))
    video = add_calcium_video(
        project,
        [pathlib.Path(p) for p in paths],
        float(fps) if fps is not None else None,
    )
    if recording is not None:
        if acquisition_recording(project, recording.get("run_id")) is recording:
            video["run_id"] = recording["run_id"]
        else:
            video["index"] = recording


def set_segmentation(project: Project, cell_segmentation: Segmentation | None) -> None:
    """Replace (or with ``None`` remove) the project's Cellpose data."""
    set_biological_network_field(project, "cell_segmentation", cell_segmentation)
    project.update_limits()
    project.mark_dirty()


def segmentation_cell_count(project: Project) -> int:
    """Neuron/stimulus-index-space count implied by the Cellpose data."""
    return cells_in(biological_network_state(project).cell_segmentation)


def remap_segmentation_indices(project: Project) -> list[str]:
    """
    Re-resolve ``TraceData.indices``/``SpikeData.spike_indices`` for every
    Suite2p-imported experiment against the current ``cellpose_data`` mapping.

    Trace/spike data carries its raw, pre-mapping Cellpose ROI id
    (``raw_cellpose_ids``) alongside the already-resolved ``indices``/
    ``spike_indices``. Whenever ``cellpose_data``'s mapping changes, call this to
    keep them in sync instead of leaving the old resolution in place.

    Returns
    -------
    list[str]
        Names of experiments whose data could not be remapped (e.g. the current
        mapping collides for their raw ids) - those are left unchanged rather than
        raising, so the caller can surface a warning.
    """
    project.history.clear()
    mapping = resolve_stimulus_to_roi(
        biological_network_state(project).cell_segmentation
    )
    failed: list[str] = []
    for name, experiment in project.experiments.items():
        for datum in experiment.data:
            if not isinstance(datum, TraceData | SpikeData):
                continue
            if datum.raw_roi_ids is None:
                continue
            try:
                new_ids = remap_raw_roi_ids(datum.raw_roi_ids, mapping)
            except ValueError:
                project.logger.warning(
                    f"Could not remap trace/spike indices for experiment "
                    f"'{name}' under the current Cellpose mapping",
                    exc_info=True,
                )
                failed.append(name)
                continue
            if isinstance(datum, TraceData):
                datum.indices = new_ids
            else:
                datum.spike_indices = new_ids
    project.mark_dirty()
    return failed


def neurons_trimmed(project: Project, kept_ids: list[int]) -> None:
    """Project.trim_to_neuron_ids kept ``kept_ids`` (renumbered 0..n-1):
    drop/renumber the segmentation's stimulus->ROI entries the same way, so
    a dropped neuron cannot leave a dangling mapping entry behind."""
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(kept_ids)}
    kept_ids_set = set(kept_ids)
    if (
        biological_network_state(project).cell_segmentation is not None
        and biological_network_state(project).cell_segmentation.stimulus_to_roi
    ):
        biological_network_state(project).cell_segmentation.stimulus_to_roi = {
            old_to_new[old_stim_id]: roi_id
            for old_stim_id, roi_id in (
                biological_network_state(
                    project
                ).cell_segmentation.stimulus_to_roi.items()
            )
            if old_stim_id in kept_ids_set
        }


def trim_to_mapped_neurons(project: Project) -> None:
    """
    Permanently keep only the neurons that have a Cellpose cell mapped to
    them (per ``cellpose_data.stimulus_to_cellpose_mapping``), discarding
    every other neuron from every StimArray and every experiment's
    TraceData/SpikeData/SynapseData. The kept neurons are re-indexed to a
    contiguous ``0..n_kept-1`` numbering (in mapping order), and
    ``stimulus_to_cellpose_mapping`` is rewritten to match.

    This is a one-way, in-memory change - the caller is responsible for
    having the result saved under a new file name rather than silently
    overwriting anything the trim discarded data from.

    Raises
    ------
    ValueError
        If there is no Cellpose data, or its stimulus mapping is empty
        (nothing to trim to).
    """
    if (
        biological_network_state(project).cell_segmentation is None
        or not biological_network_state(project).cell_segmentation.stimulus_to_roi
    ):
        raise ValueError(
            "No Cellpose input mapping to trim to - import Cellpose "
            "data with a mapping first."
        )
    kept_stim_ids = sorted(
        biological_network_state(project).cell_segmentation.stimulus_to_roi.keys()
    )
    project.trim_to_neuron_ids(kept_stim_ids)
    project.update_limits()
    project.mark_dirty()


# Archive and import hooks (called by Project through the biological network adapter) ----
#: Top-level archive entries of the segmentation in older files: raw
#: orientation since #601, and the older mirrored one (io.py migrates it).
_SEGMENTATION_ENTRIES = ("cellpose_data_v2", "cellpose_data")
_SEGMENTATION_KEY = "cellpose_import"


def _read_segmentation(zf: Any, *, networks: bool = True) -> Segmentation | None:
    """The segmentation an archive keeps with its data: the first biological
    network's (current layout; ``networks``), else the top-level copy of
    older files."""
    import json

    from neuroseq.io import load_from_zip
    from neuroseq.substrates.biological_network.adapter import (
        KIND as BIOLOGICAL_NETWORK,
    )
    from neuroseq.substrates.biological_network.adapter import segmentation_from_blob

    names = zf.namelist()
    if networks and "project_metadata.json" in names:
        meta = json.loads(zf.read("project_metadata.json"))
        for entry in meta.get("networks", []):
            blob = f"{entry.get('dir', '')}cellpose.zip"
            if (
                entry.get("kind") in (BIOLOGICAL_NETWORK, "slice")
                and "dir" in entry
                and blob in names
            ):
                return segmentation_from_blob(zf.read(blob))
    for entry in _SEGMENTATION_ENTRIES:
        found = load_from_zip(entry, zf)
        if found:
            return found.get(_SEGMENTATION_KEY)
    return None


def begin_load(project: Project, zf: Any, metadata: dict) -> None:
    """Version-2 archives (and version-3 ones written before biological networks)
    keep the network state as flat metadata keys; newer archives keep the same
    keys for one release. Read them into the detached state; finish_load
    decides once the networks are loaded."""
    data = _data(project)
    data.loading = True
    data.detached = (
        state_from_metadata(metadata, saved=True)
        if metadata
        else BiologicalNetworkState()
    )
    # Only older files' top-level copy: a network's own segmentation loads
    # with it (or stays inside it when it cannot load).
    data.legacy_segmentation = _read_segmentation(zf, networks=False)
    if metadata and "calcium_videos" not in metadata:
        load_single_calcium_video(project, metadata)


def finish_load(project: Project) -> None:
    data = _data(project)
    data.detached.cell_segmentation = data.legacy_segmentation
    data.legacy_segmentation = None
    data.loading = False
    adopt_legacy_state(project)


def prepare_save(project: Project) -> None:
    """Before saving: network state kept on the project without a biological
    network (e.g. device settings set before any biological network existed) becomes a
    biological network, so it is saved with it."""
    if not _data(project).detached.is_empty():
        attach_network(project)


def read_import_state(zf: Any) -> Segmentation | None:
    """The segmentation saved with another project's data (its ROI ids refer
    to it)."""
    return _read_segmentation(zf)


def apply_import_state(project: Project, segmentation: Segmentation | None) -> None:
    # Data saved without a segmentation has no ids to match; keep ours.
    if segmentation is not None:
        set_segmentation(project, segmentation)


# Data groups added together with calcium videos (one undoable edit) ------
def add_experiments_with_videos(
    project: Project,
    experiments: Sequence[Any],
    videos: Sequence[CalciumVideoSpec] = (),
    label: str = "Add data groups",
) -> None:
    """Add data groups and their calcium videos as one undoable edit: undo
    removes them all, movies included."""
    if not videos:
        project.add_experiments(experiments, label)
        return
    project.add_experiments(
        experiments,
        label,
        alongside=lambda: add_calcium_video_specs(project, videos),
        tracker=video_additions_tracker(project),
    )


def append_experimental_data_with_videos(
    project: Project,
    experiment_name: str,
    duration_seconds: float,
    new_data: Sequence[Any],
    time_offset_seconds: float,
    videos: Sequence[CalciumVideoSpec] = (),
) -> None:
    """Project.append_experimental_data, adding (and selecting) ``videos`` in
    the same undoable edit."""
    if not videos:
        project.append_experimental_data(
            experiment_name, duration_seconds, new_data, time_offset_seconds
        )
        return
    project.append_experimental_data(
        experiment_name,
        duration_seconds,
        new_data,
        time_offset_seconds,
        alongside=lambda: add_calcium_video_specs(project, videos),
        tracker=video_additions_tracker(project),
    )


def focused_network_id(project: Project) -> str | None:
    """The biological network biological network operations act on (see focus_biological_network)."""
    return _data(project).focused_id


# The four plugin roles, for shared code (imaging_ops) -----------------------
def role_plugin(project: Project, role: str) -> Any:
    """The plugin filling ``role`` (core.roles) for the project's current
    biological network; without one, the default plugin of the role. None:
    the role is empty or its plugin unavailable (why_role_unavailable)."""
    return roles.plugin_of(_role_state(project), role)


def why_role_unavailable(project: Project, role: str) -> str | None:
    return roles.why_unavailable(_role_state(project), role)


def _role_state(project: Project) -> Any:
    network = current_network(project)
    state = getattr(network, "biological_network_state", None)
    # Without a biological network: roles not chosen, so the defaults.
    return state if state is not None else BiologicalNetworkState()
