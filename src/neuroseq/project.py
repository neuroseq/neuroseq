from __future__ import annotations

import dataclasses
import datetime
import json
import logging
import os
import pathlib
import shutil
import tempfile
import uuid
import weakref
import zipfile
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from dataclasses import field
from inspect import ismethod
from typing import Any
from typing import Protocol
from typing import cast
from typing import overload

import numpy as np

from neuroseq.core.calibration import ARBITRARY_UNIT
from neuroseq.core.calibration import ChannelCalibration
from neuroseq.core.calibration import PortCalibrations
from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.capabilities import StateContinuity
from neuroseq.core.capabilities import modality_for_stim_type
from neuroseq.core.compile import BlockRequest
from neuroseq.core.compile import CompiledBlock
from neuroseq.core.extensions import AdoptsImports
from neuroseq.core.extensions import AdoptsOtherKinds
from neuroseq.core.extensions import AwaitsImports
from neuroseq.core.extensions import Checkpointable
from neuroseq.core.extensions import HasPluginRoles
from neuroseq.core.extensions import IncludesImportedData
from neuroseq.core.extensions import KeepsHistory
from neuroseq.core.extensions import KeepsProjectState
from neuroseq.core.extensions import MigratesProjects
from neuroseq.core.extensions import ReadsOlderFiles
from neuroseq.core.extensions import ReadsStimArrays
from neuroseq.core.extensions import SwitchesExecutionMode
from neuroseq.core.inputs import DeliveredInput
from neuroseq.core.links import LinkKind
from neuroseq.core.links import NetworkLink
from neuroseq.core.links import NeuronMap
from neuroseq.core.network import NetworkState
from neuroseq.core.network import NeuralNetwork
from neuroseq.core.network import new_network_id
from neuroseq.core.runs import Readout
from neuroseq.core.runs import RunHandle
from neuroseq.core.runs import RunProvenance
from neuroseq.core.runs import RunStatus
from neuroseq.core.substrates import ArchivePayload
from neuroseq.core.substrates import code_version
from neuroseq.core.substrates import substrate
from neuroseq.core.substrates import substrates
from neuroseq.core.substrates import unavailable_substrates
from neuroseq.core.unavailable import UnavailableNetwork
from neuroseq.data import CurveData
from neuroseq.data import Data
from neuroseq.data import Experiment
from neuroseq.data import InputData
from neuroseq.data import InputSegment
from neuroseq.data import SpikeData
from neuroseq.data import SynapseData
from neuroseq.data import TraceData
from neuroseq.data_kinds import dataset_kinds
from neuroseq.data_names import data_name_problem
from neuroseq.data_names import group_name_problem
from neuroseq.data_names import split_data_name
from neuroseq.data_names import unique_group_name
from neuroseq.data_names import unique_name
from neuroseq.io import _to_seconds
from neuroseq.io import append_to_zip
from neuroseq.io import load_from_zip
from neuroseq.project_history import ProjectCommand
from neuroseq.project_history import ProjectHistory
from neuroseq.project_history import StaleCommandError
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.stimulation.stim_timing import ensure_2d_stim_values
from neuroseq.stimulation.stim_timing import remap_stim_values_to_dt
from neuroseq.stimulation.stim_timing import seconds_to_samples_ceil
from neuroseq.stimulation.stim_timing import seconds_to_samples_nearest
from neuroseq.stimulation.stim_timing import stim_dt_matches
from neuroseq.stimulation.stim_timing import validate_stim_dt_seconds
from neuroseq.utils import append_data
from neuroseq.utils import find_by_name_and_type
from neuroseq.utils import get_downsample_factor


def _metadata_json_default(obj: object) -> object:
    """Convert numpy scalars/arrays in project metadata to plain JSON values."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _trace_data_neuron_count(data: TraceData) -> int:
    if data.indices.size > 0:
        return int(np.max(data.indices)) + 1
    if data.traces.ndim >= 1:
        return int(data.traces.shape[0])
    return 0


def _spike_data_neuron_count(data: SpikeData) -> int:
    if data.spike_indices.size == 0:
        return 0
    return int(np.max(data.spike_indices)) + 1


def _synapse_data_neuron_count(data: SynapseData) -> int:
    if data.values.ndim < 2:
        return 0
    return int(max(data.values.shape[0], data.values.shape[1]))


def _experiment_data_neuron_count(data: Data) -> int:
    if isinstance(data, TraceData):
        return _trace_data_neuron_count(data)
    if isinstance(data, SpikeData):
        return _spike_data_neuron_count(data)
    if isinstance(data, CurveData):
        return 0  # a relation y(x), not per neuron
    if isinstance(data, InputData):
        neurons = [n for n in data.channel_neurons if n is not None]
        return max(neurons) + 1 if neurons else 0
    return _synapse_data_neuron_count(data)


@dataclass
class ImportedComponents:
    """Parts read from another project file; ``None`` means not imported."""

    #: Networks read from the file (their substrates' read_v2_archive).
    networks: list[NeuralNetwork] = field(default_factory=list)
    experiments: dict[str, Experiment] | None = None
    #: What substrates read with the data, by kind (read_import_state).
    substrate_extras: dict[str, Any] = field(default_factory=dict)
    stim_arrays: dict[str, StimArray] | None = None


def _runnable(network: NeuralNetwork) -> bool:
    """Whether blocks can run on ``network`` (biological networks: not yet)."""
    return bool(network.capabilities().execution_modes - {ExecutionMode.NONE})


def _state_keepers() -> list[KeepsProjectState]:
    """Substrates that keep project state outside networks."""
    return [a for a in substrates() if isinstance(a, KeepsProjectState)]


def _older_file_readers() -> list[ReadsOlderFiles]:
    """Substrates that read their networks from version-2 archives."""
    return [a for a in substrates() if isinstance(a, ReadsOlderFiles)]


class CheckpointNetwork(NeuralNetwork, Checkpointable, Protocol):
    """A network that saves and restores named states."""


class Project:
    def __init__(
        self,
        filepath: str | pathlib.Path | None = None,
        report: Callable[[int], None] | None = None,
    ) -> None:
        # Whether this project has changes not yet written to filepath - used
        # to skip the "save before closing/discarding" prompts when there is
        # nothing to lose. Set by the mutating methods below and by callers
        # that change project state directly instead of through one of them
        # (see mark_dirty()'s docstring); cleared by save() and, defensively,
        # at the very end of this constructor regardless of how it got here.
        self.dirty = False
        # Bumped by mark_dirty(), so save() only clears ``dirty`` when nothing
        # changed while it was writing.
        self._change_count = 0
        self.history = ProjectHistory()
        self.history.subscribe(self._history_changed)
        self.filepath = None
        # Networks of any substrate, in display order; see neuroseq.core.
        self.networks: dict[str, NeuralNetwork] = {}
        self.active_network_id: str | None = None
        #: Data a substrate keeps on the project outside its networks, by
        #: substrate kind (e.g. network state waiting for a biological network).
        self.substrate_state: dict[str, Any] = {}
        # Network id -> name of the data group its runs are stored in.
        self._network_sessions: dict[str, str] = {}
        # Called with (network id, data group, whether the group is new)
        # whenever a run's data is stored (see on_run_stored).
        self._run_stored_listeners: list[
            Callable[[str, str, bool], None] | weakref.WeakMethod
        ] = []
        # Called with (network id, data group, block, handle) whenever a
        # block is submitted (see on_block_submitted).
        self._block_submitted_listeners: list[
            Callable[[str, str, CompiledBlock, RunHandle], None] | weakref.WeakMethod
        ] = []
        #: Network id -> palette slot of its colour (network_colors.py).
        self.network_colors: dict[str, int] = {}
        # Links between networks (same tissue, model twin, derived).
        self.links: list[NetworkLink] = []
        self.project_name: str | None = None
        self.project_section: str | None = None
        self.experiments: dict[str, Experiment] = {}
        self._stim_arrays: dict[str, StimArray] = {}
        # Files listed in an import dialog, by purpose (e.g. the raw calcium
        # TIFFs, #643), so reopening the dialog offers them again.
        self.import_file_lists: dict[str, list[str]] = {}
        #: Folder the project's import dialogs used last ("" = none yet).
        self.import_directory: str = ""

        self.max_ram_synapse_plot_matrix = 256
        self.max_ram_trace_plot_matrix = 256
        self.max_time_secs = 0.0
        self.data_time_secs = 0.0
        self.max_neurons = 0

        # Schema version of the most recently loaded archive (1 == pre-kinetic).
        # New archives are written at version 2.
        self._loaded_schema_version: int = 1

        self.logger = logging.getLogger(__name__)
        if filepath:
            # Substrate adapters register their archive codecs (e.g. Brian2
            # Quantities) when discovered; do that before decoding anything.
            substrates()
            self.filepath = pathlib.Path(filepath)
            self.logger.info(f"Loading project from '{filepath}'")
            with zipfile.ZipFile(filepath, "r", zipfile.ZIP_DEFLATED) as zf:
                _meta: dict = {}
                network_entries: list[dict] = []
                link_entries: list[dict] = []
                arbitrary_migrated = False
                self.experiments = load_from_zip("experimental_data", zf)
                self.stim_arrays = load_from_zip("stim_arrays", zf)
                if "project_metadata.json" in zf.namelist():
                    _meta = json.loads(zf.read("project_metadata.json"))
                # Substrates read what they keep outside networks (e.g. the
                # flat network-state keys of older archives) before the networks load.
                for keeper in _state_keepers():
                    keeper.begin_project_load(self, zf, _meta)
                if _meta:
                    self.import_file_lists = {
                        str(purpose): [str(path) for path in paths]
                        for purpose, paths in _meta.get("import_file_lists", {}).items()
                    }
                    self.import_directory = str(_meta.get("import_directory", ""))
                    self._loaded_schema_version = int(_meta.get("schema_version", 1))
                    network_entries = list(_meta.get("networks", []))
                    arbitrary_migrated = bool(
                        _meta.get("arbitrary_unit_migration")
                        or _meta.get("drive_migration")  # its earlier name
                    )
                    self.active_network_id = _meta.get("active_network_id")
                    self._network_sessions = dict(_meta.get("network_sessions", {}))
                    self.network_colors = {
                        str(k): int(v)
                        for k, v in dict(_meta.get("network_colors", {})).items()
                    }
                    link_entries = list(_meta.get("links", []))
                if any("dir" in entry for entry in network_entries):
                    self._load_networks(zf, network_entries, report)
                else:
                    self._load_v2_networks(zf, _meta, network_entries, report)
            self.links = [
                link
                for link in (NetworkLink.from_dict(e) for e in link_entries)
                if link.source_id in self.networks and link.target_id in self.networks
            ]
            for keeper in _state_keepers():
                keeper.finish_project_load(self)
            self._migrate_networks()
            # Networks read from the file get the stim arrays they read.
            for network in self.networks.values():
                self.sync_network_inputs(network)
            if not arbitrary_migrated:
                self._migrate_to_arbitrary()

        self.update_limits()
        # Constructing a Project (fresh or loaded from filepath) always
        # yields a clean baseline, regardless of anything above that
        # happened to route through a mutating method.
        self.dirty = False

    def mark_dirty(self) -> None:
        """Flag this project as having changes not yet saved to filepath.

        Call this directly wherever project state is changed without going
        through one of the mutating methods below (e.g. gui.py assigning
        ``project.networks`` or a biological network's state after a dialog
        accepts new state).
        """
        self._change_count += 1
        self.dirty = True

    def _history_changed(self, event: str) -> None:
        if event != "clear":
            self.mark_dirty()

    def _experiment_restorer(
        self, names: Sequence[str]
    ) -> Callable[[Mapping[str, Experiment | None] | None], None]:
        """Retain affected data versions without duplicating large NumPy buffers.

        The mutators using this helper replace array buffers (append_data does
        this too). They must never write into an existing buffer in place.
        Preserve object identity for callers holding an experiment or dataset.

        ``restore(expected)`` refuses (raising :class:`StaleCommandError` before
        changing anything) when a group's current object is not the one the
        command left there, e.g. after a same-named group was added outside
        the history.
        """
        order = list(self.experiments)
        states = {}
        for name in names:
            if name not in self.experiments:
                continue
            experiment = self.experiments[name]
            saved = copy(experiment)
            saved.timepoints = list(experiment.timepoints)
            saved.data = list(experiment.data)
            saved.runs = list(experiment.runs)
            saved.kinds = dict(experiment.kinds)
            states[name] = (
                experiment,
                saved,
                [(datum, vars(datum).copy()) for datum in experiment.data],
            )

        def restore(expected: Mapping[str, Experiment | None] | None = None) -> None:
            if expected is not None:
                for name in names:
                    if self.experiments.get(name) is not expected.get(name):
                        raise StaleCommandError(
                            f"Data group '{name}' was changed outside the undo history"
                        )
            for name in names:
                self.experiments.pop(name, None)
            for name, (experiment, saved, data_states) in states.items():
                experiment.name = saved.name
                experiment.description = saved.description
                experiment.duration = saved.duration
                experiment.timepoints = list(saved.timepoints)
                experiment.data = list(saved.data)
                experiment.network_id = saved.network_id
                experiment.runs = list(saved.runs)
                experiment.kinds = dict(saved.kinds)
                for datum, attributes in data_states:
                    vars(datum).update(attributes)
                self.experiments[name] = experiment
            # Restore display order, retaining any unrelated entries.
            ordered_names = [name for name in order if name in self.experiments]
            ordered_names.extend(name for name in self.experiments if name not in order)
            self.experiments = {name: self.experiments[name] for name in ordered_names}
            self.update_limits()

        return restore

    @contextmanager
    def edit_experiments(
        self,
        names: Sequence[str],
        label: str,
        *,
        tracker: Callable[[], tuple[Callable[[], None], Callable[[], None]]]
        | None = None,
    ) -> Iterator[None]:
        """Record the edits made to the named data groups as one undoable command.

        Edits inside the block must replace array buffers instead of writing
        into them (see :meth:`_experiment_restorer`). An exception rolls the
        groups back and records nothing. ``tracker`` makes other changes made
        inside the block part of the same command: called after the block,
        it returns (undo, redo) of those changes (e.g. calcium videos a
        substrate added alongside the data).
        """
        names = list(dict.fromkeys(names))
        undo = self._experiment_restorer(names)
        before = {name: self.experiments.get(name) for name in names}
        was_dirty = self.dirty
        finish_videos = tracker
        try:
            yield
        except Exception:
            undo(None)
            if finish_videos is not None:
                finish_videos()[0]()
            self.dirty = was_dirty
            raise
        else:
            redo = self._experiment_restorer(names)
            after = {name: self.experiments.get(name) for name in names}
            remove_videos, re_add_videos = (
                finish_videos() if finish_videos is not None else (None, None)
            )

            def do() -> None:
                redo(before)
                if re_add_videos is not None:
                    re_add_videos()

            def undo_command() -> None:
                undo(after)
                if remove_videos is not None:
                    remove_videos()

            # Data groups and movies only: input arrays are untouched.
            self.history.record_applied(
                ProjectCommand(label, do, undo_command, affects_inputs=False)
            )

    def set_import_files(self, purpose: str, paths: Sequence[str]) -> None:
        """Remember the files listed in ``purpose``'s import dialog.

        A convenience like the import folder: saved with the project's next
        save, but not by itself a reason to ask to save."""
        files = [str(path) for path in paths]
        if files:
            self.import_file_lists[purpose] = files
        else:
            self.import_file_lists.pop(purpose, None)

    def unique_experiment_name(self, base: str, also_taken: Iterable[str] = ()) -> str:
        """A valid, unused data group name made from ``base``: ``base``, or
        ``base (2)``, ``base (3)``, ... if taken by a data group or in
        ``also_taken`` (``"Simulation"`` always is), with ``'::'`` replaced
        (see ``data_names.unique_group_name``)."""
        return unique_group_name(base, [*self.experiments, *also_taken])

    def remove_experiments(self, names: Sequence[str]) -> None:
        """Delete a selection of data groups as one undoable edit."""
        self.remove_data(names)

    def remove_data(
        self,
        groups: Sequence[str] = (),
        datasets: Mapping[str, Sequence[Data]] | None = None,
    ) -> None:
        """Delete whole data groups and single data sets as one undoable edit.

        ``groups`` are removed with all their data. ``datasets`` maps a group
        name to data sets (matched by identity) removed from that group only, so
        deleting e.g. the calcium traces of a group leaves its other data and
        the project's input arrays untouched.
        """
        groups = [name for name in dict.fromkeys(groups) if name in self.experiments]
        removals = {
            name: [id(datum) for datum in data]
            for name, data in (datasets or {}).items()
            if name in self.experiments and name not in groups and data
        }
        if not groups and not removals:
            return
        label = "Delete data groups" if groups else "Delete data sets"
        with self.edit_experiments([*groups, *removals], label):
            for name in groups:
                del self.experiments[name]
            for name, ids in removals.items():
                experiment = self.experiments[name]
                experiment.data = [d for d in experiment.data if id(d) not in ids]
            self.update_limits()
            self.mark_dirty()

    def validate_data_name(self, name: str) -> str:
        """Return ``name`` stripped, or raise ``ValueError`` if it cannot be used
        as a data group or data set name (it is shown as ``group :: data``)."""
        problem = data_name_problem(name)
        if problem:
            raise ValueError(problem)
        return name.strip()

    def rename_experiment(self, name: str, new_name: str) -> None:
        """Rename a data group (keeping its place in the list) as one undoable edit."""
        new_name = self.validate_data_name(new_name)
        if new_name == name:
            return
        if name not in self.experiments:
            raise KeyError(f"Data group '{name}' does not exist")
        problem = group_name_problem(new_name, self.experiments)
        if problem:
            raise ValueError(problem)
        # The network whose runs this group holds keeps storing them here.
        owners = [n for n, group in self._network_sessions.items() if group == name]

        def sessions_to(group: str) -> None:
            for network_id in owners:
                self._network_sessions[network_id] = group

        def tracker() -> tuple[Callable[[], None], Callable[[], None]]:
            return (lambda: sessions_to(name), lambda: sessions_to(new_name))

        with self.edit_experiments(
            [name, new_name], "Rename data group", tracker=tracker
        ):
            experiment = self.experiments[name]
            experiment.name = new_name
            self.experiments = {
                (new_name if key == name else key): value
                for key, value in self.experiments.items()
            }
            sessions_to(new_name)
            self.mark_dirty()

    def set_experiment_description(self, name: str, description: str) -> None:
        """Change a data group's free-text description as one undoable edit."""
        experiment = self.experiments[name]
        if experiment.description == description:
            return
        with self.edit_experiments([name], "Edit data group description"):
            experiment.description = description
            self.mark_dirty()

    def rename_experiment_data(self, name: str, datum: Data, new_name: str) -> None:
        """Rename one data set of a data group as one undoable edit."""
        new_name = self.validate_data_name(new_name)
        if new_name == datum.name:
            return
        experiment = self.experiments[name]
        if not any(d is datum for d in experiment.data):
            raise KeyError(f"Data set '{datum.name}' is not in data group '{name}'")
        if any(
            d is not datum and d.name == new_name and type(d) is type(datum)
            for d in experiment.data
        ):
            raise ValueError(
                f"Data group '{name}' already has a data set named '{new_name}'."
            )
        with self.edit_experiments([name], "Rename data set"):
            old_name = datum.name
            datum.name = new_name
            # Its observable kind is kept by data-set name (shared with a
            # data set of another type of the same name: kept for that one).
            kind = experiment.kinds.get(old_name)
            shared = any(d.name == old_name for d in experiment.data)
            if kind is not None and not shared:
                kinds = dict(experiment.kinds)
                kinds.pop(old_name)
                kinds.setdefault(new_name, kind)
                experiment.kinds = kinds
            # Shared with a same-named data set of another type: the kind is
            # ambiguous, so it stays with that one and the renamed data set's
            # kind is inferred from its type.
            self.mark_dirty()

    def import_project(
        self,
        filepath: str | pathlib.Path,
        options: SaveLoadOptions,
        report: Callable[[int], None] | None = None,
    ) -> None:
        self.apply_import(self.read_import(filepath, options, report))

    def read_import(
        self,
        filepath: str | pathlib.Path,
        options: SaveLoadOptions,
        report: Callable[[int], None] | None = None,
    ) -> ImportedComponents:
        """Read the chosen parts of another project file without changing this one.

        Safe to run on a worker thread; pass the result to :meth:`apply_import`
        on the GUI thread, since that clears the undo history.
        """
        filepath = pathlib.Path(filepath)
        self.logger.info(
            f"Importing components from '{filepath}' into existing project"
        )
        components = ImportedComponents()
        with zipfile.ZipFile(filepath, "r", zipfile.ZIP_DEFLATED) as zf:
            meta = (
                json.loads(zf.read("project_metadata.json"))
                if "project_metadata.json" in zf.namelist()
                else {}
            )
            entries = [e for e in meta.get("networks", []) if "dir" in e]
            if options.include_model and entries:
                # The models (networks that simulate) of the file's networks.
                self.logger.info("  - importing the networks' models")
                for entry in entries:
                    network = self._archived_network(zf, entry, report)
                    if not network.capabilities().simulated:
                        continue
                    adapter = substrate(network.substrate)
                    if not options.include_simulation_data and adapter is not None:
                        # Without its run state (checkpoints, history).
                        network = adapter.from_archive(
                            adapter.to_archive(network, include_state=False),
                            network_id=network.id,
                            name=network.name,
                        )
                    components.networks.append(network)
            elif options.include_model:
                # A version-2 file: its models in the old layout.
                self.logger.info("  - importing the networks' models")
                for reader in _older_file_readers():
                    components.networks.extend(
                        legacy.network
                        for legacy in reader.read_v2_archive(
                            zf,
                            {},
                            [],
                            report,
                            include_state=options.include_simulation_data,
                            require_model=False,
                        )
                    )
            if options.include_experimental_data:
                self.logger.info("  - importing experimental data")
                components.experiments = load_from_zip("experimental_data", zf)
                # What substrates keep with the data (e.g. the segmentation
                # its ROI ids refer to).
                for keeper in _state_keepers():
                    extras = keeper.read_import_state(zf)
                    if extras is not None:
                        components.substrate_extras[keeper.kind] = extras
            if options.include_stim_arrays:
                self.logger.info("  - importing input arrays")
                components.stim_arrays = load_from_zip("stim_arrays", zf)
        return components

    def apply_import(self, components: ImportedComponents) -> list[str]:
        """Replace this project's parts with those from :meth:`read_import`.
        Returns why imported networks were left out (e.g. the project already
        holds as many of their kind as it may)."""
        # Replacing model/components is a new baseline, not a data command.
        self.history.clear()
        skipped: list[str] = []
        #: Imported networks whose id was taken here: old id -> new id.
        renamed_ids: dict[str, str] = {}
        for network in components.networks:
            # An imported model replaces ours where the network can adopt it.
            existing = self._network_of_kind(network.substrate)
            if isinstance(existing, AdoptsImports):
                ours = (
                    dict(existing.port_calibration)
                    if isinstance(existing, PortCalibrations)
                    else None
                )
                existing.adopt(network)
                if (
                    components.stim_arrays is None
                    and ours is not None
                    and isinstance(existing, PortCalibrations)
                ):
                    # Our input arrays stay: their calibration stays ours
                    # (the imported model's only for ports we lack).
                    existing.port_calibration = {**existing.port_calibration, **ours}
                if existing.id in self._network_sessions:
                    # Runs of the model taken over go into a new group.
                    self.start_new_session(existing.id)
                if existing.id != network.id:
                    # Its data groups are runs of the network that took it.
                    renamed_ids[network.id] = existing.id
                continue
            old_id = network.id
            if old_id in self.networks:
                # The same file imported twice, or a copy of this project.
                network.id = new_network_id()
            network.name = unique_name(
                network.name, (n.name for n in self.networks.values())
            )
            try:
                self.add_network(network)
            except ValueError as exc:
                self.logger.warning(f"Network {network.name!r} not imported: {exc}")
                skipped.append(f"{network.name}: {exc}")
                continue
            if network.id != old_id:
                renamed_ids[old_id] = network.id
        if components.experiments is not None:
            # The imported data groups follow their network to its new id.
            for experiment in components.experiments.values():
                if experiment.network_id in renamed_ids:
                    experiment.network_id = renamed_ids[experiment.network_id]
                for run in experiment.runs:
                    if run.get("network_id") in renamed_ids:
                        run["network_id"] = renamed_ids[run["network_id"]]
        if components.experiments is not None:
            self.experiments = components.experiments
            # Data saved without Cellpose data has no ids to match; keep ours.
            for kind, extras in components.substrate_extras.items():
                adapter = substrate(kind)
                if isinstance(adapter, KeepsProjectState):
                    adapter.apply_import_state(self, extras)
        if components.stim_arrays is not None:
            self.stim_arrays = components.stim_arrays
        self.update_limits()
        self.mark_dirty()
        return skipped

    def get_data_names(self, data_type: type[Data]) -> list[str]:
        """
        Get names of all data of the given type

        Parameters
        ----------
        data_type : type[TraceData | SpikeData | SynapseData]
            Type of data to get names for

        Returns
        -------
        list[str]
            List of data names that can be passed to get_data()
        """
        data_names = []
        for experiment in self.experiments.values():
            for datum in experiment.data:
                if isinstance(datum, data_type):
                    data_names.append(f"{experiment.name} :: {datum.name}")
        return data_names

    @overload
    def get_data(self, name: str, data_type: type[TraceData]) -> TraceData | None: ...
    @overload
    def get_data(self, name: str, data_type: type[SpikeData]) -> SpikeData | None: ...
    @overload
    def get_data(
        self, name: str, data_type: type[SynapseData]
    ) -> SynapseData | None: ...
    @overload
    def get_data(self, name: str, data_type: type[CurveData]) -> CurveData | None: ...
    @overload
    def get_data(self, name: str, data_type: type[InputData]) -> InputData | None: ...
    def get_data(
        self,
        name: str,
        data_type: type[Data],
    ) -> Data | None:
        """
        Get experimental data from the project

        Parameters
        ----------
        name : str
            Name of the data to get, as provided by get_data_names()
        data_type : type[TraceData | SpikeData | SynapseData]
            Type of data to get

        Returns
        -------
        TraceData | SpikeData | SynapseData | None
            The requested data, or None if not found
        """
        if name == "":
            return None
        self.logger.info(f"Getting '{name}' of type {data_type}")
        experiment_name, data_name = name.split(" :: ")
        return self._find_data(experiment_name, data_name, data_type, plot_budget=True)

    def _find_data(
        self,
        experiment_name: str,
        data_name: str,
        data_type: type[Data],
        *,
        plot_budget: bool,
    ) -> Data | None:
        experiment = self.experiments.get(experiment_name)
        if experiment is None:
            self.logger.info(f"  - experiment '{experiment_name}' not found")
            return None
        for data in experiment.data:
            if data.name == data_name and isinstance(data, data_type):
                if plot_budget and experiment.network_id is not None:
                    # Data a network produced keeps the plotting RAM budget the
                    # live simulation view had (imported data never had one).
                    return self._within_plot_budget(data)
                return data
        self.logger.info(f"  - data '{data_name}' not found")
        return None

    def _within_plot_budget(self, data: Data) -> Data:
        """A time-downsampled copy if ``data`` exceeds its plotting RAM budget."""
        if isinstance(data, TraceData):
            factor = get_downsample_factor(
                int(data.traces.size), self.max_ram_trace_plot_matrix, bits_per_float=32
            )
            if factor > 1:
                return TraceData(
                    data.name,
                    np.ascontiguousarray(data.traces[:, ::factor]),
                    data.indices,
                    data.units,
                    float(data.dt) * factor,
                    data.raw_roi_ids,
                )
        elif isinstance(data, SynapseData):
            factor = get_downsample_factor(
                int(data.values.size),
                self.max_ram_synapse_plot_matrix,
                bits_per_float=32,
            )
            if factor > 1:
                return SynapseData(
                    data.name,
                    np.ascontiguousarray(data.values[:, :, ::factor]),
                    data.timestamps[::factor],
                )
        return data

    def get_full_resolution_trace(self, name: str) -> TraceData | None:
        """Like ``get_data(name, TraceData)``, but without the plotting RAM
        budget (for exporting it)."""
        if not name:
            return None
        group, data_name = split_data_name(name)
        found = self._find_data(group, data_name, TraceData, plot_budget=False)
        return found if isinstance(found, TraceData) else None

    def data_duration_seconds(self, name: str) -> float:
        """Duration of the data group holding the data ``name``."""
        group = split_data_name(name)[0]
        experiment = self.experiments.get(group)
        return float(experiment.duration) if experiment is not None else 0.0

    def add_stim_array(self, stim_array: StimArray):
        stim_dt = validate_stim_dt_seconds(stim_array.dt)
        stim_array.values = ensure_2d_stim_values(stim_array.values)
        stim_array.dt = stim_dt
        self.history.clear()
        self.stim_arrays[stim_array.name] = stim_array
        self.update_limits()
        self.mark_dirty()

    def delete_stim_array(self, name: str):
        if name in self.stim_arrays:
            self.history.clear()
            del self.stim_arrays[name]
        self.update_limits()
        self.mark_dirty()

    def update_stim_array_properties(
        self, name: str, n_neurons: int, stim_type: StimType, units: str, dt: float
    ):
        dt = validate_stim_dt_seconds(dt)
        stim_array = self.stim_arrays[name]
        old_dt = validate_stim_dt_seconds(stim_array.dt)
        if not stim_dt_matches(old_dt, dt) or n_neurons != stim_array.values.shape[1]:
            self.history.clear()
        stim_array.stim_type = stim_type
        stim_array.units = units
        if not stim_dt_matches(old_dt, dt):
            stim_array.values = remap_stim_values_to_dt(
                stim_array.values,
                old_dt_seconds=old_dt,
                new_dt_seconds=dt,
            )
        stim_array.values = ensure_2d_stim_values(stim_array.values)
        stim_array.dt = dt
        current_n_neurons = int(stim_array.values.shape[1])
        if n_neurons < current_n_neurons:
            self.logger.info(
                f"Decreasing neurons in StimArray {name} from {current_n_neurons} to "
                f"{n_neurons} - trimming the rest of the project to match "
                "(same behavior as Trim to Mapped Neurons)"
            )
            self.trim_to_neuron_ids(list(range(n_neurons)))
        elif n_neurons > current_n_neurons:
            self.logger.info(
                f"Increasing neurons in StimArray {name} from {current_n_neurons} to {n_neurons}"
            )
            stim_array.values = np.pad(
                stim_array.values,
                ((0, 0), (0, n_neurons - current_n_neurons)),
                mode="constant",
                constant_values=0,
            )
        self.update_limits()
        self.mark_dirty()

    def replace_stim_values(
        self,
        name: str,
        values: np.ndarray,
        dt: float | None = None,
        label: str | None = None,
    ) -> None:
        """Replace a stim array's whole sample grid as one undoable edit.

        Use this instead of assigning ``values``/``dt`` directly: slice-based
        stimulation commands restore samples by index, so an unrecorded grid
        change would make them write into the wrong samples. Swapping the whole
        buffer (never writing into it) keeps every earlier command valid, because
        undo restores exactly the grid those commands were recorded on.
        """
        stim_array = self.stim_arrays[name]
        new_values = ensure_2d_stim_values(values)
        old_values = stim_array.values
        if new_values is old_values:
            new_values = new_values.copy()
        old_dt = validate_stim_dt_seconds(stim_array.dt)
        new_dt = old_dt if dt is None else validate_stim_dt_seconds(dt)

        def apply(applied_values: np.ndarray, applied_dt: float) -> None:
            stim_array.values = applied_values
            stim_array.dt = applied_dt
            self.update_limits()

        apply(new_values, new_dt)
        self.history.record_applied(
            ProjectCommand(
                label or f"Replace input {name}",
                lambda: apply(new_values, new_dt),
                lambda: apply(old_values, old_dt),
            )
        )
        self.mark_dirty()

    def rename_stim_array(self, name: str, new_name: str):
        self.history.clear()
        stim_array = self.stim_arrays.pop(name)
        stim_array.name = new_name
        self.stim_arrays[stim_array.name] = stim_array
        self.mark_dirty()

    def update_limits(self):
        self.max_time_secs = max(
            (_to_seconds(network.clock_head_s()) for network in self.networks.values()),
            default=0.0,
        )
        self.max_neurons = max(
            (len(network.neurons()) for network in self.networks.values()), default=0
        )
        for experiment in self.experiments.values():
            self.max_time_secs = max(
                self.max_time_secs, _to_seconds(experiment.duration)
            )
            for datum in experiment.data:
                self.max_neurons = max(
                    self.max_neurons,
                    _experiment_data_neuron_count(datum),
                )
        #: How far the data reach (run time), without the protocol design.
        self.data_time_secs = self.max_time_secs
        for stim_array in self.stim_arrays.values():
            stim_array.values = ensure_2d_stim_values(stim_array.values)
            stim_dt = validate_stim_dt_seconds(stim_array.dt)
            stim_array.dt = stim_dt
            self.max_time_secs = max(
                self.max_time_secs,
                _to_seconds(stim_dt) * float(stim_array.values.shape[0]),
            )
            n_stim_neurons = int(stim_array.values.shape[1])
            self.max_neurons = max(self.max_neurons, n_stim_neurons)
        for keeper in _state_keepers():
            self.max_neurons = max(
                self.max_neurons, int(keeper.neuron_count_hint(self))
            )

    def issues_with_appending_experimental_data(
        self,
        experiment_name: str,
        new_data: Sequence[Data],
    ) -> str:
        """
        Check for any issues with appending additional experimental data to an existing experiment

        Parameters
        ----------
        experiment_name : str
            Name of the experiment to append to
        new_data : Sequence[TraceData | SpikeData | SynapseData]
            List of data objects to be appended to the experiment

        Returns
        -------
        str
            Description of any issues found, or an empty string if no issues
        """
        if experiment_name not in self.experiments:
            return f"Experiment '{experiment_name}' does not exist"
        existing_experiment = self.experiments[experiment_name]

        for datum in new_data:
            if isinstance(datum, TraceData):
                existing_trace = find_by_name_and_type(
                    existing_experiment.data,
                    datum.name,
                    TraceData,
                )
                if existing_trace is None:
                    return (
                        f"Cannot append data '{datum.name}': data with this name and type "
                        f"does not exist in experiment '{experiment_name}'"
                    )
                if existing_trace.dt != datum.dt:
                    return (
                        f"Cannot append trace data '{datum.name}': dt does not match "
                        f"({existing_trace.dt} != {datum.dt})"
                    )
            elif isinstance(datum, SpikeData):
                existing_spike = find_by_name_and_type(
                    existing_experiment.data,
                    datum.name,
                    SpikeData,
                )
                if existing_spike is None:
                    return (
                        f"Cannot append data '{datum.name}': data with this name and type "
                        f"does not exist in experiment '{experiment_name}'"
                    )
            elif isinstance(datum, SynapseData):
                existing_synapse = find_by_name_and_type(
                    existing_experiment.data,
                    datum.name,
                    SynapseData,
                )
                if existing_synapse is None:
                    return (
                        f"Cannot append data '{datum.name}': data with this name and type "
                        f"does not exist in experiment '{experiment_name}'"
                    )
                if (
                    existing_synapse.values.shape[0] != datum.values.shape[0]
                    or existing_synapse.values.shape[1] != datum.values.shape[1]
                ):
                    return (
                        f"Cannot append synapse data '{datum.name}': number of neurons does not match "
                        f"({existing_synapse.values.shape[0]}x{existing_synapse.values.shape[1]} != "
                        f"{datum.values.shape[0]}x{datum.values.shape[1]})"
                    )
        return ""

    def append_experimental_data(
        self,
        experiment_name: str,
        duration_seconds: float,
        new_data: Sequence[Data],
        time_offset_seconds: float,
        *,
        alongside: Callable[[], None] | None = None,
        tracker: Callable[[], tuple[Callable[[], None], Callable[[], None]]]
        | None = None,
    ):
        """
        Append new experimental data to an existing experiment

        Parameters
        ----------
        experiment_name : str
            Name of the experiment to append to
        duration_seconds: float
            Duration in seconds of the new data to append
        new_data : Sequence[TraceData | SpikeData | SynapseData]
            List of data objects to append to the experiment
        time_offset_seconds : float
            Time in seconds at which to insert the new data.
        alongside, tracker
            Other changes made in the same undoable edit, and their undo
            tracker (see edit_experiments), e.g. calcium videos
        """
        if experiment_name not in self.experiments:
            self.logger.warning(
                f"Append requested but experiment '{experiment_name}' does not exist"
            )
            raise ValueError(f"Experiment '{experiment_name}' does not exist")
        self.logger.info(
            f"Appending experimental data to experiment '{experiment_name}'"
        )
        with self.edit_experiments(
            [experiment_name],
            "Append experimental data",
            tracker=tracker,
        ):
            if alongside is not None:
                alongside()
            existing_experiment = self.experiments[experiment_name]
            if time_offset_seconds is None:
                time_offset_seconds = existing_experiment.duration
            # match data by type and name and append
            for datum in new_data:
                existing_datum = next(
                    (
                        d
                        for d in existing_experiment.data
                        if d.name == datum.name and isinstance(d, type(datum))
                    ),
                    None,
                )
                if isinstance(datum, CurveData) or isinstance(
                    existing_datum, CurveData
                ):
                    # A relation y(x) has no time axis: the newer one replaces it.
                    existing_experiment.data = [
                        d for d in existing_experiment.data if d is not existing_datum
                    ] + [datum]
                elif isinstance(datum, InputData):
                    # Delivered input is placed by time, like a run's.
                    _place_block_input(
                        existing_experiment,
                        datum,
                        time_offset_seconds,
                        datum.end_s,
                    )
                elif existing_datum is not None and not isinstance(
                    existing_datum, InputData
                ):
                    self.logger.info(
                        f"  - appending '{datum.name}' to '{datum.name}' at {time_offset_seconds}s"
                    )
                    append_data(
                        existing_datum, datum, duration_seconds, time_offset_seconds
                    )
                else:
                    self.logger.warning(
                        f"'{datum.name}' not found when trying to append - adding new data instead of appending."
                    )
                    self.experiments[experiment_name].data.append(datum)
            for t in [time_offset_seconds, time_offset_seconds + duration_seconds]:
                if t not in existing_experiment.timepoints:
                    existing_experiment.timepoints.append(t)
            existing_experiment.timepoints.sort()
            existing_experiment.duration = max(
                existing_experiment.duration, time_offset_seconds + duration_seconds
            )
            self.update_limits()
            self.mark_dirty()

    def add_experiment(self, experiment: Experiment):
        """
        Add a new experiment to the model as one undoable edit

        Parameters
        ----------
        experiment : Experiment
            Experiment object to add

        Raises
        ------
        ValueError
            If an experiment with the same name already exists
        """
        self.add_experiments([experiment], label="Add data group")

    def add_experiments(
        self,
        experiments: Sequence[Experiment],
        label: str = "Add data groups",
        *,
        alongside: Callable[[], None] | None = None,
        tracker: Callable[[], tuple[Callable[[], None], Callable[[], None]]]
        | None = None,
    ) -> None:
        """Add several data groups as one undoable edit (e.g. a batch
        import): undo removes them all, with what ``alongside`` changed when
        ``tracker`` tracks it (see edit_experiments).

        Raises ``ValueError`` (adding nothing) if a name breaks the data-name
        rules (data_names: empty, ``'::'``, ``"Simulation"``) or is already
        used, by an existing group or twice among ``experiments``.
        """
        names = [experiment.name for experiment in experiments]
        for name in names:
            if name in self.experiments or names.count(name) > 1:
                self.logger.warning(
                    f"Add requested but experiment '{name}' already exists"
                )
                raise ValueError(f"Experiment '{name}' already exists")
            problem = group_name_problem(name, ())
            if problem:
                raise ValueError(problem)
        if not experiments and alongside is None:
            return
        with self.edit_experiments(names, label, tracker=tracker):
            for experiment in experiments:
                self.logger.info(
                    f"Adding experimental data for experiment '{experiment.name}'"
                )
                for t in [0.0, experiment.duration]:
                    if t not in experiment.timepoints:
                        experiment.timepoints.append(t)
                self.experiments[experiment.name] = experiment
            if alongside is not None:
                alongside()
            self.update_limits()
            self.mark_dirty()

    def add_experimental_data(
        self,
        experiment_name: str,
        data_list: list[Data],
    ):
        """
        Add experimental data as a new experiment to the project.

        Parameters
        ----------
        experiment_name : str
            Name of the experiment to create
        data_list : list[TraceData | SpikeData | SynapseData]
            List of data objects to add to the experiment

        Raises
        ------
        ValueError
            If an experiment with the same name already exists
        """
        if not data_list:
            raise ValueError("Cannot create experiment with empty data list")

        # Calculate duration from the data
        # All data should have the same duration, so we use the first one.
        # Traces are (neurons, samples): the duration comes from the samples.
        duration = (
            float(data_list[0].traces.shape[1]) * float(data_list[0].dt)
            if isinstance(data_list[0], TraceData)
            else 0.0
        )

        # Create and add the experiment
        experiment = Experiment(
            name=experiment_name,
            duration=duration,
            timepoints=[],
            data=data_list,
        )
        self.add_experiment(experiment)

    def add_results(
        self,
        group: str,
        datasets: Sequence[Data] = (),
        note: str = "",
        label: str = "Add results",
    ) -> None:
        """Add a routine's results to its data group ``group`` as one undoable
        edit: ``datasets`` (each replacing one of the same name and type, e.g.
        a strength-duration curve) and ``note`` appended to its description.
        Unlike place_block_data it does not touch the group's timeline."""
        if group not in self.experiments:
            raise KeyError(f"Experiment '{group}' does not exist")
        with self.edit_experiments([group], label):
            experiment = self.experiments[group]
            replaced = {(type(d), d.name) for d in datasets}
            experiment.data = [
                d for d in experiment.data if (type(d), d.name) not in replaced
            ] + list(datasets)
            if note:
                existing = experiment.description
                experiment.description = f"{existing}\n\n{note}" if existing else note
            self.update_limits()
            self.mark_dirty()

    def add_data_to_experiment(
        self,
        experiment_name: str,
        data: TraceData | SpikeData | SynapseData,
    ) -> None:
        """Append data to an existing experiment and keep timing metadata coherent."""
        experiment = self.experiments.get(experiment_name)
        if experiment is None:
            raise KeyError(f"Experiment '{experiment_name}' does not exist")

        with self.edit_experiments([experiment_name], "Add dataset"):
            experiment.data.append(data)
            if isinstance(data, TraceData):
                new_duration = float(data.traces.shape[1] * data.dt)
                if new_duration > experiment.duration:
                    experiment.duration = new_duration
                    if new_duration not in experiment.timepoints:
                        experiment.timepoints.append(new_duration)
                    experiment.timepoints.sort()
            self.update_limits()
            self.mark_dirty()

    def place_block_data(
        self,
        experiment_name: str,
        data: Sequence[TraceData | SpikeData],
        offset_seconds: float,
        duration_seconds: float,
        label: str = "Add block data",
        *,
        replace_spikes: bool = False,
    ) -> None:
        """Place the data of one block of a closed-loop routine in a data group.

        The group (created if needed) collects a whole routine run instead of one
        group per block: spikes are shifted by ``offset_seconds`` (block-relative
        times -> the stim array's timeline) and added to the spike dataset of the
        same name; a trace is resampled to that trace's ``dt`` and written at the
        offset, a gap before it holding the trace's last value. A trace overwrites
        what an earlier block left in its span; with ``replace_spikes`` the spikes
        there are replaced too (a recording's tail running into the next block).
        One undoable step.
        """
        if offset_seconds < 0 or duration_seconds < 0:
            raise ValueError("Block offset and duration must not be negative.")
        with self.edit_experiments([experiment_name], label):
            experiment = self.experiments.get(experiment_name)
            if experiment is None:
                experiment = Experiment(experiment_name, 0.0, [0.0], [])
                self.experiments[experiment_name] = experiment
            for datum in data:
                if isinstance(datum, SpikeData):
                    _place_block_spikes(
                        experiment,
                        datum,
                        offset_seconds,
                        duration_seconds if replace_spikes else 0.0,
                    )
                elif isinstance(datum, TraceData):
                    _place_block_trace(experiment, datum, offset_seconds)
                elif isinstance(datum, SynapseData):
                    _place_block_synapse(experiment, datum, offset_seconds)
                else:
                    raise TypeError(f"Cannot place {type(datum).__name__} data.")
            end = offset_seconds + duration_seconds
            experiment.duration = max(experiment.duration, end)
            experiment.timepoints = sorted(
                set(experiment.timepoints) | {offset_seconds, end}
            )
            self.update_limits()
            self.mark_dirty()

    def pad_stim_arrays(
        self, total_time_seconds: float, only_stim_name: str | None = None
    ):
        """
        Pad all StimArrays in the project to a length of total_time_seconds.

        A selected array is padded to the nearest sample, for duration editing.
        """
        for name, stim_array in self.stim_arrays.items():
            if only_stim_name is not None and name != only_stim_name:
                continue
            n_timestamps = stim_array.values.shape[0]
            array_time_secs = stim_array.dt * n_timestamps
            padding_required_secs = total_time_seconds - array_time_secs
            # Ignore float error in n * dt, or padding twice adds a sample.
            if padding_required_secs / stim_array.dt > 1e-6:
                n_pad = (
                    max(
                        0,
                        seconds_to_samples_nearest(total_time_seconds, stim_array.dt)
                        - n_timestamps,
                    )
                    if only_stim_name is not None
                    # Ceil within float tolerance: 0.2 s - 0.125 s is a hair
                    # over 75 ms and must not round up to 76 samples.
                    else max(
                        0,
                        seconds_to_samples_ceil(total_time_seconds, stim_array.dt)
                        - n_timestamps,
                    )
                )
                self.logger.info(
                    f"Adding {padding_required_secs}s / {n_pad} timestamps of padding to {name}: {stim_array.values.shape}"
                )
                self.stim_arrays[name].values = np.pad(
                    stim_array.values, pad_width=((0, n_pad), (0, 0))
                )
        self.update_limits()
        self.mark_dirty()

    def pad_stim_arrays_to_neuron_count(self, n_neurons: int) -> None:
        """
        Widen every StimArray along the neuron axis so it has at least
        ``n_neurons`` columns. New columns are filled with zeros (no
        stimulation). Arrays that are already wide enough are left untouched;
        arrays are never shrunk (so no user data is lost).

        Parameters
        ----------
        n_neurons : int
            Target minimum number of neuron columns.
        """
        if n_neurons <= 0:
            return
        if any(arr.values.shape[1] < n_neurons for arr in self.stim_arrays.values()):
            self.history.clear()
        for name, stim_array in self.stim_arrays.items():
            current_n_neurons = int(stim_array.values.shape[1])
            if current_n_neurons >= n_neurons:
                continue
            self.logger.info(
                f"Widening StimArray {name} from {current_n_neurons} to "
                f"{n_neurons} neurons: {stim_array.values.shape}"
            )
            stim_array.values = np.pad(
                stim_array.values,
                ((0, 0), (0, n_neurons - current_n_neurons)),
                mode="constant",
                constant_values=0,
            )
        self.update_limits()
        self.mark_dirty()

    def resize_stim_arrays_to_neuron_count(self, n_neurons: int) -> None:
        """
        Resize every StimArray along the neuron axis to *exactly* ``n_neurons``
        columns: grow with trailing zero columns or trim surplus columns. Used
        when the model's neuron count is reduced so the stim arrays follow the
        network size back down (``pad_stim_arrays_to_neuron_count`` only grows).

        Parameters
        ----------
        n_neurons : int
            Exact number of neuron columns to resize to.
        """
        if n_neurons <= 0:
            return
        if any(arr.values.shape[1] != n_neurons for arr in self.stim_arrays.values()):
            self.history.clear()
        for name, stim_array in self.stim_arrays.items():
            current_n_neurons = int(stim_array.values.shape[1])
            if current_n_neurons == n_neurons:
                continue
            self.logger.info(
                f"Resizing StimArray {name} from {current_n_neurons} to "
                f"{n_neurons} neurons: {stim_array.values.shape}"
            )
            if current_n_neurons < n_neurons:
                stim_array.values = np.pad(
                    stim_array.values,
                    ((0, 0), (0, n_neurons - current_n_neurons)),
                    mode="constant",
                    constant_values=0,
                )
            else:
                stim_array.values = stim_array.values[:, :n_neurons]
        self.update_limits()
        self.mark_dirty()

    def trim_to_neuron_ids(self, kept_ids: list[int]) -> None:
        """Keep only the given neuron/stim ids across every StimArray and
        every experiment's TraceData/SpikeData/SynapseData in the project,
        re-indexing the kept ones to a contiguous ``0..n_kept-1`` numbering
        (in the order given); substrates renumber what refers to neuron ids
        (``neurons_trimmed`` hook, e.g. a segmentation's mapping). Does not call `update_limits()` - callers do that once
        they're done (e.g. after also renaming/resizing the array that
        triggered the trim).

        Shared core behind trimming to the mapped neurons (biological networks) and `update_stim_array_properties()`'s
        neuron-count decrease (kept_ids = ``range(new_n_neurons)``) - both
        need the same project-wide consistency, not just a resize of the
        one array/dataset that triggered it.
        """
        self.history.clear()
        old_to_new = {old_id: new_id for new_id, old_id in enumerate(kept_ids)}

        for name, stim_array in self.stim_arrays.items():
            n_neurons = int(stim_array.values.shape[1])
            valid_ids = [i for i in kept_ids if i < n_neurons]
            if len(valid_ids) == n_neurons:
                continue
            self.logger.info(
                f"Trimming StimArray {name} from {n_neurons} to "
                f"{len(valid_ids)} neurons"
            )
            stim_array.values = stim_array.values[:, valid_ids]

        for exp_name, experiment in self.experiments.items():
            for datum in experiment.data:
                if isinstance(datum, TraceData):
                    keep_mask = np.isin(datum.indices, kept_ids)
                    if keep_mask.all():
                        continue
                    self.logger.info(
                        f"Trimming TraceData '{exp_name} :: {datum.name}' from "
                        f"{datum.traces.shape[0]} to {int(keep_mask.sum())} neurons"
                    )
                    datum.traces = datum.traces[keep_mask]
                    datum.indices = np.asarray(
                        [old_to_new[int(i)] for i in datum.indices[keep_mask]],
                        dtype=np.uint32,
                    )
                    if datum.raw_roi_ids is not None:
                        datum.raw_roi_ids = datum.raw_roi_ids[keep_mask]
                elif isinstance(datum, SpikeData):
                    keep_mask = np.isin(datum.spike_indices, kept_ids)
                    if keep_mask.all():
                        continue
                    self.logger.info(
                        f"Trimming SpikeData '{exp_name} :: {datum.name}': dropping "
                        f"{int((~keep_mask).sum())} spikes from removed neurons"
                    )
                    datum.spike_times = datum.spike_times[keep_mask]
                    datum.spike_indices = np.asarray(
                        [old_to_new[int(i)] for i in datum.spike_indices[keep_mask]],
                        dtype=np.uint32,
                    )
                    if datum.raw_roi_ids is not None:
                        datum.raw_roi_ids = datum.raw_roi_ids[keep_mask]
                elif isinstance(datum, SynapseData):
                    if datum.values.ndim < 2:
                        continue
                    n_pre, n_post = datum.values.shape[0], datum.values.shape[1]
                    if n_pre != n_post:
                        self.logger.warning(
                            f"Skipping SynapseData '{exp_name} :: {datum.name}': "
                            f"non-square neuron axes ({n_pre} x {n_post})"
                        )
                        continue
                    valid_ids = [i for i in kept_ids if i < n_pre]
                    if len(valid_ids) == n_pre:
                        continue
                    self.logger.info(
                        f"Trimming SynapseData '{exp_name} :: {datum.name}' from "
                        f"{n_pre} to {len(valid_ids)} neurons"
                    )
                    n_timesteps = datum.values.shape[2]
                    valid_ids_arr = np.asarray(valid_ids, dtype=np.int64)
                    datum.values = datum.values[
                        np.ix_(valid_ids_arr, valid_ids_arr, np.arange(n_timesteps))
                    ]
        for keeper in _state_keepers():
            keeper.neurons_trimmed(self, kept_ids)

    def loop_stim_arrays(self, n_loops: int) -> None:
        """Tile every stim array's values along the time axis."""
        if n_loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {n_loops}")
        if n_loops == 1:
            return
        self.history.clear()
        for stim_array in self.stim_arrays.values():
            stim_array.values = np.tile(stim_array.values, (n_loops, 1))
        self.update_limits()
        self.mark_dirty()

    def trim_stim_array_would_delete_data(self, total_time_seconds: float) -> bool:
        """
        Check whether trimming all StimArrays in the project to a length of total_time_seconds would delete data
        """
        for stim_array in self.stim_arrays.values():
            new_n_timestamps = seconds_to_samples_nearest(
                total_time_seconds, stim_array.dt
            )
            if new_n_timestamps < stim_array.values.shape[0] and np.any(
                stim_array.values[new_n_timestamps:, :] != 0
            ):
                return True
        return False

    def new_network(
        self,
        kind: str,
        config: Mapping[str, Any] | None = None,
        *,
        name: str | None = None,
        activate: bool = False,
    ) -> NeuralNetwork:
        """Create a network of substrate ``kind`` and add it (see add_network).

        ``config`` overrides the adapter's ``default_config()``; ``name``
        defaults to the substrate's name, made unique in the project.
        ``activate`` makes it the active network; otherwise it becomes active
        only when the project has none yet. ``ValueError`` when the substrate
        is unavailable or the project holds its maximum number."""
        adapter = substrate(kind)
        if adapter is None:
            reason = unavailable_substrates().get(kind)
            raise ValueError(reason or f"Unknown substrate '{kind}'.")
        if name is None:
            base = adapter.default_network_name
            name = unique_name(base, (n.name for n in self.networks.values()))
        network = adapter.create(
            {**adapter.default_config(), **(config or {})}, name=name
        )
        self.add_network(network, activate=activate)
        return network

    def add_network(self, network: NeuralNetwork, *, activate: bool = False) -> None:
        """Add a network (of any substrate). Not undoable: clears the history.
        It becomes the active network when ``activate`` is set, or when there
        is none yet and blocks can run on it."""
        adapter = substrate(network.substrate)
        limit = adapter.max_per_project if adapter else None
        same_kind = [
            n for n in self.networks.values() if n.substrate == network.substrate
        ]
        if limit is not None and len(same_kind) >= limit:
            raise ValueError(
                f"A project can hold at most {limit} {network.substrate} network(s)."
            )
        if network.id in self.networks:
            raise ValueError(f"Network id {network.id} is already in the project.")
        self.networks[network.id] = network
        self.sync_network_inputs(network)
        if activate or (self.active_network_id is None and _runnable(network)):
            self.active_network_id = network.id
        self.history.clear()
        self.update_limits()
        self.mark_dirty()

    def remove_network(self, network_id: str) -> None:
        """Remove a network and its links; its data groups stay."""
        del self.networks[network_id]
        self.links = [
            link
            for link in self.links
            if network_id not in (link.source_id, link.target_id)
        ]
        self._network_sessions.pop(network_id, None)
        if self.active_network_id == network_id:
            # The first network blocks can run on (as when a project opens);
            # None lets the next runnable network added become active.
            self.active_network_id = next(
                (n.id for n in self.networks.values() if _runnable(n)), None
            )
        self.history.clear()
        self.update_limits()
        self.mark_dirty()

    def add_link(
        self,
        kind: LinkKind,
        source_id: str,
        target_id: str,
        neuron_map: NeuronMap | None = None,
        note: str = "",
    ) -> NetworkLink:
        """Link two networks of the project (not undoable: clears the history)."""
        if source_id == target_id:
            raise ValueError("A link joins two different networks.")
        for network_id in (source_id, target_id):
            if network_id not in self.networks:
                raise KeyError(network_id)
        link = NetworkLink(
            uuid.uuid4().hex[:12],
            LinkKind(kind),
            source_id,
            target_id,
            neuron_map or NeuronMap(),
            note,
        )
        self.links.append(link)
        self.history.clear()
        self.mark_dirty()
        return link

    def update_link(self, link: NetworkLink) -> None:
        index = next(i for i, old in enumerate(self.links) if old.id == link.id)
        self.links[index] = link
        self.history.clear()
        self.mark_dirty()

    def remove_link(self, link_id: str) -> None:
        self.links = [link for link in self.links if link.id != link_id]
        self.history.clear()
        self.mark_dirty()

    def links_of(self, network_id: str) -> list[NetworkLink]:
        return [
            link
            for link in self.links
            if network_id in (link.source_id, link.target_id)
        ]

    def unattached_groups(self) -> list[str]:
        """Data groups no network claims (e.g. imported before networks)."""
        return [
            name
            for name, experiment in self.experiments.items()
            if experiment.network_id not in self.networks
        ]

    def attach_group(self, group: str, network_id: str | None) -> None:
        """Say which network ``group``'s data came from (None: no network).

        Fills in the kinds of its datasets that are not recorded yet (from
        their units); a recorded network grows to cover the data. One
        undoable step for the group."""
        if network_id is not None and network_id not in self.networks:
            raise KeyError(network_id)
        experiment = self.experiments[group]
        inferred = dataset_kinds(experiment.data)
        with self.edit_experiments([group], f"Attach {group}"):
            experiment = self.experiments[group]
            experiment.network_id = network_id
            experiment.kinds = {**inferred, **experiment.kinds}
        network = self.networks.get(network_id or "")
        if network is not None:
            neurons = max(
                (_experiment_data_neuron_count(d) for d in experiment.data), default=0
            )
            if isinstance(network, IncludesImportedData):
                network.include_data(neurons, tuple(experiment.kinds.values()))
            self.update_limits()
        self.mark_dirty()

    def rename_network(self, network_id: str, name: str) -> None:
        name = name.strip()
        if not name:
            raise ValueError("A network needs a name.")
        self.networks[network_id].name = name
        self.mark_dirty()

    def network(self, network_id: str) -> NeuralNetwork:
        return self.networks[network_id]

    def active_network(self) -> NeuralNetwork | None:
        if self.active_network_id in self.networks:
            return self.networks[self.active_network_id]  # type: ignore[index]
        # Without a choice, the first network blocks can run on.
        return next(
            (n for n in self.networks.values() if _runnable(n)),
            None,
        )

    def set_active_network(self, network_id: str | None) -> None:
        if network_id is not None and network_id not in self.networks:
            raise KeyError(network_id)
        self.active_network_id = network_id

    def set_execution_mode(self, network_id: str, mode: str) -> None:
        """Run the network's next blocks directly or hand them off (networks
        that offer both, e.g. a biological network). Saved with the project."""
        network = self.networks[network_id]
        if not isinstance(network, SwitchesExecutionMode):
            raise ValueError(f"'{network.name}' has a single execution mode.")
        if network.execution_mode == str(mode):
            return
        network.set_execution_mode(str(mode))
        self.mark_dirty()

    def set_network_plugin(self, network_id: str, role: str, key: str) -> None:
        """Choose the plugin filling ``role`` of a network built from plugin
        roles (e.g. a biological network's segmenter; "" leaves it empty).
        Saved with the project."""
        network = self.networks[network_id]
        if not isinstance(network, HasPluginRoles):
            raise ValueError(f"'{network.name}' has no plugin roles.")
        if network.plugin_key(role) == key:
            return
        network.set_plugin(role, key)
        self.mark_dirty()

    def active_clock_head_s(self) -> float:
        """Network time of the active network (0 without networks)."""
        network = self.active_network()
        return float(network.clock_head_s()) if network is not None else 0.0

    def network_of_kind(self, kind: str) -> NeuralNetwork | None:
        """The first network of a substrate kind, if any."""
        return next((n for n in self.networks.values() if n.substrate == kind), None)

    _network_of_kind = network_of_kind

    def network_clock_head_s(self, kind: str) -> float:
        """Clock of the first network of ``kind`` (0 if there is none)."""
        network = self.network_of_kind(kind)
        return float(network.clock_head_s()) if network is not None else 0.0

    def session_group_of_kind(self, kind: str) -> str | None:
        """Session data group of the first network of ``kind``, if any."""
        network = self.network_of_kind(kind)
        return self.session_group_name(network.id) if network is not None else None

    def is_simulated_data(self, name: str) -> bool:
        """Whether the dataset ``name`` was produced by a network that
        simulates (a model), not recorded from hardware or tissue."""
        experiment = self.experiments.get(split_data_name(name)[0])
        if experiment is None or experiment.network_id is None:
            return False
        network = self.networks.get(experiment.network_id)
        return network is not None and network.capabilities().simulated

    @property
    def stim_arrays(self) -> dict[str, StimArray]:
        """The project's input arrays, by name."""
        return self._stim_arrays

    @stim_arrays.setter
    def stim_arrays(self, arrays: dict[str, StimArray]) -> None:
        # Networks reading named inputs keep a reference to this dict, so a
        # new dict (a load, an import, a test) reaches them here.
        self._stim_arrays = arrays
        for network in self.networks.values():
            self.sync_network_inputs(network)

    def sync_network_inputs(self, network: NeuralNetwork) -> None:
        """Networks that learn their inputs from the stim arrays get them."""
        if isinstance(network, ReadsStimArrays):
            network.set_stim_arrays(self.stim_arrays)

    def session_group_name(self, network_id: str) -> str:
        """The data group a network's runs are stored in.

        Remembered per network (and saved). If the user deleted the group
        the name is reused; if another network's or imported data took the
        name meanwhile, a fresh unique name is chosen.
        """
        name = self._network_sessions.get(network_id)
        if name is not None:
            holder = self.experiments.get(name)
            if holder is None or holder.network_id == network_id:
                return name
        name = unique_group_name(self.networks[network_id].name, self.experiments)
        self._network_sessions[network_id] = name
        return name

    def protocol_duration_seconds(self, names: Sequence[str] | None = None) -> float:
        """Length of the protocol (the longest of the input arrays ``names``,
        default all), ``0.0`` without arrays."""
        arrays = [
            self.stim_arrays[n]
            for n in (self.stim_arrays if names is None else names)
            if n in self.stim_arrays
        ]
        return max(
            (float(a.dt) * float(a.values.shape[0]) for a in arrays), default=0.0
        )

    def delivery_request(
        self,
        network_id: str,
        seconds: float | None = None,
        *,
        span_s: tuple[float, float] | None = None,
        repeat: bool | None = None,
        stim_names: Sequence[str] | None = None,
        label: str = "",
    ) -> BlockRequest:
        """The block delivering protocol span ``span_s`` (default: the whole
        protocol) on a network, from its clock.

        The block lasts ``seconds`` (default: the span's length). Past the
        span it is filled with zeros, or with the span repeated (``repeat``;
        default: when the network repeats periodic input, capability
        ``input_extension == "tile"``). Arrays are cut block-local (row 0 at
        the clock) and at least as wide as the network's channel count; the
        design arrays are not changed."""
        network = self.networks[network_id]
        self.sync_network_inputs(network)
        names = list(self.stim_arrays) if stim_names is None else list(stim_names)
        arrays = [self.stim_arrays[name] for name in names]
        protocol_s = self.protocol_duration_seconds(names)
        a, b = (0.0, protocol_s) if span_s is None else span_s
        a, b = max(0.0, float(a)), max(float(a), float(b))
        duration = (b - a) if seconds is None else max(0.0, float(seconds))
        if repeat is None:
            repeat = network.capabilities().input_extension == "tile"
        assignment = network.default_id_assignment()
        blocks = tuple(
            _block_local(stim, a, b, duration, repeat, assignment.n_channels)
            for stim in arrays
        )
        clock = float(network.clock_head_s())
        return BlockRequest(
            blocks, (clock, clock + duration), assignment, label, (a, b)
        )

    def compile_block(self, network_id: str, request: BlockRequest) -> CompiledBlock:
        """Compile a block (see delivery_request) on its network."""
        network = self.networks[network_id]
        self.sync_network_inputs(network)
        if network.state() in (NetworkState.DEFINED, NetworkState.FAULTED):
            # Prepare first (again after a fault: e.g. the rig is connected
            # now, or a helper restarts); compile reports a remaining fault.
            network.prepare()
        return network.compile(request)

    def compile_run(
        self,
        network_id: str,
        seconds: float | None = None,
        *,
        span_s: tuple[float, float] | None = None,
        repeat: bool | None = None,
        stim_names: Sequence[str] | None = None,
        label: str = "",
    ) -> CompiledBlock:
        """delivery_request, compiled."""
        return self.compile_block(
            network_id,
            self.delivery_request(
                network_id,
                seconds,
                span_s=span_s,
                repeat=repeat,
                stim_names=stim_names,
                label=label,
            ),
        )

    def submit_block(
        self,
        block: CompiledBlock,
        *,
        accepted_issue_codes: Sequence[str] = (),
        group: str | None = None,
        broadcast_id: str | None = None,
    ) -> RunHandle:
        """Run a compiled block; its readout is stored when it arrives, in the
        network's session group or in ``group`` (one group per routine run, or
        per hardware delivery). ``broadcast_id`` ties the runs of one input
        broadcast to several networks together in their provenance."""
        network = self.networks[block.network_id]
        started_at = _now_iso()
        handle = network.submit(block)
        target = self.session_group_name(network.id) if group is None else group

        def provenance(readout: Readout | None) -> RunProvenance:
            return RunProvenance(
                run_id=handle.run_id,
                network_id=network.id,
                network_name=network.name,
                substrate=network.substrate,
                code_version=code_version(network),
                execution_mode=block.execution_mode,
                stim_arrays=tuple(stim.name for stim in block.request.stim_arrays),
                content_hash=block.content_hash,
                window_s=block.request.window_s,
                started_at=started_at,
                finished_at=None if readout is None else _now_iso(),
                accepted_issues=tuple(accepted_issue_codes),
                time_scale=1.0 if readout is None else float(readout.time_scale),
                broadcast_id=broadcast_id,
                inputs=tuple(d.port for d in block.delivered),
                protocol_span_s=block.request.protocol_span_s,
            )

        def on_done(readout: Readout | None) -> None:
            if readout is None or readout.stored_group is not None:
                return  # nothing recorded, or already in its data group
            if block.network_id not in self.networks:
                return  # removed meanwhile; nothing to attach the data to
            groups_before = set(self.experiments)
            stored = self.store_readout(
                network,
                readout,
                provenance(readout),
                group=group,
                delivered=block.delivered,
            )
            if stored in self.experiments:
                self._notify_run_stored(network.id, stored, stored not in groups_before)

        if handle.status == RunStatus.AWAITING_IMPORT and block.delivered:
            # A hand-off: its input is recorded when its files are written
            # (now); the recording's import later takes it over.
            self.store_handed_off_input(network, block, provenance(None), target)
        handle.on_done(on_done)
        self._notify_block_submitted(network.id, target, block, handle)
        return handle

    def store_handed_off_input(
        self,
        network: NeuralNetwork,
        block: CompiledBlock,
        provenance: RunProvenance,
        group: str,
    ) -> None:
        """Record what a handed-off block delivers in ``group`` (one undoable
        step); attach_import_to_pending_run moves it to the recording."""
        start = float(block.request.window_s[0])
        with self.edit_experiments([group], f"Hand off to {network.name}"):
            experiment = self.experiments.get(group)
            if experiment is None:
                experiment = Experiment(group, 0.0, [0.0], [])
                self.experiments[group] = experiment
            for datum in _input_datasets(block.delivered, provenance.run_id):
                _place_block_input(experiment, datum, start, block.request.duration_s)
            experiment.network_id = network.id
            end = start + block.request.duration_s
            experiment.duration = max(experiment.duration, end)
            experiment.timepoints = sorted(set(experiment.timepoints) | {start, end})
            self.update_limits()
            self.mark_dirty()

    def on_block_submitted(
        self, callback: Callable[[str, str, CompiledBlock, RunHandle], None]
    ) -> Callable[[], None]:
        """Call ``callback(network_id, group, block, handle)`` whenever a
        block is submitted (its delivered input is known before its data
        arrive); returns unsubscribe. Bound methods are held weakly."""
        listener = weakref.WeakMethod(callback) if ismethod(callback) else callback
        self._block_submitted_listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self._block_submitted_listeners:
                self._block_submitted_listeners.remove(listener)

        return unsubscribe

    def _notify_block_submitted(
        self, network_id: str, group: str, block: CompiledBlock, handle: RunHandle
    ) -> None:
        for listener in tuple(self._block_submitted_listeners):
            callback = (
                listener() if isinstance(listener, weakref.WeakMethod) else listener
            )
            if callback is None:
                self._block_submitted_listeners.remove(listener)
                continue
            try:
                callback(network_id, group, block, handle)
            except Exception:
                self.logger.exception("Block-submitted listener failed")

    def on_run_stored(
        self, callback: Callable[[str, str, bool], None]
    ) -> Callable[[], None]:
        """Call ``callback(network_id, group, created)`` whenever a submitted
        block's data is stored (a Run, or a routine's block in its own data
        group); returns unsubscribe. Bound methods are held weakly."""
        listener = weakref.WeakMethod(callback) if ismethod(callback) else callback
        self._run_stored_listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self._run_stored_listeners:
                self._run_stored_listeners.remove(listener)

        return unsubscribe

    def _notify_run_stored(self, network_id: str, group: str, created: bool) -> None:
        for listener in tuple(self._run_stored_listeners):
            callback = (
                listener() if isinstance(listener, weakref.WeakMethod) else listener
            )
            if callback is None:
                self._run_stored_listeners.remove(listener)
                continue
            try:
                callback(network_id, group, created)
            except Exception:
                self.logger.exception("Run-stored listener failed")

    def attach_import_to_pending_run(
        self, network_id: str, run_id: str, group: str
    ) -> None:
        """The data group ``group`` holds the recording of a block that the
        network ``network_id`` handed off: record the run's provenance on it
        and finish the run (one undoable step for the group)."""
        network = self.networks[network_id]
        if not isinstance(network, AwaitsImports):
            raise ValueError(f"'{network.name}' does not hand runs off.")
        experiment = self.experiments[group]
        pending = network.pending_run(run_id)
        # The import is the block's readout (a routine measures it), timed from
        # the block's start like the recording.
        record = network.complete_pending(
            run_id,
            Readout(
                list(experiment.data),
                {
                    str(name): ObservableKind(kind)
                    for name, kind in dict(getattr(experiment, "kinds", {})).items()
                    if kind in ObservableKind._value2member_map_
                },
                float((pending or {}).get("window_s", (0.0,))[0]),
                stored_group=group,
            ),
        )
        provenance = RunProvenance(
            run_id=run_id,
            network_id=network.id,
            network_name=network.name,
            substrate=network.substrate,
            code_version=code_version(network),
            execution_mode=ExecutionMode.HANDOFF,
            stim_arrays=(str(record.get("stim_array", "")),),
            content_hash=str(record.get("content_hash", "")),
            window_s=(float(record["window_s"][0]), float(record["window_s"][1])),
            started_at=str(record.get("written_at", "")),
            finished_at=_now_iso(),
        )
        # The input recorded when the block was handed off moves to the
        # recording, on the recording's time axis (it starts with the block).
        holders = [
            name
            for name, held in self.experiments.items()
            if name != group
            and any(
                isinstance(d, InputData) and any(s.run_id == run_id for s in d.segments)
                for d in held.data
            )
        ]
        with self.edit_experiments(
            [group, *holders], f"Attach {group} to {record['label']}"
        ):
            experiment = self.experiments[group]
            experiment.network_id = network.id
            moved_inputs: list[str] = []
            for name in holders:
                for datum in self.experiments[name].data:
                    if not isinstance(datum, InputData):
                        continue
                    mine = [s for s in datum.segments if s.run_id == run_id]
                    if not mine:
                        continue
                    datum.segments = [s for s in datum.segments if s.run_id != run_id]
                    t0 = float(mine[0].t0_s)
                    _place_block_input(
                        experiment,
                        InputData(
                            datum.name,
                            datum.units,
                            datum.dt,
                            datum.channel_neurons,
                            [
                                InputSegment(
                                    float(s.t0_s) - t0,
                                    s.values,
                                    s.run_id,
                                    s.protocol,
                                    s.protocol_hash,
                                    s.gain,
                                )
                                for s in mine
                            ],
                            datum.stim_type,
                        ),
                        0.0,
                        max(
                            float(s.t0_s) - t0 + s.rows * float(datum.dt) for s in mine
                        ),
                    )
                    moved_inputs.append(datum.name)
                holder = self.experiments[name]
                # Inputs left without runs go; so does a group left empty
                # (e.g. the one the hand-off was recorded in).
                holder.data = [
                    d
                    for d in holder.data
                    if not (isinstance(d, InputData) and not d.segments)
                ]
                if not holder.data:
                    del self.experiments[name]
            provenance = dataclasses.replace(provenance, inputs=tuple(moved_inputs))
            experiment.runs = [*experiment.runs, provenance.to_dict()]
        self.mark_dirty()

    def compile_broadcast(
        self,
        network_ids: Sequence[str],
        seconds: float | None = None,
        *,
        span_s: tuple[float, float] | None = None,
        repeat: bool | None = None,
    ) -> list[CompiledBlock]:
        """Compile the protocol for each network (from its own clock), all
        before any runs, so every report can be shown at once."""
        return [
            self.compile_run(network_id, seconds, span_s=span_s, repeat=repeat)
            for network_id in network_ids
        ]

    def run_broadcast(
        self,
        network_ids: Sequence[str],
        seconds: float | None = None,
        *,
        span_s: tuple[float, float] | None = None,
        repeat: bool | None = None,
    ) -> tuple[str, list[RunHandle]]:
        """Run the same input on several networks, one after another (scripts
        and tests; the GUI waits for each run). Raises ``ValueError`` with the
        reports when any block has errors. Returns the broadcast id."""
        blocks = self.compile_broadcast(
            network_ids, seconds, span_s=span_s, repeat=repeat
        )
        problems = [
            f"{self.networks[b.network_id].name}:\n{b.report.summary()}"
            for b in blocks
            if not b.report.ok
        ]
        if problems:
            raise ValueError("\n\n".join(problems))
        broadcast_id = uuid.uuid4().hex[:12]
        handles = [
            self.submit_block(
                block,
                accepted_issue_codes=[i.code for i in block.report.warnings],
                broadcast_id=broadcast_id,
            )
            for block in blocks
        ]
        return broadcast_id, handles

    def run_network(
        self,
        seconds: float | None = None,
        network_id: str | None = None,
        *,
        span_s: tuple[float, float] | None = None,
        repeat: bool | None = None,
    ) -> RunHandle:
        """Deliver the protocol (``span_s``, default all of it) for ``seconds``
        (default: its length) on a network (scripts, console, tests).

        Raises ``ValueError`` with the report when the block has errors;
        warnings are accepted. With the default synchronous executor the
        returned handle has already finished.
        """
        if network_id is None:
            network = self.active_network()
            if network is None:
                raise ValueError("The project has no network to run.")
            network_id = network.id
        block = self.compile_run(network_id, seconds, span_s=span_s, repeat=repeat)
        if not block.report.ok:
            raise ValueError(block.report.summary())
        return self.submit_block(
            block, accepted_issue_codes=[i.code for i in block.report.warnings]
        )

    def store_readout(
        self,
        network: NeuralNetwork,
        readout: Readout,
        provenance: RunProvenance,
        *,
        group: str | None = None,
        delivered: Sequence[DeliveredInput] = (),
    ) -> str:
        """Put a run's data, and the input it ``delivered``, into the
        network's session group, or ``group`` (one undoable step); returns
        the group name."""
        session = group is None
        group = self.session_group_name(network.id) if group is None else group
        if not readout.datasets and not delivered:
            return group  # nothing recorded: no (empty) data group
        existing = self.experiments.get(group)
        if session and existing is not None and not _fits(existing, readout.datasets):
            # Records other neurons (e.g. the model was rebuilt): a new
            # session group, never dropping the run's data.
            group = self.start_new_session(network.id)
            existing = None
        start = float(readout.t0_s)
        refilled = False
        if session and start > 0:
            group_end = existing.duration if existing is not None else 0.0
            # One sample of slack: a network's clock may round past the
            # requested stop.
            slack = max(
                [
                    float(d.dt)
                    for d in (existing.data if existing else [])
                    if isinstance(d, TraceData)
                ]
                # Networks recording no traces: their clock's step.
                + [float(network.capabilities().clock_resolution_s or 0.0)]
                + [1e-6]
            )
            if existing is None or start > group_end + slack:
                # A new session group mid-run (e.g. after its group was
                # deleted) or a gap (a run was undone): fill it with what the
                # network really simulated rather than inventing data.
                history = (
                    network.history_readout()
                    if isinstance(network, KeepsHistory)
                    else None
                )
                if history is not None:
                    readout = history
                    start = float(readout.t0_s)
                    refilled = True
        stop = float(provenance.window_s[1])
        continuous = (
            network.capabilities().state_continuity == StateContinuity.CONTINUOUS
        )
        clock = float(network.clock_head_s())
        if continuous and start <= clock < stop - 1e-9:
            # Stopped early: the data reach the network's clock only.
            stop = clock
            provenance = dataclasses.replace(
                provenance, window_s=(provenance.window_s[0], stop)
            )
        # A session run starting inside its group (e.g. after a checkpoint
        # restore) replaces the timeline after it.
        cut_after = (
            stop
            if session
            and existing is not None
            and start < existing.duration - 1e-9
            and continuous
            # The whole history replaces the group: no timeline discarded.
            and not refilled
            else None
        )
        # The input goes where the block started, for as long as it ran.
        input_start = float(provenance.window_s[0])
        inputs = _input_datasets(delivered, provenance.run_id)
        self._place_readout(
            group,
            network.id,
            readout,
            start,
            max(0.0, stop - start),
            provenance,
            cut_after=cut_after,
            inputs=(inputs, input_start, max(0.0, stop - input_start)),
        )
        return group

    def start_new_session(self, network_id: str) -> str:
        """Store the network's next runs in a new data group (e.g. after its
        model was replaced); the earlier group keeps its data. Returns the
        new group's name."""
        name = unique_group_name(self.networks[network_id].name, self.experiments)
        self._network_sessions[network_id] = name
        return name

    def _place_readout(
        self,
        group: str,
        network_id: str,
        readout: Readout,
        offset: float,
        duration: float,
        provenance: RunProvenance,
        *,
        cut_after: float | None = None,
        inputs: tuple[Sequence[InputData], float, float] = ((), 0.0, 0.0),
    ) -> None:
        label = f"Run on {provenance.network_name}"
        datasets = [
            d
            for d in readout.datasets
            if isinstance(d, (TraceData, SpikeData, SynapseData))
        ]
        input_data, input_offset, input_duration = inputs

        def place(experiment: Experiment) -> None:
            _place_datasets(experiment, datasets, offset, duration)
            for datum in input_data:
                _place_block_input(experiment, datum, input_offset, input_duration)
            end = input_offset + input_duration
            if input_data and end > experiment.duration:
                experiment.duration = end
                experiment.timepoints = sorted(
                    set(experiment.timepoints) | {input_offset, end}
                )

        def annotate(experiment: Experiment) -> None:
            experiment.network_id = network_id
            experiment.runs = [*experiment.runs, provenance.to_dict()]
            experiment.kinds = {
                **experiment.kinds,
                **{name: str(kind) for name, kind in readout.kinds.items()},
            }

        existing = self.experiments.get(group)
        if existing is not None and (
            cut_after is not None
            or not _appends_only(existing, datasets, offset)
            or not _appends_only(existing, input_data, input_offset)
        ):
            # Overwrites earlier data (e.g. after a checkpoint restore): the
            # general path snapshots the group for undo.
            with self.edit_experiments([group], label):
                experiment = self.experiments[group]
                place(experiment)
                if cut_after is not None:
                    _cut_after(experiment, cut_after, runs_from=offset)
                annotate(experiment)
                self.update_limits()
                self.mark_dirty()
            return

        # Appending (the usual case): undo truncates, redo re-places this
        # block, so the history holds O(block) data, not copies of the group.
        state_before = None if existing is None else _group_extent(existing)

        def apply() -> None:
            experiment = self.experiments.get(group)
            if experiment is None:
                experiment = Experiment(group, 0.0, [0.0], [])
                self.experiments[group] = experiment
            place(experiment)
            annotate(experiment)
            self.update_limits()

        def revert() -> None:
            if state_before is None:
                self.experiments.pop(group, None)
            elif group in self.experiments:
                _truncate_group(self.experiments[group], state_before)
            self.update_limits()

        apply()
        self.history.record_applied(
            ProjectCommand(label, apply, revert, affects_inputs=False)
        )
        self.mark_dirty()

    def store_checkpoint(self, checkpoint: str, network_id: str | None = None) -> None:
        """Store a named checkpoint of a network's state (saved with the project)."""
        network = self._checkpoint_network(network_id)
        network.checkpoint(checkpoint)
        self.mark_dirty()

    def restore_checkpoint(
        self,
        checkpoint: str,
        network_id: str | None = None,
        *,
        keep_copy: bool = False,
    ) -> None:
        """Restore a network's checkpoint. Later runs overwrite its session
        group from the restored time on; ``keep_copy`` first keeps the
        current results as "<group> (before restore)"."""
        network = self._checkpoint_network(network_id)
        if keep_copy:
            group = self._network_sessions.get(network.id)
            if group is not None and group in self.experiments:
                original = self.experiments[group]
                copy_name = unique_group_name(
                    f"{group} (before restore)", self.experiments
                )
                duplicate = Experiment(
                    copy_name,
                    original.duration,
                    list(original.timepoints),
                    [copy(datum) for datum in original.data],
                    original.description,
                    network_id=original.network_id,
                    runs=list(original.runs),
                    kinds=dict(original.kinds),
                )
                self.add_experiment(duplicate)
        network.restore(checkpoint)
        self.update_limits()
        self.mark_dirty()

    def _network_payload(
        self, network: NeuralNetwork, include_state: bool
    ) -> ArchivePayload:
        if isinstance(network, UnavailableNetwork):
            return network.payload
        adapter = substrate(network.substrate)
        if adapter is None:
            raise ValueError(f"No adapter to save the {network.substrate} network.")
        return adapter.to_archive(network, include_state=include_state)

    def _checkpoint_network(self, network_id: str | None) -> CheckpointNetwork:
        """The network ``network_id`` (it must be Checkpointable); None: the
        active network if it is, else the first that is."""
        if network_id is not None:
            network = self.networks[network_id]
            if not isinstance(network, Checkpointable):
                raise ValueError(f"{network.name!r} has no checkpoints.")
            return cast(CheckpointNetwork, network)
        active = self.active_network()
        candidates = [active] if active is not None else []
        for network in [*candidates, *self.networks.values()]:
            if isinstance(network, Checkpointable):
                return cast(CheckpointNetwork, network)
        raise ValueError("No network in this project supports checkpoints.")

    def _load_networks(
        self,
        zf: zipfile.ZipFile,
        entries: list[dict],
        report: Callable[[int], None] | None,
    ) -> None:
        """Networks of a schema-3 archive: one folder per network. A network
        whose adapter is missing or fails loads as an UnavailableNetwork that
        keeps its files byte for byte."""
        for entry in entries:
            if entry.get("excluded") or "dir" not in entry:
                self.logger.info(f"Network {entry.get('name')!r} was not saved.")
                continue
            network = self._archived_network(zf, entry, report)
            self.networks[network.id] = network
        if self.active_network_id not in self.networks:
            self.active_network_id = next(
                (n.id for n in self.networks.values() if _runnable(n)), None
            )

    def _archived_network(
        self,
        zf: zipfile.ZipFile,
        entry: dict,
        report: Callable[[int], None] | None,
    ) -> NeuralNetwork:
        """One network of a schema-3 archive (its folder ``entry["dir"]``); an
        UnavailableNetwork when its adapter is missing or fails."""
        names = zf.namelist()
        folder = str(entry["dir"])
        manifest = json.loads(zf.read(folder + "manifest.json"))
        blobs = {
            name[len(folder) :]: zf.read(name)
            for name in names
            if name.startswith(folder) and name != folder + "manifest.json"
        }
        payload = ArchivePayload(manifest, blobs)
        network_id, name = str(entry["id"]), str(entry.get("name", entry["id"]))
        kind = str(manifest.get("kind", entry.get("kind")))
        adapter = substrate(kind)
        network: NeuralNetwork
        if adapter is None:
            reason = f"The '{kind}' substrate is not available on this computer."
            why = unavailable_substrates().get(kind)
            if why:
                reason += f" ({why})"
            network = UnavailableNetwork(
                payload, network_id=network_id, name=name, reason=reason
            )
        else:
            try:
                network = adapter.from_archive(
                    payload, network_id=network_id, name=name, report=report
                )
            except Exception as exc:
                self.logger.exception(f"Could not load network {name!r}")
                network = UnavailableNetwork(
                    payload,
                    network_id=network_id,
                    name=name,
                    reason=f"Loading failed: {type(exc).__name__}: {exc}",
                )
        return network

    def _calibrated_consumers(self, stim_name: str) -> list[PortCalibrations]:
        """Networks with port calibrations that read ``stim_name``."""
        return [
            network
            for network in self.networks.values()
            if isinstance(network, PortCalibrations) and network.consumes(stim_name)
        ]

    def _migrate_to_arbitrary(self) -> None:
        """Express stim arrays in a.u. with per-network calibration (files
        saved before calibrations existed).

        Values already in [0, 1] keep their numbers (gain 1), so simulations
        and SysCon2 export power stay identical; arrays above 1 that a model
        reads are rescaled when float32 round-trips exactly (the gain goes to
        the model's calibration); negative values (signed currents) and the
        rest stay in their native units, untouched.
        """
        for stim in self.stim_arrays.values():
            if stim.units == ARBITRARY_UNIT:
                continue
            values = np.asarray(stim.values, dtype=np.float32)
            if values.size and float(np.nanmin(values)) < 0:
                self.logger.info(
                    f"'{stim.name}' has negative values; kept in {stim.units!r}."
                )
                continue
            consumers = self._calibrated_consumers(stim.name)
            modality = modality_for_stim_type(int(stim.stim_type))
            peak = float(np.nanmax(values)) if values.size else 0.0
            if peak <= 1.0:
                gain = 1.0
                arbitrary = values
            else:
                if not consumers:
                    continue  # no network to hold the gain: keep native
                gain = peak
                arbitrary = (values.astype(np.float64) / gain).astype(np.float32)
                back = ChannelCalibration(modality, stim.units, gain).to_native(
                    arbitrary
                )
                if not np.array_equal(back, values):
                    self.logger.info(
                        f"'{stim.name}' does not round-trip exactly in a.u.; kept "
                        f"in {stim.units!r}."
                    )
                    continue
            for network in consumers:
                network.set_port_calibration(
                    stim.name, ChannelCalibration(modality, stim.units, gain)
                )
            stim.values = arbitrary
            stim.units = ARBITRARY_UNIT
        self.history.clear()

    def native_to_arbitrary(self, stim_name: str, values: np.ndarray) -> np.ndarray:
        """Native-unit values for the stim array ``stim_name`` in a.u., using
        the calibration of a network that reads it (unchanged for a native
        array or one no network calibrates)."""
        stim = self.stim_arrays[stim_name]
        if stim.units != ARBITRARY_UNIT:
            return values
        for network in self._calibrated_consumers(stim_name):
            calibration = network.port_calibration.get(stim_name)
            if calibration is not None and calibration.native_unit != ARBITRARY_UNIT:
                return calibration.from_native(values)
        return values

    def convert_stim_to_arbitrary(self, stim_name: str, gain: float) -> None:
        """Divide a native stim array by ``gain`` and mark it a.u.; networks
        reading it get calibration (old unit, gain). One undoable step."""
        if not gain > 0:
            raise ValueError("The gain must be positive.")
        stim = self.stim_arrays[stim_name]
        if stim.units == ARBITRARY_UNIT:
            raise ValueError(f"'{stim_name}' is already in a.u.")
        old_values, old_units = stim.values, stim.units
        modality = modality_for_stim_type(int(stim.stim_type))
        consumers = self._calibrated_consumers(stim_name)
        # Only this port's entry: other calibration edits made meanwhile
        # (outside the history) survive an undo/redo.
        old_calibrations = [
            network.port_calibration.get(stim_name) for network in consumers
        ]
        new_values = (old_values.astype(np.float64) / gain).astype(np.float32)

        def apply() -> None:
            current = self.stim_arrays[stim_name]
            current.values, current.units = new_values, ARBITRARY_UNIT
            for network in consumers:
                network.set_port_calibration(
                    stim_name, ChannelCalibration(modality, old_units, gain)
                )
            self.mark_dirty()

        def revert() -> None:
            current = self.stim_arrays[stim_name]
            current.values, current.units = old_values, old_units
            for network, saved in zip(consumers, old_calibrations, strict=True):
                ports = network.port_calibration
                if saved is None:
                    ports.pop(stim_name, None)
                else:
                    ports[stim_name] = saved
            self.mark_dirty()

        apply()
        self.history.record_applied(
            ProjectCommand(f"Convert {stim_name} to a.u.", apply, revert)
        )

    def set_port_calibrations(
        self, network_id: str, calibrations: Mapping[str, ChannelCalibration]
    ) -> None:
        """Replace the a.u. -> native calibration of a named-port network's
        inputs (PortCalibrations). Like other network settings it is not an
        undoable step; the project becomes dirty."""
        network = self.networks[network_id]
        if not isinstance(network, PortCalibrations):
            raise ValueError(f"{network.name!r} has no named inputs to calibrate.")
        network.port_calibration = dict(calibrations)
        self.mark_dirty()

    def _migrate_networks(self) -> None:
        """Let substrates take over networks saved as another kind
        (``adopt``), then let networks adjust the just-loaded project.
        A failing migration leaves the data as stored."""
        self._adopt_networks()
        for network in list(self.networks.values()):
            try:
                if isinstance(network, MigratesProjects):
                    network.migrate(self)
            except Exception:
                self.logger.exception(f"Migration of network {network.name!r} failed")

    def _adopt_networks(self) -> None:
        """A substrate adapter may offer ``adopt(network) -> NeuralNetwork |
        None``: the network of another kind it now stands for (e.g. a model
        that used to run as a Python model), with the same id and name."""
        adopters = [a for a in substrates() if isinstance(a, AdoptsOtherKinds)]
        replaced: dict[str, NeuralNetwork] = {}
        for network_id, network in self.networks.items():
            for adapter in adopters:
                if adapter.kind == network.substrate:
                    continue
                try:
                    replacement = adapter.adopt(network)
                except Exception:
                    self.logger.exception(
                        f"{adapter.display_name} could not take over {network.name!r}"
                    )
                    continue
                if replacement is not None:
                    replacement.id, replacement.name = network.id, network.name
                    replaced[network_id] = replacement
                    break
        if replaced:
            self.networks = {
                network_id: replaced.get(network_id, network)
                for network_id, network in self.networks.items()
            }

    def unavailable_networks(self) -> list[UnavailableNetwork]:
        return [n for n in self.networks.values() if isinstance(n, UnavailableNetwork)]

    def _load_v2_networks(
        self,
        zf: zipfile.ZipFile,
        metadata: dict,
        entries: list[dict],
        report: Callable[[int], None] | None,
    ) -> None:
        """Networks of a version-2 archive, as each substrate reads them
        (``read_v2_archive``)."""
        for reader in _older_file_readers():
            for legacy in reader.read_v2_archive(zf, metadata, entries, report):
                self.networks[legacy.network.id] = legacy.network
                if legacy.activate:
                    self.active_network_id = legacy.network.id
                if legacy.store_history:
                    self._migrate_v2_simulation(legacy.network)
        if self.active_network_id not in self.networks:
            self.active_network_id = next(
                (n.id for n in self.networks.values() if _runnable(n)), None
            )

    def _migrate_v2_simulation(self, network: NeuralNetwork) -> None:
        """Pre-refactor archives showed Brian2's monitors as a live
        "Simulation" view; store that data once, as a normal data group."""
        readout = (
            network.history_readout() if isinstance(network, KeepsHistory) else None
        )
        if readout is None:
            return
        provenance = RunProvenance(
            run_id="migrated-v2",
            network_id=network.id,
            network_name=network.name,
            substrate=network.substrate,
            code_version=code_version(network),
            execution_mode=ExecutionMode.DIRECT,
            stim_arrays=(),
            content_hash="",
            window_s=(0.0, float(network.clock_head_s())),
            started_at="",
        )
        self.store_readout(network, readout, provenance)
        self.history.clear()

    def save(
        self,
        filepath: str | pathlib.Path,
        options: SaveLoadOptions,
    ) -> None:
        """
        Saves the project to a zipfile which contains
            - and optional stim_arrays.json file representing the StimArrays
            - an optional b2_model.json file representing the Brian2 network's model
            - an optional pickle file with that network's stored state (checkpoints)
            - an optional experimental_data.json file representing the experimental data
            - npy files for each numpy array in any TimedArray, StimArray or TraceData/SpikeData/SynapseData objects

        Parameters
        ----------
        filepath : str | pathlib.Path
            path to the file where the current project should be stored
        options: SaveLoadOptions
            options for what to include in the saved project
        """

        filepath = pathlib.Path(filepath)
        change_count = self._change_count
        # Serialise into a temporary file next to the target and only replace
        # the target once everything succeeded, so a serialisation error can
        # never truncate an existing project file.
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{filepath.name}.", suffix=".tmp", dir=filepath.parent
        )
        os.close(fd)
        tmp_path = pathlib.Path(tmp_name)
        try:
            self._write_project_zip(tmp_path, options)
            if filepath.exists():
                shutil.copymode(filepath, tmp_path)
            else:
                # mkstemp creates 0600 files; use the usual umask-based mode.
                umask = os.umask(0)
                os.umask(umask)
                os.chmod(tmp_path, 0o666 & ~umask)
            os.replace(tmp_path, filepath)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        self.filepath = filepath
        # The GUI stays usable while a worker saves; keep edits made meanwhile.
        if self._change_count == change_count:
            self.dirty = False

    def _write_project_zip(
        self, filepath: pathlib.Path, options: SaveLoadOptions
    ) -> None:
        with zipfile.ZipFile(filepath, "w", zipfile.ZIP_DEFLATED) as zf:
            metadata: dict = {"schema_version": 3}
            # What substrates keep outside networks.
            for keeper in _state_keepers():
                keeper.save_project_state(self, zf, metadata, options)
            if self.import_file_lists:
                metadata["import_file_lists"] = self.import_file_lists
            if self.import_directory:
                metadata["import_directory"] = self.import_directory
            entries: list[dict] = []
            for network in self.networks.values():
                entry = {
                    "id": network.id,
                    "name": network.name,
                    "kind": network.substrate,
                }
                adapter = substrate(network.substrate)
                always_saved = adapter is not None and adapter.always_saved
                if not options.include_model and not always_saved:
                    entries.append({**entry, "excluded": True})
                    continue
                payload = self._network_payload(
                    network,
                    options.include_experimental_data
                    if always_saved
                    else options.include_simulation_data,
                )
                folder = f"networks/{network.id}/"
                zf.writestr(folder + "manifest.json", json.dumps(payload.manifest))
                for blob_name, data in payload.blobs.items():
                    zf.writestr(folder + blob_name, data)
                entries.append({**entry, "dir": folder})
            metadata["networks"] = entries
            saved = {entry["id"] for entry in entries if "dir" in entry}
            metadata["links"] = [
                link.to_dict()
                for link in self.links
                if link.source_id in saved and link.target_id in saved
            ]
            # Stim arrays were migrated to a.u. on load; never again.
            metadata["arbitrary_unit_migration"] = 1
            if self.active_network_id is not None:
                metadata["active_network_id"] = self.active_network_id
            if self._network_sessions:
                metadata["network_sessions"] = self._network_sessions
            colors = {i: c for i, c in self.network_colors.items() if i in saved}
            if colors:
                metadata["network_colors"] = colors
            zf.writestr(
                "project_metadata.json",
                json.dumps(metadata, default=_metadata_json_default),
            )
            if options.include_stim_arrays:
                append_to_zip(self.stim_arrays, "stim_arrays", zf)
            if options.include_experimental_data:
                append_to_zip(self.experiments, "experimental_data", zf)


def _place_block_spikes(
    experiment: Experiment,
    spikes: SpikeData,
    offset_seconds: float,
    replaced_seconds: float,
) -> None:
    times = np.asarray(spikes.spike_times, dtype=np.float64) + offset_seconds
    existing = find_by_name_and_type(experiment.data, spikes.name, SpikeData)
    if existing is None:
        experiment.data.append(
            SpikeData(
                spikes.name, spikes.spike_indices.copy(), times, spikes.raw_roi_ids
            )
        )
        return
    # Spikes an earlier block put in [offset, offset + replaced) are replaced.
    old_times = np.asarray(existing.spike_times, np.float64)
    keep = (old_times < offset_seconds) | (
        old_times >= offset_seconds + replaced_seconds
    )
    # New buffers, never in place: the undo history keeps the old ones.
    indices = np.concatenate([existing.spike_indices[keep], spikes.spike_indices])
    all_times = np.concatenate([old_times[keep], times])
    order = np.argsort(all_times, kind="stable")
    existing.spike_indices = indices[order]
    existing.spike_times = all_times[order].astype(np.float32)
    # Raw Cellpose ids follow their spikes; one side without them drops them all.
    if existing.raw_roi_ids is not None and spikes.raw_roi_ids is not None:
        existing.raw_roi_ids = np.concatenate(
            [existing.raw_roi_ids[keep], spikes.raw_roi_ids]
        )[order]
    else:
        existing.raw_roi_ids = None


def _place_block_trace(
    experiment: Experiment, trace: TraceData, offset_seconds: float
) -> None:
    if trace.traces.shape[1] == 0:
        return  # an empty readback adds nothing
    existing = find_by_name_and_type(experiment.data, trace.name, TraceData)
    dt = float(existing.dt) if existing is not None else float(trace.dt)
    values = np.asarray(trace.traces, dtype=np.float32)
    if not np.isclose(dt, trace.dt):
        source_t = np.arange(values.shape[1]) * float(trace.dt)
        grid = np.arange(int(np.floor(source_t[-1] / dt)) + 1) * dt
        values = np.stack([np.interp(grid, source_t, row) for row in values]).astype(
            np.float32
        )
    start = int(round(offset_seconds / dt))
    if existing is None:
        lead = np.repeat(values[:, :1], start, axis=1)
        experiment.data.append(
            TraceData(
                trace.name,
                np.concatenate([lead, values], axis=1),
                trace.indices.copy(),
                trace.units,
                dt,
                trace.raw_roi_ids,
            )
        )
        return
    if not np.array_equal(existing.indices, trace.indices):
        raise ValueError(
            f"Trace '{trace.name}' records other neurons than the data group's."
        )
    old = np.asarray(existing.traces)
    values = values.astype(old.dtype, copy=False)
    if start >= old.shape[1]:
        # The usual case, a block after the last one: one copy, gap held.
        gap = np.repeat(old[:, -1:], start - old.shape[1], axis=1)
        existing.traces = np.concatenate([old, gap, values], axis=1)
        return
    stop = start + values.shape[1]
    existing.traces = np.concatenate([old[:, :start], values, old[:, stop:]], axis=1)


def _block_local(
    stim: StimArray,
    span_start: float,
    span_stop: float,
    duration: float,
    repeat: bool,
    n_channels: int,
) -> StimArray:
    """``stim``'s protocol span [span_start, span_stop) as a block of
    ``duration`` seconds from row 0: zeros past the span, or the span
    repeated; at least ``n_channels`` columns."""
    dt = float(stim.dt)
    values = ensure_2d_stim_values(stim.values)
    first = min(seconds_to_samples_nearest(span_start, dt), values.shape[0])
    last = min(seconds_to_samples_nearest(span_stop, dt), values.shape[0])
    span = values[first:last]
    rows = seconds_to_samples_nearest(duration, dt)
    width = max(int(values.shape[1]), int(n_channels))
    block = np.zeros((rows, width), dtype=values.dtype)
    if span.shape[0] and rows:
        if repeat:
            reps = -(-rows // span.shape[0])
            block[:, : span.shape[1]] = np.tile(span, (reps, 1))[:rows]
        else:
            n = min(rows, span.shape[0])
            block[:n, : span.shape[1]] = span[:n]
    return StimArray(stim.name, stim.stim_type, block, stim.units, dt)


def _now_iso() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def _place_datasets(
    experiment: Experiment,
    datasets: Sequence[TraceData | SpikeData | SynapseData],
    offset: float,
    duration: float,
) -> None:
    for datum in datasets:
        if isinstance(datum, SpikeData):
            _place_block_spikes(experiment, datum, offset, duration)
        elif isinstance(datum, TraceData):
            _place_block_trace(experiment, datum, offset)
        elif isinstance(datum, SynapseData):
            _place_block_synapse(experiment, datum, offset)
    end = offset + duration
    experiment.duration = max(experiment.duration, end)
    experiment.timepoints = sorted(set(experiment.timepoints) | {offset, end})


def _input_datasets(
    delivered: Sequence[DeliveredInput], run_id: str
) -> list[InputData]:
    """A block's delivered input as block-local InputData (one segment at 0)."""
    return [
        InputData(
            d.port,
            d.units,
            float(d.dt),
            tuple(d.channel_neurons),
            [
                InputSegment(
                    0.0, d.values, run_id, d.protocol, d.protocol_hash, float(d.gain)
                )
            ],
            int(d.stim_type),
        )
        for d in delivered
    ]


def _input_name(experiment: Experiment, datum: InputData) -> str:
    """The name ``datum`` is stored under: its port, unless the group holds
    that port in other units or at another step (then "port [units]")."""
    existing = find_by_name_and_type(experiment.data, datum.name, InputData)
    if existing is None or (
        existing.units == datum.units and np.isclose(existing.dt, datum.dt)
    ):
        return datum.name
    return f"{datum.name} [{datum.units}, {datum.dt:g} s]"


def _place_block_input(
    experiment: Experiment, datum: InputData, offset: float, duration: float
) -> None:
    """Append a block's input (block-local segments) at ``offset``, cut to
    ``duration`` (what ran); it replaces what earlier blocks left from the
    offset on. New buffers and lists, never in place (undo keeps the old)."""
    dt = float(datum.dt)
    rows = int(round(max(0.0, duration) / dt))
    segments = [
        InputSegment(
            offset + float(seg.t0_s),
            seg.values[: max(0, rows - int(round(float(seg.t0_s) / dt)))],
            seg.run_id,
            seg.protocol,
            seg.protocol_hash,
            seg.gain,
        )
        for seg in datum.segments
    ]
    segments = [seg for seg in segments if seg.rows]
    if not segments:
        return
    name = _input_name(experiment, datum)
    existing = find_by_name_and_type(experiment.data, name, InputData)
    if existing is None:
        experiment.data.append(
            InputData(
                name,
                datum.units,
                dt,
                tuple(datum.channel_neurons),
                segments,
                datum.stim_type,
            )
        )
        return
    kept = _segments_before(existing, offset)
    existing.segments = kept + segments
    if len(datum.channel_neurons) > len(existing.channel_neurons):
        existing.channel_neurons = tuple(datum.channel_neurons)


def _segments_before(datum: InputData, end: float) -> list[InputSegment]:
    """``datum``'s segments cut at ``end`` (new list; cut segments copied)."""
    dt = float(datum.dt)
    kept = []
    for seg in datum.segments:
        if seg.t0_s >= end - 1e-9:
            continue
        rows = int(round((end - float(seg.t0_s)) / dt))
        if rows < seg.rows:
            seg = InputSegment(
                seg.t0_s,
                seg.values[:rows].copy(),
                seg.run_id,
                seg.protocol,
                seg.protocol_hash,
                seg.gain,
            )
        kept.append(seg)
    return kept


def _fits(experiment: Experiment, datasets: Sequence[Data]) -> bool:
    """Whether ``datasets`` can go into ``experiment``: traces of the same
    name record the same neurons."""
    for datum in datasets:
        if isinstance(datum, TraceData):
            existing = find_by_name_and_type(experiment.data, datum.name, TraceData)
            if existing is not None and not np.array_equal(
                existing.indices, datum.indices
            ):
                return False
    return True


def _cut_after(experiment: Experiment, end: float, *, runs_from: float) -> None:
    """Drop what ``experiment`` holds after ``end`` (new buffers, so undo
    snapshots keep theirs)."""
    for datum in experiment.data:
        if isinstance(datum, TraceData):
            keep = int(round(end / float(datum.dt)))
            datum.traces = datum.traces[:, :keep].copy()
        elif isinstance(datum, SpikeData):
            mask = datum.spike_times < end - 1e-12
            datum.spike_times = datum.spike_times[mask].copy()
            datum.spike_indices = datum.spike_indices[mask].copy()
            if datum.raw_roi_ids is not None:
                datum.raw_roi_ids = datum.raw_roi_ids[mask].copy()
        elif isinstance(datum, SynapseData):
            mask = datum.timestamps < end - 1e-12
            datum.values = datum.values[:, :, mask].copy()
            datum.timestamps = datum.timestamps[mask].copy()
        elif isinstance(datum, InputData):
            datum.segments = _segments_before(datum, end)
    experiment.duration = end
    experiment.timepoints = sorted(
        {t for t in experiment.timepoints if t <= end} | {end}
    )
    # Runs whose data the new run replaced or the cut removed (they started
    # at or after the new run's start ``runs_from``).
    experiment.runs = [
        run
        for run in experiment.runs
        if float(run.get("window_s", (0.0, 0.0))[0]) < runs_from - 1e-12
    ]


def _appends_only(
    experiment: Experiment,
    datasets: Sequence[TraceData | SpikeData | SynapseData | InputData],
    offset: float,
) -> bool:
    """Whether placing ``datasets`` at ``offset`` only extends the group."""
    eps = 1e-9
    for datum in datasets:
        existing = find_by_name_and_type(experiment.data, datum.name, type(datum))
        if isinstance(existing, TraceData):
            start = seconds_to_samples_nearest(offset, existing.dt)
            overlaps = start < existing.traces.shape[1]
        elif isinstance(existing, SpikeData):
            times = existing.spike_times
            overlaps = bool(times.size) and float(np.max(times)) >= offset - eps
        elif isinstance(existing, SynapseData):
            times = existing.timestamps
            overlaps = bool(times.size) and float(np.max(times)) >= offset - eps
        elif isinstance(existing, InputData):
            overlaps = existing.end_s > offset + eps
        else:
            overlaps = False
        if overlaps:
            return False
    return True


def _group_extent(experiment: Experiment) -> dict:
    """What undoing an append needs to cut the group back to."""
    return {
        "duration": experiment.duration,
        "timepoints": list(experiment.timepoints),
        "runs": list(experiment.runs),
        "kinds": dict(experiment.kinds),
        "network_id": experiment.network_id,
        "data": {
            id(datum): (
                datum.traces.shape[1]
                if isinstance(datum, TraceData)
                else datum.spike_times.size
                if isinstance(datum, SpikeData)
                else datum.timestamps.size
                if isinstance(datum, SynapseData)
                else len(datum.segments)
                if isinstance(datum, InputData)
                else 0  # a curve has no time axis
            )
            for datum in experiment.data
        },
        "order": [id(datum) for datum in experiment.data],
    }


def _truncate_group(experiment: Experiment, extent: dict) -> None:
    sizes = extent["data"]
    kept = []
    for datum in experiment.data:
        size = sizes.get(id(datum))
        if size is None:
            continue  # added by the undone block
        # New buffers, never in place: redo/other history entries keep the old.
        if isinstance(datum, TraceData):
            datum.traces = datum.traces[:, :size].copy()
        elif isinstance(datum, SpikeData):
            datum.spike_times = datum.spike_times[:size].copy()
            datum.spike_indices = datum.spike_indices[:size].copy()
            if datum.raw_roi_ids is not None:
                datum.raw_roi_ids = datum.raw_roi_ids[:size].copy()
        elif isinstance(datum, SynapseData):
            datum.values = datum.values[:, :, :size].copy()
            datum.timestamps = datum.timestamps[:size].copy()
        elif isinstance(datum, InputData):
            datum.segments = list(datum.segments[:size])
        kept.append(datum)
    experiment.data = kept
    experiment.duration = extent["duration"]
    experiment.timepoints = list(extent["timepoints"])
    experiment.runs = list(extent["runs"])
    experiment.kinds = dict(extent["kinds"])
    experiment.network_id = extent["network_id"]


def _place_block_synapse(
    experiment: Experiment, synapse: SynapseData, offset_seconds: float
) -> None:
    """Synapse data of a block, timed from its start, placed at the offset;
    it replaces what an earlier block left from the offset on."""
    if synapse.timestamps.size == 0:
        return
    timestamps = np.asarray(synapse.timestamps, dtype=np.float64) + offset_seconds
    existing = find_by_name_and_type(experiment.data, synapse.name, SynapseData)
    if existing is None:
        experiment.data.append(
            SynapseData(
                synapse.name, synapse.values.copy(), timestamps.astype(np.float32)
            )
        )
        return
    if existing.values.shape[:2] != synapse.values.shape[:2]:
        raise ValueError(
            f"Synapse data '{synapse.name}' has another shape than the data group's."
        )
    keep = np.asarray(existing.timestamps, dtype=np.float64) < offset_seconds - 1e-9
    existing.values = np.concatenate(
        [existing.values[:, :, keep], synapse.values], axis=2
    )
    existing.timestamps = np.concatenate(
        [np.asarray(existing.timestamps, dtype=np.float64)[keep], timestamps]
    ).astype(np.float32)
