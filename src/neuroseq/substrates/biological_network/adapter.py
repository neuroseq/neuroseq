"""A biological network as a NeuralNetwork.

Holds what NeuroSeq knows about one organotypic slice seen through one
field of view: its cell segmentation (the neurons), calcium videos and
imaging acquisitions, and the settings of the devices that stimulate and
image it. The devices are plugins (core.devices) named by key in the
network state; this substrate names none of them.

A block runs in one of two modes (``biological_network_state.execution_mode``):
HANDOFF writes the stimulator's files into the network's run folder and
waits until the recording is imported and attached
(Project.attach_import_to_pending_run); DIRECT delivers it through the
workspace's delivery host of the stimulator, which records it with the
imager, and returns the ΔF/F traces and deconvolved spikes.
"""

from __future__ import annotations

import datetime
import io
import zipfile
from collections.abc import Callable
from collections.abc import Mapping
from typing import TYPE_CHECKING
from typing import Any

from neuroseq.core import roles as core_roles
from neuroseq.core.calibration import Calibration
from neuroseq.core.calibration import ChannelCalibration
from neuroseq.core.calibration import InputKey
from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.capabilities import InputCapability
from neuroseq.core.capabilities import InputModality
from neuroseq.core.capabilities import ObservableCapability
from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.capabilities import StateContinuity
from neuroseq.core.compile import BlockRequest
from neuroseq.core.compile import CompiledBlock
from neuroseq.core.compile import CompileIssue
from neuroseq.core.compile import CompileReport
from neuroseq.core.compile import Severity
from neuroseq.core.network import BaseNetwork
from neuroseq.core.network import NetworkState
from neuroseq.core.network import NeuralNetwork
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.core.roles import Deconvolves
from neuroseq.core.roles import DeliversDirectly
from neuroseq.core.runs import Readout
from neuroseq.core.runs import RunHandle
from neuroseq.core.structure import NetworkStructure
from neuroseq.core.structure import groups_from_tags
from neuroseq.core.structure import positions_from_locators
from neuroseq.core.substrates import ArchivePayload
from neuroseq.core.substrates import BaseAdapter
from neuroseq.core.substrates import register_substrate
from neuroseq.substrates.biological_network import roles
from neuroseq.substrates.biological_network.actuator import check_block
from neuroseq.substrates.biological_network.actuator import recording_payload_datasets
from neuroseq.substrates.biological_network.actuator import stimulator_of
from neuroseq.substrates.biological_network.registry import registry_from_segmentation
from neuroseq.substrates.biological_network.state import BiologicalNetworkState
from neuroseq.substrates.biological_network.state import state_from_metadata
from neuroseq.substrates.biological_network.state import state_to_metadata

if TYPE_CHECKING:
    from neuroseq.project import Project

KIND = "biological_network"
DEFAULT_NAME = "Biological network"
#: Shortest holographic pulse: one spiral period (ChrimsonR protocols).
#: Opsins that also hyperpolarise (bidirectional constructs).
BIDIRECTIONAL_OPSINS = ("biPOLES", "somBiPOLES")
HANDOFF = "handoff"
DIRECT = "direct"
#: Recording options of direct runs unless the network sets its own.
DEFAULT_DIRECT_OPTIONS: dict[str, Any] = {
    "record": True,
    "tail_s": 3.0,
    "extraction": "roi_average",
    "spike_threshold": 0.1,
    "remove_artefact": True,
}


def _plugin_name(plugin: Any) -> str:
    """A plugin's short name, else its display name."""
    return str(plugin.short_name) if plugin is not None else ""


class BiologicalNetwork(BaseNetwork):
    """One slice + one field of view (decision D1)."""

    substrate = KIND

    def __init__(
        self,
        state: BiologicalNetworkState | None = None,
        *,
        name: str = DEFAULT_NAME,
        network_id: str | None = None,
    ) -> None:
        super().__init__(network_id=network_id, name=name)
        self.biological_network_state = (
            state if state is not None else BiologicalNetworkState()
        )
        # Roles not chosen yet take the defaults (Settings, else the first
        # plugin of the role); saved explicitly from now on.
        roles.fill_defaults(self.biological_network_state)
        self._registry_key: tuple | None = None
        self._registry = NeuronRegistry()
        #: The workspace's delivery host of the stimulator (direct runs), if
        #: attached: signals block_completed, block_failed, block_note.
        self._host: Any = None
        #: Live handles of this session's runs, by run id.
        self._handles: dict[str, RunHandle] = {}

    # the four plugin roles ----------------------------------------------
    def plugin(self, role: str) -> Any:
        """The plugin filling ``role`` (core.roles; None: empty or
        unavailable, see why_unavailable)."""
        return roles.plugin_of(self.biological_network_state, role)

    def plugin_key(self, role: str) -> str:
        """The key of the plugin chosen for ``role`` ("": none)."""
        return roles.chosen_key(self.biological_network_state, role)

    def why_unavailable(self, role: str) -> str | None:
        return roles.why_unavailable(self.biological_network_state, role)

    def set_plugin(self, role: str, key: str) -> None:
        """Choose the plugin of ``role`` by key ("": none)."""
        if role not in roles.ROLES:
            raise ValueError(f"Unknown role {role!r}.")
        if self.plugin_key(role) != key:
            setattr(self.biological_network_state, role, key)
            self._registry_key = None
            self._unprepare()

    def stimulator(self) -> Any:
        return self.plugin(core_roles.STIMULATOR)

    def imager(self) -> Any:
        return self.plugin(core_roles.IMAGER)

    def segmenter(self) -> Any:
        return self.plugin(core_roles.SEGMENTER)

    def trace_extractor(self) -> Any:
        return self.plugin(core_roles.TRACE_EXTRACTOR)

    # descriptive API -----------------------------------------------------
    def neurons(self) -> NeuronRegistry:
        cells = self.biological_network_state.cell_segmentation
        mapping = getattr(cells, "stimulus_to_roi", None)
        key = (
            id(cells),
            id(getattr(cells, "label_image", None)),
            tuple(sorted(mapping.items())) if mapping else None,
            getattr(cells, "linear_offset", None),
            getattr(cells, "mapping_strategy", None),
        )
        if key != self._registry_key:
            self._registry = registry_from_segmentation(cells)
            self._registry_key = key
        return self._registry

    def structure(self) -> NetworkStructure:
        """ROI centroids as positions (pixels); no connectivity (a biological
        network does not report one); groups from the neurons' tags."""
        neurons = self.neurons()
        return NetworkStructure(
            neurons,
            positions=positions_from_locators(neurons),
            position_unit="px",
            groups=groups_from_tags(neurons),
        )

    def _opsins(self) -> tuple[str, ...]:
        opsins = self.biological_network_state.preparation.get("opsins", ())
        if isinstance(opsins, str):
            opsins = (opsins,)
        return tuple(str(o) for o in opsins)

    def capabilities(self) -> Capabilities:
        """What the network can do follows from its four roles: inputs and
        hand-off runs need a stimulator, direct runs also its direct
        delivery and an imager; ΔF/F needs recordings (an imager or imported
        videos) and cells (a segmenter or a segmentation); deconvolved
        spikes a trace extractor that deconvolves."""
        state = self.biological_network_state
        stimulator = self.stimulator()
        imager = self.imager()
        inputs: list[InputCapability] = []
        modes: set[ExecutionMode] = set()
        if stimulator is not None:
            unit = self._unit_calibration(stimulator)[0]
            min_pulse_s = float(stimulator.min_pulse_s or 0.0)
            inputs.append(
                InputCapability(InputModality.EXCITATORY, unit, min_pulse_s=min_pulse_s)
            )
            if any(
                b.lower() in o.lower()
                for o in self._opsins()
                for b in BIDIRECTIONAL_OPSINS
            ):
                inputs.append(
                    InputCapability(
                        InputModality.INHIBITORY, unit, min_pulse_s=min_pulse_s
                    )
                )
            modes.add(ExecutionMode.HANDOFF)
            if imager is not None and isinstance(stimulator, DeliversDirectly):
                modes.add(ExecutionMode.DIRECT)
        observables: list[ObservableCapability] = []
        records = imager is not None or bool(state.calcium_videos)
        cells = self.segmenter() is not None or state.cell_segmentation is not None
        if records and cells:
            observables.append(ObservableCapability(ObservableKind.DFF, "dF/F"))
            if isinstance(self.trace_extractor(), Deconvolves):
                observables.append(
                    ObservableCapability(ObservableKind.DECONVOLVED_SPIKES, "spikes")
                )
        return Capabilities(
            inputs=tuple(inputs),
            observables=tuple(observables),
            state_continuity=StateContinuity.CONTINUOUS,
            execution_modes=frozenset(modes or {ExecutionMode.NONE}),
            notes=(
                "Biological tissue cannot be reset; every block changes it.",
                *self._role_notes(),
            ),
        )

    def _role_notes(self) -> tuple[str, ...]:
        """Which plugin fills each role, or why none does."""
        parts = []
        for role in roles.ROLES:
            plugin = self.plugin(role)
            label = roles.ROLE_LABELS[role]
            if plugin is not None:
                name = plugin.short_name
                parts.append(f"{label}: {name}.")
            else:
                parts.append(self.why_unavailable(role) or f"{label}: none.")
        return tuple(parts)

    def _unit_calibration(self, stimulator: Any) -> tuple[str, float]:
        """(unit, gain) of 1 a.u. on the stimulator (a.u. when it does not say)."""
        if stimulator is None:
            return "a.u.", 1.0
        return stimulator.unit_calibration(self.biological_network_state)

    def calibration(self) -> Calibration:
        """1 a.u. = the stimulator's target power (its own unit)."""
        unit, gain = self._unit_calibration(self.stimulator())
        defaults: dict[InputKey, ChannelCalibration] = {
            (capability.modality, None): ChannelCalibration(
                capability.modality, unit, gain
            )
            for capability in self.capabilities().inputs
        }
        return Calibration(defaults)

    def describe(self) -> dict[str, Any]:
        description = super().describe()
        description["preparation"] = dict(self.biological_network_state.preparation)
        description["videos"] = len(self.biological_network_state.calcium_videos)
        description["acquisitions"] = len(
            self.biological_network_state.imaging_acquisitions
        )
        return description

    def clock_head_s(self) -> float:
        return float(self.biological_network_state.clock_head_s)

    # execution -----------------------------------------------------------
    def direct_options(self) -> dict[str, Any]:
        """How direct runs record each block: the network's own options over
        the defaults (record tail, trace extraction, spike threshold,
        artefact removal)."""
        options = {
            **DEFAULT_DIRECT_OPTIONS,
            **self.biological_network_state.direct_options,
        }
        # Only the network's own trace extractor (or the ROI average)
        # extracts its blocks, whatever was chosen under another extractor.
        extractor = self.trace_extractor()
        if options["extraction"] not in (
            DEFAULT_DIRECT_OPTIONS["extraction"],
            extractor.kind if extractor is not None else None,
        ):
            options["extraction"] = DEFAULT_DIRECT_OPTIONS["extraction"]
        return options

    @property
    def execution_mode(self) -> str:
        return self.biological_network_state.execution_mode

    def set_execution_mode(self, mode: str) -> None:
        if mode not in (HANDOFF, DIRECT):
            raise ValueError(f"Unknown execution mode {mode!r}.")
        if mode != self.biological_network_state.execution_mode:
            self.biological_network_state.execution_mode = mode
            self._unprepare()

    def _unprepare(self) -> None:
        """What a run needs changed (mode, a device): prepare again before
        the next run (READY or FAULTED -> DEFINED)."""
        if self.state() in (NetworkState.READY, NetworkState.FAULTED):
            self._set_state(NetworkState.DEFINED)

    def rig_unavailable(self) -> str | None:
        """Why the rig cannot take a direct run now (no stimulator that
        delivers directly, no imager, no workspace host, the device not
        connected); None: it can. Hand-off runs need no rig."""
        stimulator: Any = self.stimulator()
        if stimulator is None:
            return self.why_unavailable(core_roles.STIMULATOR) or "No stimulator."
        delivers = isinstance(stimulator, DeliversDirectly)
        if not delivers:
            return f"{stimulator.display_name} cannot deliver directly."
        if self.imager() is None:
            return self.why_unavailable(core_roles.IMAGER) or "No imager."
        if self._host is None:
            return (
                f"Direct runs need the {stimulator.short_name} controls of a workspace."
            )
        return stimulator.delivery_unavailable(self._host, self.direct_options())

    def _prepare_native(self) -> RunHandle:
        """Preparing means the rig is connected: direct runs check it (a
        failure faults the network with the reason, and the next run
        prepares again); hand-off runs need nothing."""
        if self.execution_mode != DIRECT:
            return RunHandle.done()
        reason = self.rig_unavailable()
        return RunHandle.done() if reason is None else RunHandle.failed(reason)

    def attach_host(self, host: Any) -> None:
        """Use the workspace's delivery host of the stimulator for direct runs."""
        if host is self._host:
            return
        if self._host is not None:
            for signal, slot in self._host_slots():
                signal.disconnect(slot)
        self._host = host
        if host is not None:
            for signal, slot in self._host_slots():
                signal.connect(slot)

    def _host_slots(self) -> list[tuple[Any, Callable]]:
        host = self._host
        return [
            (host.block_completed, self._on_block_completed),
            (host.block_failed, self._on_block_failed),
            (host.block_note, self._on_block_note),
        ]

    def pending_runs(self) -> list[dict]:
        return [dict(run) for run in self.biological_network_state.pending_runs]

    def pending_run(self, run_id: str) -> dict | None:
        return next(
            (
                dict(r)
                for r in self.biological_network_state.pending_runs
                if r["run_id"] == run_id
            ),
            None,
        )

    def _execution_mode(self, request: BlockRequest) -> ExecutionMode:
        return (
            ExecutionMode.DIRECT
            if self.execution_mode == DIRECT
            else ExecutionMode.HANDOFF
        )

    def _compile_native(self, request: BlockRequest) -> tuple[object, CompileReport]:
        block, report = check_block(self.biological_network_state, request)
        if (
            block is not None
            and self.execution_mode == DIRECT
            and ExecutionMode.DIRECT not in self.capabilities().execution_modes
        ):
            why = self.why_unavailable("imager") or (
                "Its stimulator cannot deliver directly."
            )
            return block, report.merged(
                CompileReport(
                    (
                        CompileIssue(
                            Severity.ERROR,
                            "no_direct_delivery",
                            f"Direct runs need an imager and direct delivery. {why}",
                        ),
                    )
                )
            )
        if block is not None and self.execution_mode == DIRECT and self._host is None:
            stimulator = stimulator_of(self.biological_network_state)
            name = stimulator.short_name if stimulator is not None else "device"
            report = report.merged(
                CompileReport(
                    (
                        CompileIssue(
                            Severity.ERROR,
                            "no_delivery_host",
                            f"Direct runs need the {name} controls of a workspace.",
                        ),
                    )
                )
            )
        return block, report

    def _submit_native(self, block: CompiledBlock) -> RunHandle:
        if block.execution_mode == ExecutionMode.DIRECT:
            reason = self.rig_unavailable()
            if reason is not None:
                # The rig went away since it was prepared: fault, so the next
                # run prepares (checks) again; nothing is written.
                self._fault(reason)
                return RunHandle.failed(reason)
        payload: Any = block.payload
        stimulator = stimulator_of(self.biological_network_state)
        name = f"{payload.label}_{datetime.datetime.now():%Y-%m-%d_%H%M%S}"
        try:
            result = stimulator.write_block(
                self.biological_network_state, payload, self.name, name
            )
        except Exception as exc:
            return RunHandle.failed(f"Could not write the block: {exc}")
        if block.execution_mode == ExecutionMode.HANDOFF:
            return self._hand_off(payload, result, block.content_hash)
        return self._deliver(payload, result)

    def _advance_clock(self, payload: Any) -> None:
        self.biological_network_state.clock_head_s = max(
            float(self.biological_network_state.clock_head_s),
            float(payload.window_s[1]),
        )

    def _hand_off(self, payload: Any, result: Any, content_hash: str) -> RunHandle:
        handle = RunHandle()
        stimulator = stimulator_of(self.biological_network_state)
        handoff_file = stimulator.handoff_file(result) if stimulator else None
        self.biological_network_state.pending_runs.append(
            {
                "run_id": handle.run_id,
                "label": payload.label,
                "seq_path": str(handoff_file) if handoff_file else "",
                "stim_array": payload.stim.name,
                "content_hash": content_hash,
                "window_s": [float(payload.window_s[0]), float(payload.window_s[1])],
                "written_at": datetime.datetime.now(datetime.UTC).isoformat(),
            }
        )
        self._handles[handle.run_id] = handle
        self._advance_clock(payload)
        handle._await_import()
        handle._report_progress(
            (stimulator.handoff_instructions(result) if stimulator else None)
            or (
                f"Block written by {_plugin_name(stimulator)}. Run and record it, "
                "then import the recording and attach it to this run."
            )
        )
        return handle

    def complete_pending(self, run_id: str, readout: Readout | None = None) -> dict:
        """The handed-off run ``run_id`` got its recording: forget it and
        finish its handle (when it is still alive) with ``readout`` (the
        imported data). Returns its record."""
        record = self.pending_run(run_id)
        if record is None:
            raise KeyError(run_id)
        self.biological_network_state.pending_runs = [
            r
            for r in self.biological_network_state.pending_runs
            if r["run_id"] != run_id
        ]
        handle = self._handles.pop(run_id, None)
        if handle is not None and not handle.finished:
            handle._finish(readout)
        return record

    def _deliver(self, payload: Any, result: Any) -> RunHandle:
        stimulator = stimulator_of(self.biological_network_state)
        handle = RunHandle(canceller=lambda: self._cancel(handle))
        options = self.direct_options()
        self._handles[handle.run_id] = handle
        handle._running()
        self._delivering = (handle, payload)
        if not stimulator.deliver(self._host, payload, result, options, owner=handle):
            self._handles.pop(handle.run_id, None)
            if not handle.finished:
                handle._fail(f"{_plugin_name(stimulator)} did not accept the block.")
        return handle

    _delivering: tuple[RunHandle, Any] | None = None

    def _cancel(self, handle: RunHandle) -> None:
        if self._host is not None:
            self._host.cancel(owner=handle)
        self._handles.pop(handle.run_id, None)
        if not handle.finished:
            handle._cancelled()

    def _owned(self, owner: object) -> RunHandle | None:
        if isinstance(owner, RunHandle) and owner.run_id in self._handles:
            return owner
        return None

    def _on_block_completed(self, owner: object, payload: object) -> None:
        handle = self._owned(owner)
        if handle is None or handle.finished:
            return
        self._handles.pop(handle.run_id, None)
        delivering, self._delivering = self._delivering, None
        block = delivering[1] if delivering and delivering[0] is handle else None
        if block is not None:
            self._advance_clock(block)
        trace, spikes = recording_payload_datasets(payload)
        datasets = [d for d in (trace, spikes) if d is not None]
        if not datasets:
            handle._finish(None)
            return
        kinds = {}
        if trace is not None:
            kinds[trace.name] = ObservableKind.DFF
        if spikes is not None:
            kinds[spikes.name] = ObservableKind.DECONVOLVED_SPIKES
        handle._finish(
            Readout(
                datasets,
                kinds,
                t0_s=float(block.window_s[0]) if block is not None else 0.0,
            )
        )

    def _on_block_failed(self, owner: object, message: str) -> None:
        handle = self._owned(owner)
        if handle is None or handle.finished:
            return
        self._handles.pop(handle.run_id, None)
        self._delivering = None
        handle._fail(message)

    def _on_block_note(self, owner: object, message: str) -> None:
        handle = self._owned(owner)
        if handle is not None:
            handle._report_progress(message)


def _segmentation_blob(state: BiologicalNetworkState) -> bytes:
    from neuroseq.io import append_to_zip

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as memory:
        append_to_zip({"cellpose_import": state.cell_segmentation}, "cellpose", memory)
    return buffer.getvalue()


def segmentation_from_blob(data: bytes) -> Any:
    from neuroseq.io import load_from_zip

    with zipfile.ZipFile(io.BytesIO(data)) as memory:
        return load_from_zip("cellpose", memory).get("cellpose_import")


class BiologicalNetworkAdapter(BaseAdapter):
    kind = KIND
    #: Saved as "slice" before the rename (old files and config keys).
    legacy_kinds = ("slice",)
    display_name = "Biological network"
    #: Name of a new biological network (Project.new_network).
    default_network_name = DEFAULT_NAME

    @property
    def ops(self) -> Any:
        """What projects do with biological networks (project_ops), for shared code that
        must not import this substrate (core.substrates.imaging_ops())."""
        from neuroseq.substrates.biological_network import project_ops

        return project_ops

    # Project hooks (Project calls them on every substrate that has them) --
    def begin_project_load(self, project: Any, zf: Any, metadata: dict) -> None:
        self.ops.begin_load(project, zf, metadata)

    def finish_project_load(self, project: Any) -> None:
        self.ops.finish_load(project)

    def save_project_state(
        self, project: Any, zf: Any, metadata: dict, options: Any
    ) -> None:
        self.ops.prepare_save(project)

    def read_import_state(self, zf: Any) -> Any:
        return self.ops.read_import_state(zf)

    def apply_import_state(self, project: Any, extras: Any) -> None:
        self.ops.apply_import_state(project, extras)

    def neurons_trimmed(self, project: Any, kept_ids: list[int]) -> None:
        self.ops.neurons_trimmed(project, kept_ids)

    def neuron_count_hint(self, project: Any) -> int:
        """Neurons the project's current segmentation implies."""
        return int(self.ops.segmentation_cell_count(project))

    SCHEMA = 1
    #: Saved even when network definitions are left out: the state is
    #: recorded data (segmentation, videos), not a model definition.
    always_saved = True

    def load_settings(
        self, stored: Mapping[str, Any] | None, config: Mapping[str, Any]
    ) -> dict[str, Any]:
        """``execution_mode``: the mode new biological networks start in (config
        files written before the settings moved per substrate kept it in
        "slice_execution_mode")."""
        values = dict(stored) if isinstance(stored, Mapping) else {}
        if "execution_mode" not in values and "slice_execution_mode" in config:
            values["execution_mode"] = config["slice_execution_mode"]
        if values.get("execution_mode") not in (HANDOFF, DIRECT):
            values["execution_mode"] = HANDOFF
        chosen = values.get("roles")
        values["roles"] = (
            {r: str(k) for r, k in chosen.items() if r in roles.ROLES}
            if isinstance(chosen, Mapping)
            else {}
        )
        if not values["roles"]:
            del values["roles"]
        return values

    def apply_settings(self, values: Mapping[str, Any]) -> None:
        """``roles``: the default plugin of each role for new networks."""
        chosen = values.get("roles")
        roles.set_default_plugins(dict(chosen) if isinstance(chosen, Mapping) else {})

    def default_config(self) -> dict[str, Any]:
        return {}

    def create(
        self, config: Mapping[str, Any], *, name: str, network_id: str | None = None
    ) -> BiologicalNetwork:
        return BiologicalNetwork(
            state_from_metadata(dict(config), keep_unclaimed=True),
            name=name,
            network_id=network_id,
        )

    def to_archive(
        self, network: NeuralNetwork, *, include_state: bool = True
    ) -> ArchivePayload:
        """``include_state`` here means the segmentation (it goes with the
        recorded data groups, whose Cellpose ids refer to it)."""
        assert isinstance(network, BiologicalNetwork)
        state = network.biological_network_state
        blobs: dict[str, bytes] = {}
        if include_state and state.cell_segmentation is not None:
            blobs["cellpose.zip"] = _segmentation_blob(state)
        manifest = {
            "kind": KIND,
            "schema": self.SCHEMA,
            "state": state_to_metadata(state),
        }
        return ArchivePayload(manifest, blobs)

    def from_archive(
        self,
        payload: ArchivePayload,
        *,
        network_id: str,
        name: str,
        report: Callable[[int], None] | None = None,
    ) -> BiologicalNetwork:
        network = BiologicalNetwork(
            state_from_metadata(
                dict(payload.manifest.get("state", {})),
                keep_unclaimed=True,
                saved=True,
            ),
            name=name,
            network_id=network_id,
        )
        blob = payload.blobs.get("cellpose.zip")
        if blob:
            network.biological_network_state.cell_segmentation = segmentation_from_blob(
                blob
            )
        return network


ADAPTER = BiologicalNetworkAdapter()
register_substrate(ADAPTER)


def biological_networks(project: Project) -> list[BiologicalNetwork]:
    """The project's biological networks, in project order."""
    return [n for n in project.networks.values() if isinstance(n, BiologicalNetwork)]


def biological_network(project: Project) -> BiologicalNetwork | None:
    """The biological network the project's network state refers to: the active
    network if it is a biological network, else the first biological network."""
    active = project.networks.get(project.active_network_id or "")
    if isinstance(active, BiologicalNetwork):
        return active
    networks = biological_networks(project)
    return networks[0] if networks else None
