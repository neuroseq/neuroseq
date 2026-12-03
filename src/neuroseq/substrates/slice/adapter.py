"""A slice field of view as a NeuralNetwork (refactor phase 08).

Holds what NeuroSeq knows about one organotypic slice seen through one
field of view: the Cellpose segmentation (its neurons), calcium videos and
ScanImage acquisitions (the sensor), and the SysCon2/HOLO4D export settings
and power LUTs (the actuator).

A block runs in one of two modes (``slice_state.execution_mode``):
HANDOFF writes the .seq into the network's run folder and waits until the
recording is imported and attached (Project.attach_import_to_pending_run);
DIRECT delivers it through the workspace's SysCon2 host, which records it
with ScanImage, and returns the ΔF/F traces and deconvolved spikes.
"""

from __future__ import annotations

import datetime
import io
import zipfile
from collections.abc import Callable
from collections.abc import Mapping
from typing import TYPE_CHECKING
from typing import Any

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
from neuroseq.core.network import NeuralNetwork
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.core.runs import Readout
from neuroseq.core.runs import RunHandle
from neuroseq.core.structure import NetworkStructure
from neuroseq.core.structure import groups_from_tags
from neuroseq.core.structure import positions_from_locators
from neuroseq.core.substrates import ArchivePayload
from neuroseq.core.substrates import register_substrate
from neuroseq.substrates.slice.actuator import SliceBlock
from neuroseq.substrates.slice.actuator import check_block
from neuroseq.substrates.slice.actuator import recording_payload_datasets
from neuroseq.substrates.slice.actuator import run_folder
from neuroseq.substrates.slice.actuator import write_block
from neuroseq.substrates.slice.registry import cellpose_neuron_count
from neuroseq.substrates.slice.registry import registry_from_cellpose
from neuroseq.substrates.slice.state import NETWORK_ONLY_KEYS
from neuroseq.substrates.slice.state import SliceState
from neuroseq.substrates.slice.state import state_from_metadata
from neuroseq.substrates.slice.state import state_to_metadata

if TYPE_CHECKING:
    from neuroseq.project import Project

KIND = "slice"
VERSION = "1"
DEFAULT_NAME = "Slice"
#: Shortest holographic pulse: one spiral period (ChrimsonR protocols).
SPIRAL_PERIOD_S = 0.0166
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


class SliceNetwork(BaseNetwork):
    """One slice + one field of view (decision D1)."""

    substrate = KIND
    adapter_version = VERSION

    def __init__(
        self,
        state: SliceState | None = None,
        *,
        name: str = DEFAULT_NAME,
        network_id: str | None = None,
    ) -> None:
        super().__init__(network_id=network_id, name=name)
        self.slice_state = state if state is not None else SliceState()
        self._registry_key: tuple | None = None
        self._registry = NeuronRegistry()
        #: The workspace's SysCon2StimulationHost (direct runs), if attached.
        self._host: Any = None
        #: Live handles of this session's runs, by run id.
        self._handles: dict[str, RunHandle] = {}

    # descriptive API -----------------------------------------------------
    def neurons(self) -> NeuronRegistry:
        cellpose = self.slice_state.cell_segmentation
        mapping = getattr(cellpose, "stimulus_to_roi", None)
        key = (
            id(cellpose),
            id(getattr(cellpose, "label_image", None)),
            tuple(sorted(mapping.items())) if mapping else None,
            getattr(cellpose, "linear_offset", None),
            getattr(cellpose, "mapping_strategy", None),
        )
        if key != self._registry_key:
            self._registry = registry_from_cellpose(cellpose)
            self._registry_key = key
        return self._registry

    def _sample_dt_s(self) -> float | None:
        state = self.slice_state
        video = next(
            (
                v
                for v in state.calcium_videos
                if v["id"] == state.selected_calcium_video_id
            ),
            None,
        )
        fps = video.get("fps") if video else None
        return 1.0 / float(fps) if fps else None

    def structure(self) -> NetworkStructure:
        """ROI centroids as positions (pixels); no connectivity (a slice
        does not report one); groups from the neurons' tags."""
        neurons = self.neurons()
        return NetworkStructure(
            neurons,
            positions=positions_from_locators(neurons),
            position_unit="px",
            groups=groups_from_tags(neurons),
        )

    def _opsins(self) -> tuple[str, ...]:
        opsins = self.slice_state.preparation.get("opsins", ())
        if isinstance(opsins, str):
            opsins = (opsins,)
        return tuple(str(o) for o in opsins)

    def capabilities(self) -> Capabilities:
        inputs = [
            InputCapability(InputModality.EXCITATORY, "mW", min_pulse_s=SPIRAL_PERIOD_S)
        ]
        if any(
            b.lower() in o.lower() for o in self._opsins() for b in BIDIRECTIONAL_OPSINS
        ):
            inputs.append(
                InputCapability(
                    InputModality.INHIBITORY, "mW", min_pulse_s=SPIRAL_PERIOD_S
                )
            )
        sample_dt = self._sample_dt_s()
        return Capabilities(
            inputs=tuple(inputs),
            observables=(
                ObservableCapability(ObservableKind.DFF, "dF/F", sample_dt_s=sample_dt),
                ObservableCapability(
                    ObservableKind.DECONVOLVED_SPIKES, "spikes", sample_dt_s=sample_dt
                ),
            ),
            state_continuity=StateContinuity.CONTINUOUS,
            execution_modes=frozenset({ExecutionMode.DIRECT, ExecutionMode.HANDOFF}),
            checkpointable=False,
            typical_block_latency_s=60.0,
            notes=(
                "Biological tissue cannot be reset; every block changes it.",
                "Holographic stimulation through SysCon2, imaging through ScanImage.",
            ),
        )

    def calibration(self) -> Calibration:
        settings = self.slice_state.syscon_export_settings
        power = float(getattr(settings, "target_power_mw", 1.0) or 1.0)
        defaults: dict[InputKey, ChannelCalibration] = {
            (capability.modality, None): ChannelCalibration(
                capability.modality, "mW", power
            )
            for capability in self.capabilities().inputs
        }
        return Calibration(defaults)

    def describe(self) -> dict[str, Any]:
        description = super().describe()
        description["preparation"] = dict(self.slice_state.preparation)
        description["videos"] = len(self.slice_state.calcium_videos)
        description["acquisitions"] = len(self.slice_state.imaging_acquisitions)
        return description

    def clock_s(self) -> float:
        return float(self.slice_state.clock_s)

    # execution -----------------------------------------------------------
    @property
    def execution_mode(self) -> str:
        return self.slice_state.execution_mode

    def set_execution_mode(self, mode: str) -> None:
        if mode not in (HANDOFF, DIRECT):
            raise ValueError(f"Unknown execution mode {mode!r}.")
        self.slice_state.execution_mode = mode

    def attach_host(self, host: Any) -> None:
        """Use the workspace's SysCon2StimulationHost for direct runs."""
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
        return [dict(run) for run in self.slice_state.pending_runs]

    def pending_run(self, run_id: str) -> dict | None:
        return next(
            (dict(r) for r in self.slice_state.pending_runs if r["run_id"] == run_id),
            None,
        )

    def _execution_mode(self, request: BlockRequest) -> ExecutionMode:
        return (
            ExecutionMode.DIRECT
            if self.execution_mode == DIRECT
            else ExecutionMode.HANDOFF
        )

    def _compile_native(self, request: BlockRequest) -> tuple[object, CompileReport]:
        block, report = check_block(self.slice_state, request)
        if block is not None and self.execution_mode == DIRECT and self._host is None:
            report = report.merged(
                CompileReport(
                    (
                        CompileIssue(
                            Severity.ERROR,
                            "no_syscon2_host",
                            "Direct runs need the SysCon2 tab of a workspace.",
                        ),
                    )
                )
            )
        return block, report

    def _submit_native(self, block: CompiledBlock) -> RunHandle:
        payload = block.payload
        assert isinstance(payload, SliceBlock)
        name = f"{payload.label}_{datetime.datetime.now():%Y-%m-%d_%H%M%S}"
        try:
            result = write_block(
                self.slice_state, payload, run_folder(self.slice_state, self.name), name
            )
        except Exception as exc:
            return RunHandle.failed(f"Could not write the block: {exc}")
        if block.execution_mode == ExecutionMode.HANDOFF:
            return self._hand_off(payload, result, block.content_hash)
        return self._deliver(payload, result)

    def _advance_clock(self, payload: SliceBlock) -> None:
        self.slice_state.clock_s = max(
            float(self.slice_state.clock_s), float(payload.window_s[1])
        )

    def _hand_off(
        self, payload: SliceBlock, result: Any, content_hash: str
    ) -> RunHandle:
        handle = RunHandle()
        self.slice_state.pending_runs.append(
            {
                "run_id": handle.run_id,
                "label": payload.label,
                "seq_path": str(result.seq_path),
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
            f"{result.seq_path.name} written to {result.seq_path.parent}. Run it in "
            "SysCon2, record it, then import the recording and attach it to this run."
        )
        return handle

    def complete_pending(self, run_id: str) -> dict:
        """The handed-off run ``run_id`` got its recording: forget it and
        finish its handle (when it is still alive). Returns its record."""
        record = self.pending_run(run_id)
        if record is None:
            raise KeyError(run_id)
        self.slice_state.pending_runs = [
            r for r in self.slice_state.pending_runs if r["run_id"] != run_id
        ]
        handle = self._handles.pop(run_id, None)
        if handle is not None and not handle.finished:
            handle._finish(None)  # the imported data group holds the data
        return record

    def _deliver(self, payload: SliceBlock, result: Any) -> RunHandle:
        from neuroseq.device_control.syscon2_stimulation_host import BlockRecording

        host = self._host
        handle = RunHandle(canceller=lambda: self._cancel(handle))
        options = {**DEFAULT_DIRECT_OPTIONS, **self.slice_state.direct_options}
        recording = (
            BlockRecording(
                label=payload.label,
                stim_block=payload.stim,
                tail_s=float(options["tail_s"]),
                spike_threshold=float(options["spike_threshold"]),
                remove_artefact=bool(options["remove_artefact"]),
                extraction=str(options["extraction"]),
                store_data=False,
            )
            if options["record"]
            else None
        )
        self._handles[handle.run_id] = handle
        handle._running()
        self._delivering = (handle, payload)
        if not host.deliver_exported(
            result,
            payload.duration_s,
            owner=handle,
            recording=recording,
            settings=payload.settings,
        ):
            self._handles.pop(handle.run_id, None)
            if not handle.finished:
                handle._fail("SysCon2 did not accept the block.")
        return handle

    _delivering: tuple[RunHandle, SliceBlock] | None = None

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


def _cellpose_blob(state: SliceState) -> bytes:
    from neuroseq.io import append_to_zip

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as memory:
        append_to_zip({"cellpose_import": state.cell_segmentation}, "cellpose", memory)
    return buffer.getvalue()


def _cellpose_from_blob(data: bytes) -> Any:
    from neuroseq.io import load_from_zip

    with zipfile.ZipFile(io.BytesIO(data)) as memory:
        return load_from_zip("cellpose", memory).get("cellpose_import")


class SliceAdapter:
    kind = KIND
    display_name = "Slice (holography + imaging)"
    #: Name of a new slice network (Project.new_network).
    default_network_name = DEFAULT_NAME
    #: Slice networks keep the project's imaging state (SliceState); the
    #: project reaches it through core.substrates.imaging_substrate().
    holds_imaging_state = True

    def new_state(self) -> SliceState:
        """An empty imaging state (kept on a project without a slice network
        until it holds something)."""
        return SliceState()

    def state_from_metadata(self, metadata: dict[str, Any]) -> SliceState:
        """The state of the flat (version-2 style) project metadata keys."""
        return state_from_metadata(metadata)

    def state_metadata(self, state: SliceState) -> dict[str, Any]:
        """``state`` as the flat version-2 keys an older NeuroSeq reads."""
        return {
            key: value
            for key, value in state_to_metadata(state).items()
            if key not in NETWORK_ONLY_KEYS
        }

    def cell_count(self, state: SliceState) -> int:
        """Neurons implied by the state's segmentation (see
        registry.cellpose_neuron_count)."""
        return cellpose_neuron_count(state.cell_segmentation)

    version = VERSION
    max_per_project: int | None = None
    SCHEMA = 1
    #: Saved even when network definitions are left out: the state is
    #: recorded data (segmentation, videos), not a model definition.
    always_saved = True

    def load_settings(
        self, stored: Mapping[str, Any] | None, config: Mapping[str, Any]
    ) -> dict[str, Any]:
        """``execution_mode``: the mode new slice networks start in (config
        files written before the settings moved per substrate kept it in
        "slice_execution_mode")."""
        values = dict(stored) if isinstance(stored, Mapping) else {}
        if "execution_mode" not in values and "slice_execution_mode" in config:
            values["execution_mode"] = config["slice_execution_mode"]
        if values.get("execution_mode") not in (HANDOFF, DIRECT):
            values["execution_mode"] = HANDOFF
        return values

    def default_config(self) -> dict[str, Any]:
        return {}

    def create(
        self, config: Mapping[str, Any], *, name: str, network_id: str | None = None
    ) -> SliceNetwork:
        return SliceNetwork(
            state_from_metadata(dict(config)), name=name, network_id=network_id
        )

    def to_archive(
        self, network: NeuralNetwork, *, include_state: bool = True
    ) -> ArchivePayload:
        """``include_state`` here means the segmentation (it goes with the
        recorded data groups, whose Cellpose ids refer to it)."""
        assert isinstance(network, SliceNetwork)
        state = network.slice_state
        blobs: dict[str, bytes] = {}
        if include_state and state.cell_segmentation is not None:
            blobs["cellpose.zip"] = _cellpose_blob(state)
        manifest = {
            "kind": KIND,
            "adapter_version": VERSION,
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
    ) -> SliceNetwork:
        network = self.create(
            payload.manifest.get("state", {}), name=name, network_id=network_id
        )
        blob = payload.blobs.get("cellpose.zip")
        if blob:
            network.slice_state.cell_segmentation = _cellpose_from_blob(blob)
        return network


ADAPTER = SliceAdapter()
register_substrate(ADAPTER)


def slice_networks(project: Project) -> list[SliceNetwork]:
    """The project's slice networks, in project order."""
    return [n for n in project.networks.values() if isinstance(n, SliceNetwork)]


def slice_network(project: Project) -> SliceNetwork | None:
    """The slice network the project's slice state refers to: the active
    network if it is a slice, else the first slice network."""
    active = project.networks.get(project.active_network_id or "")
    if isinstance(active, SliceNetwork):
        return active
    networks = slice_networks(project)
    return networks[0] if networks else None
