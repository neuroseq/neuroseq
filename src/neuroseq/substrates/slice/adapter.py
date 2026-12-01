"""A slice field of view as a NeuralNetwork (refactor phase 08).

Holds what NeuroSeq knows about one organotypic slice seen through one
field of view: the Cellpose segmentation (its neurons), calcium videos and
ScanImage acquisitions (the sensor), and the SysCon2/HOLO4D export settings
and power LUTs (the actuator). Delivery still runs through the SysCon2
panel and the dynamic input routines; running blocks through the network
comes with the execution part of the phase.
"""

from __future__ import annotations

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
from neuroseq.core.compile import CompileIssue
from neuroseq.core.compile import CompileReport
from neuroseq.core.compile import Severity
from neuroseq.core.network import BaseNetwork
from neuroseq.core.network import NeuralNetwork
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.core.substrates import ArchivePayload
from neuroseq.core.substrates import register_substrate
from neuroseq.substrates.slice.registry import registry_from_cellpose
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

    # descriptive API -----------------------------------------------------
    def neurons(self) -> NeuronRegistry:
        cellpose = self.slice_state.cellpose_data
        mapping = getattr(cellpose, "stimulus_to_cellpose_mapping", None)
        key = (
            id(cellpose),
            id(getattr(cellpose, "segmentation_array", None)),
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
            # Blocks are delivered through the SysCon2 panel and the routines
            # for now; running them through the network comes later.
            execution_modes=frozenset({ExecutionMode.NONE}),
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

    def _compile_native(self, request: BlockRequest) -> tuple[object, CompileReport]:
        return None, CompileReport(
            (
                CompileIssue(
                    Severity.ERROR,
                    "slice_delivery_via_panel",
                    f"'{self.name}' is stimulated through the SysCon2 panel or a "
                    "dynamic input routine, not through Run.",
                ),
            )
        )


def _cellpose_blob(state: SliceState) -> bytes:
    from neuroseq.io import append_to_zip

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as memory:
        append_to_zip({"cellpose_import": state.cellpose_data}, "cellpose", memory)
    return buffer.getvalue()


def _cellpose_from_blob(data: bytes) -> Any:
    from neuroseq.io import load_from_zip

    with zipfile.ZipFile(io.BytesIO(data)) as memory:
        return load_from_zip("cellpose", memory).get("cellpose_import")


class SliceAdapter:
    kind = KIND
    display_name = "Slice (holography + imaging)"
    version = VERSION
    max_per_project: int | None = None
    SCHEMA = 1
    #: Saved even when network definitions are left out: the state is
    #: recorded data (segmentation, videos), not a model definition.
    always_saved = True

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
        if include_state and state.cellpose_data is not None:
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
            network.slice_state.cellpose_data = _cellpose_from_blob(blob)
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
