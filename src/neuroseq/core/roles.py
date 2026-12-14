"""The four plugin roles a biological network is built from (Qt-free).

A biological network names one plugin per role (any role may be left
empty): a STIMULATOR delivers input blocks, an IMAGER records the field of
view, a SEGMENTER finds the cells, a TRACE_EXTRACTOR turns recordings into
per-cell traces. A plugin is an adapter object (``ADAPTER`` of a device or
processing package, or an entry point) that says which roles it fills in
``roles`` and provides the members below. One plugin may fill several roles.

``REQUIRED`` and ``OPTIONAL`` list each role's members; ``conformance``
says what a plugin is missing. The registries offer a plugin for a role only
when nothing required is missing. The protocols document the signatures
(``state`` is the network's BiologicalNetworkState, ``request`` a RunRequest,
``stim`` an input array). Qt contributions (connection controls, the
per-tab tool that records or delivers, settings pages) come from the
plugin's ``gui`` package and are described in network_gui_registry.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from typing import Protocol
from typing import runtime_checkable

#: Role names (the values of DeviceRole / ProcessingRole).
STIMULATOR = "stimulator"
IMAGER = "imager"
SEGMENTER = "segmenter"
TRACE_EXTRACTOR = "trace_extractor"
ROLES = (STIMULATOR, IMAGER, SEGMENTER, TRACE_EXTRACTOR)

#: Every plugin: its kind (registry key, saved by networks), the name shown,
#: the roles it fills.
COMMON = ("kind", "display_name", "roles")


class Stimulator(Protocol):
    """Delivers a network's input blocks (e.g. holographic optogenetics)."""

    kind: str
    display_name: str

    def check_block(self, state: Any, request: Any, stim: Any) -> tuple[Any, Any]:
        """(block or None, CompileReport) for the window of one input array."""
        ...

    def write_block(self, state: Any, block: Any, network_name: str, name: str) -> Any:
        """Write a checked block (e.g. a sequence file); the result is what
        handoff_file / handoff_instructions / deliver take."""
        ...

    # Optional ------------------------------------------------------------
    #: Input arrays must use this sample timestep (None: any).
    sample_dt_s: float | None
    #: Shortest pulse it can deliver (None: no limit).
    min_pulse_s: float | None

    def unit_calibration(self, state: Any) -> tuple[str, float]:
        """(unit, gain): what 1 a.u. of input is on this device."""
        ...

    def summary(self, state: Any) -> list[tuple[str, str]]:
        """(title, text) rows the network's Setup section shows."""
        ...

    def handoff_file(self, result: Any) -> Path:
        """The file a person runs for a handed-off block."""
        ...

    def handoff_instructions(self, result: Any) -> str: ...

    def deliver(
        self, host: Any, block: Any, result: Any, options: dict, owner: object
    ) -> bool:
        """Deliver a written block directly (and record it as ``options``
        ask); False when the device refused it."""
        ...

    def delivery_unavailable(self, host: Any, options: dict) -> str | None:
        """Why a direct run cannot be delivered through ``host`` now (the
        rig is not connected); None: it can."""
        ...

    def state_from_metadata(self, metadata: dict) -> Any:
        """Its settings for one network, read from saved network state."""
        ...

    def state_to_metadata(self, settings: Any) -> dict: ...

    def state_metadata_keys(self) -> tuple[str, ...]:
        """The saved keys it owns (kept while the plugin is missing)."""
        ...


class Imager(Protocol):
    """Records the field of view (e.g. two-photon calcium imaging). The
    recording itself runs in the plugin's per-tab tool (Qt)."""

    kind: str
    display_name: str

    # Optional ------------------------------------------------------------
    def compact_index(self, index: Any) -> Any:
        """A recording index as kept in a project."""
        ...


class Segmenter(Protocol):
    """Finds the cells of a field of view (-> neuroseq.segmentation)."""

    kind: str
    display_name: str

    def read_segmentation(self, path: Any) -> Any:
        """The label masks of a saved segmentation."""
        ...

    def segmentation_from_masks(
        self, masks: Any, background: Any, image_path: Any, *, segmentation_path=None
    ) -> Any:
        """A Segmentation from label masks and the image they were made on."""
        ...

    def load_image(self, path: Any) -> Any:
        """A field-of-view image as an array (None: cannot be read)."""
        ...

    # Optional ------------------------------------------------------------
    def segmentation_background(self, path: Any) -> Any:
        """The image a saved segmentation was made on, if it can be found."""
        ...


class TraceExtractor(Protocol):
    """Turns a recording into per-cell traces (and spikes)."""

    kind: str
    display_name: str
    #: How its extraction method is shown.
    extraction_label: str

    def extract_block(
        self,
        tif_paths: Any,
        masks: Any,
        params: Any,
        *,
        progress: Any = None,
        reference_image: Any = None,
        stim_block: Any = None,
        on_registered: Any = None,
    ) -> tuple[Any, Any, Any]:
        """(fluorescence, ΔF/F divisor, ROI labels) of a recorded block."""
        ...

    # Optional ------------------------------------------------------------
    def deconvolve(self, traces: Any, *, tau: float, fs: float) -> Any:
        """Spike estimates (events) of ΔF/F traces."""
        ...


@runtime_checkable
class DeliversDirectly(Protocol):
    """A stimulator that delivers blocks itself (direct runs), not only
    writes them for a person to run (hand-off)."""

    def deliver(
        self, host: Any, block: Any, result: Any, options: dict, owner: object
    ) -> bool: ...


@runtime_checkable
class Deconvolves(Protocol):
    """A trace extractor that also estimates spikes."""

    def deconvolve(self, traces: Any, *, tau: float, fs: float) -> Any: ...


#: Members each role needs.
REQUIRED: dict[str, tuple[str, ...]] = {
    STIMULATOR: ("check_block", "write_block"),
    IMAGER: (),
    SEGMENTER: ("read_segmentation", "segmentation_from_masks", "load_image"),
    TRACE_EXTRACTOR: ("extraction_label", "extract_block"),
}

#: Members a role may offer: defaults on BaseDeviceAdapter /
#: BaseProcessingPlugin, except deliver and deconvolve, whose presence turns
#: on direct runs and spike estimates (DeliversDirectly, Deconvolves).
OPTIONAL: dict[str, tuple[str, ...]] = {
    STIMULATOR: (
        "sample_dt_s",
        "min_pulse_s",
        "unit_calibration",
        "summary",
        "handoff_file",
        "handoff_instructions",
        "deliver",
        "delivery_unavailable",
        "state_from_metadata",
        "state_to_metadata",
        "state_metadata_keys",
    ),
    IMAGER: ("compact_index",),
    SEGMENTER: ("segmentation_background",),
    TRACE_EXTRACTOR: ("deconvolve",),
}


def conformance(plugin: Any, role: str) -> list[str]:
    """The members ``plugin`` lacks to fill ``role`` (empty: it can)."""
    role = str(role)
    missing = [name for name in COMMON if not hasattr(plugin, name)]
    for name in REQUIRED.get(role, ()):
        value = getattr(plugin, name, None)
        if value is None:
            missing.append(name)
    return missing
