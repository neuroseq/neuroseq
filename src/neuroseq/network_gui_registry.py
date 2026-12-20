"""GUI contributions of the network substrates (Qt; not in core).

Each substrate says how the Project tree adds a network of its kind, edits
one, shows it (icon, Setup panel) and which Settings page it has, with a
:class:`SubstrateGui` named ``SUBSTRATE_GUI`` in its ``gui`` package
(``neuroseq.substrates.<kind>.gui``, or the module its adapter names in
``gui_module``). Every substrate must provide this descriptor. They are found
through the substrate registry, so this module names no substrate.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import Any

from qtpy import QtWidgets

from neuroseq.core.network import NeuralNetwork
from neuroseq.core.substrates import substrate
from neuroseq.core.substrates import substrates
from neuroseq.core.substrates import unavailable_substrates

if TYPE_CHECKING:
    from neuroseq.project import Project

logger = logging.getLogger(__name__)

DEFAULT_NETWORK_ICON = "mdi6.graph-outline"


@dataclass
class NetworkPanelContext:
    """What a substrate's setup panel may use from the workspace, passed
    explicitly (panels never reach into ProjectWorkspace)."""

    #: The app-level device connections (WorkspaceConnections).
    devices: Any = None
    #: The workspace's WorkspaceSelection.
    selection: Any = None
    #: Call after changing the project from a panel (refreshes the workspace).
    refresh: Callable[[], None] = lambda: None
    #: Opens a network's configuration editor and refreshes the workspace.
    edit_network: Callable[[Any], None] = lambda _network: None
    #: Store / restore a checkpoint of the network (asks for the name).
    store_checkpoint: Callable[[], None] = lambda: None
    restore_checkpoint: Callable[[], None] = lambda: None
    #: The substrates' workspace tools of this tab, by substrate kind (see
    #: SubstrateGui.workspace_tool), e.g. the BrainScaleS-2 panel whose
    #: delivery controls a BSS-2 network's Setup section shows.
    tools: dict[str, Any] = field(default_factory=dict)
    #: Biological networks: segment (Cellpose import into the selected biological network),
    #: show a video in the Imaging view, open a device's controls ("syscon2",
    #: "scanimage", "bss2") and the SysCon2 export settings dialog.
    segment: Callable[[], None] = lambda: None
    select_video: Callable[[str], None] = lambda _video_id: None
    show_device: Callable[[str], Any] = lambda _kind: None
    open_export_settings: Callable[[], None] = lambda: None


@dataclass(frozen=True)
class ExternalConnection:
    """A connection to something outside NeuroSeq (an instrument, a helper
    in a container) that the app keeps open for all project tabs
    (WorkspaceConnections.connections[kind]) and shows in the status bar. A
    device plugin's DEVICE_GUI is one; a substrate may bring some
    (SubstrateGui.connections), e.g. the BrainScaleS-2 helper."""

    kind: str
    #: "BrainScaleS-2" (tooltips, "… is busy" messages).
    name: str
    #: "BSS-2" (the status-bar indicator).
    short_name: str
    #: Creates the connection (its parent: the WorkspaceConnections).
    create: Callable[[Any], Any]
    #: Whether the connection is connected.
    is_connected: Callable[[Any], bool]
    #: The connection's signals after which the indicator is refreshed.
    changed: Callable[[Any], tuple[Any, ...]]
    #: Builds the device's tool of one project tab (see
    #: SubstrateGui.workspace_tool), e.g. the SysCon2 panel.
    workspace_tool: Callable[[ToolContext], WorkspaceTool] | None = None
    #: The device's page of the Settings dialog (None: no settings).
    settings_page: Callable[[Any, QtWidgets.QWidget], QtWidgets.QWidget] | None = None
    #: Menu and toolbar entries it adds (e.g. importing its files).
    actions: tuple[PluginAction, ...] = ()


@dataclass(frozen=True)
class PluginAction:
    """A menu or toolbar entry a plugin adds (the ``actions`` of its
    DEVICE_GUI, PROCESSING_GUI or SUBSTRATE_GUI)."""

    #: Where it goes: "import_input", "import_output", "tools" or "toolbar"
    #: (the input editor's toolbar).
    menu: str
    label: str
    #: Called with the workspace, and ``path=`` a file dropped on it.
    run: Callable[..., None]
    icon: str | None = None
    #: Files it imports when dropped on the window, e.g. (".seq",).
    file_suffixes: tuple[str, ...] = ()
    #: How such files are named in hints, e.g. "SysCon2 sequences (.seq)".
    file_description: str = ""
    tooltip: str = ""
    #: Shown only when this says so (called with the workspace whenever the
    #: project or a background job changes); None: always shown.
    visible: Callable[[Any], bool] | None = None
    #: Enabled only when this says so; None: always enabled.
    enabled: Callable[[Any], bool] | None = None
    #: Disabled while the workspace runs a background job.
    idle_only: bool = False


@dataclass(frozen=True)
class ProcessingGui:
    """What a processing plugin adds to the window: ``PROCESSING_GUI`` in its
    ``gui`` package (or the module its adapter names in ``gui_module``).
    Each hook is optional; the workspace offers what a plugin has."""

    #: Menu and toolbar entries (e.g. importing the tool's outputs).
    actions: tuple[PluginAction, ...] = ()
    #: A segmenter's import dialog: ``(parent, *, existing, delete_handler,
    #: import_folders, segment, auto_brightness, prefill)`` -> the
    #: Segmentation it produced, or None when cancelled.
    import_segmentation: Callable[..., Any] | None = None
    #: A trace extractor's dialog importing raw imaging stacks: ``(parent, *,
    #: segmentation, stim_arrays, import_folders, paths, segmenter)`` -> the
    #: dialog, whose results the workspace adds to the project.
    raw_movie_dialog: Callable[..., Any] | None = None
    #: Starts the tool's own program (e.g. the Cellpose GUI): ``(parent)``.
    launch_tool: Callable[[Any], None] | None = None


#: Processing plugins' PROCESSING_GUI, by plugin key.
_processing_registry: dict[str, ProcessingGui] = {}
_processing_looked_up: set[str] = set()


def processing_guis() -> dict[str, ProcessingGui]:
    """The processing plugins' GUIs (PROCESSING_GUI in their gui package),
    in processing-registry order."""
    from neuroseq.core.processing import tools

    for adapter in tools():
        if (
            adapter.kind in _processing_registry
            or adapter.kind in _processing_looked_up
        ):
            continue
        _processing_looked_up.add(adapter.kind)
        name = gui_module_name(adapter)
        try:
            module = importlib.import_module(name)
        except Exception as exc:
            logger.warning(
                "GUI of processing plugin %s unavailable: %s", adapter.kind, exc
            )
            continue
        gui = getattr(module, "PROCESSING_GUI", None)
        if isinstance(gui, ProcessingGui):
            _processing_registry[adapter.kind] = gui
    order = {adapter.kind: k for k, adapter in enumerate(tools())}
    return dict(
        sorted(
            _processing_registry.items(),
            key=lambda kv: order.get(kv[0], len(order)),
        )
    )


def processing_gui_of(plugin: Any) -> ProcessingGui | None:
    """The PROCESSING_GUI of ``plugin`` (None: none, or no plugin)."""
    if plugin is None:
        return None
    return processing_guis().get(str(plugin.kind))


def plugin_actions(menu: str | None = None) -> list[PluginAction]:
    """The plugins' menu entries (those of ``menu``, if given): the device
    plugins', the processing plugins', then the substrates'."""
    found = [
        *(action for gui in device_guis().values() for action in gui.actions),
        *(action for gui in processing_guis().values() for action in gui.actions),
        *(action for gui in substrate_guis().values() for action in gui.actions),
    ]
    return [action for action in found if menu is None or action.menu == menu]


def _nothing(*_args: Any) -> None:
    return None


@dataclass(frozen=True)
class WorkspaceTool:
    """What one project tab gets from a device's or substrate's tool: the
    ``workspace_tool`` factory of a ExternalConnection or SubstrateGui returns one.
    Every hook but ``tool`` is optional; the workspace uses what a tool
    offers and looks nothing up by name."""

    #: The tool object itself (e.g. the SysCon2 panel), owned by its plugin;
    #: the workspace keeps it hidden. A substrate's setup panels reach their
    #: own tool through NetworkPanelContext.tools.
    tool: Any
    # Every tool ------------------------------------------------------------
    #: The device whose status-bar popover shows ``connection_widget``.
    connection_kind: str = ""
    connection_widget: QtWidgets.QWidget | None = None
    #: The tab's project changed (or was replaced).
    set_project: Callable[[Any], None] = _nothing
    #: Why the tab cannot close now (None: it can).
    busy_reason: Callable[[], str | None] = _nothing
    #: The tab closes: disconnect from the shared device, without stopping it.
    shutdown: Callable[[], None] = _nothing
    #: Signal(str): it added a data group to the project.
    experiment_added: Any = None
    # A stimulator's tool -------------------------------------------------------
    #: What delivers stimulation blocks for the tab (direct runs, sends).
    stimulation_host: Any = None
    #: The tab's identity for device leases.
    lease_holder: str | None = None
    #: What the stimulator records with each acquisition (metadata).
    recording_metadata: Callable[[], dict] | None = None
    #: Opens the stimulator's export settings.
    open_export_settings: Callable[[], None] | None = None
    #: Signal(object): the stimulation targets changed.
    targets_changed: Any = None
    # An imager's tool ------------------------------------------------------------
    #: What records the stimulator's blocks (BlockAcquisition).
    acquisition: Any = None
    #: The functional imaging channel chosen in its controls.
    imaging_channel: Callable[[], int] | None = None
    #: The channel to show for a recording: ``(index, channel)`` -> the
    #: channel itself, or one the recording saved when it lacks it.
    recorded_imaging_channel: Callable[[dict | None, int], int] | None = None
    #: Signals: a recording was added; a block was recorded; its trace
    #: extraction progressed / ended; a field-of-view image is ready.
    recording_added: Any = None
    block_recorded: Any = None
    block_extraction_progress: Any = None
    block_extraction_ended: Any = None
    fov_ready: Any = None


@dataclass
class ToolContext:
    """What a substrate's workspace tool gets from the tab that hosts it."""

    devices: Any
    settings: Any
    parent: QtWidgets.QWidget
    #: The input array shown in the editor (None: none).
    current_stim: Callable[[], Any] = lambda: None
    #: The tab's project (it changes when another project is opened).
    project: Callable[[], Any] = lambda: None
    #: The tab's calcium video widgets (imagers mark recordings in them).
    video_widgets: Callable[[], Any] = lambda: ()
    #: What the tab's stimulator records about a recording (imagers store it).
    stimulator_record: Callable[[], dict] = lambda: {}


SetupPanelFactory = Callable[
    [NeuralNetwork, "Project", NetworkPanelContext], QtWidgets.QWidget | None
]


@dataclass(frozen=True)
class SubstrateGui:
    kind: str
    #: Label of the "Add network" menu entry.
    label: str
    #: Asks what it needs and adds a network to the project; returns it, or
    #: None when the user cancelled. None: not offered in "Add network"
    #: (e.g. recorded networks come from imports).
    add: Callable[[Project, QtWidgets.QWidget], NeuralNetwork | None] | None
    #: Opens the network's configuration editor (None: nothing to edit);
    #: True when it changed something. It may accept None (no network of the
    #: kind yet), e.g. simulator's editor then creates the model.
    edit: Callable[[Any, Project, QtWidgets.QWidget], bool] | None = None
    #: qtawesome icon name of the substrate's networks.
    icon: str = DEFAULT_NETWORK_ICON
    #: The network's Setup section in the Network panel (None: nothing). The
    #: panel may offer ``refresh()`` (the project changed), ``release()``
    #: (it is dropped: disconnect signals) and ``needs_rebuild`` (True when
    #: its layout must be built again, e.g. after a role changed).
    setup_panel: SetupPanelFactory | None = None
    #: Entry of "New project with…" ("a biological network"); empty: not
    #: offered there.
    start_label: str = ""
    #: External connections this substrate brings (app-level).
    connections: tuple[ExternalConnection, ...] = ()
    #: Builds the substrate's tool of one project tab (e.g. the BrainScaleS-2
    #: panel) and returns its WorkspaceTool.
    workspace_tool: Callable[[ToolContext], WorkspaceTool] | None = None
    #: The substrate's page of the Settings dialog (None: no settings).
    settings_page: Callable[[Any, QtWidgets.QWidget], QtWidgets.QWidget] | None = None
    #: Menu and toolbar entries (e.g. a model's own protocol or analysis).
    actions: tuple[PluginAction, ...] = ()
    #: Texts of the background job running a network's blocks
    #: ("preparing", "running", "failure_title", "failure_prefix"); missing
    #: keys use generic texts naming the network.
    job_texts: Mapping[str, str] = field(default_factory=dict)
    #: The window and tab title a network suggests (e.g. its model's name).
    title_hint: Callable[[Any], str] | None = None
    #: Names it adds to the Python console for a network.
    console_namespace: Callable[[Any], dict[str, Any]] | None = None


_registry: dict[str, SubstrateGui] = {}
#: Substrate kinds whose gui module was already looked for.
_looked_up: set[str] = set()


def register_substrate_gui(gui: SubstrateGui) -> None:
    _registry[gui.kind] = gui


def substrate_guis() -> dict[str, SubstrateGui]:
    """The registered substrate GUIs, in substrate-registry order."""
    _discover()
    order = {adapter.kind: k for k, adapter in enumerate(substrates())}
    return dict(sorted(_registry.items(), key=lambda kv: order.get(kv[0], len(order))))


#: Device plugins' DEVICE_GUI (ExternalConnection), by device key.
_device_registry: dict[str, ExternalConnection] = {}
_devices_looked_up: set[str] = set()


def device_guis() -> dict[str, ExternalConnection]:
    """The device plugins' GUIs (DEVICE_GUI in their gui package), in
    device-registry order."""
    from neuroseq.core.devices import devices

    for adapter in devices():
        if adapter.kind in _device_registry or adapter.kind in _devices_looked_up:
            continue
        _devices_looked_up.add(adapter.kind)
        name = gui_module_name(adapter)
        try:
            module = importlib.import_module(name)
        except Exception as exc:
            logger.warning("GUI of device %s unavailable: %s", adapter.kind, exc)
            continue
        gui = getattr(module, "DEVICE_GUI", None)
        if isinstance(gui, ExternalConnection):
            _device_registry[adapter.kind] = gui
    order = {adapter.kind: k for k, adapter in enumerate(devices())}
    return dict(
        sorted(_device_registry.items(), key=lambda kv: order.get(kv[0], len(order)))
    )


def external_connections() -> list[ExternalConnection]:
    """Every external connection: the device plugins', then those the
    substrates bring."""
    return [*device_guis().values()] + [
        connection
        for gui in substrate_guis().values()
        for connection in gui.connections
    ]


def addable_substrate_guis() -> dict[str, SubstrateGui]:
    """The substrates "Add network" offers."""
    from neuroseq.core.substrates import offered
    from neuroseq.core.substrates import substrate

    def shown(kind: str) -> bool:
        adapter = substrate(kind)
        return adapter is None or offered(adapter)

    return {k: g for k, g in substrate_guis().items() if g.add is not None and shown(k)}


def substrate_gui_of(network: Any) -> SubstrateGui | None:
    """The GUI of ``network``'s substrate (None: it has none)."""
    return substrate_guis().get(str(getattr(network, "substrate", "")))


def substrate_icon(kind: str) -> str:
    gui = substrate_guis().get(kind)
    return gui.icon if gui is not None else DEFAULT_NETWORK_ICON


def add_unavailable_reason(project: Project, kind: str) -> str | None:
    """Why no network of ``kind`` can be added now, or None."""
    adapter = substrate(kind)
    if adapter is None:
        return unavailable_substrates().get(kind, "This substrate is not available.")
    limit = adapter.max_per_project
    count = sum(1 for n in project.networks.values() if n.substrate == kind)
    if limit is not None and count >= limit:
        return f"A project holds at most {limit} {adapter.display_name} network(s)."
    return None


def gui_module_name(adapter: Any) -> str:
    """The module holding an adapter's ``SUBSTRATE_GUI``: its ``gui_module``,
    else the ``gui`` package next to the adapter's module."""
    if adapter.gui_module:
        return str(adapter.gui_module)
    return type(adapter).__module__.rpartition(".")[0] + ".gui"


def _discover() -> None:
    """Look for the GUI of each substrate not looked at yet (substrates may
    register after the first call)."""
    for adapter in substrates():
        if adapter.kind in _registry or adapter.kind in _looked_up:
            continue
        _looked_up.add(adapter.kind)
        name = gui_module_name(adapter)
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name != name:
                logger.warning("GUI of substrate %s unavailable: %s", adapter.kind, exc)
            else:
                logger.warning(
                    "GUI of substrate %s unavailable: required module %s is missing",
                    adapter.kind,
                    name,
                )
            continue
        except Exception as exc:
            logger.warning("GUI of substrate %s unavailable: %s", adapter.kind, exc)
            continue
        gui = getattr(module, "SUBSTRATE_GUI", None)
        if not isinstance(gui, SubstrateGui):
            logger.warning(
                "GUI of substrate %s unavailable: %s must export SUBSTRATE_GUI "
                "as a SubstrateGui",
                adapter.kind,
                name,
            )
            continue
        if gui.kind != adapter.kind:
            logger.warning(
                "GUI of substrate %s unavailable: SUBSTRATE_GUI.kind is %r",
                adapter.kind,
                gui.kind,
            )
            continue
        register_substrate_gui(gui)


def _reset_registry_for_tests() -> None:
    _registry.clear()
    _looked_up.clear()
    _device_registry.clear()
    _devices_looked_up.clear()
