from __future__ import annotations

import contextlib
import gc
import logging
import pathlib
import threading
import uuid
from collections.abc import Callable
from collections.abc import Sequence
from typing import Any
from typing import Literal

import numpy as np
from qtpy import QtCore
from qtpy import QtGui
from qtpy import QtWidgets
from qtpy.compat import getopenfilename
from qtpy.compat import getsavefilename

from neuroseq import __version__
from neuroseq import console_art
from neuroseq import theme as theme_module
from neuroseq import workspace_menus
from neuroseq.add_experiment_data_dialog import NEW_RECORDED_NETWORK
from neuroseq.add_experiment_data_dialog import AddExperimentDataDialog
from neuroseq.analysis_plugins import AnalysisPlugin
from neuroseq.analysis_plugins import kind_problem
from neuroseq.background_jobs import BackgroundIOWorker
from neuroseq.background_jobs import BackgroundJob
from neuroseq.background_jobs import ProgressWorker
from neuroseq.background_jobs import SimulationGuard
from neuroseq.background_jobs import wait_for_jobs
from neuroseq.biological_network_views_controller import (
    BiologicalNetworkViewsController,
)
from neuroseq.console_widget import ConsoleWidget
from neuroseq.core.calibration import PortCalibrations
from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.devices import DeviceRole
from neuroseq.core.devices import device as device_adapter
from neuroseq.core.extensions import AwaitsImports
from neuroseq.core.extensions import KeepsImagingState
from neuroseq.core.network import NeuralNetwork
from neuroseq.core.runs import RunStatus
from neuroseq.core.substrates import imaging_ops
from neuroseq.core.substrates import imported_data_substrate
from neuroseq.core.substrates import substrates
from neuroseq.data import Experiment
from neuroseq.data import InputData
from neuroseq.data import SpikeData
from neuroseq.data import SynapseData
from neuroseq.data import TraceData
from neuroseq.data_kinds import infer_kind
from neuroseq.data_names import split_data_name
from neuroseq.data_views_controller import DataViewsController
from neuroseq.detached_panels import build_detached_widget
from neuroseq.device_control.device_status import DeviceStatusBar
from neuroseq.device_control.workspace_connections import WorkspaceConnections
from neuroseq.example_projects import default_project
from neuroseq.export.stimulus_export_dialog import show_stimulus_export_dialog
from neuroseq.gui_settings import GuiSettings
from neuroseq.icon_manager import icons
from neuroseq.importers.import_folders import ImportFolders
from neuroseq.importers.importer_tif import DEFAULT_FS
from neuroseq.importers.patch_clamp_data_input_import_dialog import (
    PatchClampDataInputImportDialog,
)
from neuroseq.llm.chat_widget import ChatWidget
from neuroseq.llm.chat_widget import notify_llm_settings_changed
from neuroseq.llm.llm_settings_dialog import LLMSettingsDialog
from neuroseq.main_scroll import WorkspaceZoom
from neuroseq.main_scroll import ZoomControl
from neuroseq.main_scroll import make_main_scroll_area
from neuroseq.network_calibration_dialog import NetworkCalibrationDialog
from neuroseq.network_gui_registry import NetworkPanelContext
from neuroseq.network_gui_registry import PluginAction
from neuroseq.network_gui_registry import ToolContext
from neuroseq.network_gui_registry import WorkspaceTool
from neuroseq.network_gui_registry import plugin_actions
from neuroseq.network_gui_registry import processing_gui_of
from neuroseq.network_gui_registry import substrate_gui_of
from neuroseq.network_gui_registry import substrate_guis
from neuroseq.network_panel import NetworkPanel
from neuroseq.project import ImportedComponents
from neuroseq.project import Project
from neuroseq.project_tree import ProjectTree
from neuroseq.project_tree_model import SECTION_NETWORKS
from neuroseq.run_bar_state import RunBarState
from neuroseq.run_controller import RunController
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.save_load_options import SaveLoadOptionsDialog
from neuroseq.segmentation import Segmentation
from neuroseq.segmentation import clone_segmentation
from neuroseq.settings_dialog import SettingsDialog
from neuroseq.startup_dialog import new_project_with
from neuroseq.stimulation.dynamic_input.dynamic_input_controller import (
    DynamicInputController,
)
from neuroseq.stimulation.static_input.static_input_controller import (
    StaticInputController,
)
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.stimulation.stim_editor import StimEditor
from neuroseq.synthetic_data_dialog import SyntheticDataDialog
from neuroseq.utils import add_action
from neuroseq.utils import with_wait_cursor
from neuroseq.visualization.calcium_video_widget import CalciumVideoWidget
from neuroseq.visualization.custom_analysis_widget import CustomAnalysisType
from neuroseq.visualization.custom_analysis_widget import CustomAnalysisWidget
from neuroseq.visualization.custom_analysis_widget import CustomAnalysisWindow
from neuroseq.visualization.data_widget import DataWidget
from neuroseq.visualization.delivered_input_widget import DeliveredInputWidget
from neuroseq.visualization.heatmap_widget import HeatmapWidget
from neuroseq.visualization.network_structure_view import NetworkStructureView
from neuroseq.visualization.spatial_footprint_widget import SpatialFootprintWidget
from neuroseq.visualization.spike_widget import SpikeWidget
from neuroseq.visualization.time_slider_widget import TimeSliderWidget
from neuroseq.visualization.timeseries_widget import TimeseriesWidget
from neuroseq.visualization.trace_comparison_window import open_trace_comparison
from neuroseq.visualization.trace_widget import TraceWidget
from neuroseq.visualization_support.constrained_pan_zoom_controller import (
    ConstrainedPanZoomController,
)
from neuroseq.visualization_support.spatial_footprint_state import SpatialFootprintState
from neuroseq.visualization_support.trace_widget_state import TraceWidgetState
from neuroseq.workspace_selection import DATA_FIELDS
from neuroseq.workspace_selection import WorkspaceSelection
from neuroseq.workspace_selection import split_any_data


class DetachedPanelWindow(QtWidgets.QWidget):
    """Top-level window wrapping one detached panel instance."""

    def __init__(
        self,
        widget: QtWidgets.QWidget,
        title: str,
        *,
        on_close: Callable[[], None] | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowFlags(QtCore.Qt.WindowType.Window | QtCore.Qt.WindowType.Tool)
        self.setWindowTitle(title)
        self.resize(800, 600)
        self._widget = widget
        self._on_close = on_close

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        scroll_area = QtWidgets.QScrollArea(self)
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(widget)
        layout.addWidget(scroll_area)

    @property
    def panel_widget(self) -> QtWidgets.QWidget:
        return self._widget

    def closeEvent(self, event: QtGui.QCloseEvent | None) -> None:
        self._widget.close()
        if self._on_close is not None:
            self._on_close()
        super().closeEvent(event)


#: Label prefix of the toolbar progress bar while a routine block's traces are extracted.
EXTRACTION_PROGRESS_PREFIX = "Extracting traces: "


class ToolbarProgressWidget(QtWidgets.QWidget):
    """Compact progress and cancellation controls embedded in a toolbar."""

    canceled = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._toolbar_action: QtWidgets.QAction | None = None
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(6, 0, 2, 0)
        layout.setSpacing(4)

        self.label = QtWidgets.QLabel("Simulating...", self)
        self.progress_bar = QtWidgets.QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFixedWidth(100)
        self.cancel_button = QtWidgets.QPushButton("Cancel", self)
        self.cancel_button.setFixedWidth(58)
        self.cancel_button.clicked.connect(self._cancel)

        layout.addWidget(self.progress_bar)
        layout.addWidget(self.cancel_button)
        layout.addWidget(self.label)
        self.cancel_button.hide()
        self.hide()

    def set_toolbar_action(self, action: QtWidgets.QAction) -> None:
        self._toolbar_action = action
        action.setVisible(False)

    def show(self) -> None:
        if self._toolbar_action is not None:
            self._toolbar_action.setVisible(True)
        super().show()

    def hide(self) -> None:
        if self._toolbar_action is not None:
            self._toolbar_action.setVisible(False)
        super().hide()

    def is_shown(self) -> bool:
        """Whether the bar is shown, per its last show()/hide(). isVisible() and
        isHidden() can lag for a widget embedded in a toolbar."""
        if self._toolbar_action is not None:
            return self._toolbar_action.isVisible()
        return not self.isHidden()

    @QtCore.Slot()
    def _cancel(self) -> None:
        self.hide()
        self.canceled.emit()

    @QtCore.Slot(str)
    def setLabelText(self, text: str) -> None:
        self.label.setText(text)

    def labelText(self) -> str:
        """Return the progress label, matching ``QProgressDialog``'s API."""
        return self.label.text()

    def setRange(self, minimum: int, maximum: int) -> None:
        self.progress_bar.setRange(minimum, maximum)

    def setValue(self, value: int) -> None:
        # Do not auto-hide when the bar reaches its maximum: progress callbacks
        # can legitimately report 100% before an operation is fully done, and
        # every operation hides the bar explicitly via reset() at teardown.
        self.progress_bar.setValue(value)

    def value(self) -> int:
        return self.progress_bar.value()

    def setCancelButtonText(self, text: str) -> None:
        self.cancel_button.setText(text)
        self.cancel_button.setEnabled(True)
        self.cancel_button.show()

    def setCancelButton(self, button: QtWidgets.QPushButton | None) -> None:
        if button is None:
            self.cancel_button.hide()

    def setAutoClose(self, _enabled: bool) -> None:
        # No-op: the bar is never auto-hidden on reaching its maximum; teardown
        # paths hide it explicitly via reset(). Kept for QProgressDialog API
        # compatibility.
        pass

    def setAutoReset(self, _enabled: bool) -> None:
        # Resetting is explicitly managed by the operation teardown paths.
        pass

    def setMinimumDuration(self, _milliseconds: int) -> None:
        # Toolbar progress is shown immediately and never spawns a dialog.
        pass

    def reset(self) -> None:
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.cancel_button.hide()
        self.hide()


# File drops (issue #597): imaging files and what can be done with them.
DROP_IMAGE_SUFFIXES = {
    ".tif",
    ".tiff",
    ".png",
    ".gif",
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm",
}
DROP_SEGMENT = "Segment cells"
DROP_TRACES = "Extract calcium traces"
DROP_VIDEO = "Add as imaging data (video)"


#: How long closing waits for cancelled background jobs to wind down.
CLOSE_JOB_TIMEOUT_MS = 10000

DOCUMENTATION_URL = "https://neuroseq.github.io/"
SOURCE_CODE_URL = "https://github.com/neuroseq/neuroseq"
LICENSE_URL = f"{SOURCE_CODE_URL}/blob/main/LICENSE"
AUTHORS_URL = f"{SOURCE_CODE_URL}/blob/main/AUTHORS.md"


class WorkspaceCloseGate(QtCore.QObject):
    """Decide, without stopping anything, whether workspaces may close now.

    Closing first collects every workspace's close blockers (work that cannot
    be cancelled safely) and refuses with one message listing them all. Only
    when there are none does it cancel running jobs, wait for them to wind
    down without blocking the GUI, and retry the close.
    """

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self._window = parent
        self._waiter: QtCore.QObject | None = None

    @property
    def waiting(self) -> bool:
        return self._waiter is not None

    def ready(
        self,
        workspaces: Sequence[ProjectWorkspace],
        title: str,
        retry: Callable[[], object],
    ) -> bool:
        """Return True when ``workspaces`` can be stopped and disposed now.

        Otherwise the close is refused: either blockers are reported, or
        cancellable jobs are cancelled and ``retry`` runs once they have ended.
        """
        if self._waiter is not None:
            return False
        blockers = [
            (workspace, reason)
            for workspace in workspaces
            for reason in workspace.close_blockers()
        ]
        if blockers:
            if len(workspaces) > 1:
                lines = [
                    f"- {workspace._tab_label_for(workspace.project)}: {reason}"
                    for workspace, reason in blockers
                ]
            else:
                lines = [f"- {reason}" for _workspace, reason in blockers]
            QtWidgets.QMessageBox.information(
                self._window,
                title,
                "This cannot be closed yet:\n\n"
                + "\n".join(lines)
                + "\n\nNothing was stopped.",
            )
            return False
        busy = [w for w in workspaces if w._background_job.busy]
        if not busy:
            return True
        for workspace in busy:
            workspace._cancel_background_job()

        def _idle() -> None:
            self._waiter = None
            retry()

        def _timed_out() -> None:
            self._waiter = None
            names = ", ".join(
                f"'{w._tab_label_for(w.project)}'"
                for w in busy
                if w._background_job.busy
            )
            QtWidgets.QMessageBox.warning(
                self._window,
                title,
                f"Background work in {names} is still stopping, so it stays "
                "open. Close again once the work has finished.",
            )

        self._waiter = wait_for_jobs(
            [w._background_job for w in busy],
            on_idle=_idle,
            on_timeout=_timed_out,
            timeout_ms=CLOSE_JOB_TIMEOUT_MS,
            parent=self,
        )
        return False


class ProjectWorkspace(QtWidgets.QMainWindow):
    """Own one project's widgets, controllers, dialogs and background jobs.

    QMainWindow provides the workspace's menu/toolbar layout; when embedded
    in Gui it is an ordinary child widget, not another application window.
    """

    open_project_requested = QtCore.Signal(object)
    exit_requested = QtCore.Signal()
    theme_changed = QtCore.Signal(str)

    TOOLBAR_ICON_SIZE = QtCore.QSize(20, 20)

    def _configure_toolbar_icon_style(self, toolbar: QtWidgets.QToolBar) -> None:
        toolbar.setIconSize(self.TOOLBAR_ICON_SIZE)
        toolbar.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonIconOnly)
        toolbar.setStyleSheet("QToolButton { margin: 0px; padding: 2px 1px; }")

    def __init__(
        self,
        filename: pathlib.Path | str | Project | None = None,
        *,
        parent: QtWidgets.QWidget | None = None,
        settings: GuiSettings | None = None,
        devices: WorkspaceConnections | None = None,
    ) -> None:
        super().__init__(parent)
        if parent is not None:
            self.setWindowFlags(QtCore.Qt.WindowType.Widget)
        self._embedded = parent is not None
        self._owns_devices = devices is None
        self.devices = devices if devices is not None else WorkspaceConnections(self)
        self._disposed = False
        # Movies the Imaging views were last refreshed for (see
        # _project_history_changed).
        self._calcium_videos_shown: tuple = ()
        # The input array (identity, values buffer, dt) the trace overlays
        # last showed (see _refresh_stim_overlays).
        self._stim_overlay_token: tuple | None = None
        self._background_job = BackgroundJob(self)
        self._background_job_label = ""
        self._close_gate = WorkspaceCloseGate(self)
        self.logger = logging.getLogger(__name__)
        self.logger.info("starting ProjectWorkspace")
        self.settings = settings if settings is not None else GuiSettings()
        self.project = Project()
        #: Runs blocks on the networks (Run menu, run bar, routines).
        self.run_controller = RunController(self)
        self.run_controller.changed.connect(self._on_networks_changed)
        #: Run is refused while a job runs (the run bar says why).
        self._run_busy = False
        # Start folder of the import file dialogs, per project (#646).
        self.import_folders = ImportFolders(lambda: self.project, self.settings)
        self._unsubscribe_project_history: Callable[[], None] | None = None
        self._unsubscribe_run_stored: Callable[[], None] | None = None
        self._unsubscribe_block_submitted: Callable[[], None] | None = None
        #: Data groups a stored run created since the views last refreshed.
        self._new_run_groups: list[str] = []
        self._run_refresh_pending = False
        self.setWindowTitle("NeuroSeq")
        #: What the workspace shows (input, data sets, network); the Project
        #: tree writes it, the input editor and the data views follow it.
        self.selection = WorkspaceSelection()
        self.selection.project_source = lambda: getattr(self, "project", None)
        #: The protocol designer's own time axis (protocol time, from 0).
        self.controller = ConstrainedPanZoomController()
        #: The data's time axis (run time): the Delivered input lane's; the
        #: trace, spike and data panels link to it.
        self.data_controller = ConstrainedPanZoomController()
        self.trace_controller = ConstrainedPanZoomController()
        self.spike_controller = ConstrainedPanZoomController()
        # Vertical views of the plots per set of hidden neurons; see
        # _on_neurons_greyed_out_changed().
        self._saved_vertical_views: dict[
            frozenset[int], list[tuple[float, float] | None]
        ] = {}
        self._trace_state = TraceWidgetState(parent=self)
        self._spatial_footprint_state = SpatialFootprintState(parent=self)
        self.trace_widget = TraceWidget(
            self.trace_controller,
            parent=self,
            default_controller=self.data_controller,
            show_axis_link_controls=True,
            state=self._trace_state,
        )
        self.trace_widget.neuron_hovered.connect(
            self._spatial_footprint_state.set_hovered_stim_id
        )
        self.heatmap_widget = HeatmapWidget(parent=self)
        # The heatmap is the Connectivity tab of the Network structure view.
        self.network_structure_view = NetworkStructureView(
            self.heatmap_widget, parent=self
        )
        self.spatial_footprint_widget = SpatialFootprintWidget(
            parent=self, state=self._spatial_footprint_state
        )
        self.spatial_footprint_widget.import_requested.connect(
            self.btn_import_segmentation_clicked
        )
        self.spatial_footprint_widget.neurons_greyed_out_changed.connect(
            self._on_neurons_greyed_out_changed
        )
        self.network_structure_view.neuron_clicked.connect(self._focus_traces_on_neuron)
        self.spatial_footprint_widget.neuron_focus_requested.connect(
            self._focus_traces_on_neuron
        )
        # The calcium video now lives in the second tab of the imaging panel;
        # keep this attribute as a compatibility handle for timeline and
        # project synchronization code.
        self.calcium_video_widget = self.spatial_footprint_widget.calcium_video_widget
        #: Feeds the imaging views from the focused biological network.
        self.biological_network_views = BiologicalNetworkViewsController(self)
        self.calcium_video_widget.import_requested.connect(
            self._on_calcium_video_import_requested
        )
        self.calcium_video_widget.remove_requested.connect(
            self.biological_network_views.remove_video
        )
        self.calcium_video_widget.locate_requested.connect(
            self.biological_network_views.locate_video
        )
        self.calcium_video_widget.channels_changed.connect(
            self.biological_network_views.set_channels
        )
        #: The block whose trace extraction the toolbar progress bar shows.
        self._extraction_progress_run: str | None = None
        #: The lab devices' tools of this tab (e.g. the stimulator's panel and
        #: the imager's acquisition controller), by device key
        #: (ExternalConnection.workspace_tool); wired by role in _connect_device_tools.
        self.device_tools: dict[str, WorkspaceTool] = {}
        device_context = ToolContext(
            self.devices,
            self.settings,
            self,
            self._current_stim_array,
            project=lambda: self.project,
            video_widgets=lambda: self.findChildren(CalciumVideoWidget),
            stimulator_record=self._stimulator_record,
        )
        for key, device in self.devices.contributed.items():
            if device.workspace_tool is not None:
                tool = device.workspace_tool(device_context)
                if not isinstance(tool, WorkspaceTool):
                    self.logger.warning(
                        f"{key}: workspace_tool returned no WorkspaceTool"
                    )
                    continue
                self.device_tools[key] = tool
        self._connect_device_tools()
        #: Plugins' menu/toolbar entries and their QActions (PluginAction).
        self.plugin_qactions: list[tuple[Any, QtWidgets.QAction]] = []
        workspace_menus.create_menus_and_toolbars(self)
        self.setWindowIcon(QtGui.QIcon(str(console_art.app_icon_path())))
        main_horizontal_layout = QtWidgets.QHBoxLayout()
        central_widget = QtWidgets.QWidget()
        central_widget.setLayout(main_horizontal_layout)
        # vertical toolbar for stim editing on the left
        self.toolbar_stim_editor = QtWidgets.QToolBar()
        self.toolbar_stim_editor.setOrientation(QtCore.Qt.Orientation.Vertical)
        self._configure_toolbar_icon_style(self.toolbar_stim_editor)
        # left/right splitters between custom analysis and console
        split_left_right = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.custom_analysis_widget = CustomAnalysisWidget(parent=self)
        split_left_right.addWidget(self.custom_analysis_widget)
        self.console_widget = ConsoleWidget(parent=self)
        split_left_right.addWidget(self.console_widget)
        self.chat_widget = ChatWidget(parent=self)
        self.chat_widget.setVisible(False)
        self.chat_widget.request_settings_dialog.connect(self.open_llm_settings)
        self.chat_widget.set_busy_check(self._background_job_busy)
        split_left_right.addWidget(self.chat_widget)
        #: The substrates' tools of this tab (e.g. the BrainScaleS-2 panel),
        #: by substrate kind (SubstrateGui.workspace_tool).
        self.substrate_tools: dict[str, WorkspaceTool] = {}
        tool_context = ToolContext(
            self.devices, self.settings, self, self._current_stim_array
        )
        for kind, gui in substrate_guis().items():
            if gui.workspace_tool is None:
                continue
            missing = [
                d.kind for d in gui.connections if d.kind in self.devices.unavailable
            ]
            if missing:
                self.logger.warning(
                    f"{kind} tools left out: device(s) {', '.join(missing)} unavailable"
                )
                continue
            tool = gui.workspace_tool(tool_context)
            if not isinstance(tool, WorkspaceTool):
                self.logger.warning(f"{kind}: workspace_tool returned no WorkspaceTool")
                continue
            if tool.experiment_added is not None:
                tool.experiment_added.connect(self._on_tool_experiment_added)
            if isinstance(tool.tool, QtWidgets.QWidget):
                tool.tool.hide()
            self.substrate_tools[kind] = tool
        # Lab devices are app-level: indicators in the status bar open their
        # controls (a tool's other controls, e.g. BrainScaleS-2 delivery, go
        # to its networks' setup panels).
        self.device_status = DeviceStatusBar(
            self.devices,
            self.statusBar(),
            holder_id=self.lease_holder,
            contents={
                tool.connection_kind: tool.connection_widget
                for tool in (
                    *self.device_tools.values(),
                    *self.substrate_tools.values(),
                )
                if tool.connection_kind and tool.connection_widget is not None
            },
            parent=self,
        )
        # A network may be READY only while its connection is up (e.g. a
        # BrainScaleS-2 chip): show the change in the tree, Network panel and
        # run bar. Bound slots: the connections outlive this tab.
        for key, connection in self.devices.contributed.items():
            for signal in connection.changed(self.devices.connection(key)):
                signal.connect(self._on_connection_changed)
        split_left_right.setSizes([1000, 1000, 1000])
        # synapses (heatmap) and cell segmentation (spatial footprint) stacked
        # to the right of the stim editor
        self.split_stim_right = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.split_stim_right.addWidget(self.network_structure_view)
        self.split_stim_right.addWidget(self.spatial_footprint_widget)
        self.split_stim_right.setSizes([1000, 1400])
        self.split_stim_right.setHandleWidth(3)
        self._apply_right_splitter_style(self.settings.theme)
        # main vertical splitter layout
        split_vertical = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        split_vertical.setHandleWidth(0)
        split_vertical.setChildrenCollapsible(False)
        # The timeseries panels and the time slider all share one column, so
        # they are always exactly as wide as each other and their time axes
        # line up: a sample at a given x in the stim editor sits at the same x
        # in the traces, the spikes and under the slider handle.
        split_timeseries = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        split_timeseries.setHandleWidth(0)
        split_timeseries.setChildrenCollapsible(False)
        self.stim_editor = StimEditor(
            controller=self.controller,
            selection=self.selection,
            toolbar=self.toolbar_stim_editor,
            parent=self,
        )
        self.static_input_controller = StaticInputController(self.stim_editor, self)
        static_input_action = add_action(
            "Design static input",
            self.static_input_controller.open_pattern_designer,
            self.stim_editor.context_menu,
            None,
            self,
            icon="mdi6.pencil-box-outline",
        )
        self.stim_editor.context_menu.insertAction(
            self.stim_editor.action_show_all_stim_arrays, static_input_action
        )
        self.dynamic_input_controller = DynamicInputController(self.stim_editor, self)
        dynamic_input_action = add_action(
            "Design dynamic input",
            self.dynamic_input_controller.open_dynamic_input_designer,
            self.stim_editor.context_menu,
            None,
            self,
            icon="mdi6.pencil-box-multiple-outline",
        )
        self.stim_editor.context_menu.insertAction(
            self.stim_editor.action_show_all_stim_arrays, dynamic_input_action
        )
        self.dynamic_input_controller.change_network_requested.connect(
            self._focus_network_picker
        )
        self.dynamic_input_controller.routine_running_changed.connect(
            self._on_routine_running_changed
        )
        self.stim_editor.current_stim_changed.connect(self._on_current_stim_changed)
        self.stim_editor.run_selection_requested.connect(
            lambda start, stop: self.run_controller.run_selection((start, stop))
        )
        self.stim_editor.stimulation_host = self.stimulator_host()
        self.stim_editor.trim_to_mapped_neurons_requested.connect(
            self.btn_trim_to_mapped_neurons_clicked
        )
        self._spatial_footprint_state.data_changed.connect(
            self._on_spatial_footprint_data_changed_for_trim_action
        )
        self.stim_editor.stim_widget.neuron_hovered.connect(
            self._spatial_footprint_state.set_hovered_stim_id
        )
        self._add_stim_array_ops_button_to_data_toolbar()
        split_timeseries.addWidget(self.stim_editor)
        #: What the networks received, on the data's time axis (read only).
        self.delivered_input_widget = DeliveredInputWidget(
            self.data_controller, parent=self
        )
        split_timeseries.addWidget(self.delivered_input_widget)
        data_scroll_bars = (
            self.delivered_input_widget.x_scrollbar,
            self.delivered_input_widget.y_scrollbar,
        )
        self.trace_widget.set_default_scroll_bars(*data_scroll_bars)
        split_timeseries.addWidget(self.trace_widget)
        self.spike_widget = SpikeWidget(
            self.spike_controller,
            parent=self,
            default_controller=self.data_controller,
            show_axis_link_controls=True,
        )
        self.spike_widget.set_default_scroll_bars(*data_scroll_bars)
        split_timeseries.addWidget(self.spike_widget)
        self.data_widget = DataWidget(self.data_controller, parent=self)
        self.data_widget.set_default_scroll_bars(*data_scroll_bars)
        split_timeseries.addWidget(self.data_widget)
        self.time_slider = TimeSliderWidget(self)
        self.plot_widgets: list[
            TimeseriesWidget | HeatmapWidget | DataWidget | CalciumVideoWidget
        ] = [
            self.stim_editor.stim_widget,
            self.delivered_input_widget.stim_widget,
            self.trace_widget,
            self.spike_widget,
            self.data_widget,
            self.heatmap_widget,
            self.calcium_video_widget,
        ]
        # The slider moves through the data (run time); the protocol designer
        # has a time axis of its own.
        for widget in self.plot_widgets:
            if widget is not self.stim_editor.stim_widget:
                self.time_slider.connect_widget(widget)
        self.time_slider.time_changed.connect(self._on_time_changed)
        split_timeseries.addWidget(self.time_slider)
        # Synapses / cell segmentation sit beside the whole timeseries column,
        # not just beside the stim editor, so narrowing them widens every
        # timeseries panel together.
        split_timeseries_row = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        split_timeseries_row.addWidget(split_timeseries)
        split_timeseries_row.addWidget(self.split_stim_right)
        split_timeseries_row.setSizes([3000, 1000])
        split_vertical.addWidget(split_timeseries_row)
        self.data_widget.setVisible(False)
        self.delivered_input_widget.setVisible(False)
        self.trace_widget.setVisible(False)
        self.spike_widget.setVisible(False)
        self.network_structure_view.setVisible(False)
        # Shown only for a network with a field of view (_update_imaging_panel).
        self.spatial_footprint_widget.setVisible(False)
        self.custom_analysis_widget.setVisible(False)
        # heatmap / custom analysis widget / console
        split_vertical.addWidget(split_left_right)
        # Reserve 25% of the initial workspace height for the console row.
        split_vertical.setSizes([750, 250])
        # The Project tree sits left of everything else (inputs, networks,
        # data and links); the rest keeps its layout.
        self.project_tree = ProjectTree(self.selection, parent=self)
        self.project_tree.input_menu = self.stim_array_ops_menu
        self.project_tree.project_changed.connect(self._on_project_tree_changed)
        self.project_tree.networks_changed.connect(self._on_networks_changed)
        self.project_tree.message.connect(self._show_status_message)
        self.project_tree.active_lock = self.active_network_lock
        #: Badges, input header, broadcast comparison and structure view.
        self.data_views = DataViewsController(self)
        self.project_tree.compare_broadcast_requested.connect(
            self.data_views.compare_broadcast
        )
        content = QtWidgets.QWidget()
        content_layout = QtWidgets.QHBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.addWidget(self.toolbar_stim_editor)
        content_layout.addWidget(split_vertical)
        self.split_tree = self.project_tree.dock_beside(content, self.settings)
        # The selected network's panel, right of the plots (U2).
        self.network_panel = NetworkPanel(self.selection, self._network_panel_context)
        self.network_panel.add_requested.connect(self.project_tree.add_network)
        self.network_panel.setMinimumWidth(240)
        self.split_tree.addWidget(self.network_panel)
        self.split_tree.setSizes([self.settings.project_tree_width, 1400, 320])
        self.network_panel.setVisible(self.settings.network_panel_visible)
        main_horizontal_layout.addWidget(self.split_tree)
        outer_widget = QtWidgets.QWidget()
        outer_layout = QtWidgets.QVBoxLayout(outer_widget)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)
        # Zoom controls sit at the top right, beside the project tabs.
        self.zoom_control = ZoomControl()
        tab_row = QtWidgets.QHBoxLayout()
        self._project_tab_row = tab_row
        tab_row.setContentsMargins(0, 0, 4, 0)
        tab_row.addStretch(1)
        tab_row.addWidget(self.zoom_control)
        outer_layout.addLayout(tab_row)
        # Scroll the whole workspace on small screens; nested widgets keep wheel
        # priority until they hit their end (see main_scroll.py).
        self._main_scroll = make_main_scroll_area(central_widget, 1500, 950)
        outer_layout.addWidget(self._main_scroll)
        self._workspace_zoom = WorkspaceZoom(central_widget, 1500, 950)
        self.zoom_control.zoom_changed.connect(self._workspace_zoom.apply)
        self.setCentralWidget(outer_widget)
        workspace_menus.create_actions(self)
        for action in self.findChildren(QtGui.QAction):
            if not action.shortcut().isEmpty():
                action.setShortcutContext(
                    QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut
                )
                self.addAction(action)
        if not self._embedded:
            self.showMaximized()
        self._create_progressbar()
        # connect widgets
        self.console_widget.console_command_entered.connect(self._update_data)
        self.console_widget.close_requested.connect(
            lambda: (
                self._view_actions[self.console_widget].trigger()
                if self._view_actions.get(self.console_widget, None) is not None
                and self._view_actions[self.console_widget].isChecked()
                else None
            )
        )
        self.trace_widget.custom_analysis_requested.connect(self._custom_analysis)
        self.data_widget.trace_widget.custom_analysis_requested.connect(
            self._custom_analysis
        )
        self.trace_widget.compare_traces_requested.connect(self._compare_traces)
        self.data_widget.trace_widget.compare_traces_requested.connect(
            self._compare_traces
        )
        self.trace_widget.stim_overlay_toggled.connect(
            self._on_trace_view_stim_overlay_toggled
        )
        self.data_widget.trace_widget.stim_overlay_toggled.connect(
            self.action_overlay_stim_on_data_traces.setChecked
        )
        self.spike_widget.custom_analysis_requested.connect(self._custom_analysis)
        self.data_widget.spike_widget.custom_analysis_requested.connect(
            self._custom_analysis
        )
        self._install_detach_context_menus()
        self.selection.subscribe(self._on_selection_changed)
        self._update_imaging_panel()
        self.stim_editor.limits_modified.connect(self.update_limits)
        self.last_segmentation_import: Segmentation | None = None
        self._last_custom_analysis: (
            tuple[
                TraceData | SpikeData | SynapseData,
                CustomAnalysisType | AnalysisPlugin | None,
                slice | Sequence[int] | None,
                slice | None,
            ]
            | None
        ) = None
        self._detached_panel_windows: list[DetachedPanelWindow] = []
        # Tracks a panel's detached window only when it was detached via
        # plain "Detach panel" (not "Detach copy of panel") - i.e. exactly
        # the windows _set_widget_visible should close if the docked panel
        # is shown again, so re-showing it doesn't leave both visible at
        # once (which is what "Detach copy" is for).
        self._plain_detached_windows: dict[QtWidgets.QWidget, DetachedPanelWindow] = {}
        self._llm_settings_dialog: LLMSettingsDialog | None = None
        self._io_on_success: Callable[[object], None] | None = None
        self._io_on_failure: Callable[[str], None] | None = None
        self._io_failure_title = "File operation failed"
        self._io_failure_prefix = "The file operation could not complete:"
        self._close_confirmed = False
        if filename is not None:
            self.load_project(filename, new_tab=False)
        else:
            self.load_project(default_project(), new_tab=False)
        self.apply_theme(self.settings.theme)
        # Files dropped from the file explorer are imported (issue #597).
        self.setAcceptDrops(True)

    def _tab_label_for(self, project: Project) -> str:
        if project.filepath is not None:
            return pathlib.Path(project.filepath).name
        if project.project_section and project.project_name:
            return f"{project.project_section} / {project.project_name}"
        return _networks_title(project) or "Untitled"

    def _popup_title(self, title: str) -> str:
        return f"{title} - {self._tab_label_for(self.project)}"

    def set_project_tab_bar(self, tab_bar: QtWidgets.QTabBar) -> None:
        """Place the application's project tabs beside this workspace's zoom."""
        first_item = self._project_tab_row.itemAt(0)
        if first_item is not None and first_item.spacerItem() is not None:
            self._project_tab_row.takeAt(0)
        self._project_tab_row.insertWidget(0, tab_bar, stretch=1)
        tab_bar.show()

    def set_active(self, active: bool) -> None:
        """Pause hidden playback without changing its position or plot state."""
        if not active:
            self.time_slider.timer.stop()

    def _plot_limits(self) -> tuple[float, int]:
        """The data's extent (run time; the protocol designer has its own)."""
        return float(self.project.data_time_secs), int(self.project.max_neurons)

    def update_limits(self) -> None:
        protocol_secs = max(self.project.protocol_duration_seconds(), 1e-3)
        self.controller.set_limits(protocol_secs, int(self.project.max_neurons))
        max_time_secs, max_neurons = self._plot_limits()
        self.data_controller.set_limits(max_time_secs, max_neurons)
        self.trace_controller.set_limits(max_time_secs, max_neurons)
        self.spike_controller.set_limits(max_time_secs, max_neurons)
        self.data_widget.set_limits(max_time_secs, max_neurons)
        for window in self._detached_panel_windows:
            # Detached Trace/Spike/Data panels own their controllers.
            set_limits = getattr(window._widget, "set_limits", None)
            if callable(set_limits):
                set_limits(max_time_secs, max_neurons)
        self.time_slider.set_max_time_secs(max_time_secs)

    def _kind_of(self, data: object) -> ObservableKind | None:
        """The stored kind of a dataset of the project, else inferred."""
        for experiment in self.project.experiments.values():
            if any(d is data for d in experiment.data):
                stored = experiment.kinds.get(getattr(data, "name", ""))
                if stored:
                    try:
                        return ObservableKind(stored)
                    except ValueError:
                        return None
        return infer_kind(data)

    def _custom_analysis(
        self,
        data: TraceData | SpikeData | SynapseData,
        analysis_type: CustomAnalysisType | AnalysisPlugin | None,
        new_window: bool,
        neuron_slice: slice | Sequence[int] | None,
        time_slice: slice | None,
    ):
        if isinstance(analysis_type, AnalysisPlugin):
            problem = kind_problem(analysis_type, self._kind_of(data))
            if problem is not None:
                QtWidgets.QMessageBox.information(self, analysis_type.label, problem)
                return
        if isinstance(analysis_type, AnalysisPlugin) and analysis_type.open_dialog:
            analysis_type.open_dialog(
                self,
                self.project,
                data,
                neuron_slice if isinstance(neuron_slice, slice) else None,
                time_slice,
            )
            return
        if new_window:
            analysis_window = CustomAnalysisWindow(parent=self)
            analysis_window.analysis_widget.set_data(
                data,
                analysis_type,
                neuron_slice,
                time_slice,
            )
            analysis_window.setWindowTitle(
                self._popup_title(analysis_window.analysis_widget.subplot.get_title())
            )
            analysis_window.show()
        else:
            self._last_custom_analysis = (
                data,
                analysis_type,
                neuron_slice,
                time_slice,
            )
            self.custom_analysis_widget.set_data(
                data, analysis_type, neuron_slice, time_slice
            )

    def _compare_traces(
        self, data: TraceData | None, neuron_ids: Sequence[int]
    ) -> QtWidgets.QDialog:
        """Open the "Compare traces" dialog and its popup(s) (#662)."""
        return open_trace_comparison(
            self.project,
            data,
            neuron_ids,
            theme=self.settings.theme,
            parent=self,
            title_suffix=self._tab_label_for(self.project),
            on_data_added=lambda _name: self._refresh_after_data_added(),
        )

    def _refresh_after_data_added(self) -> None:
        """List a trace array added outside an importer (as undo/redo do)."""
        self._update_data(keep_undo_history=True, refresh_stim_editor=False)
        self._update_window_title()

    def _update_data(
        self, keep_undo_history: bool = False, refresh_stim_editor: bool = True
    ) -> None:
        self._refresh_run_bar()
        if refresh_stim_editor:
            self.stim_editor.set_project(self.project, keep_undo_history)
        self.update_limits()
        self._update_data_selection()
        self.refresh_plugin_actions()
        self.biological_network_views.refresh()
        self._update_imaging_panel()

    def _on_selection_changed(self, field: str, value: str | None) -> None:
        if field in DATA_FIELDS:
            self._show_selected_data(field)
        elif field == "network_id" and hasattr(self, "data_views"):
            self.data_views.show_network_structure()
        if field == "network_id" and value in self.project.networks:
            # The imaging views and imaging imports follow the selected biological network.
            network = self.project.networks[value]
            if (
                isinstance(network, KeepsImagingState)
                and imaging_ops().focused_network_id(self.project) != value
            ):
                imaging_ops().focus_biological_network(self.project, value)
                self.biological_network_views.refresh()
            self.biological_network_views.show_source()
        if field == "network_id":
            self._update_imaging_panel()

    def _selected_network_has_fov(self) -> bool:
        """Whether the network selected in the Project tree has a field of
        view (cell segmentation, imaging): a network that keeps imaging state."""
        network = self.project.networks.get(self.selection.network_id or "")
        return isinstance(network, KeepsImagingState)

    def _update_imaging_panel(self) -> None:
        """The imaging views (Cell segmentation, Imaging) belong to the
        selected network: shown only while it has a field of view, and then
        only if the user has not hidden them (View > Show Imaging views)."""
        action = getattr(self, "_view_actions", {}).get(self.spatial_footprint_widget)
        has_fov = self._selected_network_has_fov()
        if action is not None:
            action.setEnabled(has_fov)
            action.setToolTip(
                "Show the selected network's cell segmentation and imaging"
                if has_fov
                else "The selected network has no field of view (no cell "
                "segmentation or imaging)"
            )
        wanted = action.isChecked() if action is not None else True
        self.spatial_footprint_widget.setVisible(has_fov and wanted)

    def _show_selected_data(self, field: str) -> None:
        name = getattr(self.selection, field) or ""
        {
            "trace": self.set_neuron,
            "spike": self.set_spike,
            "synapse": self.set_synapse,
            "any_data": self.set_data,
        }[field](name)
        if hasattr(self, "data_views"):
            self.data_views.show_badges()
        self._refresh_delivered_input()

    # Delivered input: the data view's input lane ---------------------------
    def _delivered_input_group(self) -> str | None:
        """The data group whose input the lane shows: that of the selected
        traces, else spikes, else data set, else the active network's."""
        experiments = self.project.experiments
        for name in (
            self.selection.trace,
            self.selection.spike,
            split_any_data(self.selection.any_data)[0],
        ):
            if name:
                group = split_data_name(name)[0]
                if group in experiments:
                    return group
        network = self.project.active_network()
        if network is not None:
            group = self.project.session_group_name(network.id)
            if group in experiments:
                return group
        return None

    def _shown_delivered_input(self) -> tuple[str | None, InputData | None]:
        """(group, input) for the lane: an input selected in the Project tree,
        else the first input of the group (see _delivered_input_group)."""
        name, data_type = split_any_data(self.selection.any_data)
        if data_type is InputData and name:
            data = self.project.get_data(name, InputData)
            if data is not None:
                return split_data_name(name)[0], data
        group = self._delivered_input_group()
        experiment = self.project.experiments.get(group or "")
        inputs = (
            [d for d in experiment.data if isinstance(d, InputData)]
            if experiment is not None
            else []
        )
        return group, (inputs[0] if inputs else None)

    def _refresh_delivered_input(self) -> None:
        """Show the delivered input of the data shown, and overlay it."""
        if not hasattr(self, "delivered_input_widget"):
            return
        group, data = self._shown_delivered_input()
        self.delivered_input_widget.set_input(group, data)
        if hasattr(self, "data_views"):
            self.data_views.show_delivered_badge()
        self._refresh_stim_overlays(self._delivered_overlay(), force=True)

    def _delivered_overlay(self) -> StimArray | None:
        """The shown delivered input by neuron, as the trace views overlay it
        (on the data's time axis)."""
        data = self.delivered_input_widget.input
        if data is None:
            return None
        try:
            stim_type = StimType(int(data.stim_type))
        except ValueError:
            stim_type = StimType.Excitation
        return StimArray(data.name, stim_type, data.by_neuron(), data.units, data.dt)

    def _on_block_submitted(
        self, network_id: str, _group: str, block: Any, handle: Any
    ) -> None:
        """A block went out: show its input at once (dimmed) where its data
        will land, and follow it, until its data are stored."""
        if self._disposed or not block.delivered:
            return
        if handle.status == RunStatus.AWAITING_IMPORT or handle.finished:
            self._refresh_delivered_input()
            return
        delivered = block.delivered[0]
        values = np.asarray(delivered.values, np.float32)
        neurons = [n for n in delivered.channel_neurons if n is not None]
        by_neuron = np.zeros(
            (values.shape[0], (max(neurons) + 1) if neurons else 0), np.float32
        )
        for channel, neuron in enumerate(delivered.channel_neurons):
            if neuron is not None and channel < values.shape[1]:
                by_neuron[:, neuron] += values[:, channel]
        t0, t1 = (float(t) for t in block.request.window_s)
        self.delivered_input_widget.set_pending(
            by_neuron, t0, delivered.dt, delivered.units, delivered.stim_type
        )
        self.data_views.show_delivered_badge(pending_network_id=network_id)
        if not self.action_overlay_stim_on_traces.isChecked():
            self._auto_show_widget(self.delivered_input_widget)
        view = self.data_controller.current_time_range()
        if view is None or t1 > view[1] or t0 < view[0]:
            width = max(t1 - t0, (view[1] - view[0]) if view is not None else 0.0)
            start = max(0.0, t1 - width)
            for controller in (
                self.data_controller,
                self.trace_controller,
                self.spike_controller,
            ):
                controller.focus_time_range(start, start + width)

        def clear(*_args: object) -> None:
            QtCore.QTimer.singleShot(0, self._clear_pending_input)

        handle.on_done(clear)
        handle.on_failed(clear)
        handle.on_cancelled(clear)

    def _clear_pending_input(self) -> None:
        if self._disposed:
            return
        self.delivered_input_widget.set_pending(None)
        self._refresh_delivered_input()

    def _update_data_selection(self) -> None:
        """Refresh the Project tree and the data views after the project's
        data changed: names that vanished fall back to the first one left,
        and every view re-reads the data it shows."""
        changed: set[str] = set()
        unsubscribe = self.selection.subscribe(lambda f, _v: changed.add(f))
        try:
            self.selection.reconcile(self.project, (*DATA_FIELDS, "network_id"))
        finally:
            unsubscribe()
        self.project_tree.set_project(self.project)
        for field in DATA_FIELDS:
            if field not in changed and getattr(self.selection, field):
                self._show_selected_data(field)
        self.data_views.show_network_structure()
        self.data_views.show_badges()
        self.data_views.show_input_header()
        self._refresh_delivered_input()

    def _on_project_tree_changed(self) -> None:
        self.update_project(self.project, preserve_dynamic_input=True)

    def _show_status_message(self, text: str) -> None:
        status_bar = self.statusBar()
        if status_bar is not None:
            status_bar.showMessage(text, 5000)

    def _prompt_save_before_action(
        self, title: str, message: str, proceed: Callable[[], None]
    ) -> None:
        """Warn that an action may discard unsaved changes, offering to save first.

        Shows a Save / Discard / Cancel prompt. Cancel aborts. Discard runs
        ``proceed`` immediately. Save persists the current project first and
        runs ``proceed`` only after the save completes (asking again if the
        project was edited while it ran); if the user backs out
        of the save dialog, ``proceed`` never runs and the current project is
        left untouched.

        Skipped entirely (``proceed`` runs right away) when the active
        project has no unsaved changes - see ``Project.dirty``.
        """
        if not self.project.dirty:
            proceed()
            return
        answer = QtWidgets.QMessageBox.warning(
            self,
            title,
            message,
            QtWidgets.QMessageBox.StandardButton.Save
            | QtWidgets.QMessageBox.StandardButton.Discard
            | QtWidgets.QMessageBox.StandardButton.Cancel,
            QtWidgets.QMessageBox.StandardButton.Save,
        )
        if answer == QtWidgets.QMessageBox.StandardButton.Cancel:
            return
        if answer == QtWidgets.QMessageBox.StandardButton.Save:
            # Ask again rather than proceed: edits made while the save ran
            # leave the project dirty and must not be dropped silently.
            self._save_project(
                on_success=lambda _result: self._prompt_save_before_action(
                    title, message, proceed
                )
            )
            return
        proceed()

    def btn_new_clicked(self) -> None:
        # Opens in a new tab (see load_project), so there is nothing to
        # discard here -- the current tab's project is left untouched.
        self._create_new_project()

    def _prompt_save_before_close(self) -> bool:
        """Return True when the standalone window's close may continue now.

        Skipped (returns True right away) when this workspace's project has
        no unsaved changes - see ``Project.dirty``. Choosing Save returns
        False and closes again once the save has completed.
        """
        if not self.project.dirty:
            self._close_confirmed = True
            return True
        message = (
            "Closing NeuroSeq will discard any unsaved changes to the "
            "current project.\n\nSave the current project first?"
        )
        answer = QtWidgets.QMessageBox.warning(
            self,
            "Close NeuroSeq",
            message,
            QtWidgets.QMessageBox.StandardButton.Save
            | QtWidgets.QMessageBox.StandardButton.Discard
            | QtWidgets.QMessageBox.StandardButton.Cancel,
            QtWidgets.QMessageBox.StandardButton.Save,
        )
        if answer == QtWidgets.QMessageBox.StandardButton.Cancel:
            return False
        if answer == QtWidgets.QMessageBox.StandardButton.Save:

            def _close_after_save(_result: object) -> None:
                # Close again through the prompt: it only asks again if the
                # project was edited while the save ran.
                self.close()

            self._save_project(on_success=_close_after_save)
            return False
        self._close_confirmed = True
        return True

    def _create_new_project(self) -> None:
        gc.collect()
        self.load_project(default_project())

    def _load_example_project(self, generator: Callable[[], Project]) -> None:
        gc.collect()
        self.load_project(generator())

    def btn_open_clicked(self) -> None:
        # Opens in a new tab (see load_project), so there is nothing to
        # discard here -- the current tab's project is left untouched.
        self._open_project_dialog()

    def _open_project_dialog(self) -> None:
        filename, _ = getopenfilename(
            self,
            "load project",
            "project.nseq",
            "neuroseq project (*.nseq)",
        )
        if filename != "":
            self.load_project(filename)

    def btn_import_clicked(self) -> None:
        self._prompt_save_before_action(
            "Import from a project",
            "Importing may overwrite parts of the current project.\n\nSave the "
            "current project first?",
            self._import_project_dialog,
        )

    def _import_project_dialog(self) -> None:
        filename, _ = getopenfilename(
            self,
            "import from project",
            "project.nseq",
            "neuroseq project (*.nseq)",
        )
        if filename == "":
            return
        options_dialog = SaveLoadOptionsDialog(action="Import")
        if not options_dialog.exec():
            return
        if self._background_job.busy:
            QtWidgets.QMessageBox.information(
                self,
                "Busy",
                "Another background operation is already in progress.",
            )
            return

        project = self.project
        options = options_dialog.options
        filename_path = pathlib.Path(filename)

        def _import_task(report: Callable[[int], None]) -> ImportedComponents:
            return project.read_import(filename_path, options, report=report)

        def _on_imported(components: object) -> None:
            # Applied here: it clears the undo history, whose listeners are widgets.
            assert isinstance(components, ImportedComponents)
            skipped = project.apply_import(components)
            self.update_project(self.project)
            if skipped:
                QtWidgets.QMessageBox.information(
                    self,
                    "Some networks were not imported",
                    "\n".join(skipped),
                )

        self._dispatch_io_task(
            _import_task,
            f"Importing from {filename_path.name}…",
            _on_imported,
        )

    def btn_generate_synthetic_data_clicked(self) -> None:
        dialog = SyntheticDataDialog(self.project, parent=self)
        dialog.exec()
        # Refresh combo boxes if new data was added
        if dialog.data_added:
            self._update_data_selection()

    def btn_save_clicked(self) -> None:
        self._save_project()

    def btn_save_as_clicked(self) -> None:
        self._save_project(force_dialog=True)

    def _save_project(
        self,
        on_success: Callable[[object], None] | None = None,
        force_dialog: bool = False,
        *,
        on_failure: Callable[[str], None] | None = None,
    ) -> bool:
        """Run the interactive save flow.

        If the project already has a file path and ``force_dialog`` is False
        (a plain "Save"), it is written straight back to that path with no
        prompts. Otherwise (a "Save As", or a first-ever save with no existing
        path), a file picker is shown. All four project components are always
        included; the options dialog remains available for import workflows.

        Returns True if a save task was dispatched, False if the user cancelled
        at the file dialog (or a background operation is already running).
        ``on_success`` runs after the save completes successfully; it lets a
        caller (e.g. New) chain an action once the current project is safely
        persisted.
        """
        if self._background_job.busy:
            QtWidgets.QMessageBox.information(
                self,
                "Busy",
                "Another background operation is already in progress.",
            )
            return False

        options = SaveLoadOptions(True, True, True, True)
        if not force_dialog and self.project.filepath is not None:
            filename = self.project.filepath
        else:
            picked_filename, _ = getsavefilename(
                self,
                "Save project",
                str(self.project.filepath) if self.project.filepath else "project.nseq",
                "neuroseq project (*.nseq)",
            )
            if picked_filename == "":
                return False
            filename = pathlib.Path(picked_filename)
            if filename.suffix != ".nseq":
                filename = filename.with_suffix(".nseq")

        project = self.project

        def _save_task(report: Callable[[int], None]) -> pathlib.Path:
            # project.save has no native progress callback; bracket it with
            # 0% / 100% so the dialog at least shows start/end.
            report(0)
            project.save(filename, options)
            report(100)
            return filename

        def _on_saved(result: object) -> None:
            self.logger.info(f"Project saved to '{result}'.")
            self.settings.add_recent_project(str(result))
            self._update_window_title()
            if on_success is not None:
                on_success(result)

        if on_failure is None:
            self._dispatch_io_task(_save_task, f"Saving to {filename.name}…", _on_saved)
        else:
            self._dispatch_io_task(
                _save_task,
                f"Saving to {filename.name}…",
                _on_saved,
                on_failure=on_failure,
            )
        return True

    def btn_edit_clicked(self) -> None:
        """Network ▸ Edit… (Ctrl+E): edit the network the Network menu acts
        on (the selected one, else the active one)."""
        network = self.project.networks.get(self.selection.network_id or "")
        self.edit_network(network or self.project.active_network())

    def edit_network(self, network: NeuralNetwork | None) -> None:
        """Open ``network``'s configuration editor. Without a network, the
        editor of the substrate new projects start with (``in_new_projects``)
        creates one."""
        guis = substrate_guis()
        if network is not None:
            gui = guis.get(network.substrate)
        else:
            kind = next(
                (a.kind for a in substrates() if a.in_new_projects),
                None,
            )
            gui = guis.get(kind) if kind is not None else None
        if gui is None or gui.edit is None:
            return
        if gui.edit(network, self.project, self):
            self.run_controller.attach_executors()
            self._warn_if_segmentation_model_mismatch()
            self.project.update_limits()
            self.update_project(self.project)

    def btn_manage_data_clicked(self) -> None:
        """Data is managed in the Project tree: show its Data branch."""
        self._show_project_tree()
        self.project_tree.focus_data()

    def _show_project_tree(self) -> None:
        action = self._view_actions.get(self.project_tree)
        if action is not None and not action.isChecked():
            action.trigger()

    def load_project(
        self, project: str | pathlib.Path | Project, new_tab: bool = True
    ) -> None:
        """Load a project. File paths run on a worker thread; in-memory
        ``Project`` instances (test fixtures, example projects) load
        synchronously since there is no file IO to thread off.

        By default the project opens in a new tab, leaving any other open
        tabs untouched. Pass ``new_tab=False`` to instead replace the active
        tab's project in place (used only for the initial tab at startup).
        """

        def _place(loaded: Project) -> None:
            if new_tab and self._embedded:
                self.open_project_requested.emit(loaded)
            else:
                self.update_project(loaded, reset_controller=True)

        if isinstance(project, Project):
            self.logger.info("Project loaded from Project object")
            self.last_segmentation_import = clone_segmentation(
                imaging_ops().biological_network_state(project).cell_segmentation
            )
            imaging_ops().set_biological_network_field(
                project, "cell_segmentation", self.last_segmentation_import
            )
            _place(project)
            return

        if self._background_job.busy:
            QtWidgets.QMessageBox.information(
                self,
                "Busy",
                "Another background operation is already in progress.",
            )
            return
        filename = pathlib.Path(project)

        def _load_task(report: Callable[[int], None]) -> Project:
            return Project(filename, report=report)

        def _on_loaded(result: object) -> None:
            if not isinstance(result, Project):
                return
            self.logger.info(f"Project loaded from {filename}")
            self.settings.add_recent_project(str(filename))
            self.last_segmentation_import = clone_segmentation(
                imaging_ops().biological_network_state(result).cell_segmentation
            )
            imaging_ops().set_biological_network_field(
                result, "cell_segmentation", self.last_segmentation_import
            )
            _place(result)
            self._warn_about_unavailable_networks(result)

        self._dispatch_io_task(_load_task, f"Loading {filename.name}…", _on_loaded)

    def _warn_about_unavailable_networks(self, project: Project) -> None:
        """Networks whose software is missing here are kept, not dropped."""
        unavailable = project.unavailable_networks()
        if not unavailable:
            return
        lines = "\n".join(
            f"• {network.name}: {network.reason}" for network in unavailable
        )
        QtWidgets.QMessageBox.warning(
            self,
            "Networks unavailable",
            "These networks cannot run on this computer. Their data and "
            f"settings are kept and saved unchanged:\n\n{lines}",
        )

    def _update_window_title(self) -> None:
        title_context: str | None = None
        if self.project is not None:
            if self.project.project_section and self.project.project_name:
                title_context = (
                    f"{self.project.project_section} / {self.project.project_name}"
                )
            else:
                title_context = _networks_title(self.project)
        model_suffix = f" [{title_context}]" if title_context else ""
        if self.project.filepath is not None:
            self.setWindowTitle(f"{self.project.filepath}{model_suffix} - Neuroseq")
        else:
            self.setWindowTitle(f"{model_suffix} - Neuroseq")

    @with_wait_cursor
    def update_project(
        self,
        project: Project,
        reset_controller: bool = False,
        *,
        preserve_dynamic_input: bool = False,
    ) -> None:
        preserve_dynamic_input = preserve_dynamic_input and project is self.project
        replaced = project is not self.project
        if project is not self.project or self._unsubscribe_project_history is None:
            if self._unsubscribe_project_history is not None:
                self._unsubscribe_project_history()
            if self._unsubscribe_run_stored is not None:
                self._unsubscribe_run_stored()
            if self._unsubscribe_block_submitted is not None:
                self._unsubscribe_block_submitted()
            self._unsubscribe_project_history = project.history.subscribe(
                self._project_history_changed
            )
            self._unsubscribe_run_stored = project.on_run_stored(self._on_run_stored)
            self._unsubscribe_block_submitted = project.on_block_submitted(
                self._on_block_submitted
            )
        self.project = project
        self._saved_vertical_views.clear()
        self._update_window_title()
        # Refresh this workspace's controllers/time-slider range unconditionally.
        # StimEditor.set_project() below
        # only does this itself when the project has stim arrays, which
        # would otherwise leave a stale range (and a stale time-slider
        # position) for any project with none.
        self.update_limits()
        if reset_controller:
            self.controller.reset()
            self.trace_controller.reset()
            self.spike_controller.reset()
        for widget in self.plot_widgets:
            widget.clear_data()
        self.custom_analysis_widget.clear_data()
        self._last_custom_analysis = None
        if self.project is not None:
            self.last_segmentation_import = clone_segmentation(
                imaging_ops().biological_network_state(self.project).cell_segmentation
            )
            imaging_ops().set_biological_network_field(
                self.project, "cell_segmentation", self.last_segmentation_import
            )

        # A replaced project must not inherit the previous run's Design dynamic
        # input state (plots, log, EPSP history) or static pattern designer;
        # drop the cached dialogs (before the editor switches project) so they
        # are rebuilt fresh on next open.
        self.dynamic_input_controller.update_project(self.project)
        self.stim_editor.set_project(
            self.project, keep_undo_history=preserve_dynamic_input
        )
        self.dynamic_input_controller.refresh()
        if not preserve_dynamic_input:
            self.static_input_controller.discard_dialog()
        self.console_widget.set_project(self.project)
        self.chat_widget.set_project(self.project)
        for tool in (*self.device_tools.values(), *self.substrate_tools.values()):
            tool.set_project(self.project)
        self.network_panel.set_project(self.project)
        self._follow_active_network(replaced)
        self._update_data_selection()
        self._refresh_run_bar()
        self.refresh_plugin_actions()
        self.biological_network_views.refresh()
        self.time_slider.set_current_time_ms(self.time_slider.t_ms)

    def _follow_active_network(self, replaced: bool) -> None:
        """The data views show the active network's data only: switching
        networks replaces what they show by the new network's data (or
        nothing). A data set picked in the Project tree is shown whatever its
        network, until the next switch."""
        active = self.project.active_network_id
        if replaced:
            self.selection.data_network_id = active
        elif active != self.selection.data_network_id:
            self.selection.follow_network(self.project, active)

    def _project_history_changed(self, event: str) -> None:
        if self._disposed:
            return
        if event in ("undo", "redo"):
            videos_before = self._calcium_videos_shown
            # The stim editor rebuilds itself from its own history listener.
            self._update_data(keep_undo_history=True, refresh_stim_editor=False)
            self._update_window_title()
            if self.biological_network_views.videos_state() != videos_before:
                # Imported data and its movies are undone/redone together.
                self.biological_network_views.refresh_videos()
        # The trace views overlay the delivered input of their data group:
        # undo/redo of a run changes it (designs never do).
        if event in ("undo", "redo"):
            self._refresh_delivered_input()

    def _on_run_stored(self, _network_id: str, group: str, created: bool) -> None:
        """A run's data was stored (a Run, or a routine's block in its own
        data group): show it. A group the run created is shown in the data
        views; later blocks only refresh them. Coalesced, since a routine
        stores many blocks."""
        if created and group not in self._new_run_groups:
            self._new_run_groups.append(group)
        if not self._run_refresh_pending:
            self._run_refresh_pending = True
            QtCore.QTimer.singleShot(0, self._refresh_stored_runs)

    def _refresh_stored_runs(self) -> None:
        self._run_refresh_pending = False
        groups, self._new_run_groups = self._new_run_groups, []
        if self._disposed:
            return
        self.update_limits()
        self._update_data_selection()
        # The network's clock and its data groups and runs changed.
        self.network_panel.refresh()
        self._refresh_run_bar()
        for group in groups:
            if group in self.project.experiments:
                self._select_experiment_data(group)

    def _warn_if_segmentation_model_mismatch(self) -> None:
        """Warn when Cellpose data is present but its cell count differs from the
        model's neuron count (the two must agree for neuron-to-cell mapping,
        e.g. holographic stimulation export)."""
        if (
            self.project is None
            or imaging_ops().biological_network_state(self.project).cell_segmentation
            is None
        ):
            return
        cell_count = imaging_ops().segmentation_cell_count(self.project)
        # The models (networks that simulate) map their neurons to the cells.
        model_count = next(
            (
                len(network.neurons())
                for network in self.project.networks.values()
                if network.capabilities().simulated and len(network.neurons()) > 0
            ),
            0,
        )
        if cell_count > 0 and model_count > 0 and cell_count != model_count:
            QtWidgets.QMessageBox.warning(
                self,
                "Cellpose / model size mismatch",
                f"The model has {model_count} neuron(s) but the Cellpose "
                f"segmentation has {cell_count} cell(s).\n\n"
                "These counts should match so that model neurons map one-to-one "
                "onto segmented cells (e.g. for holographic input export).",
            )

    def _expand_stim_arrays_to_neuron_count(
        self, target_neuron_count: int
    ) -> list[str]:
        if self.project is None:
            return []
        resized_names: list[str] = []
        for name, stim_array in self.project.stim_arrays.items():
            if int(stim_array.values.shape[1]) >= target_neuron_count:
                continue
            self.project.update_stim_array_properties(
                name,
                n_neurons=target_neuron_count,
                stim_type=stim_array.stim_type,
                units=stim_array.units,
                dt=stim_array.dt,
            )
            resized_names.append(name)
        return resized_names

    def _apply_segmentation_import(
        self,
        imported: Segmentation,
    ) -> list[str]:
        imported_copy = clone_segmentation(imported)
        if imported_copy is None:
            return []
        self.last_segmentation_import = imported_copy
        if self.project is None:
            return []

        imaging_ops().set_segmentation(self.project, imported_copy)
        failed_remaps = imaging_ops().remap_segmentation_indices(self.project)
        if failed_remaps:
            QtWidgets.QMessageBox.warning(
                self,
                "Trace mapping conflict",
                "Could not update the neuron mapping for previously imported "
                "trace/spike data in: "
                + ", ".join(sorted(set(failed_remaps)))
                + ".\n\nThe new Cellpose mapping conflicts with this data (e.g. "
                "duplicate or out-of-range IDs); their displayed indices were left "
                "unchanged.",
            )
        detected_neurons = imaging_ops().segmentation_cell_count(self.project)
        resized_names: list[str] = []
        if detected_neurons > 0 and self.project.stim_arrays:
            current_max_neurons = max(
                int(stim_array.values.shape[1])
                for stim_array in self.project.stim_arrays.values()
            )
            if detected_neurons > current_max_neurons:
                resize_reply = QtWidgets.QMessageBox.question(
                    self,
                    "Resize Input Arrays",
                    "The imported Cellpose segmentation contains "
                    f"{detected_neurons} cells, but the largest existing input "
                    f"array has {current_max_neurons} neurons.\n\n"
                    "Expand all existing input arrays to match the Cellpose "
                    "cell count?",
                    QtWidgets.QMessageBox.StandardButton.Yes
                    | QtWidgets.QMessageBox.StandardButton.No,
                    QtWidgets.QMessageBox.StandardButton.Yes,
                )
                if resize_reply == QtWidgets.QMessageBox.StandardButton.Yes:
                    resized_names = self._expand_stim_arrays_to_neuron_count(
                        detected_neurons
                    )
                    self.update_project(self.project)
                    return resized_names

        self.project.update_limits()
        self.update_limits()
        if hasattr(self, "spatial_footprint_widget"):
            self.spatial_footprint_widget.set_data(
                imaging_ops().biological_network_state(self.project).cell_segmentation
            )
        return resized_names

    def _focus_neuron_range(self, n_neurons: int) -> None:
        if int(n_neurons) <= 0:
            return
        self.controller.focus_neuron_range(0, int(n_neurons))

    def _keep_cell_selection(self, widget: TimeseriesWidget | DataWidget) -> None:
        """New data shows every neuron; hide again those that the cells
        selected in the spatial footprints exclude (issue #596)."""
        hidden = self._spatial_footprint_state.greyed_stim_ids
        if hidden:
            widget.set_neurons_greyed(sorted(hidden), [])

    def _apply_trace_selection(self, cmb_name: str) -> None:
        data = self.project.get_data(cmb_name, TraceData)
        self.trace_widget.set_data(data)
        self._keep_cell_selection(self.trace_widget)
        if data is not None and hasattr(self, "_auto_show_widget"):
            self._auto_show_widget(self.trace_widget)
        self._focus_neuron_range(self.trace_widget.n_neurons)

    @with_wait_cursor
    def set_neuron(self, cmb_name: str) -> None:
        self.project.max_ram_trace_plot_matrix = self.settings.max_ram_trace_plot_matrix
        self._apply_trace_selection(cmb_name)

    @with_wait_cursor
    def set_synapse(self, cmb_name: str) -> None:
        self.project.max_ram_synapse_plot_matrix = (
            self.settings.max_ram_synapse_plot_matrix
        )
        data = self.project.get_data(cmb_name, SynapseData)
        self.heatmap_widget.set_data(data)
        self.data_views.show_network_structure()
        # set_data() itself treats a shapeless/zero-length SynapseData (e.g. a
        # model that defines synapses but was never simulated) as empty and
        # leaves self.data unset - check that, not the pre-fetch value, so an
        # empty result doesn't pop the panel open with nothing to show.
        if getattr(self.heatmap_widget, "data", None) is not None and hasattr(
            self, "_auto_show_widget"
        ):
            self._auto_show_widget(self.heatmap_widget)

    def _on_neurons_greyed_out_changed(
        self,
        newly_hidden: list[int],
        newly_shown: list[int],
    ) -> None:
        before = frozenset(self._trace_state.greyed_neuron_ids)
        views = self._vertical_views()
        self._trace_state.set_neurons_greyed(newly_hidden, newly_shown)
        self.stim_editor.stim_widget.set_neurons_greyed(newly_hidden, newly_shown)
        self.spike_widget.set_neurons_greyed(newly_hidden, newly_shown)
        self.data_widget.set_neurons_greyed(newly_hidden, newly_shown)
        after = frozenset(self._trace_state.greyed_neuron_ids)
        if after == before:
            return
        # Hiding rows fits the plots to the remaining neurons. Going back to
        # an earlier selection, e.g. deselecting a cell, restores the vertical
        # zoom and position it had then instead of zooming out (issue #604).
        self._saved_vertical_views[before] = views
        while len(self._saved_vertical_views) > 8:
            del self._saved_vertical_views[next(iter(self._saved_vertical_views))]
        restored = self._saved_vertical_views.pop(after, None)
        if restored is not None:
            for controller, view in zip(
                self._plot_controllers(), restored, strict=True
            ):
                if view is not None:
                    controller.set_vertical_view(view)

    def _focus_traces_on_neuron(self, neuron_id: int) -> None:
        """Centre the traces on a neuron right-clicked in the spatial
        footprints, keeping the zoom and the other traces (issue #603)."""
        if not self.trace_widget.center_on_neuron(neuron_id):
            self.logger.info("Neuron %d has no visible trace to centre on", neuron_id)

    def _plot_controllers(self) -> list[ConstrainedPanZoomController]:
        return [self.controller, self.trace_controller, self.spike_controller]

    def _vertical_views(self) -> list[tuple[float, float] | None]:
        return [controller.vertical_view() for controller in self._plot_controllers()]

    def _current_stim_array(self) -> StimArray | None:
        modifier = self.stim_editor.current_stim_modifier
        return modifier.stim_array if modifier is not None else None

    def _on_current_stim_changed(self, stim_array: StimArray | None) -> None:
        if hasattr(self, "data_views"):
            self.data_views.show_input_header()

    def _stim_overlay_trace_widgets(self) -> list[TraceWidget]:
        """Every trace view that can overlay the selected input: the Neuron
        data panel, the All data panel's trace view and any detached copies
        of either (issue #663). Each keeps its own on/off setting."""
        widgets = [self.trace_widget, self.data_widget.trace_widget]
        for window in self._detached_panel_windows:
            widget = window.panel_widget
            if isinstance(widget, DataWidget):
                widgets.append(widget.trace_widget)
            elif isinstance(widget, TraceWidget):
                widgets.append(widget)
        return widgets

    def _refresh_stim_overlays(
        self, stim_array: StimArray | None, *, force: bool = False
    ) -> None:
        """Point every trace view's input overlay at ``stim_array`` (the
        delivered input of the data shown, by neuron). Views with the
        overlay switched off only store it.

        Skipped when the same array, values buffer and dt are already shown,
        unless ``force``d."""
        token = (
            None
            if stim_array is None
            else (id(stim_array), id(stim_array.values), float(stim_array.dt))
        )
        if not force and token == self._stim_overlay_token:
            return
        self._stim_overlay_token = token
        for widget in self._stim_overlay_trace_widgets():
            widget.set_stim_overlay_data(stim_array)

    def _on_time_changed(self, time_ms: int) -> None:
        """Highlight, with a red cross in the Spatial Footprints panel,
        every neuron receiving nonzero stimulation at the current time
        slider position - from the input delivered in the data shown, not
        by an interaction with the panel itself."""
        self._spatial_footprint_state.set_active_stim_ids(
            self._stim_ids_active_at(self._delivered_overlay(), time_ms)
        )

    @staticmethod
    def _stim_ids_active_at(stim_array: StimArray | None, time_ms: int) -> set[int]:
        if stim_array is None or stim_array.dt <= 0:
            return set()
        time_index = int(time_ms / (stim_array.dt * 1000.0))
        if not (0 <= time_index < stim_array.values.shape[0]):
            return set()
        return {int(i) for i in np.nonzero(stim_array.values[time_index])[0]}

    def _toggle_stim_trace_overlay(self) -> None:
        """Toggle between the separated Stimuli+Traces panels and a single
        combined view where the stim heatmap renders behind the trace lines
        (issue #530). Only overlays a neuron's stim row onto its own trace
        row for now - overlaying a different neuron's stim/trace pair is
        deferred."""
        enabled = self.action_overlay_stim_on_traces.isChecked()
        self.trace_widget.set_stim_overlay_data(self._delivered_overlay())
        self.trace_widget.set_stim_overlay_enabled(enabled)
        # The overlay replaces the Delivered input lane above the traces.
        stim_panel_action = self._view_actions[self.delivered_input_widget]
        if enabled:
            self._stim_panel_visible_before_overlay = stim_panel_action.isChecked()
            if stim_panel_action.isChecked():
                stim_panel_action.trigger()
        elif (
            getattr(self, "_stim_panel_visible_before_overlay", True)
            and not stim_panel_action.isChecked()
        ):
            stim_panel_action.trigger()

    def _on_trace_view_stim_overlay_toggled(self, enabled: bool) -> None:
        """Keep the toolbar toggle in step with the Neuron data panel's own
        context-menu toggle (it also hides/restores the Stimuli panel)."""
        if self.action_overlay_stim_on_traces.isChecked() != enabled:
            self.action_overlay_stim_on_traces.trigger()

    def _toggle_data_stim_trace_overlay(self) -> None:
        """Overlay the selected input on the All data panel's traces,
        independently of the Neuron data panel (issue #663)."""
        trace_widget = self.data_widget.trace_widget
        trace_widget.set_stim_overlay_data(self._delivered_overlay())
        trace_widget.set_stim_overlay_enabled(
            self.action_overlay_stim_on_data_traces.isChecked()
        )

    def _apply_spike_selection(self, cmb_name: str) -> None:
        data = self.project.get_data(cmb_name, SpikeData)
        self.spike_widget.set_data(data)
        self._keep_cell_selection(self.spike_widget)
        # set_data() itself treats a spike-less SpikeData (e.g. a model that
        # defines a spike monitor but was never simulated) as empty and
        # leaves self.data unset - check that, not the pre-fetch value, so an
        # empty result doesn't pop the panel open with nothing to show.
        if getattr(self.spike_widget, "data", None) is not None and hasattr(
            self, "_auto_show_widget"
        ):
            self._auto_show_widget(self.spike_widget)
        self._focus_neuron_range(self.spike_widget.n_neurons)

    @with_wait_cursor
    def set_spike(self, cmb_name: str) -> None:
        self._apply_spike_selection(cmb_name)

    def _apply_data_selection(self, cmb_name: str) -> None:
        name, data_type = split_any_data(cmb_name)
        if data_type is TraceData and not self.data_widget.isVisible():
            return
        data = self.project.get_data(name, data_type) if data_type else None
        self.data_widget.set_data(data)
        self._keep_cell_selection(self.data_widget)
        if isinstance(data, TraceData):
            self._focus_neuron_range(self.data_widget.trace_widget.n_neurons)
        elif isinstance(data, SpikeData):
            self._focus_neuron_range(self.data_widget.spike_widget.n_neurons)

    @with_wait_cursor
    def set_data(self, cmb_name: str) -> None:
        self._apply_data_selection(cmb_name)

    def btn_exit_clicked(self) -> None:
        if self._embedded:
            self.exit_requested.emit()
        else:
            self.close()

    def show_networks(self) -> None:
        """Show the Networks branch of the Project tree."""
        self._show_project_tree()
        index = self.project_tree.index_of(SECTION_NETWORKS)
        if index.isValid():
            self.project_tree.view.setExpanded(index, True)
            self.project_tree.view.setCurrentIndex(index)
        self.project_tree.view.setFocus()

    def _on_routine_running_changed(self, running: bool) -> None:
        """A routine runs its blocks on the active network: on this tab's
        background job and delivery host."""
        if running:
            self.run_controller.attach_executors()
        self._refresh_run_bar()

    def _on_networks_changed(self) -> None:
        self.run_controller.attach_executors()
        self.update_project(self.project, preserve_dynamic_input=True)

    @QtCore.Slot()
    @QtCore.Slot(str)
    @QtCore.Slot(bool)
    @QtCore.Slot(object)
    def _on_connection_changed(self, *_args: object) -> None:
        # After the networks following the connection changed state (they
        # hear the same change through their own sessions).
        QtCore.QTimer.singleShot(0, self._refresh_network_states)

    def _refresh_network_states(self) -> None:
        """Show the networks' current states (no project change)."""
        if self._disposed:
            return
        self.project_tree.refresh()
        self.network_panel.refresh()
        self._refresh_run_bar()

    def _refresh_run_bar(self) -> None:
        run_bar = getattr(self, "run_bar", None)
        if run_bar is None:
            return
        run_bar.set_state(RunBarState.from_project(self.project, busy=self._run_busy))
        run_bar.set_busy(self._run_busy)
        if hasattr(self, "data_views"):
            # The input's native unit follows the active network (D2).
            self.data_views.show_input_header()
        locked = self.active_network_lock()
        run_bar.cmb_network.setEnabled(
            locked is None and run_bar.cmb_network.count() > 0
        )
        if locked is not None:
            run_bar.cmb_network.setToolTip(locked)

    def active_network_lock(self) -> str | None:
        """Why the active network cannot change now (a routine runs on it)."""
        if not self.stim_editor.routine_running:
            return None
        active = self.project.active_network()
        name = active.name if active is not None else "the active network"
        return f"A routine is running on {name}; stop it to change the active network."

    def _focus_network_picker(self) -> None:
        """A routine's "change…": open the run bar's network picker."""
        picker = self.run_bar.cmb_network
        self.activateWindow()
        picker.setFocus()
        if picker.isEnabled():
            picker.showPopup()

    def _append_experimental_data(
        self,
        experiment: Experiment,
        calcium_videos: Sequence[Any] = (),
    ) -> None:
        """Ask whether to add ``experiment`` as a new data group or append it
        to one, then do so as one undoable step together with its
        ``calcium_videos`` (nothing is added if the user cancels)."""
        try:
            dialog = AddExperimentDataDialog(experiment, self.project, parent=self)
            if not dialog.exec():
                return
            if dialog.append_to_experiment:
                imaging_ops().append_experimental_data_with_videos(
                    self.project,
                    dialog.append_experiment_name,
                    dialog.experiment.duration,
                    dialog.experiment.data,
                    dialog.offset,
                    calcium_videos,
                )
            else:
                imaging_ops().add_experiments_with_videos(
                    self.project, [experiment], calcium_videos, "Add data group"
                )
            self.update_project(self.project, preserve_dynamic_input=True)
            self._select_experiment_data(experiment.name)
            group = (
                dialog.append_experiment_name
                if dialog.append_to_experiment
                else experiment.name
            )
            self._attach_imported_group(group, dialog.network_choice)
            self._offer_pending_run_attachment(group)
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self,
                "Data import error",
                f"Could not import data to Input IDs: {e}",
            )
            self.logger.exception(e)
            return

    def _attach_imported_group(self, group: str, choice: str | None) -> None:
        """Attach an imported data group to the network chosen in the import
        dialog (a new recorded network when asked)."""
        if choice is None or group not in self.project.experiments:
            return
        if choice == NEW_RECORDED_NETWORK:
            adapter = imported_data_substrate()
            if adapter is None:
                return
            choice = self.project.new_network(adapter.kind, name=group).id
        self.project.attach_group(group, choice)
        self.project_tree.refresh()

    def _offer_pending_run_attachment(self, group: str) -> None:
        """Offer to attach the just-imported data group to a block a biological
        network handed off (its .seq was run by hand and recorded)."""
        if group not in self.project.experiments:
            return
        choices: list[tuple[str, str, str]] = []
        for network in self.project.networks.values():
            if not isinstance(network, AwaitsImports):
                continue
            for run in network.pending_runs():
                seq = pathlib.Path(run["seq_path"]).name
                choices.append(
                    (
                        f"{network.name}: {run['label']} ({seq})",
                        network.id,
                        run["run_id"],
                    )
                )
        if not choices:
            return
        keep = "Do not attach"
        item, ok = QtWidgets.QInputDialog.getItem(
            self,
            "Attach to a handed-off run?",
            f"Is '{group}' the recording of one of these blocks?",
            [label for label, _network, _run in choices] + [keep],
            0,
            False,
        )
        if not ok or item == keep:
            return
        _label, network_id, run_id = next(c for c in choices if c[0] == item)
        self.project.attach_import_to_pending_run(network_id, run_id, group)
        self.update_project(self.project, preserve_dynamic_input=True)

    def _set_simulation_actions_enabled(self, enabled: bool) -> None:
        self._run_busy = not enabled
        self._refresh_run_bar()
        self.stim_editor.history_enabled = bool(enabled)
        self.stim_editor._stim_values_updated()

    def _iter_menu_actions(self, menu: QtWidgets.QMenu) -> list[QtWidgets.QAction]:
        """Recursively collect every leaf action in ``menu``, including submenus'."""
        actions: list[QtWidgets.QAction] = []
        for action in menu.actions():
            submenu = action.menu()
            if submenu is not None:
                actions.extend(self._iter_menu_actions(submenu))
            else:
                actions.append(action)
        return actions

    #: (action or widget, enabled before) held disabled during file IO
    #: (each tab assigns its own list).
    _io_gated: list[tuple[Any, bool]] = []  # noqa: RUF012

    def _set_io_actions_enabled(self, enabled: bool) -> None:
        """Gate file-IO entry points while a save/load/simulation worker is running.

        Disables this workspace's File and simulation actions so a simulation
        cannot mutate its project while a file operation is reading it.
        Other workspaces and the application tab bar remain available.

        ``QMenu.setEnabled``/``QToolBar.setEnabled`` only grey out the
        container and block mouse interaction with it -- the ``QAction``s
        inside keep their own ``enabled`` state, so a ``Qt.WindowShortcut``
        such as Ctrl+N/Ctrl+O/Ctrl+E still fires even while the File menu
        looks disabled. Disable every action reachable from the File menu
        (each one doubles as its toolbar button, since ``add_action``
        shares one ``QAction`` between the two) so the shortcuts are
        blocked too.
        """
        for attr in ("menu_file", "toolbar_file"):
            target = getattr(self, attr, None)
            if target is not None:
                target.setEnabled(bool(enabled))
        menu_file = getattr(self, "menu_file", None)
        if menu_file is not None:
            for action in self._iter_menu_actions(menu_file):
                action.setEnabled(bool(enabled))
        # The Network and Data menus and the Project tree change the project
        # too (add/remove networks, import, delete data): gated as well, and
        # restored to the state they had (some are disabled for other
        # reasons).
        if not enabled:
            if not self._io_gated:
                gated: list[tuple[Any, bool]] = []
                for attr in ("menu_network", "menu_data"):
                    menu = getattr(self, attr, None)
                    if menu is not None:
                        # The menu itself too: opening it would refresh its
                        # actions (aboutToShow) and re-enable them.
                        gated.append((menu, menu.isEnabled()))
                        menu.setEnabled(False)
                        for action in self._iter_menu_actions(menu):
                            gated.append((action, action.isEnabled()))
                            action.setEnabled(False)
                tree = getattr(self, "project_tree", None)
                if tree is not None:
                    gated.append((tree, tree.isEnabled()))
                    tree.setEnabled(False)
                self._io_gated = gated
        else:
            gated, self._io_gated = self._io_gated, []
            for item, was_enabled in gated:
                # Rebuilt meanwhile (a menu's dynamic entries): gone.
                with contextlib.suppress(RuntimeError):
                    item.setEnabled(was_enabled)
            if getattr(self, "project_tree", None) is not None:
                workspace_menus.refresh_network_actions(self)
        self._set_simulation_actions_enabled(bool(enabled))

    def _dispatch_io_task(
        self,
        task: Callable[[Callable[[int], None]], object],
        label: str,
        on_success: Callable[[object], None],
        failure_title: str = "File operation failed",
        failure_prefix: str = "The file operation could not complete:",
        cancel_callback: Callable[[], None] | None = None,
        on_failure: Callable[[str], None] | None = None,
    ) -> bool:
        """Run a blocking IO task on a worker thread.

        Returns ``True`` if the task was dispatched, ``False`` if another
        background job is already in flight.

        If ``cancel_callback`` is given, the progress dialog shows a Cancel
        button wired to it that calls the callback on the GUI thread.
        """
        if self._background_job.busy:
            QtWidgets.QMessageBox.information(
                self,
                "Busy",
                "Another background operation is in progress. Please wait for it "
                "to finish before starting a new one.",
            )
            return False

        self._prepare_background_job(
            label, cancellable=cancel_callback is not None, block_io=True
        )
        self._io_on_success = on_success
        self._io_failure_title = failure_title
        self._io_failure_prefix = failure_prefix
        self._io_on_failure = on_failure

        self._background_job.start(
            BackgroundIOWorker(task),
            on_progress=self._on_io_progress,
            on_finished=self._on_io_finished,
            on_failed=self._on_io_failed,
            cancel=cancel_callback,
        )
        self.logger.info(f"Dispatching IO task: {label}")
        return True

    def _teardown_io_task(self) -> None:
        self._teardown_background_job()
        self._io_on_success = None
        self._io_on_failure = None
        self._io_failure_title = "File operation failed"
        self._io_failure_prefix = "The file operation could not complete:"

    @QtCore.Slot(int)
    def _on_io_progress(self, percent: int) -> None:
        clamped = max(0, min(100, int(percent)))
        self.progress_dialog.setValue(clamped)

    @QtCore.Slot(object)
    def _on_io_finished(self, result: object) -> None:
        on_success = self._io_on_success
        # _teardown_io_task resets the dialog and restores its default
        # auto-close/auto-reset/min-duration behaviour for the next user.
        self._teardown_io_task()
        # BackgroundJob reports exceptions raised by completion callbacks.
        if on_success is not None:
            on_success(result)

    @QtCore.Slot(str)
    def _on_io_failed(self, message: str) -> None:
        failure_title = self._io_failure_title
        failure_prefix = self._io_failure_prefix
        on_failure = getattr(self, "_io_on_failure", None)
        # _teardown_io_task resets the dialog and restores its defaults.
        self._teardown_io_task()
        self.logger.error(f"IO task failed: {message}")
        QtWidgets.QMessageBox.critical(
            self,
            failure_title,
            f"{failure_prefix} {message}",
        )
        if on_failure is not None:
            on_failure(message)

    def acquire_simulation_guard(self) -> bool:
        return self._acquire_simulation_guard()

    def release_simulation_guard(self) -> None:
        SimulationGuard.release(self)

    def edit_network_calibration(self) -> None:
        """Edit a.u. -> native calibration of the active network's inputs."""
        network = self.project.active_network()
        if not isinstance(network, PortCalibrations):
            QtWidgets.QMessageBox.information(
                self,
                "Network calibration",
                "The active network has no input calibration to edit.",
            )
            return
        dialog = NetworkCalibrationDialog(network, self.project.stim_arrays, self)
        if not dialog.exec():
            return
        self.project.set_port_calibrations(network.id, dialog.calibrations)

    def _acquire_simulation_guard(self) -> bool:
        """Take the application-wide simulation guard, or explain who holds it.

        Released by ``_teardown_background_job`` on every job outcome and by
        ``dispose``.
        """
        busy = SimulationGuard.acquire(self, self._tab_label_for(self.project))
        if busy is None:
            return True
        QtWidgets.QMessageBox.information(
            self,
            "Simulation in progress",
            f"Project '{busy}' is already simulating. simulator's random seed and "
            "code generation settings are shared by all open projects, so only "
            "one simulation can run at a time. Wait for it to finish or cancel it.",
        )
        return False

    def btn_playback_speed_clicked(self) -> None:
        new_speed, ok = QtWidgets.QInputDialog.getText(
            self,
            "Set playback speed",
            "Playback speed (1.0=realtime, 0.5=half speed, 2.0=double speed, etc.)",
            QtWidgets.QLineEdit.EchoMode.Normal,
            f"{self.time_slider.relative_playback_speed}",
        )
        if not ok:
            return
        try:
            new_speed_as_float = float(new_speed)
            if new_speed_as_float <= 0:
                raise ValueError("Playback speed must be a positive number")
            self.time_slider.set_relative_playback_speed(new_speed_as_float)
        except ValueError:
            QtWidgets.QMessageBox.critical(
                self,
                "Invalid input",
                f"Could not parse playback speed '{new_speed}' as a valid positive number",
            )
            return

    def toggle_selection_text(self):
        for widget in [
            self.stim_editor.stim_widget,
            self.trace_widget,
            self.spike_widget,
            self.data_widget.trace_widget,
            self.data_widget.spike_widget,
        ]:
            widget.toggle_selection_text()

    def toggle_grid(self, is_visible: bool) -> None:
        for widget in [
            self.stim_editor.stim_widget,
            self.delivered_input_widget.stim_widget,
            self.trace_widget,
            self.spike_widget,
            self.data_widget.trace_widget,
            self.data_widget.spike_widget,
        ]:
            widget.set_grid_visible(is_visible)

    def toggle_minimum_stimulus_size(self, is_visible: bool) -> None:
        self.stim_editor.stim_widget.set_keep_short_stimuli_visible(is_visible)
        self.delivered_input_widget.stim_widget.set_keep_short_stimuli_visible(
            is_visible
        )

    def _select_experiment_data(self, experiment_name: str) -> None:
        """Select the experiment within the GUI, for example after an import."""
        self.selection.select_group(self.project, experiment_name)

    def btn_import_tif_clicked(
        self, *, paths: list[pathlib.Path] | None = None
    ) -> None:
        """Open the trace extractor's dialog for raw imaging stacks (TIFFs),
        optionally with ``paths`` already listed."""
        if not self.biological_network_views.choose_biological_network_for_import(
            "this recording"
        ):
            return
        # The chosen network's trace extractor (and its segmenter, for the
        # masks the extraction uses).
        ops = imaging_ops()
        extractor = ops.role_plugin(self.project, "trace_extractor")
        gui = processing_gui_of(extractor)
        make_dialog = gui.raw_movie_dialog if gui is not None else None
        if make_dialog is None:
            QtWidgets.QMessageBox.information(
                self,
                "Calcium imaging",
                ops.why_role_unavailable(self.project, "trace_extractor")
                or "The trace extractor cannot import raw imaging stacks.",
            )
            return
        dialog = make_dialog(
            self,
            segmentation=self.last_segmentation_import,
            stim_arrays=self.project.stim_arrays,
            import_folders=self.import_folders,
            paths=paths,
            segmenter=ops.role_plugin(self.project, "segmenter"),
        )
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        if dialog.batch_imports:
            self._add_batch_tif_imports(dialog)
        else:
            # The movie is added with the data, in the same undo step.
            videos = (
                [
                    imaging_ops().CalciumVideoSpec(
                        list(dialog.imported_tif_paths),
                        dialog.imported_fps,
                        name=dialog.experiment_name,
                        channels=dialog.imported_channels,
                        shown_channel=dialog.imported_functional_channel,
                    )
                ]
                if dialog.imported_tif_paths
                else []
            )
            self._append_experimental_data(
                Experiment(
                    dialog.experiment_name,
                    dialog.experiment_duration,
                    [],
                    dialog.imported_data,
                ),
                videos,
            )
        if dialog.new_segmentation is not None:
            self._apply_segmentation_import(dialog.new_segmentation)
            if hasattr(self, "_auto_show_widget"):
                self._auto_show_widget(self.spatial_footprint_widget)
        if dialog.imported_tif_paths or dialog.batch_imports:
            self.biological_network_views.refresh_videos()
            if hasattr(self, "_auto_show_widget"):
                self._auto_show_widget(self.calcium_video_widget)

    def _add_batch_tif_imports(self, dialog: Any) -> None:
        """Add each file of a batch TIFF import (#643) as its own data group,
        named after the file, with its movie in the Imaging tab - all as one
        undoable step."""
        experiments: list[Experiment] = []
        videos: list[Any] = []
        for item in dialog.batch_imports:
            if item.status != "imported":
                continue
            name = self.project.unique_experiment_name(
                item.path.stem, also_taken=[e.name for e in experiments]
            )
            experiments.append(Experiment(name, item.duration, [], item.data))
            videos.append(
                imaging_ops().CalciumVideoSpec(
                    [item.path],
                    dialog.imported_fps,
                    name=name,
                    channels=dialog.imported_channels,
                    shown_channel=dialog.imported_functional_channel,
                )
            )
        if experiments:
            imaging_ops().add_experiments_with_videos(
                self.project, experiments, videos, label="Import calcium imaging files"
            )
            self.update_project(self.project, preserve_dynamic_input=True)
            self._select_experiment_data(experiments[-1].name)

    def _on_calcium_video_import_requested(
        self, *, paths: list[pathlib.Path] | None = None
    ) -> None:
        if paths is None:
            chosen, _ = QtWidgets.QFileDialog.getOpenFileNames(
                self,
                "Select raw calcium imaging file(s)",
                self.import_folders.directory(),
                "Imaging files (*.tif *.tiff *.gif *.mp4 *.avi *.mov *.mkv *.webm);;"
                "TIFF files (*.tif *.tiff);;GIF files (*.gif);;"
                "Movie files (*.mp4 *.avi *.mov *.mkv *.webm);;All files (*)",
            )
            paths = [pathlib.Path(path) for path in chosen]
            if paths:
                self.import_folders.remember(paths[0])
        if not paths:
            return
        fps, ok = QtWidgets.QInputDialog.getDouble(
            self, "Frame rate", "Frames per second:", DEFAULT_FS, 0.001, 10000.0, 3
        )
        if not ok:
            return
        tif_paths = [pathlib.Path(path) for path in paths]
        imaging_ops().add_calcium_video(self.project, tif_paths, fps)
        self.biological_network_views.refresh_videos()
        self._auto_show_widget(self.calcium_video_widget)

    def _on_recording_added(self) -> None:
        self.biological_network_views.refresh_videos()
        self._update_data_selection()
        self.update_limits()

    def _on_block_extraction_progress(
        self, run_id: str, stage: str, percent: int
    ) -> None:
        """Show a routine block's trace extraction in the toolbar progress bar,
        unless another operation (e.g. a simulation) is using it."""
        bar = self.progress_dialog
        if self._extraction_progress_run == run_id and not self._shows_extraction():
            # Another operation took the bar over meanwhile: leave it to that one.
            self._extraction_progress_run = None
            return
        if self._extraction_progress_run != run_id:
            if bar.is_shown():
                return
            self._extraction_progress_run = run_id
            bar.setRange(0, 100)
            bar.setCancelButton(None)
            bar.show()
        bar.setLabelText(f"{EXTRACTION_PROGRESS_PREFIX}{stage}")
        bar.setValue(percent)

    def _shows_extraction(self) -> bool:
        bar = self.progress_dialog
        return bar.is_shown() and bar.labelText().startswith(EXTRACTION_PROGRESS_PREFIX)

    def _on_block_extraction_ended(self, run_id: str) -> None:
        if self._extraction_progress_run == run_id:
            self._extraction_progress_run = None
            if self._shows_extraction():
                self.progress_dialog.reset()

    def _on_tool_experiment_added(self, name: str) -> None:
        self._update_data_selection()
        self.update_limits()
        self._select_experiment_data(name)

    # Lab device tools ----------------------------------------------------
    def _device_tool(self, role: DeviceRole) -> WorkspaceTool | None:
        """This tab's tool of the first device with ``role``, if any."""
        for key, tool in self.device_tools.items():
            adapter = device_adapter(key)
            if adapter is not None and role in adapter.roles:
                return tool
        return None

    def stimulator_tool(self) -> WorkspaceTool | None:
        return self._device_tool(DeviceRole.STIMULATOR)

    def imager_tool(self) -> WorkspaceTool | None:
        return self._device_tool(DeviceRole.IMAGER)

    def stimulator_host(self) -> Any:
        """What delivers stimulation blocks for this tab (direct runs, the
        stim editor's sends), or None without a stimulator."""
        tool = self.stimulator_tool()
        return tool.stimulation_host if tool is not None else None

    @property
    def lease_holder(self) -> str:
        """This tab's identity for device leases."""
        tool = self.stimulator_tool()
        holder = tool.lease_holder if tool is not None else None
        if holder is None:
            holder = self.__dict__.setdefault("_lease_holder", uuid.uuid4().hex)
        return holder

    def _stimulator_record(self) -> dict:
        tool = self.stimulator_tool()
        if tool is None or tool.recording_metadata is None:
            return {}
        return tool.recording_metadata()

    def _open_stimulator_export_settings(self) -> None:
        tool = self.stimulator_tool()
        if tool is not None and tool.open_export_settings is not None:
            tool.open_export_settings()

    def _connect_device_tools(self) -> None:
        """Wire the device tools by what they offer: the imager records the
        stimulator's blocks; their signals reach the workspace."""
        imager = self.imager_tool()
        host = self.stimulator_host()
        if imager is not None and imager.acquisition is not None and host is not None:
            host.set_acquisition(imager.acquisition)
        for tool in self.device_tools.values():
            for signal, slot in (
                (tool.recording_added, self._on_recording_added),
                (tool.block_extraction_progress, self._on_block_extraction_progress),
                (tool.block_extraction_ended, self._on_block_extraction_ended),
                (tool.fov_ready, self._segment_field_of_view),
                (
                    tool.targets_changed,
                    self._spatial_footprint_state.set_targeted_stim_ids,
                ),
                (tool.experiment_added, self._on_tool_experiment_added),
            ):
                if signal is not None:
                    signal.connect(slot)
            if isinstance(tool.tool, QtWidgets.QWidget):
                tool.tool.hide()

    def _segment_field_of_view(self, path: str) -> None:
        """An imager grabbed the field of view: segment it."""
        self.btn_import_segmentation_clicked(
            segment=pathlib.Path(path),
            auto_brightness=self.settings.fov_auto_brightness,
        )

    def selected_imaging_channel(self) -> int:
        """The functional channel chosen in the imager's controls (1 when
        this tab has no imager, e.g. its device could not be connected)."""
        tool = self.imager_tool()
        if tool is None or tool.imaging_channel is None:
            return 1
        return int(tool.imaging_channel())

    def _recorded_imaging_channel(self, index: dict | None, channel: int) -> int:
        imager = self.imager_tool()
        if imager is None or imager.recorded_imaging_channel is None:
            return channel
        return imager.recorded_imaging_channel(index, channel)

    def btn_open_fiji_clicked(self) -> None:
        from neuroseq.external_tools import launch_fiji

        launch_fiji(self)

    def choose_fiji_path(self) -> None:
        """Let the user pick/correct the Fiji executable path from Settings."""
        from neuroseq.fiji import resolve_fiji_path

        resolve_fiji_path(self, force_prompt=True)

    def btn_import_segmentation_clicked(
        self,
        *,
        segment: pathlib.Path | None = None,
        auto_brightness: bool = False,
        prefill: pathlib.Path | None = None,
    ) -> None:
        """Open the cell segmentation dialog; with ``segment``, it segments
        that image right away, after automatic brightness/contrast (Fiji's
        Enhance Contrast) if ``auto_brightness``; with ``prefill`` the image
        waits there to be segmented with the options the user picks."""
        if not self.biological_network_views.choose_biological_network_for_import(
            "this segmentation"
        ):
            return
        ops = imaging_ops()
        segmenter = ops.role_plugin(self.project, "segmenter")
        gui = processing_gui_of(segmenter)
        run_import = gui.import_segmentation if gui is not None else None
        if run_import is None:
            QtWidgets.QMessageBox.information(
                self,
                "Cell segmentation",
                ops.why_role_unavailable(self.project, "segmenter")
                or "The segmenter cannot import segmentations.",
            )
            return
        imported = run_import(
            self,
            existing=self.last_segmentation_import,
            delete_handler=self._delete_segmentation,
            import_folders=self.import_folders,
            segment=segment,
            auto_brightness=auto_brightness,
            prefill=prefill,
        )
        if imported is not None:
            resized_names = self._apply_segmentation_import(imported)
            if hasattr(self, "_auto_show_widget"):
                self._auto_show_widget(self.spatial_footprint_widget)
            message = "Cell spatial footprints loaded."
            if resized_names:
                detected_neurons = imaging_ops().segmentation_cell_count(self.project)
                message += (
                    "\n\nExpanded "
                    f"{len(resized_names)} input array(s) to {detected_neurons} neurons."
                )
            QtWidgets.QMessageBox.information(
                self,
                "Cell spatial footprint import",
                message,
            )
            self._warn_if_segmentation_model_mismatch()

    def _complete_import(
        self,
        dialog: Any,
        path: pathlib.Path | None = None,
    ) -> bool:
        """Load an optional file into an import dialog, run it, and refresh the
        GUI if it was accepted. The dialog is scheduled for deletion; its Python
        attributes (selected names) stay readable for the caller."""
        try:
            if path is not None:
                dialog.load_file(str(path))
            accepted = dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted
            # A .pxp session imports waves while the dialog stays open; closing
            # it with Escape or the title bar rejects it, but the data is
            # already in the project and the views must still show it.
            if not accepted and not getattr(dialog, "had_successful_import", False):
                return False
            self.project.mark_dirty()
            self.update_project(self.project)
            return True
        finally:
            dialog.deleteLater()

    def complete_stimulus_import(
        self,
        dialog: Any,
        path: pathlib.Path | None = None,
    ) -> None:
        """Run a stimulus import dialog and select the imported stim array."""
        if self._complete_import(dialog, path) and dialog.selected_stim_name:
            self.selection.set_input(dialog.selected_stim_name)

    def btn_import_patch_clamp_input_clicked(
        self, *, path: pathlib.Path | None = None
    ) -> None:
        dialog = PatchClampDataInputImportDialog(
            self.project, parent=self, import_folders=self.import_folders
        )
        self.complete_stimulus_import(dialog, path)

    def btn_import_patch_clamp_output_clicked(
        self, *, path: pathlib.Path | None = None
    ) -> None:
        from neuroseq.importers.patch_clamp_data_output_import_dialog import (
            PatchClampDataOutputImportDialog,
        )

        dialog = PatchClampDataOutputImportDialog(
            self.project, parent=self, import_folders=self.import_folders
        )
        if not self._complete_import(dialog, path) or not dialog.selected_trace_name:
            return
        combo_label = (
            f"{dialog.selected_experiment_name} :: {dialog.selected_trace_name}"
        )
        # update_project() clears the trace widget; if the selection did not
        # change (for example importing into the currently selected TraceData),
        # nothing is notified, so refresh explicitly.
        if not self.selection.set_trace(combo_label):
            self._apply_trace_selection(combo_label)

    def _delete_segmentation(self) -> None:
        """Remove stored cellpose data from both GUI and project."""
        self.last_segmentation_import = None
        if self.project is not None:
            imaging_ops().set_segmentation(self.project, None)
            self.update_limits()
        if hasattr(self, "spatial_footprint_widget"):
            self.spatial_footprint_widget.set_data(None)
            self.calcium_video_widget.set_cell_segmentation(None)

    def _on_spatial_footprint_data_changed_for_trim_action(self) -> None:
        """Keep the left toolbar's "Trim to Mapped Neurons…" action enabled
        only once there's an actual mapping to trim to - it lives in
        stim_editor.py's toolbar, not the Spatial Footprints panel itself,
        so it can't gate its own enabled state off the panel's own data."""
        cell_segmentation = self._spatial_footprint_state.cell_segmentation
        self.stim_editor.action_trim_to_mapped_neurons.setEnabled(
            bool(cell_segmentation is not None and cell_segmentation.stimulus_to_roi)
        )

    def btn_trim_to_mapped_neurons_clicked(self) -> None:
        """Permanently keep only Cellpose-mapped neurons across the whole
        project, then require the result to be saved under a new file (never
        silently overwriting the currently-open one)."""
        if (
            self.project is None
            or imaging_ops().biological_network_state(self.project).cell_segmentation
            is None
        ):
            return
        mapping = (
            imaging_ops()
            .biological_network_state(self.project)
            .cell_segmentation.stimulus_to_roi
        )
        if not mapping:
            QtWidgets.QMessageBox.information(
                self,
                "Nothing to trim",
                "No Cellpose input mapping is set, so there is nothing to trim to.",
            )
            return
        n_kept = len(mapping)
        n_removed = max(0, int(self.project.max_neurons) - n_kept)
        if n_removed == 0:
            QtWidgets.QMessageBox.information(
                self,
                "Nothing to trim",
                f"All {n_kept} neuron(s) already have a Cellpose cell mapped "
                "to them - there is nothing to remove.",
            )
            return
        reply = QtWidgets.QMessageBox.warning(
            self,
            "Trim to Cellpose-mapped neurons",
            f"This will permanently remove {n_removed} neuron(s) with no "
            f"Cellpose cell mapped to them, keeping the {n_kept} that do, "
            "from every input array and every experiment's trace/spike/synapse "
            "data in this project.\n\n"
            "This cannot be undone. You will be asked to save the result "
            "under a new file name.\n\n"
            "Continue?",
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if reply != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        imaging_ops().trim_to_mapped_neurons(self.project)
        self.update_project(self.project)
        if not self._save_project(force_dialog=True):
            QtWidgets.QMessageBox.information(
                self,
                "Not saved",
                "The trim was applied in this open project, but hasn't been "
                "saved yet - use Save Project As to keep it.",
            )

    # Export wrappers

    def btn_export_patch_clamp_stim_clicked(self) -> None:
        show_stimulus_export_dialog(
            self.project,
            "patch-clamp",
            parent=self,
            current_stim_name=self.selection.input or "",
        )

    def btn_export_light_stimulus_clicked(self) -> None:
        show_stimulus_export_dialog(
            self.project,
            "light",
            parent=self,
            current_stim_name=self.selection.input or "",
            open_stimulator_export=self._open_stimulator_export_settings,
        )

    def btn_export_numpy_clicked(self, kind: Literal["traces", "spikes"]) -> None:
        """File > Export > Traces/Spikes as NumPy array, preselecting the shown data."""
        from neuroseq.export.numpy_export_dialog import NumpyExportDialog

        current = self.selection.trace if kind == "traces" else self.selection.spike
        dialog = NumpyExportDialog(
            self.project, kind, current_name=current or "", parent=self
        )
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def apply_theme(self, theme: str) -> None:
        """Apply a light/dark/retro theme to the whole application and all plots."""
        theme = theme_module.normalize_theme(theme)
        self.logger.info(f"Applying {theme} theme")
        # Widgets below read the theme from the settings.
        self.settings.theme = theme
        theme_module.apply_app_theme(QtWidgets.QApplication.instance(), theme)
        self._apply_right_splitter_style(theme)
        icons.apply_theme(theme)
        self.project_tree.set_theme(theme)
        for widget in self.plot_widgets:
            widget.apply_theme(theme)
        self.custom_analysis_widget.apply_theme(theme)
        self.spatial_footprint_widget.apply_theme(theme)
        self.dynamic_input_controller.apply_dynamic_input_theme(theme)
        self.data_views.apply_theme(theme)
        action = getattr(self, "_theme_actions", {}).get(theme)
        if action is not None and not action.isChecked():
            action.setChecked(True)
        self.theme_changed.emit(theme)

    def _apply_right_splitter_style(self, theme: str) -> None:
        colors = {
            theme_module.LIGHT: "#b8b8b8",
            theme_module.DARK: "#555555",
            theme_module.RETRO: "#7d8b9d",
        }
        if hasattr(self, "split_stim_right"):
            color = colors.get(theme_module.normalize_theme(theme), "#b8b8b8")
            self.split_stim_right.setStyleSheet(
                f"QSplitter::handle {{ background-color: {color}; }}"
            )

    def open_llm_settings(self) -> None:
        self.open_settings("Assistant")

    def open_settings(self, page: str | None = None) -> SettingsDialog:
        """Settings…: General, Assistant and one page per kind of network."""

        def assistant() -> QtWidgets.QWidget:
            llm = LLMSettingsDialog()
            llm.setWindowFlags(QtCore.Qt.WindowType.Widget)
            llm.close_button.hide()  # the Settings dialog closes it
            llm.settings_changed.connect(notify_llm_settings_changed)
            return llm

        dialog = SettingsDialog(
            self.settings,
            apply_theme=self.apply_theme,
            assistant_page=assistant,
            parent=self,
        )
        # Plot RAM limits apply to the data shown once the dialog closes.
        dialog.finished.connect(lambda _r: self._update_data(keep_undo_history=True))
        if page is not None:
            dialog.show_page(page)
        dialog.exec()
        return dialog

    def new_project_with(self, kind: str) -> None:
        """File ▸ New project with ▸ <kind>: a blank project with one network
        of ``kind``, in a new tab."""
        project = new_project_with(kind, self)
        if project is not None:
            self.load_project(project)

    def about(self) -> None:
        QtWidgets.QMessageBox.about(
            self,
            "About NeuroSeq",
            f"<h3>NeuroSeq</h3><p>Version {__version__}</p>"
            "<p>Copyright © 2024-2026 Andrey Formozov<br>"
            f'Released under the <a href="{LICENSE_URL}">MIT License</a>.<br>'
            f'See <a href="{AUTHORS_URL}">AUTHORS</a> for the list of contributors.</p>'
            f'<p><a href="{DOCUMENTATION_URL}">Documentation</a><br>'
            f'<a href="{SOURCE_CODE_URL}">Source code</a></p>',
        )

    @staticmethod
    def open_documentation() -> None:
        QtGui.QDesktopServices.openUrl(QtCore.QUrl(DOCUMENTATION_URL))

    @staticmethod
    def open_source_code() -> None:
        QtGui.QDesktopServices.openUrl(QtCore.QUrl(SOURCE_CODE_URL))

    def _add_stim_array_ops_button_to_data_toolbar(self) -> None:
        """Add a single dropdown button for the stim array lifecycle actions.

        Create/Edit/Delete/Clear stim array, Trim to Mapped Neurons, and
        Pad/Trim/Loop stim array used to be eight separate buttons on the
        stim editor's left toolbar (issue #535). They now live in one
        dropdown next to the stim array combobox instead, reusing the
        StimEditor QActions directly rather than duplicating them, so state
        like Trim to Mapped Neurons' enabled/disabled status stays in sync
        automatically no matter which menu shows it.
        """
        self.btn_stim_array_ops = QtWidgets.QToolButton(self.toolbar_data)
        self.btn_stim_array_ops.setToolTip("Input array operations")
        icons.set_widget_icon(self.btn_stim_array_ops, "mdi6.text-box-multiple-outline")
        self.btn_stim_array_ops.setToolButtonStyle(
            QtCore.Qt.ToolButtonStyle.ToolButtonIconOnly
        )
        self.btn_stim_array_ops.setPopupMode(
            QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup
        )
        self.stim_array_ops_menu = QtWidgets.QMenu(self.btn_stim_array_ops)
        self.stim_array_ops_menu.addAction(self.stim_editor.action_create_stim_array)
        self.stim_array_ops_menu.addAction(self.stim_editor.action_edit_stim_array)
        self.stim_array_ops_menu.addAction(self.stim_editor.action_delete_stim_array)
        self.stim_array_ops_menu.addAction(self.stim_editor.action_clear_stim_array)
        self.stim_array_ops_menu.addSeparator()
        self.stim_array_ops_menu.addAction(
            self.stim_editor.action_trim_to_mapped_neurons
        )
        self.stim_array_ops_menu.addSeparator()
        self.stim_array_ops_menu.addAction(self.stim_editor.action_pad_stim_array)
        self.stim_array_ops_menu.addAction(self.stim_editor.action_trim_stim_array)
        self.stim_array_ops_menu.addAction(self.stim_editor.action_loop_stim_array)
        self.btn_stim_array_ops.setMenu(self.stim_array_ops_menu)
        self.toolbar_data.insertWidget(
            self._stim_array_ops_anchor_action, self.btn_stim_array_ops
        )

    def _create_progressbar(self) -> None:
        self.progress_dialog = ToolbarProgressWidget(self.toolbar_view)
        self.toolbar_view.addSeparator()
        action = self.toolbar_view.addWidget(self.progress_dialog)
        assert action is not None
        self.progress_dialog.set_toolbar_action(action)

    def _set_project_tree_visible(self, toggled: bool) -> None:
        self._set_widget_visible(self.project_tree, toggled)
        self.project_tree.remember_visible(toggled)

    def _set_widget_visible(self, widget: QtWidgets.QWidget, toggled: bool) -> None:
        if toggled:
            # Showing a panel that's currently only visible as a plain
            # (non-copy) detached window should bring it back into the
            # dock, not leave both visible - close the floating window
            # rather than leaving it stranded alongside the redocked panel.
            detached_window = self._plain_detached_windows.pop(widget, None)
            if detached_window is not None:
                detached_window.close()
        if widget is self.spatial_footprint_widget:
            toggled = toggled and self._selected_network_has_fov()
        widget.setVisible(toggled)
        if toggled and widget is self.data_widget:
            self.set_data(self.selection.any_data or "")

    def show_image_acquisition(self) -> None:
        """Open the imager's controls (its status-bar popover)."""
        imager = self.imager_tool()
        if imager is not None and imager.connection_kind:
            self.device_status.show_device(imager.connection_kind)

    def _network_panel_context(self) -> NetworkPanelContext:
        return NetworkPanelContext(
            devices=self.devices,
            selection=self.selection,
            refresh=lambda: self.update_project(
                self.project, preserve_dynamic_input=True
            ),
            edit_network=self.edit_network,
            store_checkpoint=self.run_controller.store_checkpoint,
            restore_checkpoint=self.run_controller.restore_checkpoint,
            tools={kind: tool.tool for kind, tool in self.substrate_tools.items()},
            segment=self.btn_import_segmentation_clicked,
            select_video=self.biological_network_views.select_video,
            show_device=self.device_status.show_device,
            open_export_settings=self._open_stimulator_export_settings,
        )

    def _auto_show_widget(self, widget: QtWidgets.QWidget) -> None:
        if (
            widget
            in (
                self.spatial_footprint_widget,
                self.calcium_video_widget,
            )
            and not self._selected_network_has_fov()
        ):
            # Imaging data just arrived: select the network holding it, whose
            # field of view the imaging views show.
            network = imaging_ops().current_network(self.project)
            if network is not None:
                self.selection.set_network_id(network.id)
        if widget is self.heatmap_widget:
            self.network_structure_view.show_connectivity()
        if widget is self.calcium_video_widget:
            self.spatial_footprint_widget.tabs.setCurrentWidget(widget)
        elif widget is self.spatial_footprint_widget:
            self.spatial_footprint_widget.tabs.setCurrentIndex(0)
        action = getattr(self, "_view_actions", {}).get(widget)
        if action is not None and not action.isChecked():
            action.trigger()

    def _install_detach_context_menus(self) -> None:
        for source, targets in {
            self.data_widget: (
                self.data_widget,
                self.data_widget.stacked_widget,
                self.data_widget.heatmap_widget,
                self.data_widget.heatmap_widget.widget,
            ),
            self.heatmap_widget: (self.heatmap_widget, self.heatmap_widget.widget),
            self.spatial_footprint_widget: (
                self.spatial_footprint_widget,
                self.spatial_footprint_widget.empty_state_widget,
                self.spatial_footprint_widget.overlay_widget,
                self.calcium_video_widget,
                self.calcium_video_widget.widget,
                self.calcium_video_widget.empty_state_widget,
                self.calcium_video_widget.missing_state_widget,
                # Deliberately excludes overlay_view/overlay_view.widget: a
                # right click there is the panel's own lasso-select gesture
                # (see SpatialFootprintWidget), not a request to detach.
            ),
            self.custom_analysis_widget: (
                self.custom_analysis_widget,
                self.custom_analysis_widget.canvas,
            ),
            self.console_widget: (self.console_widget,),
            self.chat_widget: (
                self.chat_widget,
                self.chat_widget.history_view,
            ),
        }.items():
            for target in targets:
                target.setContextMenuPolicy(
                    QtCore.Qt.ContextMenuPolicy.CustomContextMenu
                )
                target.customContextMenuRequested.connect(
                    lambda pos, s=source, t=target: self._show_detach_context_menu(
                        s,
                        t.mapToGlobal(pos),
                    )
                )

    def _show_detach_context_menu(
        self,
        widget: QtWidgets.QWidget,
        global_position: QtCore.QPoint,
    ) -> None:
        menu = QtWidgets.QMenu(widget)
        detach_action = menu.addAction("Detach panel")
        assert detach_action is not None
        detach_action.triggered.connect(
            lambda: self.detach_panel(widget, keep_original=False)
        )
        copy_action = menu.addAction("Detach copy of panel")
        assert copy_action is not None
        copy_action.triggered.connect(
            lambda: self.detach_panel(widget, keep_original=True)
        )
        menu.exec(global_position)

    def _panel_title(self, widget: QtWidgets.QWidget) -> str:
        source = self._detachable_panel_source(widget)
        action = self._view_actions.get(source)
        if action is None:
            return "Panel"
        return action.text().split(" ", 1)[-1].replace("&", "")

    def _detachable_panel_source(self, widget: QtWidgets.QWidget) -> QtWidgets.QWidget:
        if widget in (
            self.data_widget.trace_widget,
            self.data_widget.spike_widget,
            self.data_widget.heatmap_widget,
        ):
            return self.data_widget
        if widget in (
            self.calcium_video_widget,
            self.calcium_video_widget.widget,
            self.calcium_video_widget.empty_state_widget,
            self.calcium_video_widget.missing_state_widget,
        ):
            return self.spatial_footprint_widget
        return widget

    def detach_panel(self, source: QtWidgets.QWidget, *, keep_original: bool) -> None:
        source = self._detachable_panel_source(source)
        widget = build_detached_widget(self, source)
        if widget is None:
            QtWidgets.QMessageBox.information(
                self,
                "Nothing to detach",
                "This panel has nothing to show yet.",
            )
            return

        window: DetachedPanelWindow | None = None

        def _forget_window() -> None:
            if window in self._detached_panel_windows:
                self._detached_panel_windows.remove(window)
            if self._plain_detached_windows.get(source) is window:
                del self._plain_detached_windows[source]
            if (
                source is self.spatial_footprint_widget
                and isinstance(widget, SpatialFootprintWidget)
                and widget.calcium_video_widget in self.time_slider.widgets
            ):
                self.time_slider.widgets.remove(widget.calcium_video_widget)

        window = DetachedPanelWindow(
            widget,
            self._popup_title(self._panel_title(source)),
            on_close=_forget_window,
            parent=self,
        )
        if isinstance(widget, SpatialFootprintWidget):
            self.time_slider.connect_widget(widget.calcium_video_widget)
            widget.calcium_video_widget.set_time_ms(self.time_slider.t_ms)
        # A widget's own embedded "close" control (e.g. ConsoleWidget's
        # close_requested) should close the detached window it's actually
        # in, not reach back and toggle the original docked panel.
        close_requested = getattr(widget, "close_requested", None)
        if close_requested is not None:
            close_requested.connect(window.close)
        self._detached_panel_windows.append(window)
        window.show()
        if not keep_original:
            self._plain_detached_windows[source] = window
            action = self._view_actions.get(source)
            if action is not None and action.isChecked():
                action.trigger()

    def _copy_stim_overlay_setting(
        self, source: TraceWidget, target: TraceWidget
    ) -> None:
        """A detached trace view starts with its source's input overlay
        setting, then toggles on its own (context menu)."""
        target.set_stim_overlay_data(self._delivered_overlay())
        target.set_stim_overlay_enabled(source.stim_overlay_enabled)

    def _background_job_busy(self) -> bool:
        job = getattr(self, "_background_job", None)
        return job is not None and job.busy

    def refresh_plugin_actions(self) -> None:
        """Show and enable the plugins' menu and toolbar entries as their
        ``visible`` / ``enabled`` say (see PluginAction)."""
        busy = self._background_job_busy()
        for action, qaction in getattr(self, "plugin_qactions", ()):
            try:
                visible = action.visible is None or bool(action.visible(self))
                enabled = action.enabled is None or bool(action.enabled(self))
            except Exception:
                self.logger.exception(f"Plugin action {action.label!r} failed")
                visible, enabled = True, False
            qaction.setVisible(visible)
            qaction.setEnabled(enabled and not (action.idle_only and busy))

    def run_progress_task(
        self,
        title: str,
        label: str,
        run_fn: Callable[..., Any],
        kwargs: dict,
        on_finished: Callable[[Any], None],
    ) -> bool:
        """Run ``run_fn(progress=..., **kwargs)`` on the background job with a
        cancellable progress dialog (for plugins' long tasks). ``on_finished``
        gets the result; cancelling and failures are reported under
        ``title``. False when another background job is running."""
        if self._background_job.busy:
            QtWidgets.QMessageBox.warning(
                self, title, "Another background operation is already in progress."
            )
            return False
        cancel_event = threading.Event()
        self._prepare_background_job(label, cancellable=True)

        def progress(fraction: float) -> None:
            clamped = max(0.0, min(1.0, float(fraction)))
            self.progress_dialog.setValue(int(round(clamped * 100)))

        def finished(result: Any) -> None:
            self._teardown_background_job()
            self.progress_dialog.setValue(100)
            self.progress_dialog.reset()
            on_finished(result)

        def cancelled() -> None:
            self._teardown_background_job()
            self.progress_dialog.reset()
            QtWidgets.QMessageBox.information(self, title, f"{title}: cancelled.")

        def failed(message: str) -> None:
            self._teardown_background_job()
            self.progress_dialog.reset()
            self.logger.error(f"{title} failed: {message}")
            QtWidgets.QMessageBox.critical(self, title, f"{title} failed: {message}")

        self._background_job.start(
            ProgressWorker(run_fn=run_fn, kwargs=kwargs, cancel_event=cancel_event),
            on_progress=progress,
            on_finished=finished,
            on_failed=failed,
            on_cancelled=cancelled,
            cancel=cancel_event.set,
        )
        return True

    def _prepare_background_job(
        self, label: str, cancellable: bool, *, block_io: bool = False
    ) -> None:
        self._background_job_label = label
        self.progress_dialog.setLabelText(label)
        self.progress_dialog.setRange(0, 100)
        self.progress_dialog.setAutoClose(False)
        self.progress_dialog.setAutoReset(False)
        self.progress_dialog.setMinimumDuration(0)
        self.progress_dialog.setValue(0)
        if cancellable:
            self.progress_dialog.setCancelButtonText("Cancel")
            self.progress_dialog.canceled.connect(self._cancel_background_job)
        else:
            self.progress_dialog.setCancelButton(None)
        self.progress_dialog.setWindowModality(QtCore.Qt.WindowModality.NonModal)
        self.progress_dialog.show()
        self.progress_dialog.raise_()
        self.setCursor(QtCore.Qt.CursorShape.WaitCursor)
        if block_io:
            self._set_io_actions_enabled(False)
        else:
            self._set_simulation_actions_enabled(False)
        for action, qaction in getattr(self, "plugin_qactions", ()):
            if action.idle_only:
                qaction.setEnabled(False)

    #: How often the user cancelled a running job (Stop or Cancel); a run on
    #: several networks stops when it changes.
    cancel_count = 0

    def _cancel_background_job(self) -> None:
        if not self._background_job.busy or not self._background_job.cancellable:
            return
        self.cancel_count += 1
        self._background_job.cancel()
        self.progress_dialog.setLabelText("Cancelling...")
        self.progress_dialog.setRange(0, 0)
        self.progress_dialog.setCancelButton(None)
        self.progress_dialog.show()

    def _teardown_background_job(self) -> None:
        SimulationGuard.release(self)
        self.unsetCursor()
        self.progress_dialog.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        self.progress_dialog.setAutoClose(True)
        self.progress_dialog.setAutoReset(True)
        self.progress_dialog.setMinimumDuration(10)
        with contextlib.suppress(TypeError, RuntimeError):
            self.progress_dialog.canceled.disconnect()
        self.progress_dialog.setCancelButton(None)
        self.progress_dialog.reset()
        self._set_io_actions_enabled(True)
        self.refresh_plugin_actions()

    @staticmethod
    def _dropped_paths(
        event: QtGui.QDropEvent | QtGui.QDragEnterEvent,
    ) -> list[pathlib.Path]:
        mime = event.mimeData()
        if mime is None or not mime.hasUrls():
            return []
        return [
            pathlib.Path(url.toLocalFile()) for url in mime.urls() if url.isLocalFile()
        ]

    def dragEnterEvent(self, event: QtGui.QDragEnterEvent | None) -> None:
        if event is None:
            return
        if self._dropped_paths(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event: QtGui.QDragMoveEvent | None) -> None:
        if event is not None:
            event.acceptProposedAction()

    def dropEvent(self, event: QtGui.QDropEvent | None) -> None:
        if event is None:
            return
        paths = self._dropped_paths(event)
        if not paths:
            event.ignore()
            return
        event.acceptProposedAction()
        target = self._drop_target(event.position().toPoint())
        # After the drop returns, so the file explorer is not left waiting
        # while an import dialog is open.
        QtCore.QTimer.singleShot(0, lambda: self.import_dropped_files(paths, target))

    def _drop_target(self, pos: QtCore.QPoint) -> str | None:
        """The kind of panel under ``pos``: "segmentation", "imaging",
        "input", "traces", or None elsewhere."""
        widget = self.childAt(pos)
        while widget is not None:
            if widget is self.spatial_footprint_widget:
                return (
                    "imaging"
                    if self.spatial_footprint_widget.tabs.currentIndex() == 1
                    else "segmentation"
                )
            if widget is self.stim_editor:
                return "input"
            if widget in (self.trace_widget, self.spike_widget, self.data_widget):
                return "traces"
            widget = widget.parentWidget()
        return None

    def import_dropped_files(
        self, paths: list[pathlib.Path], target: str | None = None
    ) -> None:
        """Import files dropped onto the window (issue #597), choosing the
        import from each file's type and, where a type fits several, from the
        panel it was dropped on (``target``, see _drop_target). Each import
        opens its usual dialog with the file already loaded, so the data can
        be named and checked before it is added."""
        images = [p for p in paths if p.suffix.lower() in DROP_IMAGE_SUFFIXES]
        file_actions = {
            suffix: action
            for action in plugin_actions()
            for suffix in action.file_suffixes
        }
        unsupported = []
        unavailable: list[str] = []
        for path in paths:
            suffix = path.suffix.lower()
            if suffix == ".nseq":
                self.load_project(path)
            elif suffix in file_actions:
                why_not = self._plugin_action_unavailable(file_actions[suffix])
                if why_not:
                    unavailable.append(f"{path.name}: {why_not}")
                else:
                    file_actions[suffix].run(self, path=path)
            elif suffix in {".ibw", ".pxp", ".csv", ".txt"}:
                if target == "input":
                    self.btn_import_patch_clamp_input_clicked(path=path)
                else:
                    self.btn_import_patch_clamp_output_clicked(path=path)
            elif suffix not in DROP_IMAGE_SUFFIXES:
                unsupported.append(path.name)
        if images:
            self._import_dropped_images(images, target)
        if unsupported:
            QtWidgets.QMessageBox.information(
                self,
                "Cannot import these files",
                "NeuroSeq does not know how to import:\n"
                + "\n".join(unsupported)
                + "\n\nDrop projects (.nseq), "
                + "".join(
                    f"{a.file_description}, "
                    for a in plugin_actions()
                    if a.file_description
                )
                + "patch-clamp waves (.ibw, .pxp, .csv, .txt), or imaging data "
                "(TIFF, PNG, GIF, movies).",
            )
        if unavailable:
            QtWidgets.QMessageBox.information(
                self, "Cannot import these files now", "\n".join(unavailable)
            )

    def _plugin_action_unavailable(self, action: PluginAction) -> str | None:
        """Why ``action`` cannot run now (as its menu entry would be hidden
        or disabled), or None."""
        try:
            if action.visible is not None and not action.visible(self):
                return f"{action.label} is not available for this project."
            if action.enabled is not None and not action.enabled(self):
                return f"{action.label} is not available right now."
        except Exception:
            self.logger.exception(f"Plugin action {action.label!r} failed")
            return f"{action.label} failed."
        if action.idle_only and self._background_job_busy():
            return f"{action.label} waits until the running operation finishes."
        return None

    def _import_dropped_images(
        self, paths: list[pathlib.Path], target: str | None
    ) -> None:
        segmentable = [
            p for p in paths if p.suffix.lower() in {".tif", ".tiff", ".png"}
        ]
        tiffs = [p for p in paths if p.suffix.lower() in {".tif", ".tiff"}]
        movies = [p for p in paths if p.suffix.lower() != ".png"]
        choices = {
            DROP_SEGMENT: bool(segmentable),
            DROP_TRACES: bool(tiffs),
            DROP_VIDEO: bool(movies),
        }
        action = {
            "segmentation": DROP_SEGMENT,
            "traces": DROP_TRACES,
            "imaging": DROP_VIDEO,
        }.get(target or "")
        if action is None or not choices[action]:
            options = [name for name, possible in choices.items() if possible]
            if not options:
                return
            action, ok = QtWidgets.QInputDialog.getItem(
                self,
                "Import imaging data",
                f"What should NeuroSeq do with {paths[0].name}"
                + (f" and {len(paths) - 1} more" if len(paths) > 1 else "")
                + "?",
                options,
                0,
                False,
            )
            if not ok:
                return
        if action == DROP_SEGMENT:
            # The usual dialog with the file waiting, so its model and
            # brightness options apply (issue #658).
            self.btn_import_segmentation_clicked(prefill=segmentable[0])
        elif action == DROP_TRACES:
            self.btn_import_tif_clicked(paths=tiffs)
        else:
            self._on_calcium_video_import_requested(paths=movies)

    def close_blockers(self) -> list[str]:
        """Describe work that must finish before this workspace can close.

        Non-destructive: nothing is cancelled or stopped. Cancellable
        background jobs are not blockers; closing cancels them.
        """
        blockers = []
        for tool in (*self.device_tools.values(), *self.substrate_tools.values()):
            reason = tool.busy_reason()
            if reason:
                blockers.append(reason)
        if self._background_job.busy and not self._background_job.cancellable:
            label = self._background_job_label.rstrip(".…") or "A background task"
            blockers.append(
                f"{label} is running and cannot be cancelled. Wait for it to finish."
            )
        return blockers

    def stop_background_job(self) -> bool:
        """Stop remaining work synchronously before this workspace is disposed.

        Callers first pass the close gate (see ``WorkspaceCloseGate``), so a
        background job normally is no longer running here.
        """
        for chat in self.findChildren(ChatWidget):
            if not chat.stop_worker():
                QtWidgets.QMessageBox.warning(
                    self,
                    "Close",
                    "The chat is still stopping; this project stays open. "
                    "Try again in a moment.",
                )
                return False
        if not self._background_job.busy:
            return True
        self._cancel_background_job()
        if not self._background_job.stop(timeout_ms=CLOSE_JOB_TIMEOUT_MS):
            QtWidgets.QMessageBox.warning(
                self,
                "Close",
                "A background job is still stopping; this project stays open. "
                "Try again once it has finished.",
            )
            return False
        self._teardown_background_job()
        return True

    def dispose(self) -> None:
        """Release resources after background jobs have stopped."""
        if self._disposed:
            return
        self._disposed = True
        SimulationGuard.release(self)
        if self._unsubscribe_project_history is not None:
            self._unsubscribe_project_history()
            self._unsubscribe_project_history = None
        if self._unsubscribe_run_stored is not None:
            self._unsubscribe_run_stored()
            self._unsubscribe_run_stored = None
        if self._unsubscribe_block_submitted is not None:
            self._unsubscribe_block_submitted()
            self._unsubscribe_block_submitted = None
        self.stim_editor.disconnect_history()
        self.set_active(False)
        for tool in (*self.device_tools.values(), *self.substrate_tools.values()):
            tool.shutdown()
        if self._owns_devices:
            self.devices.shutdown()
        self.time_slider.close()
        for widget in self.plot_widgets:
            widget.close()
        self.spatial_footprint_widget.close()
        for analysis_window in self.findChildren(CustomAnalysisWindow):
            analysis_window.close()
        for detached_window in self.findChildren(DetachedPanelWindow):
            detached_window.close()
        self.static_input_controller.discard_dialog()
        self.dynamic_input_controller.discard_dynamic_input_dialogs()
        if self._llm_settings_dialog is not None:
            self._llm_settings_dialog.close()

    def closeEvent(self, event):
        if self._disposed:
            super().closeEvent(event)
            return
        if not self._close_gate.ready([self], "Close NeuroSeq", self.close):
            self._close_confirmed = False
            event.ignore()
            return
        if not self._close_confirmed and not self._prompt_save_before_close():
            event.ignore()
            return
        if not self.stop_background_job():
            self._close_confirmed = False
            event.ignore()
            return
        self.dispose()
        super().closeEvent(event)


def _networks_title(project: Project) -> str:
    """What the networks suggest as a window and tab title (their
    substrate GUI's ``title_hint``, e.g. a simulator model's name), or ""."""
    for network in project.networks.values():
        gui = substrate_gui_of(network)
        hint = str(gui.title_hint(network) or "") if gui and gui.title_hint else ""
        if hint:
            return hint
    return ""
