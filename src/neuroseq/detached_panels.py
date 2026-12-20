"""Fresh copies of the workspace's panels for "Detach (copy of) panel".

Each builder makes a new widget showing what the docked panel shows, wired
to the same workspace state (selection, controllers, shared states).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtWidgets

from neuroseq.console_widget import ConsoleWidget
from neuroseq.core.substrates import imaging_ops
from neuroseq.llm.chat_widget import ChatWidget
from neuroseq.visualization.custom_analysis_widget import CustomAnalysisWidget
from neuroseq.visualization.data_widget import DataWidget
from neuroseq.visualization.heatmap_widget import HeatmapWidget
from neuroseq.visualization.spatial_footprint_widget import SpatialFootprintWidget
from neuroseq.visualization.spike_widget import SpikeWidget
from neuroseq.visualization.trace_widget import TraceWidget
from neuroseq.visualization_support.constrained_pan_zoom_controller import (
    ConstrainedPanZoomController,
)

if TYPE_CHECKING:
    from neuroseq.project_workspace import ProjectWorkspace


def build_detached_widget(
    ws: ProjectWorkspace,
    source: QtWidgets.QWidget,
) -> QtWidgets.QWidget | None:
    source = ws._detachable_panel_source(source)
    if source is ws.trace_widget:
        return build_fresh_trace_widget(ws)
    if source is ws.spike_widget:
        return build_fresh_spike_widget(ws)
    if source is ws.data_widget:
        return build_fresh_data_widget(ws)
    if source is ws.heatmap_widget:
        return build_fresh_heatmap_widget(ws)
    if source is ws.spatial_footprint_widget:
        return build_fresh_spatial_footprint_widget(ws)
    if source is ws.custom_analysis_widget:
        return build_fresh_custom_analysis_widget(ws)
    if source is ws.console_widget:
        return build_fresh_console_widget(ws)
    if source is ws.chat_widget:
        return build_fresh_chat_widget(ws)
    return None


def build_fresh_trace_widget(ws: ProjectWorkspace) -> TraceWidget:
    widget = TraceWidget(
        ConstrainedPanZoomController(),
        parent=None,
        default_controller=ws.controller,
        show_axis_link_controls=True,
        state=ws._trace_state,
    )
    widget.set_limits(*ws._plot_limits())
    widget.custom_analysis_requested.connect(ws._custom_analysis)
    widget.neuron_hovered.connect(ws._spatial_footprint_state.set_hovered_stim_id)
    widget.compare_traces_requested.connect(ws._compare_traces)
    ws._copy_stim_overlay_setting(ws.trace_widget, widget)
    return widget


def build_fresh_spike_widget(ws: ProjectWorkspace) -> SpikeWidget:
    widget = SpikeWidget(
        ConstrainedPanZoomController(),
        parent=None,
        default_controller=ws.controller,
        show_axis_link_controls=True,
    )
    # Before set_data(): the row count includes silent neurons up to the limit.
    widget.set_limits(*ws._plot_limits())
    widget.set_data(ws.selection.data(ws.project, "spike"))
    widget.custom_analysis_requested.connect(ws._custom_analysis)
    return widget


def build_fresh_data_widget(ws: ProjectWorkspace) -> DataWidget:
    widget = DataWidget(ws.controller, parent=None)
    widget.set_limits(*ws._plot_limits())
    widget.set_data(ws.selection.data(ws.project, "any_data"))
    widget.trace_widget.custom_analysis_requested.connect(ws._custom_analysis)
    widget.trace_widget.compare_traces_requested.connect(ws._compare_traces)
    widget.spike_widget.custom_analysis_requested.connect(ws._custom_analysis)
    ws._copy_stim_overlay_setting(ws.data_widget.trace_widget, widget.trace_widget)
    return widget


def build_fresh_heatmap_widget(ws: ProjectWorkspace) -> HeatmapWidget:
    widget = HeatmapWidget(parent=None)
    widget.set_data(ws.selection.data(ws.project, "synapse"))
    return widget


def build_fresh_spatial_footprint_widget(
    ws: ProjectWorkspace,
) -> SpatialFootprintWidget:
    widget = SpatialFootprintWidget(parent=None, state=ws._spatial_footprint_state)
    widget.import_requested.connect(ws.btn_import_segmentation_clicked)
    widget.neuron_focus_requested.connect(ws._focus_traces_on_neuron)
    widget.calcium_video_widget.import_requested.connect(
        ws._on_calcium_video_import_requested
    )
    widget.calcium_video_widget.remove_requested.connect(
        ws.biological_network_views.remove_video
    )
    widget.calcium_video_widget.locate_requested.connect(
        ws.biological_network_views.locate_video
    )
    widget.calcium_video_widget.channels_changed.connect(
        ws.biological_network_views.set_channels
    )
    if imaging_ops() is None:
        widget.calcium_video_widget.set_stim_arrays(ws.project.stim_arrays)
        return widget
    widget.calcium_video_widget.set_cell_segmentation(
        imaging_ops().biological_network_state(ws.project).cell_segmentation
    )
    widget.calcium_video_widget.set_stim_arrays(ws.project.stim_arrays)
    widget.calcium_video_widget.set_video_paths(
        imaging_ops().calcium_video_paths(ws.project),
        imaging_ops().calcium_video_fps(ws.project),
        recording_index=imaging_ops().calcium_recording_index(ws.project),
        channel=ws._recorded_imaging_channel(
            imaging_ops().calcium_recording_index(ws.project),
            ws.selected_imaging_channel(),
        ),
        channels=imaging_ops().calcium_video_channels(ws.project)[0],
        shown_channel=imaging_ops().calcium_video_channels(ws.project)[1],
        warn_if_missing_segmentation=False,
    )
    return widget


def build_fresh_custom_analysis_widget(
    ws: ProjectWorkspace,
) -> CustomAnalysisWidget | None:
    if ws._last_custom_analysis is None:
        return None
    widget = CustomAnalysisWidget(parent=None)
    data, analysis_type, neuron_slice, time_slice = ws._last_custom_analysis
    widget.set_data(data, analysis_type, neuron_slice, time_slice)
    return widget


def build_fresh_console_widget(ws: ProjectWorkspace) -> ConsoleWidget:
    widget = ConsoleWidget(parent=None)
    widget.set_project(ws.project)
    widget.output.setPlainText(ws.console_widget.output.toPlainText())
    widget.input.history = list(ws.console_widget.input.history)
    widget.console_command_entered.connect(ws._update_data)
    # close_requested is wired generically in detach_panel() to close
    # this widget's own detached window, not the original docked panel.
    return widget


def build_fresh_chat_widget(ws: ProjectWorkspace) -> ChatWidget:
    widget = ChatWidget(parent=None)
    widget.set_project(ws.project)
    widget.copy_conversation_from(ws.chat_widget)
    widget.request_settings_dialog.connect(ws.open_llm_settings)
    widget.set_busy_check(ws._background_job_busy)
    return widget
