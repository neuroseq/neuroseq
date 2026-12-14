"""Qt contributions of the ScanImage device plugin: the device
(status-bar indicator) and its tool of each project tab, the acquisition
controller with the ScanImage controls."""

from __future__ import annotations

from typing import Any

from neuroseq.network_gui_registry import ExternalConnection
from neuroseq.network_gui_registry import WorkspaceTool


def _create(parent: Any) -> Any:
    from neuroseq.devices.scanimage.connection import ScanImageConnection

    return ScanImageConnection(parent)


def _tool(context: Any) -> WorkspaceTool:
    """This tab's acquisition controller: its ``controls`` are the device's
    popover, and it records the stimulator's blocks (``acquisition``)."""
    from neuroseq.devices.scanimage.gui.acquisition import (
        WorkspaceAcquisitionController,
    )

    controller = WorkspaceAcquisitionController(
        context.devices.connection("scanimage"),
        context.settings,
        project=context.project,
        current_stim=context.current_stim,
        stimulator_record=context.stimulator_record,
        video_widgets=context.video_widgets,
        parent=context.parent,
    )
    return WorkspaceTool(
        controller,
        connection_kind="scanimage",
        connection_widget=controller.controls,
        set_project=controller.set_project,
        busy_reason=lambda: controller.busy_reason,
        shutdown=controller.shutdown,
        acquisition=controller,
        imaging_channel=lambda: int(controller.controls.channel_spin.value()),
        recorded_imaging_channel=controller.recorded_imaging_channel,
        recording_added=controller.recording_added,
        block_recorded=controller.block_recorded,
        block_extraction_progress=controller.block_extraction_progress,
        block_extraction_ended=controller.block_extraction_ended,
        fov_ready=controller.fov_ready,
    )


DEVICE_GUI = ExternalConnection(
    "scanimage",
    "ScanImage (imaging)",
    "ScanImage",
    _create,
    lambda connection: bool(getattr(connection, "connected", False)),
    lambda connection: (connection.connected_changed,),
    workspace_tool=_tool,
)
