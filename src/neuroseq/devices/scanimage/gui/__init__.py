"""Qt contributions of the ScanImage device plugin: the device
(status-bar indicator) and its tool of each project tab, the acquisition
controller with the ScanImage controls."""

from __future__ import annotations

from typing import Any

from neuroseq.network_gui_registry import LabDevice


def _create(parent: Any) -> Any:
    from neuroseq.devices.scanimage.connection import ScanImageConnection

    return ScanImageConnection(parent)


def _tool(context: Any) -> Any:
    """This tab's acquisition controller (its ``controls`` are the device's
    popover; it records the stimulator's blocks as ``acquisition``)."""
    from neuroseq.devices.scanimage.gui.acquisition import (
        WorkspaceAcquisitionController,
    )

    return WorkspaceAcquisitionController(
        context.devices.connection("scanimage"),
        context.settings,
        project=context.project,
        current_stim=context.current_stim,
        stimulator_record=context.stimulator_record,
        video_widgets=context.video_widgets,
        parent=context.parent,
    )


DEVICE_GUI = LabDevice(
    "scanimage",
    "ScanImage (imaging)",
    "ScanImage",
    _create,
    lambda connection: bool(getattr(connection, "connected", False)),
    lambda connection: (connection.connected_changed,),
    workspace_tool=_tool,
)
