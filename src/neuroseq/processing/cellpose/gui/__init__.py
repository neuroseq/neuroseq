"""Qt contributions of the Cellpose plugin (PROCESSING_GUI): its
segmentation import dialog, launching the Cellpose GUI and Tools ▸ Open
Cellpose."""

from __future__ import annotations

from typing import Any

from neuroseq.network_gui_registry import PluginAction
from neuroseq.network_gui_registry import ProcessingGui


def import_segmentation(
    parent: Any,
    *,
    existing: Any = None,
    delete_handler: Any = None,
    import_folders: Any = None,
    segment: Any = None,
    auto_brightness: bool = False,
    prefill: Any = None,
) -> Any:
    """Run the Cellpose import dialog; the Segmentation it produced, or None
    when cancelled. ``segment``: segment that image right away (after
    automatic brightness/contrast if ``auto_brightness``); ``prefill``: the
    image waits there to be segmented with the options the user picks."""
    from qtpy import QtCore
    from qtpy import QtWidgets

    from neuroseq.processing.cellpose.gui.import_dialog import CellposeImportDialog

    dialog = CellposeImportDialog(
        parent,
        existing_data=existing,
        delete_handler=delete_handler,
        import_folders=import_folders,
    )
    if prefill is not None:
        dialog.prefill_segmentation_file(str(prefill))
    if segment is not None:
        # Once the dialog is shown, so it is there while Cellpose runs.
        QtCore.QTimer.singleShot(
            0,
            lambda: dialog.segment_file(str(segment), auto_brightness=auto_brightness),
        )
    if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return dialog.get_imported_data()


def launch_tool(parent: Any) -> None:
    """Start the Cellpose GUI (e.g. to segment a projection by hand)."""
    from neuroseq.processing.cellpose.gui.launch import launch_cellpose

    launch_cellpose(parent)


def _open_cellpose(workspace: Any) -> None:
    from neuroseq.processing.cellpose.gui.launch import launch_cellpose

    launch_cellpose(workspace)


PROCESSING_GUI = ProcessingGui(
    actions=(
        PluginAction(
            "tools", "Open &Cellpose", _open_cellpose, icon="mdi6.dots-hexagon"
        ),
    ),
    import_segmentation=import_segmentation,
    launch_tool=launch_tool,
)
