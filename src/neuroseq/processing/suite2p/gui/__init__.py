"""Qt contributions of the Suite2p plugin: Import ▸ Output ▸ Calcium
Imaging (Suite2p outputs)."""

from __future__ import annotations

from typing import Any

from neuroseq.network_gui_registry import PluginAction


def import_outputs(workspace: Any, path: Any = None) -> None:
    """Import traces/spikes of a Suite2p output folder (or CSV files) into
    the slice the user picks, mapped through its segmentation."""
    from qtpy import QtWidgets

    from neuroseq.core.substrates import imaging_ops
    from neuroseq.data import Experiment
    from neuroseq.processing.suite2p.gui.import_dialog import Suite2pImportDialog
    from neuroseq.segmentation import resolve_stimulus_to_roi

    if not workspace.slice_views.choose_slice_for_import("this recording"):
        return
    dialog = Suite2pImportDialog(
        workspace,
        stimulus_to_roi=resolve_stimulus_to_roi(
            imaging_ops().slice_state(workspace.project).cell_segmentation
        ),
        import_folders=workspace.import_folders,
    )
    if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
        workspace._append_experimental_data(
            Experiment(
                dialog.experiment_name,
                dialog.experiment_duration,
                [],
                dialog.imported_data,
            )
        )


ACTIONS = (
    PluginAction(
        "import_output",
        "Calcium Imaging (&Suite2p outputs)",
        import_outputs,
        icon="mdi.waves",
    ),
)
