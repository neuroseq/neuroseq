"""Qt contributions of the Suite2p plugin (PROCESSING_GUI): Import ▸
Output ▸ Calcium Imaging (Suite2p outputs) and the raw imaging stack
import."""

from __future__ import annotations

from typing import Any

from neuroseq.network_gui_registry import PluginAction
from neuroseq.network_gui_registry import ProcessingGui


def import_outputs(workspace: Any, path: Any = None) -> None:
    """Import traces/spikes of a Suite2p output folder (or CSV files) into
    the biological network the user picks, mapped through its segmentation."""
    from qtpy import QtWidgets

    from neuroseq.core.substrates import imaging_ops
    from neuroseq.data import Experiment
    from neuroseq.processing.suite2p.gui.import_dialog import Suite2pImportDialog
    from neuroseq.segmentation import resolve_stimulus_to_roi

    if not workspace.biological_network_views.choose_biological_network_for_import(
        "this recording"
    ):
        return
    dialog = Suite2pImportDialog(
        workspace,
        stimulus_to_roi=resolve_stimulus_to_roi(
            imaging_ops().biological_network_state(workspace.project).cell_segmentation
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


def raw_movie_dialog(
    parent: Any,
    *,
    segmentation: Any = None,
    stim_arrays: Any = None,
    import_folders: Any = None,
    paths: Any = None,
    segmenter: Any = None,
) -> Any:
    """The dialog importing raw imaging stacks (TIFFs) with this pipeline.
    Its results (experiment_name, experiment_duration, imported_data,
    imported_tif_paths, imported_fps, imported_channels,
    imported_functional_channel, new_segmentation, batch_imports) are what
    the workspace adds to the project. ``segmenter``: the target network's
    segmenter (None: the default one)."""
    from neuroseq.processing.suite2p.gui.tif_dialog import TifImportDialog

    dialog = TifImportDialog(
        parent,
        cellpose_import=segmentation,
        stim_arrays=stim_arrays,
        import_folders=import_folders,
        segmenter=segmenter,
    )
    if paths:
        dialog.add_tif_paths(paths)
    return dialog


PROCESSING_GUI = ProcessingGui(
    actions=(
        PluginAction(
            "import_output",
            "Calcium Imaging (&Suite2p outputs)",
            import_outputs,
            icon="mdi.waves",
        ),
    ),
    raw_movie_dialog=raw_movie_dialog,
)
