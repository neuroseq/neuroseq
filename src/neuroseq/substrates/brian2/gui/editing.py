"""Editing a project's Brian2 model (Network ▸ Edit…, Ctrl+E)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtWidgets

from neuroseq.substrates.brian2.adapter import add_brian2_network
from neuroseq.substrates.brian2.model import B2Model
from neuroseq.substrates.brian2.model_editor import ModelEditorDialog

if TYPE_CHECKING:
    from neuroseq.project import Project
    from neuroseq.substrates.brian2.adapter import Brian2Network


def edit_brian2_model(
    network: Brian2Network | None, project: Project, parent: QtWidgets.QWidget
) -> bool:
    """Open the model editor on ``network`` (None: an empty model that becomes
    the project's Brian2 network). Keeps the input arrays in step with the
    neuron count. True when the model changed."""
    # Without a Brian2 network the editor starts from an empty model.
    model = network.model if network is not None else B2Model()
    old_neuron_count = model.get_defined_neuron_count()
    dialog = ModelEditorDialog(model, parent=parent, project=project)
    if not dialog.exec():
        return False
    project.mark_dirty()
    if network is not None:
        network.replace_model(dialog.b2model)
        # The edited model's runs go into a new data group (the earlier one
        # keeps the old model's results).
        project.start_new_session(network.id)
    else:
        add_brian2_network(project, model=dialog.b2model)
    # Keep the stim arrays in step with the (possibly changed) neuron count:
    # grow to cover more neurons, or trim back when the count is reduced.
    # Grow-only on increase/unchanged edits so a deliberately wider stim
    # (e.g. from Cellpose) isn't lost.
    new_neuron_count = dialog.b2model.get_defined_neuron_count()
    if 0 < new_neuron_count < old_neuron_count:
        project.resize_stim_arrays_to_neuron_count(new_neuron_count)
    else:
        project.pad_stim_arrays_to_neuron_count(new_neuron_count)
    return True
