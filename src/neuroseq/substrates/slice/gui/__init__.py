"""Qt contributions of the slice substrate (see network_gui_registry)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtWidgets

from neuroseq.network_gui_registry import SubstrateGui

if TYPE_CHECKING:
    from neuroseq.core.network import NeuralNetwork
    from neuroseq.project import Project


def _add(project: Project, parent: QtWidgets.QWidget) -> NeuralNetwork | None:
    from neuroseq.data_names import unique_name
    from neuroseq.gui_settings import GuiSettings
    from neuroseq.substrates.slice.adapter import DEFAULT_NAME
    from neuroseq.substrates.slice.adapter import HANDOFF
    from neuroseq.substrates.slice.adapter import KIND
    from neuroseq.substrates.slice.adapter import SliceNetwork

    name, ok = QtWidgets.QInputDialog.getText(
        parent,
        "Add slice network",
        "Name of the slice field of view (one slice, one field of view):",
        text=unique_name(DEFAULT_NAME, (n.name for n in project.networks.values())),
    )
    if not ok or not name.strip():
        return None
    network = project.new_network(KIND, name=name.strip())
    assert isinstance(network, SliceNetwork)
    # The mode new slice networks start in (Settings ▸ Slice field of view).
    defaults = GuiSettings().substrate_settings_of(KIND)
    network.set_execution_mode(defaults.get("execution_mode", HANDOFF))
    return network


def _edit(network: NeuralNetwork, project: Project, parent: QtWidgets.QWidget) -> bool:
    from neuroseq.substrates.slice.gui.preparation_dialog import SlicePreparationDialog

    dialog = SlicePreparationDialog(network.slice_state.preparation, parent)  # type: ignore[attr-defined]
    if not dialog.exec():
        return False
    network.slice_state.preparation = dialog.preparation()  # type: ignore[attr-defined]
    project.mark_dirty()
    return True


def _setup(network, project, context):
    from neuroseq.substrates.slice.gui.setup_panel import SliceSetupPanel

    return SliceSetupPanel(network, project, context)


def _settings(settings, parent):
    from neuroseq.substrates.slice.gui.settings_page import SliceSettingsPage

    return SliceSettingsPage(settings, parent)


SUBSTRATE_GUI = SubstrateGui(
    "slice",
    "Slice field of view…",
    _add,
    _edit,
    icon="mdi6.microscope",
    start_label="a slice field of view",
    setup_panel=_setup,
    settings_page=_settings,
)
