"""Qt contributions of the biological network substrate (see network_gui_registry)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtWidgets

from neuroseq.network_gui_registry import SubstrateGui
from neuroseq.substrates.biological_network.adapter import KIND

if TYPE_CHECKING:
    from neuroseq.core.network import NeuralNetwork
    from neuroseq.project import Project


def _add(project: Project, parent: QtWidgets.QWidget) -> NeuralNetwork | None:
    from neuroseq.data_names import unique_name
    from neuroseq.gui_settings import GuiSettings
    from neuroseq.substrates.biological_network.adapter import DEFAULT_NAME
    from neuroseq.substrates.biological_network.adapter import HANDOFF
    from neuroseq.substrates.biological_network.adapter import BiologicalNetwork

    name, ok = QtWidgets.QInputDialog.getText(
        parent,
        "Add biological network",
        "Name of the biological network (one preparation, one field of view):",
        text=unique_name(DEFAULT_NAME, (n.name for n in project.networks.values())),
    )
    if not ok or not name.strip():
        return None
    network = project.new_network(KIND, name=name.strip())
    assert isinstance(network, BiologicalNetwork)
    # The mode new biological networks start in (Settings ▸ Biological network).
    defaults = GuiSettings().plugin_settings_of(KIND)
    network.set_execution_mode(defaults.get("execution_mode", HANDOFF))
    return network


def _edit(network: NeuralNetwork, project: Project, parent: QtWidgets.QWidget) -> bool:
    from neuroseq.substrates.biological_network.gui.preparation_dialog import (
        PreparationDialog,
    )

    dialog = PreparationDialog(network.biological_network_state.preparation, parent)  # type: ignore[attr-defined]
    if not dialog.exec():
        return False
    network.biological_network_state.preparation = dialog.preparation()  # type: ignore[attr-defined]
    project.mark_dirty()
    return True


def _setup(network, project, context):
    from neuroseq.substrates.biological_network.gui.setup_panel import (
        BiologicalNetworkSetupPanel,
    )

    return BiologicalNetworkSetupPanel(network, project, context)


def _settings(settings, parent):
    from neuroseq.substrates.biological_network.gui.settings_page import (
        BiologicalNetworkSettingsPage,
    )

    return BiologicalNetworkSettingsPage(settings, parent)


SUBSTRATE_GUI = SubstrateGui(
    KIND,
    "Biological network…",
    _add,
    _edit,
    icon="mdi6.microscope",
    start_label="a biological network",
    setup_panel=_setup,
    settings_page=_settings,
)
