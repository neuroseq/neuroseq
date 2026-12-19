"""Qt contributions of the recorded-data substrate (see network_gui_registry).

Recorded networks come from data imports, so "Add network" does not offer
them."""

from __future__ import annotations

from typing import TYPE_CHECKING

from neuroseq.network_gui_registry import SubstrateGui

if TYPE_CHECKING:
    from qtpy import QtWidgets

    from neuroseq.core.network import NeuralNetwork
    from neuroseq.network_gui_registry import NetworkPanelContext
    from neuroseq.project import Project


def _setup(
    network: NeuralNetwork,
    project: Project,
    context: NetworkPanelContext,
) -> QtWidgets.QWidget:
    from neuroseq.substrates.recorded.gui.setup_panel import RecordedSetupPanel
    from neuroseq.substrates.recorded.network import RecordedNetwork

    assert isinstance(network, RecordedNetwork)
    return RecordedSetupPanel(network, project, context)


SUBSTRATE_GUI = SubstrateGui(
    "recorded",
    "Recorded data",
    None,
    icon="mdi6.database-outline",
    setup_panel=_setup,
)
