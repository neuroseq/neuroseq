"""Qt contributions of the BrainScaleS-2 substrate (see network_gui_registry)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from neuroseq.network_gui_registry import SubstrateGui

if TYPE_CHECKING:
    from qtpy import QtWidgets

    from neuroseq.core.network import NeuralNetwork
    from neuroseq.project import Project


def _add(project: Project, parent: QtWidgets.QWidget) -> NeuralNetwork | None:
    from neuroseq.substrates.bss2.adapter import KIND

    return project.new_network(KIND)


def _setup(network, project, context):
    from neuroseq.substrates.bss2.gui.setup_panel import Bss2SetupPanel

    return Bss2SetupPanel(network, project, context)


def _settings(settings, parent):
    from neuroseq.substrates.bss2.gui.settings_page import Bss2SettingsPage

    return Bss2SettingsPage(settings, parent)


SUBSTRATE_GUI = SubstrateGui(
    "bss2",
    "BrainScaleS-2 chip",
    _add,
    icon="mdi6.chip",
    start_label="a BrainScaleS-2 chip",
    setup_panel=_setup,
    settings_page=_settings,
)
