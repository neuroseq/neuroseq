"""Qt contributions of the BrainScaleS-2 substrate (see network_gui_registry)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from neuroseq.network_gui_registry import LabDevice
from neuroseq.network_gui_registry import SubstrateGui

if TYPE_CHECKING:
    from qtpy import QtWidgets

    from neuroseq.core.network import NeuralNetwork
    from neuroseq.project import Project


def _add(project: Project, parent: QtWidgets.QWidget) -> NeuralNetwork | None:
    from neuroseq.substrates.bss2.adapter import KIND

    return project.new_network(KIND)


def _create_connection(parent):
    from neuroseq.substrates.bss2.connection import Bss2Connection

    return Bss2Connection(parent)


def _is_connected(connection) -> bool:
    return bool(connection.is_connected)


def _changed(connection) -> tuple:
    return (connection.connected, connection.disconnected)


def _tool(context):
    """This tab's BrainScaleS-2 panel (its own view of the shared helper)."""
    from neuroseq.substrates.bss2.adapter import KIND
    from neuroseq.substrates.bss2.connection import Bss2Session
    from neuroseq.substrates.bss2.gui.panel import Bss2Panel

    session = Bss2Session(context.devices.connection(KIND), context.parent)
    panel = Bss2Panel(session, parent=context.parent, settings=context.settings)
    panel.set_current_stim_provider(context.current_stim)
    return panel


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
    devices=(
        LabDevice(
            "bss2",
            "BrainScaleS-2",
            "BSS-2",
            _create_connection,
            _is_connected,
            _changed,
        ),
    ),
    workspace_tool=_tool,
    settings_page=_settings,
)
