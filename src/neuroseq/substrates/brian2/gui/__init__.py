"""Qt contributions of the Brian2 substrate (see network_gui_registry)."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

from neuroseq.network_gui_registry import SubstrateGui

if TYPE_CHECKING:
    from qtpy import QtWidgets

    from neuroseq.core.network import NeuralNetwork
    from neuroseq.project import Project


def _add(project: Project, parent: QtWidgets.QWidget) -> NeuralNetwork | None:
    from neuroseq.substrates.brian2.adapter import KIND

    return project.new_network(KIND)


def _edit(network, project: Project, parent: QtWidgets.QWidget) -> bool:
    from neuroseq.substrates.brian2.gui.editing import edit_brian2_model

    return edit_brian2_model(network, project, parent)


def _setup(network, project, context):
    from neuroseq.substrates.brian2.gui.setup_panel import Brian2SetupPanel

    return Brian2SetupPanel(network, project, context)


def _settings(settings, parent):
    from neuroseq.substrates.brian2.gui.settings_page import Brian2SettingsPage

    return Brian2SettingsPage(settings, parent)


def _title_hint(network) -> str:
    """The model's name, for window and tab titles."""
    return str(getattr(network.model, "name", "") or "")


def _console_namespace(network) -> dict[str, Any]:
    import brian2 as b2

    return {"b2": b2, "model": network.model}


SUBSTRATE_GUI = SubstrateGui(
    "brian2",
    "Brian2 model",
    _add,
    _edit,
    icon="mdi6.brain",
    setup_panel=_setup,
    settings_page=_settings,
    job_texts={
        "preparing": "Preparing Brian2 simulation…",
        "running": "Simulating Brian2...",
    },
    title_hint=_title_hint,
    console_namespace=_console_namespace,
)
