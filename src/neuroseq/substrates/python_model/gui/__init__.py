"""Editing and running existing Python-model networks and plugin subclasses."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

from qtpy import QtWidgets

from neuroseq.network_gui_registry import SubstrateGui

if TYPE_CHECKING:
    from neuroseq.core.network import NeuralNetwork
    from neuroseq.network_gui_registry import NetworkPanelContext
    from neuroseq.project import Project


def _edit(network: Any, project: Project, parent: QtWidgets.QWidget) -> bool:
    from neuroseq.substrates.python_model.gui.params_editor import (
        edit_python_model_params,
    )

    return edit_python_model_params(network, project, parent)


def _setup(
    network: NeuralNetwork,
    project: Project,
    context: NetworkPanelContext,
) -> QtWidgets.QWidget:
    from neuroseq.substrates.python_model.gui.setup_panel import PythonModelSetupPanel
    from neuroseq.substrates.python_model.network import PythonModelNetwork

    assert isinstance(network, PythonModelNetwork)
    return PythonModelSetupPanel(network, project, context)


SUBSTRATE_GUI = SubstrateGui(
    "python_model",
    "Python model",
    None,
    _edit,
    icon="mdi6.language-python",
    setup_panel=_setup,
    job_texts={
        "preparing": "Simulating...",
        "running": "Simulating...",
        "failure_title": "External Simulation error",
        "failure_prefix": "Could not run external simulation:",
    },
)
