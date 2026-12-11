"""Qt contributions of the Python-model substrate (see network_gui_registry)."""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING

from qtpy import QtWidgets

from neuroseq.network_gui_registry import SubstrateGui

if TYPE_CHECKING:
    from neuroseq.core.network import NeuralNetwork
    from neuroseq.project import Project


def _add(project: Project, parent: QtWidgets.QWidget) -> NeuralNetwork | None:
    from neuroseq.substrates.python_model.adapter import add_python_model_network

    filename, _ = QtWidgets.QFileDialog.getOpenFileName(
        parent, "Python model with a simulate() function", "", "Python (*.py)"
    )
    if not filename:
        return None
    source = str(pathlib.Path(filename).resolve())
    network = add_python_model_network(project, source)
    if network.simulate_function is None:
        project.remove_network(network.id)
        QtWidgets.QMessageBox.critical(
            parent,
            "Error loading simulate function",
            f"Could not load a simulate function from {source}: "
            f"{network.fault_message}",
        )
        return None
    # A model just loaded is what the user wants to run next.
    project.set_active_network(network.id)
    return network


def _edit(network: NeuralNetwork, project: Project, parent: QtWidgets.QWidget) -> bool:
    from neuroseq.substrates.python_model.gui.params_editor import (
        PythonModelParamsDialog,
    )

    dialog = PythonModelParamsDialog(network, parent=parent)  # type: ignore[arg-type]
    if not dialog.exec():
        return False
    network.params = dialog.params  # type: ignore[attr-defined]
    project.mark_dirty()
    return True


def _setup(network, project, context):
    from neuroseq.substrates.python_model.gui.setup_panel import PythonModelSetupPanel

    return PythonModelSetupPanel(network, project, context)


SUBSTRATE_GUI = SubstrateGui(
    "python_model",
    "Python model (.py)…",
    _add,
    _edit,
    icon="mdi6.language-python",
    start_label="a Python model (.py)",
    setup_panel=_setup,
    job_texts={
        "preparing": "Simulating...",
        "running": "Simulating...",
        "failure_title": "External Simulation error",
        "failure_prefix": "Could not run external simulation:",
    },
)
