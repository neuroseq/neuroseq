"""Template role: the window side (Qt; imported only by the app).

``SUBSTRATE_GUI`` says how the app offers the substrate: the "Add network"
entry, an editor, its icon, its Setup section, a settings page, devices,
menu actions (all but kind, label and add are optional; see
network_gui_registry.SubstrateGui). Keep widget imports inside the
functions so importing this module stays cheap.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from neuroseq.network_gui_registry import SubstrateGui
from neuroseq.substrates.template import KIND

if TYPE_CHECKING:
    from qtpy import QtWidgets

    from neuroseq.core.network import NeuralNetwork
    from neuroseq.project import Project


def _add(project: Project, parent: QtWidgets.QWidget) -> NeuralNetwork | None:
    """Add a template network with the default config and make it active."""
    network = project.new_network(KIND)
    project.set_active_network(network.id)
    return network


SUBSTRATE_GUI = SubstrateGui(
    KIND,
    "Template network (developer)",
    _add,
    icon="mdi6.content-copy",
    start_label="the template network (developer)",
    job_texts={"running": "Simulating the template network…"},
)
