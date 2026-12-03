"""Routines run on the ACTIVE network (UI phase 07).

A routine dialog no longer picks its target: it shows "Runs on: <network>"
and follows the project's active network (the run bar's picker). Each
routine says which networks qualify (``requires``) and why not.

Delivery per kind of network (the dialogs keep their internal paths):
  brian2  the simulation path (blocks through the workspace's run);
  slice   the SysCon2 path, its automatic/manual mode following the slice
          network's direct/hand-off mode (kept as the rig-tested fallback
          until direct delivery through the slice network is verified);
  others  RoutineSession blocks (readout spikes or membrane voltage).
No substrate is imported here (layering rule R4).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.capabilities import StateContinuity
from neuroseq.stimulation.dynamic_input.routine_session import (
    spike_response_requirement,
)

if TYPE_CHECKING:
    from neuroseq.core.network import NeuralNetwork
    from neuroseq.project import Project

#: Substrates with their own routine path inside the dialogs.
SIMULATION = "brian2"
SLICE = "slice"


def rheobase_requires(network: NeuralNetwork) -> str | None:
    """Rheobase needs a network that takes inputs and reports a response
    (spikes, deconvolved spikes or membrane voltage)."""
    return spike_response_requirement(network.capabilities())


def stdp_requires(network: NeuralNetwork) -> str | None:
    """STDP pairs pre/post spikes and measures the postsynaptic response
    across blocks, so the network must keep its state between blocks
    (episodic networks restart from rest every block: refused) and report
    membrane voltage (EPSPs) or a calcium response (ΔF/F)."""
    capabilities: Capabilities = network.capabilities()
    if not capabilities.controllable:
        return "The network takes no input blocks."
    if capabilities.state_continuity == StateContinuity.EPISODIC:
        return (
            f"STDP pairs and tests across blocks, but {network.name} restarts "
            "from rest every block (episodic), so its synapses keep no change."
        )
    if (
        capabilities.observable(ObservableKind.MEMBRANE_VOLTAGE) is None
        and capabilities.observable(ObservableKind.DFF) is None
    ):
        return (
            f"STDP measures the postsynaptic response; {network.name} reports "
            "neither membrane voltage nor a calcium response (ΔF/F)."
        )
    return None


def tuning_requires(network: NeuralNetwork) -> str | None:
    """Synaptic tuning reads the model's synapse weights (Brian2 only)."""
    if network.substrate == SIMULATION:
        return None
    return f"Synaptic tuning edits a Brian2 model's synapses; {network.name} is {network.substrate}."


@dataclass(frozen=True)
class RoutineTarget:
    network: NeuralNetwork | None
    #: None: the routine can run on it.
    why_not: str | None

    @property
    def text(self) -> str:
        if self.network is None:
            return "no network"
        mode = ""
        current = getattr(self.network, "execution_mode", None)
        if current is not None and self.network.substrate == SLICE:
            mode = ", " + ("direct" if current == ExecutionMode.DIRECT else "hand-off")
        return f"{self.network.name} ({self.network.substrate}{mode})"


def routine_target(project: Project | None, requires) -> RoutineTarget:
    active = getattr(project, "active_network", None)
    if not callable(active):
        # A stand-in project without networks: leave the dialog's target.
        return RoutineTarget(None, None)
    network = active()
    if network is None:
        return RoutineTarget(None, "The project has no network to run the routine on.")
    # Networks that learn their inputs from the input arrays (e.g. ports of a
    # model) report them only once synced.
    sync = getattr(project, "sync_network_inputs", None)
    if callable(sync):
        sync(network)
    return RoutineTarget(network, requires(network))


class RunsOnRow(QtWidgets.QWidget):
    """ "Runs on: <network> (kind)  change…" and, when it cannot, why not."""

    change_requested = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        self.label = QtWidgets.QLabel(self)
        self.link = QtWidgets.QLabel("<a href='change'>change…</a>", self)
        self.link.setToolTip("Choose the active network in the run bar")
        self.link.linkActivated.connect(lambda _href: self.change_requested.emit())
        row.addWidget(self.label)
        row.addWidget(self.link)
        row.addStretch(1)
        layout.addLayout(row)
        self.reason = QtWidgets.QLabel(self)
        self.reason.setWordWrap(True)
        self.reason.setStyleSheet("color: #b03030;")
        self.reason.hide()
        layout.addWidget(self.reason)

    def set_target(self, target: RoutineTarget, running: bool) -> None:
        self.label.setText(target.text)
        self.link.setVisible(not running)
        self.reason.setText(target.why_not or "")
        self.reason.setVisible(target.why_not is not None)
