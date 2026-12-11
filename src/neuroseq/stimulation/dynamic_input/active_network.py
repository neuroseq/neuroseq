"""Routines run on the ACTIVE network (UI phase 07).

A routine dialog no longer picks its target: it shows "Runs on: <network>"
and follows the project's active network (the run bar's picker). Each
routine says which networks qualify (``requires``) and why not.

Every routine runs its blocks as RoutineSession runs on that network and
measures them from the readouts (spikes, membrane voltage, ΔF/F, synaptic
weights); which networks qualify follows from their capabilities. No
substrate is named here (layering rules R4/R5).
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
from neuroseq.core.extensions import SwitchesExecutionMode
from neuroseq.stimulation.dynamic_input.routine_session import (
    spike_response_requirement,
)

if TYPE_CHECKING:
    from neuroseq.core.network import NeuralNetwork
    from neuroseq.project import Project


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
    """Synaptic tuning pairs spikes until the postsynaptic EPSP reaches a
    target: the network must keep its state between blocks and report
    membrane voltage."""
    capabilities: Capabilities = network.capabilities()
    if not capabilities.controllable:
        return "The network takes no input blocks."
    if capabilities.state_continuity == StateContinuity.EPISODIC:
        return (
            f"Synaptic tuning pairs and tests across blocks, but {network.name} "
            "restarts from rest every block (episodic)."
        )
    if capabilities.observable(ObservableKind.MEMBRANE_VOLTAGE) is None:
        return f"Synaptic tuning measures EPSPs; {network.name} reports no membrane voltage."
    return None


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
        # Networks that can deliver directly or hand blocks off say which.
        current = (
            self.network.execution_mode
            if isinstance(self.network, SwitchesExecutionMode)
            else None
        )
        modes = self.network.capabilities().execution_modes
        if current is not None and ExecutionMode.HANDOFF in modes:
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
