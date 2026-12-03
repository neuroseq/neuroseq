"""The Setup section of a Brian2 network: the model at a glance, its editor
and its checkpoints."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtWidgets

if TYPE_CHECKING:
    from neuroseq.network_gui_registry import NetworkPanelContext
    from neuroseq.project import Project
    from neuroseq.substrates.brian2.adapter import Brian2Network


def model_summary(network: Brian2Network) -> list[tuple[str, str]]:
    """(label, value) rows describing the model definition."""
    model = network.model
    groups = [
        f"{name} ({spec['neuronnumber']})"
        if "neuronnumber" in spec
        else f"{name} (part of {spec.get('target', '?')})"
        for name, spec in model.neurongroups.items()
    ]
    synapses = [
        f"{name}: {spec.get('origin', '?')} → {spec.get('target', '?')}"
        for name, spec in model.synapses.items()
    ]
    monitors = [
        f"{name} ({spec.get('type', '?')})" for name, spec in model.monitors.items()
    ]
    return [
        ("Neuron groups", ", ".join(groups) or "none"),
        ("Synapses", "; ".join(synapses) or "none"),
        ("Monitors", ", ".join(monitors) or "none"),
        ("Defined neurons", str(model.get_defined_neuron_count())),
    ]


class Brian2SetupPanel(QtWidgets.QWidget):
    def __init__(
        self,
        network: Brian2Network,
        project: Project,
        context: NetworkPanelContext,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.network = network
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.form = QtWidgets.QFormLayout()
        layout.addLayout(self.form)
        self.btn_edit = QtWidgets.QPushButton("Edit model…", self)
        self.btn_edit.clicked.connect(lambda: context.edit_network(network))
        layout.addWidget(self.btn_edit)
        layout.addWidget(QtWidgets.QLabel("Checkpoints", self))
        self.checkpoints = QtWidgets.QListWidget(self)
        self.checkpoints.setMaximumHeight(90)
        layout.addWidget(self.checkpoints)
        row = QtWidgets.QHBoxLayout()
        self.btn_store = QtWidgets.QPushButton("Store…", self)
        self.btn_store.clicked.connect(lambda: context.store_checkpoint())
        self.btn_restore = QtWidgets.QPushButton("Restore…", self)
        self.btn_restore.clicked.connect(lambda: context.restore_checkpoint())
        row.addWidget(self.btn_store)
        row.addWidget(self.btn_restore)
        row.addStretch(1)
        layout.addLayout(row)
        self.refresh()

    def refresh(self) -> None:
        while self.form.rowCount():
            self.form.removeRow(0)
        for label, value in model_summary(self.network):
            text = QtWidgets.QLabel(value, self)
            text.setWordWrap(True)
            self.form.addRow(label, text)
        self.checkpoints.clear()
        self.checkpoints.addItems(list(self.network.checkpoints()))
        self.btn_restore.setEnabled(self.checkpoints.count() > 0)
