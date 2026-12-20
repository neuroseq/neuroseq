"""The Setup section of a recorded network: where its data came from."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtWidgets

if TYPE_CHECKING:
    from neuroseq.network_gui_registry import NetworkPanelContext
    from neuroseq.project import Project
    from neuroseq.substrates.recorded.network import RecordedNetwork


class RecordedSetupPanel(QtWidgets.QWidget):
    def __init__(
        self,
        network: RecordedNetwork,
        project: Project,
        context: NetworkPanelContext,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.network = network
        self.project = project
        self.context = context
        layout = QtWidgets.QFormLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.edit_source = QtWidgets.QLineEdit(network.source, self)
        self.edit_source.setPlaceholderText("file, lab or publication")
        self.edit_source.editingFinished.connect(self._source_edited)
        layout.addRow("Source", self.edit_source)
        groups = [
            key for key, e in project.experiments.items() if e.network_id == network.id
        ]
        label = QtWidgets.QLabel(", ".join(groups) or "none", self)
        label.setWordWrap(True)
        layout.addRow("Data groups", label)
        layout.addRow("Kinds", QtWidgets.QLabel(", ".join(network.kinds) or "—", self))

    def _source_edited(self) -> None:
        text = self.edit_source.text().strip()
        if text != self.network.source:
            self.network.source = text
            self.project.mark_dirty()
