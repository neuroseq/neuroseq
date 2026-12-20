"""The Setup section of a Python-model network: its source and parameters."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

from qtpy import QtWidgets

from neuroseq.substrates.python_model.gui.params_editor import PythonModelParamsTree

if TYPE_CHECKING:
    from neuroseq.network_gui_registry import NetworkPanelContext
    from neuroseq.project import Project
    from neuroseq.substrates.python_model.network import PythonModelNetwork


class PythonModelSetupPanel(QtWidgets.QWidget):
    def __init__(
        self,
        network: PythonModelNetwork,
        project: Project,
        context: NetworkPanelContext,
        parent: QtWidgets.QWidget | None = None,
        *,
        source_label: str | None = None,
        show_reload: bool = True,
    ) -> None:
        super().__init__(parent)
        self.network = network
        self.project = project
        self.context = context
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        form = QtWidgets.QFormLayout()
        self.lbl_source = QtWidgets.QLabel(
            network.source if source_label is None else source_label, self
        )
        self.lbl_source.setWordWrap(True)
        self.lbl_source.setTextInteractionFlags(
            self.lbl_source.textInteractionFlags()
            | self.lbl_source.textInteractionFlags().TextSelectableByMouse
        )
        form.addRow("Source", self.lbl_source)
        layout.addLayout(form)
        self.btn_reload = QtWidgets.QPushButton("Reload source", self)
        self.btn_reload.setToolTip(
            "Load the simulate() function again (after editing the file)."
        )
        self.btn_reload.clicked.connect(self.reload)
        self.btn_reload.setVisible(show_reload)
        layout.addWidget(self.btn_reload)
        self.params = copy.deepcopy(network.params)
        self.tree = PythonModelParamsTree(self.params, parent=self)
        self.tree.setMinimumHeight(160)
        layout.addWidget(self.tree)
        row = QtWidgets.QHBoxLayout()
        self.btn_apply = QtWidgets.QPushButton("Apply parameters", self)
        self.btn_apply.clicked.connect(self.apply)
        self.btn_reset = QtWidgets.QPushButton("Revert", self)
        self.btn_reset.clicked.connect(self.revert)
        row.addWidget(self.btn_apply)
        row.addWidget(self.btn_reset)
        row.addStretch(1)
        layout.addLayout(row)
        self.tree.setVisible(bool(self.params))
        self.btn_apply.setVisible(bool(self.params))
        self.btn_reset.setVisible(bool(self.params))

    def apply(self) -> None:
        self.network.params = copy.deepcopy(self.params)
        self.project.mark_dirty()
        self.context.refresh()

    def revert(self) -> None:
        self.params.clear()
        self.params.update(copy.deepcopy(self.network.params))
        self.tree.params_dict = self.params
        self.tree._build_tree()

    def reload(self) -> None:
        self.network.reload()
        self.context.refresh()
