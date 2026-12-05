"""Dialogs of the Run actions ("Run on several networks…")."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtCore
from qtpy import QtWidgets

if TYPE_CHECKING:
    from neuroseq.project import Project


class BroadcastDialog(QtWidgets.QDialog):
    """Pick networks and a duration for "Run on several networks…"."""

    def __init__(self, project: Project, parent: QtWidgets.QWidget | None) -> None:
        super().__init__(parent)
        from neuroseq.core.capabilities import ExecutionMode

        self.setWindowTitle("Run on several networks")
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(
            QtWidgets.QLabel(
                "The input arrays run on each checked network in turn; every "
                "network's data goes to its own session group.",
                self,
            )
        )
        self.list = QtWidgets.QListWidget(self)
        for network in project.networks.values():
            item = QtWidgets.QListWidgetItem(f"{network.name} ({network.substrate})")
            item.setData(QtCore.Qt.ItemDataRole.UserRole, network.id)
            runnable = bool(
                network.capabilities().execution_modes - {ExecutionMode.NONE}
            )
            flags = item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable
            if not runnable:
                flags &= ~QtCore.Qt.ItemFlag.ItemIsEnabled
                item.setToolTip("Blocks cannot run on this network.")
            item.setFlags(flags)
            item.setCheckState(
                QtCore.Qt.CheckState.Checked
                if runnable
                else QtCore.Qt.CheckState.Unchecked
            )
            self.list.addItem(item)
        layout.addWidget(self.list)
        form = QtWidgets.QFormLayout()
        self.spn_seconds = QtWidgets.QDoubleSpinBox(self)
        self.spn_seconds.setRange(0.001, 1e6)
        self.spn_seconds.setDecimals(3)
        self.spn_seconds.setValue(
            max(0.001, project.suggested_simulation_time_seconds())
        )
        self.spn_seconds.setSuffix(" s")
        form.addRow("Duration", self.spn_seconds)
        layout.addLayout(form)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def network_ids(self) -> list[str]:
        ids = []
        for row in range(self.list.count()):
            item = self.list.item(row)
            assert item is not None
            if item.checkState() == QtCore.Qt.CheckState.Checked:
                ids.append(str(item.data(QtCore.Qt.ItemDataRole.UserRole)))
        return ids

    def seconds(self) -> float:
        return float(self.spn_seconds.value())
