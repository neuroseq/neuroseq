"""The Networks tab: every network of the project, whatever its substrate.

Lists the networks with their substrate and state; adds (per registered
substrate), removes, renames and edits them, and picks the active one (the
network Run acts on).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq.core.substrates import substrate
from neuroseq.core.substrates import unavailable_substrates
from neuroseq.network_gui_registry import substrate_guis

if TYPE_CHECKING:
    from neuroseq.core.network import NeuralNetwork
    from neuroseq.project import Project

NETWORKS_TAB_TITLE = "Networks"


def network_summary(network: NeuralNetwork) -> str:
    """One line: name, substrate and state (with the reason when faulted)."""
    state = str(network.state())
    reason = getattr(network, "fault_message", None) or getattr(network, "reason", None)
    text = f"{network.name}  —  {network.substrate}, {state}"
    if reason:
        text += f" ({reason})"
    return text


def add_unavailable_reason(project: Project, kind: str) -> str | None:
    """Why no network of ``kind`` can be added now, or None."""
    adapter = substrate(kind)
    if adapter is None:
        return unavailable_substrates().get(kind, "This substrate is not available.")
    limit = getattr(adapter, "max_per_project", None)
    count = sum(1 for n in project.networks.values() if n.substrate == kind)
    if limit is not None and count >= limit:
        return f"A project holds at most {limit} {adapter.display_name} network(s)."
    return None


class NetworksPane(QtWidgets.QWidget):
    #: The project's networks or the active network changed.
    networks_changed = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.project: Project | None = None
        layout = QtWidgets.QVBoxLayout(self)
        self.list = QtWidgets.QListWidget(self)
        self.list.setToolTip(
            "The project's networks. The active one (bold) is what Run acts on."
        )
        self.list.itemDoubleClicked.connect(lambda _item: self.make_active())
        layout.addWidget(self.list)
        buttons = QtWidgets.QHBoxLayout()
        self.btn_add = QtWidgets.QToolButton(self)
        self.btn_add.setText("Add")
        self.btn_add.setPopupMode(
            QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup
        )
        self.add_menu = QtWidgets.QMenu(self.btn_add)
        self.add_menu.aboutToShow.connect(self._fill_add_menu)
        self.btn_add.setMenu(self.add_menu)
        self.btn_active = QtWidgets.QPushButton("Make active", self)
        self.btn_active.clicked.connect(self.make_active)
        self.btn_rename = QtWidgets.QPushButton("Rename…", self)
        self.btn_rename.clicked.connect(self.rename)
        self.btn_edit = QtWidgets.QPushButton("Edit…", self)
        self.btn_edit.clicked.connect(self.edit)
        self.btn_attach = QtWidgets.QPushButton("Attach data…", self)
        self.btn_attach.setToolTip(
            "Say that a data group no network claims came from this network."
        )
        self.btn_attach.clicked.connect(self.attach_data)
        self.btn_remove = QtWidgets.QPushButton("Remove", self)
        self.btn_remove.clicked.connect(self.remove)
        for button in (
            self.btn_add,
            self.btn_active,
            self.btn_rename,
            self.btn_edit,
            self.btn_attach,
            self.btn_remove,
        ):
            buttons.addWidget(button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self.list.currentRowChanged.connect(lambda _row: self._update_buttons())
        self._update_buttons()

    def set_project(self, project: Project | None) -> None:
        self.project = project
        self.refresh()

    def refresh(self) -> None:
        selected = self.selected_network_id()
        self.list.clear()
        if self.project is None:
            self._update_buttons()
            return
        active = self.project.active_network()
        for network in self.project.networks.values():
            item = QtWidgets.QListWidgetItem(network_summary(network))
            item.setData(QtCore.Qt.ItemDataRole.UserRole, network.id)
            font = item.font()
            font.setBold(network is active)
            item.setFont(font)
            item.setToolTip(
                f"{network.name}: {network.substrate} network, "
                f"{len(network.neurons())} neurons, clock {network.clock_s():g} s"
            )
            self.list.addItem(item)
            if network.id == selected:
                self.list.setCurrentItem(item)
        self._update_buttons()

    def selected_network_id(self) -> str | None:
        item = self.list.currentItem()
        return item.data(QtCore.Qt.ItemDataRole.UserRole) if item else None

    def _selected(self) -> NeuralNetwork | None:
        network_id = self.selected_network_id()
        if self.project is None or network_id not in (self.project.networks or {}):
            return None
        return self.project.networks[network_id]  # type: ignore[index]

    def _update_buttons(self) -> None:
        network = self._selected()
        for button in (
            self.btn_active,
            self.btn_rename,
            self.btn_remove,
            self.btn_attach,
        ):
            button.setEnabled(network is not None)
        guis = substrate_guis()
        editable = (
            network is not None
            and network.substrate in guis
            and guis[network.substrate].edit is not None
        )
        self.btn_edit.setEnabled(editable)
        self.btn_add.setEnabled(self.project is not None)

    def _fill_add_menu(self) -> None:
        self.add_menu.clear()
        if self.project is None:
            return
        for kind, gui in substrate_guis().items():
            action = self.add_menu.addAction(gui.label)
            assert action is not None
            reason = add_unavailable_reason(self.project, kind)
            action.setEnabled(reason is None)
            if reason:
                action.setToolTip(reason)
            action.triggered.connect(lambda _checked=False, k=kind: self.add(k))
        self.add_menu.setToolTipsVisible(True)

    def add(self, kind: str) -> NeuralNetwork | None:
        if self.project is None:
            return None
        reason = add_unavailable_reason(self.project, kind)
        if reason is not None:
            QtWidgets.QMessageBox.information(self, "Add network", reason)
            return None
        try:
            network = substrate_guis()[kind].add(self.project, self)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Add network", str(exc))
            return None
        if network is not None:
            self.refresh()
            self.networks_changed.emit()
        return network

    def make_active(self) -> None:
        network = self._selected()
        if network is None or self.project is None:
            return
        self.project.set_active_network(network.id)
        self.refresh()
        self.networks_changed.emit()

    def rename(self) -> None:
        network = self._selected()
        if network is None or self.project is None:
            return
        name, ok = QtWidgets.QInputDialog.getText(
            self, "Rename network", "Name:", text=network.name
        )
        if not ok:
            return
        try:
            self.project.rename_network(network.id, name)
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, "Rename network", str(exc))
            return
        self.refresh()
        self.networks_changed.emit()

    def edit(self) -> None:
        network = self._selected()
        if network is None or self.project is None:
            return
        gui = substrate_guis().get(network.substrate)
        if gui is None or gui.edit is None:
            return
        if gui.edit(network, self.project, self):
            self.refresh()
            self.networks_changed.emit()

    def attach_data(self) -> None:
        network = self._selected()
        if network is None or self.project is None:
            return
        groups = self.project.unattached_groups()
        if not groups:
            QtWidgets.QMessageBox.information(
                self, "Attach data", "Every data group belongs to a network."
            )
            return
        group, ok = QtWidgets.QInputDialog.getItem(
            self,
            "Attach data",
            f"Data group recorded from '{network.name}':",
            groups,
            0,
            False,
        )
        if not ok:
            return
        self.project.attach_group(group, network.id)
        self.refresh()
        self.networks_changed.emit()

    def remove(self) -> None:
        network = self._selected()
        if network is None or self.project is None:
            return
        answer = QtWidgets.QMessageBox.question(
            self,
            "Remove network",
            f"Remove the network '{network.name}'? Its data groups stay in the "
            "project. This cannot be undone.",
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        self.project.remove_network(network.id)
        self.refresh()
        self.networks_changed.emit()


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
