"""The Network panel: the network selected in the Project tree, one at a time.

Sections: Overview (what it is and can do), Setup (the substrate's own
panel, from its SubstrateGui), Calibration (a.u. -> native units) and
Links. Setup panels are built on first selection, cached per network and
dropped when the network is removed.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq.core.calibration import PortCalibrations
from neuroseq.icon_manager import icons
from neuroseq.network_calibration_dialog import NetworkCalibrationEditor
from neuroseq.network_gui_registry import NetworkPanelContext
from neuroseq.network_gui_registry import add_unavailable_reason
from neuroseq.network_gui_registry import addable_substrate_guis
from neuroseq.network_gui_registry import substrate_guis
from neuroseq.network_gui_registry import substrate_icon
from neuroseq.network_overview import overview_rows

if TYPE_CHECKING:
    from neuroseq.core.network import NeuralNetwork
    from neuroseq.project import Project
    from neuroseq.workspace_selection import WorkspaceSelection

EMPTY_TEXT = "Select a network in the Project tree."


class Section(QtWidgets.QWidget):
    """A titled section whose body folds away."""

    def __init__(self, title: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(2)
        self.toggle = QtWidgets.QToolButton(self)
        self.toggle.setText(title)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(True)
        self.toggle.setToolButtonStyle(
            QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.toggle.setArrowType(QtCore.Qt.ArrowType.DownArrow)
        self.toggle.setStyleSheet("QToolButton { border: none; font-weight: bold; }")
        self.toggle.toggled.connect(self._toggled)
        layout.addWidget(self.toggle)
        self.body = QtWidgets.QWidget(self)
        self.body_layout = QtWidgets.QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(12, 0, 0, 4)
        layout.addWidget(self.body)

    def _toggled(self, expanded: bool) -> None:
        self.toggle.setArrowType(
            QtCore.Qt.ArrowType.DownArrow
            if expanded
            else QtCore.Qt.ArrowType.RightArrow
        )
        self.body.setVisible(expanded)

    def set_content(self, widget: QtWidgets.QWidget | None) -> None:
        while self.body_layout.count():
            item = self.body_layout.takeAt(0)
            child = item.widget() if item is not None else None
            if child is not None:
                child.setParent(None)  # type: ignore[call-overload]
        if widget is not None:
            self.body_layout.addWidget(widget)


class NetworkPanel(QtWidgets.QWidget):
    #: The user asked to add a network of a kind (from the empty state).
    add_requested = QtCore.Signal(str)

    def __init__(
        self,
        selection: WorkspaceSelection,
        context: Callable[[], NetworkPanelContext] | NetworkPanelContext,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.selection = selection
        self._context = context
        self.project: Project | None = None
        self.network: NeuralNetwork | None = None
        #: Setup panels by network id (built on first selection).
        self.setup_panels: dict[str, QtWidgets.QWidget | None] = {}
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        self.header = QtWidgets.QLabel(self)
        self.header.setStyleSheet("font-weight: bold; font-size: 13px;")
        outer.addWidget(self.header)
        self.stack = QtWidgets.QStackedWidget(self)
        outer.addWidget(self.stack)

        # empty state
        self.empty = QtWidgets.QWidget(self)
        empty_layout = QtWidgets.QVBoxLayout(self.empty)
        self.empty_label = QtWidgets.QLabel(EMPTY_TEXT, self.empty)
        self.empty_label.setWordWrap(True)
        empty_layout.addWidget(self.empty_label)
        self.btn_add = QtWidgets.QToolButton(self.empty)
        self.btn_add.setText("Add a network")
        self.btn_add.setPopupMode(
            QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup
        )
        self.add_menu = QtWidgets.QMenu(self.btn_add)
        self.add_menu.aboutToShow.connect(self._fill_add_menu)
        self.btn_add.setMenu(self.add_menu)
        empty_layout.addWidget(self.btn_add)
        empty_layout.addStretch(1)
        self.stack.addWidget(self.empty)

        # network view
        scroll = QtWidgets.QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        content = QtWidgets.QWidget()
        self._content_layout = QtWidgets.QVBoxLayout(content)
        self.overview = Section("Overview", content)
        self.setup = Section("Setup", content)
        self.calibration = Section("Calibration", content)
        self.links = Section("Links", content)
        for section in (self.overview, self.setup, self.calibration, self.links):
            self._content_layout.addWidget(section)
        self._content_layout.addStretch(1)
        scroll.setWidget(content)
        self.stack.addWidget(scroll)
        self._scroll = scroll
        self.calibration_editor: NetworkCalibrationEditor | None = None
        selection.subscribe_weak(self._on_selection_changed)

    # ------------------------------------------------------------ plumbing
    def context(self) -> NetworkPanelContext:
        return self._context() if callable(self._context) else self._context

    def _on_selection_changed(self, field: str, _value: str | None) -> None:
        if field == "network_id":
            self.refresh()

    def set_project(self, project: Project | None) -> None:
        if project is not self.project:
            self._drop_panels(list(self.setup_panels))
        self.project = project
        self.refresh()

    def _drop_panels(self, network_ids: list[str]) -> None:
        for network_id in network_ids:
            panel = self.setup_panels.pop(network_id, None)
            release = getattr(panel, "release", None)
            if callable(release):
                release()
            if panel is not None:
                panel.setParent(None)  # type: ignore[call-overload]
                panel.deleteLater()

    # ---------------------------------------------------------------- view
    def refresh(self) -> None:
        project = self.project
        if project is not None:
            gone = [i for i in self.setup_panels if i not in project.networks]
            self._drop_panels(gone)
        network_id = self.selection.network_id
        network = None
        if project is not None and network_id in project.networks:
            network = project.networks[network_id]  # type: ignore[index]
        self.network = network
        if network is None or project is None:
            self.header.setText("Network")
            self.empty_label.setText(
                EMPTY_TEXT
                if project is not None and project.networks
                else "This project has no network yet."
            )
            self.setup.set_content(None)
            self.stack.setCurrentWidget(self.empty)
            return
        self.header.setText(f"{network.name}  ·  {network.substrate}")
        self._fill_overview(project, network)
        self._fill_setup(project, network)
        self._fill_calibration(project, network)
        self._fill_links(project, network)
        self.stack.setCurrentWidget(self._scroll)

    def _fill_overview(self, project: Project, network: NeuralNetwork) -> None:
        widget = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(widget)
        form.setContentsMargins(0, 0, 0, 0)
        icon = QtWidgets.QLabel()
        icon.setPixmap(icons.icon(substrate_icon(network.substrate)).pixmap(20, 20))
        form.addRow(icon)
        for label, value in overview_rows(project, network):
            text = QtWidgets.QLabel(value)
            text.setWordWrap(True)
            text.setTextInteractionFlags(
                QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
            )
            form.addRow(label, text)
        self.overview.set_content(widget)

    def _fill_setup(self, project: Project, network: NeuralNetwork) -> None:
        if network.id not in self.setup_panels:
            gui = substrate_guis().get(network.substrate)
            panel = None
            if gui is not None and gui.setup_panel is not None:
                panel = gui.setup_panel(network, project, self.context())
            self.setup_panels[network.id] = panel
        elif getattr(self.setup_panels[network.id], "needs_rebuild", False):
            # Its layout depends on what changed (e.g. a plugin role).
            self._drop_panels([network.id])
            self._fill_setup(project, network)
            return
        else:
            panel = self.setup_panels[network.id]
            refresh = getattr(panel, "refresh", None)
            if callable(refresh):
                refresh()
        if panel is None:
            panel = QtWidgets.QLabel("Nothing to set up for this network.")
        self.setup.set_content(panel)

    def _fill_calibration(self, project: Project, network: NeuralNetwork) -> None:
        self.calibration_editor = None
        if isinstance(network, PortCalibrations):
            widget = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout(widget)
            layout.setContentsMargins(0, 0, 0, 0)
            editor = NetworkCalibrationEditor(network, project.stim_arrays, widget)
            layout.addWidget(editor)
            apply = QtWidgets.QPushButton("Apply calibration", widget)
            apply.clicked.connect(self.apply_calibration)
            layout.addWidget(apply)
            self.calibration_editor = editor
            self.calibration.set_content(widget)
            return
        rows = [
            row for row in overview_rows(project, network) if row[0] == "Calibration"
        ]
        text = rows[0][1] if rows else "This network reports no input calibration."
        label = QtWidgets.QLabel(text.replace("; ", "\n"))
        label.setWordWrap(True)
        self.calibration.set_content(label)

    def apply_calibration(self) -> None:
        editor = self.calibration_editor
        network = self.network
        if editor is None or self.project is None:
            return
        if not isinstance(network, PortCalibrations):
            return
        calibrations = editor.read()
        if calibrations is None:
            return
        network.port_calibration = dict(calibrations)
        self.project.mark_dirty()

    def _fill_links(self, project: Project, network: NeuralNetwork) -> None:
        lines = []
        for link in project.links_of(network.id):
            other_id = (
                link.target_id if link.source_id == network.id else link.source_id
            )
            other = project.networks.get(other_id)
            kind = str(link.kind).replace("_", " ")
            pairs = len(link.neuron_map.pairs)
            lines.append(
                f"⇄ {other.name if other else other_id} · {kind}, {pairs} neuron pair(s)"
            )
        label = QtWidgets.QLabel("\n".join(lines) or "No links.")
        label.setWordWrap(True)
        self.links.set_content(label)

    def _fill_add_menu(self) -> None:
        self.add_menu.clear()
        for kind, gui in addable_substrate_guis().items():
            action = self.add_menu.addAction(icons.icon(gui.icon), gui.label)
            assert action is not None
            reason = (
                add_unavailable_reason(self.project, kind) if self.project else None
            )
            action.setEnabled(reason is None)
            action.triggered.connect(
                lambda _c=False, k=kind: self.add_requested.emit(k)
            )
