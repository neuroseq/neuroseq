"""The Project tree: inputs, networks, data and links in one place.

Renders :func:`project_tree_model.build_tree` and writes what the user picks
into the workspace's :class:`WorkspaceSelection`. Its context menus change
the project only through :class:`Project` methods (``data_actions``,
``network_gui_registry``), then emit :attr:`ProjectTree.project_changed`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from qtpy import QtCore
from qtpy import QtGui
from qtpy import QtWidgets

from neuroseq import data_actions
from neuroseq.data_badges import KIND_LABELS
from neuroseq.icon_manager import icons
from neuroseq.network_gui_registry import add_unavailable_reason
from neuroseq.network_gui_registry import addable_substrate_guis
from neuroseq.network_gui_registry import substrate_guis
from neuroseq.network_gui_registry import substrate_icon
from neuroseq.project_tree_model import SECTION_DATA
from neuroseq.project_tree_model import Action
from neuroseq.project_tree_model import NodeKind
from neuroseq.project_tree_model import TreeNode
from neuroseq.project_tree_model import build_tree
from neuroseq.project_tree_model import runnable
from neuroseq.workspace_selection import any_data_name

if TYPE_CHECKING:
    from neuroseq.core.network import NeuralNetwork
    from neuroseq.gui_settings import GuiSettings
    from neuroseq.project import Project
    from neuroseq.workspace_selection import WorkspaceSelection

_ID_ROLE = QtCore.Qt.ItemDataRole.UserRole + 1


class ProjectTree(QtWidgets.QWidget):
    #: The project changed through a tree action (rename, delete, networks…).
    project_changed = QtCore.Signal()
    #: The networks or the active network changed (executors need attaching).
    networks_changed = QtCore.Signal()
    #: A short message for the status bar (e.g. why a selection was refused).
    message = QtCore.Signal(str)
    #: "Compare broadcast" on a group: the broadcast id.
    compare_broadcast_requested = QtCore.Signal(str)

    def __init__(
        self,
        selection: WorkspaceSelection,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.selection = selection
        self.project: Project | None = None
        self.nodes: list[TreeNode] = []
        self._by_id: dict[str, TreeNode] = {}
        #: Menu shown for input nodes (the input editor's array operations).
        self.input_menu: QtWidgets.QMenu | None = None
        #: Why the active network cannot change now (None: it can).
        self.active_lock: Callable[[], str | None] = lambda: None
        self._expanded: set[str] | None = None
        #: Node ids of the previous build (new ones get the default expansion).
        self._seen: set[str] = set()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.filter_edit = QtWidgets.QLineEdit(self)
        self.filter_edit.setPlaceholderText("Filter…")
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.textChanged.connect(lambda _text: self._apply_filter())
        #: Data filters: only one network's data, only one kind of data.
        self.network_filter: str | None = None
        self.kind_filter: str | None = None
        #: Colours follow the theme (set_theme).
        self.theme = "light"
        filters = QtWidgets.QHBoxLayout()
        filters.setContentsMargins(0, 0, 0, 0)
        filters.addWidget(self.filter_edit, 1)
        self.cmb_kind = QtWidgets.QComboBox(self)
        self.cmb_kind.setToolTip("Show only data of one kind")
        self.cmb_kind.activated.connect(self._kind_chosen)
        filters.addWidget(self.cmb_kind)
        layout.addLayout(filters)
        self.btn_network_filter = QtWidgets.QToolButton(self)
        self.btn_network_filter.setToolButtonStyle(
            QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self.btn_network_filter.setToolTip("Show the data of every network again")
        self.btn_network_filter.clicked.connect(lambda: self.set_network_filter(None))
        self.btn_network_filter.hide()
        layout.addWidget(self.btn_network_filter)
        self.model = QtGui.QStandardItemModel(self)
        self.view = QtWidgets.QTreeView(self)
        self.view.setModel(self.model)
        self.view.setHeaderHidden(True)
        self.view.setUniformRowHeights(True)
        self.view.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.view.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.view.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._show_context_menu)
        self.view.clicked.connect(self._on_clicked)
        self.view.activated.connect(self._on_clicked)
        self.view.doubleClicked.connect(self._on_double_clicked)
        layout.addWidget(self.view)
        self.selection.subscribe_weak(self._on_selection_changed)

    # ----------------------------------------------------------------- dock
    def dock_beside(
        self, content: QtWidgets.QWidget, settings: GuiSettings
    ) -> QtWidgets.QSplitter:
        """A splitter with this tree left of ``content``; its width and
        visibility are kept in ``settings`` (old settings: the defaults)."""
        self._settings = settings
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self)
        splitter.addWidget(content)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([settings.project_tree_width, 1500])

        def remember_width(*_args: object) -> None:
            width = splitter.sizes()[0]
            if width > 0 and width != settings.project_tree_width:
                settings.project_tree_width = width

        splitter.splitterMoved.connect(remember_width)
        self.setVisible(settings.project_tree_visible)
        return splitter

    def remember_visible(self, visible: bool) -> None:
        settings = getattr(self, "_settings", None)
        if settings is not None and settings.project_tree_visible != visible:
            settings.project_tree_visible = visible

    # ------------------------------------------------------------- building
    def set_project(self, project: Project | None) -> None:
        if project is not self.project:
            self._expanded = None
            self._seen = set()
        self.project = project
        self.refresh()

    def refresh(self) -> None:
        """Rebuild from the project, keeping expanded nodes and the current one."""
        if self._expanded is not None or self.model.rowCount():
            self._expanded = self._expanded_ids()
        current = self._node_at(self.view.currentIndex())
        current_id = current.id if current is not None else None
        self.model.clear()
        self.nodes = (
            build_tree(self.project, self.selection, self.theme) if self.project else []
        )
        self._by_id = {n.id: n for root in self.nodes for n in root.walk()}
        root_item = self.model.invisibleRootItem()
        assert root_item is not None
        for node in self.nodes:
            root_item.appendRow(self._item(node))
        self._fill_kind_filter()
        self._restore_expansion()
        self._mark_selection()
        if current_id is not None:
            index = self.index_of(current_id)
            if index.isValid():
                self.view.setCurrentIndex(index)
        self._apply_filter()

    def _item(self, node: TreeNode) -> QtGui.QStandardItem:
        text = f"{node.label}   {node.state}" if node.state else node.label
        item = QtGui.QStandardItem(text)
        item.setData(node.id, _ID_ROLE)
        item.setToolTip(node.tooltip)
        icon_name = node.icon
        if icon_name.startswith("substrate:"):
            icon_name = substrate_icon(icon_name.removeprefix("substrate:"))
        if icon_name:
            # Data and networks wear their network's colour.
            if node.color:
                item.setIcon(icons.icon(icon_name, color=node.color))
            else:
                item.setIcon(icons.icon(icon_name))
        if node.bold or node.kind == NodeKind.SECTION:
            font = item.font()
            font.setBold(True)
            item.setFont(font)
        if node.kind == NodeKind.NETWORK and self.project is not None:
            network = self.project.networks.get(node.payload["network_id"])
            if network is not None and not runnable(network):
                item.setForeground(
                    self.palette().brush(
                        QtGui.QPalette.ColorGroup.Disabled,
                        QtGui.QPalette.ColorRole.Text,
                    )
                )
        for child in node.children:
            item.appendRow(self._item(child))
        return item

    def _expanded_ids(self) -> set[str]:
        expanded = set()

        def visit(parent: QtCore.QModelIndex) -> None:
            for row in range(self.model.rowCount(parent)):
                index = self.model.index(row, 0, parent)
                if self.view.isExpanded(index):
                    expanded.add(str(index.data(_ID_ROLE)))
                visit(index)

        visit(QtCore.QModelIndex())
        return expanded

    def _restore_expansion(self) -> None:
        def visit(parent: QtCore.QModelIndex) -> None:
            for row in range(self.model.rowCount(parent)):
                index = self.model.index(row, 0, parent)
                node_id = str(index.data(_ID_ROLE))
                node = self._by_id.get(node_id)
                if self._expanded is None or node_id not in self._seen:
                    # New nodes: open the sections and the data folders.
                    expand = node is not None and node.kind in (
                        NodeKind.SECTION,
                        NodeKind.DATA_FOLDER,
                    )
                else:
                    expand = node_id in self._expanded
                self.view.setExpanded(index, expand)
                visit(index)

        visit(QtCore.QModelIndex())
        self._seen = set(self._by_id)
        if self._expanded is None:
            self._expanded = self._expanded_ids()

    def _mark_selection(self) -> None:
        """Underline the nodes the workspace shows (input, data sets, network)."""
        shown = set()
        if self.selection.input:
            shown.add(f"input:{self.selection.input}")
        if self.selection.network_id:
            shown.add(f"network:{self.selection.network_id}")
        names = {self.selection.trace, self.selection.spike, self.selection.synapse}
        for node in self._by_id.values():
            if node.kind == NodeKind.DATASET and node.payload["name"] in names:
                shown.add(node.id)
        for node_id, item in self._items():
            font = item.font()
            font.setUnderline(node_id in shown)
            item.setFont(font)

    def _items(self):
        stack = [self.model.item(row) for row in range(self.model.rowCount())]
        while stack:
            item = stack.pop()
            if item is None:
                continue
            yield str(item.data(_ID_ROLE)), item
            stack.extend(item.child(row) for row in range(item.rowCount()))

    def _passes_data_filters(self, node: TreeNode) -> bool:
        """Groups of the filtered network only; data sets of the filtered kind
        only (a group shows when one of its data sets does)."""
        if node.kind == NodeKind.GROUP:
            if (
                self.network_filter
                and node.payload["network_id"] != self.network_filter
            ):
                return False
            if self.kind_filter:
                return any(self._passes_data_filters(c) for c in node.children)
            return True
        if node.kind == NodeKind.DATASET:
            return not self.kind_filter or node.payload.get("kind") == self.kind_filter
        return True

    def _apply_filter(self) -> None:
        text = self.filter_edit.text().strip().lower()

        def visit(parent: QtCore.QModelIndex, parent_ok: bool) -> bool:
            any_visible = False
            for row in range(self.model.rowCount(parent)):
                index = self.model.index(row, 0, parent)
                node = self._by_id.get(str(index.data(_ID_ROLE)))
                passes = node is None or self._passes_data_filters(node)
                child_visible = visit(index, parent_ok and passes)
                own = (
                    parent_ok
                    and passes
                    and (not text or (node is not None and text in node.label.lower()))
                )
                is_section = node is not None and node.kind == NodeKind.SECTION
                is_folder = node is not None and node.kind == NodeKind.DATA_FOLDER
                if is_folder and (self.network_filter or self.kind_filter):
                    own = False  # a folder shows when its groups do
                visible = own or child_visible or is_section
                self.view.setRowHidden(row, parent, not visible)
                if visible and text and child_visible:
                    self.view.setExpanded(index, True)
                any_visible = any_visible or own or child_visible
            return any_visible

        visit(QtCore.QModelIndex(), True)

    def set_network_filter(self, network_id: str | None) -> None:
        """Show only the data of ``network_id`` (None: every network's)."""
        self.network_filter = network_id
        network = self.project.networks.get(network_id or "") if self.project else None
        if network is not None:
            self.btn_network_filter.setText(f"Data of {network.name}  ✕")
            self.btn_network_filter.show()
        else:
            self.network_filter = None
            self.btn_network_filter.hide()
        self._apply_filter()

    def set_kind_filter(self, kind: str | None) -> None:
        self.kind_filter = kind or None
        index = self.cmb_kind.findData(self.kind_filter)
        self.cmb_kind.setCurrentIndex(max(0, index))
        self._apply_filter()

    def _kind_chosen(self, index: int) -> None:
        self.set_kind_filter(self.cmb_kind.itemData(index))

    def _fill_kind_filter(self) -> None:
        kinds = sorted(
            {
                n.payload["kind"]
                for n in self._by_id.values()
                if n.kind == NodeKind.DATASET and n.payload.get("kind")
            }
        )
        self.cmb_kind.blockSignals(True)
        self.cmb_kind.clear()
        self.cmb_kind.addItem("All kinds", None)
        for kind in kinds:
            self.cmb_kind.addItem(KIND_LABELS.get(kind, kind), kind)
        if self.kind_filter not in kinds:
            self.kind_filter = None
        self.cmb_kind.setCurrentIndex(max(0, self.cmb_kind.findData(self.kind_filter)))
        self.cmb_kind.blockSignals(False)
        self.cmb_kind.setVisible(bool(kinds))

    def set_theme(self, theme: str) -> None:
        if theme != self.theme:
            self.theme = theme
            self.refresh()

    # -------------------------------------------------------------- lookups
    def _node_at(self, index: QtCore.QModelIndex) -> TreeNode | None:
        if not index.isValid():
            return None
        return self._by_id.get(str(index.data(_ID_ROLE)))

    def node(self, node_id: str) -> TreeNode | None:
        return self._by_id.get(node_id)

    def require_node(self, node_id: str) -> TreeNode:
        node = self._by_id.get(node_id)
        if node is None:
            raise KeyError(node_id)
        return node

    def index_of(self, node_id: str) -> QtCore.QModelIndex:
        for found_id, item in self._items():
            if found_id == node_id:
                return item.index()
        return QtCore.QModelIndex()

    def selected_nodes(self) -> list[TreeNode]:
        nodes = []
        for index in self.view.selectionModel().selectedIndexes():
            node = self._node_at(index)
            if node is not None:
                nodes.append(node)
        return nodes

    def focus_data(self) -> None:
        """Show the Data branch (File ▸ Manage Data)."""
        index = self.index_of(SECTION_DATA)
        if index.isValid():
            self.view.setExpanded(index, True)
            self.view.scrollTo(
                index, QtWidgets.QAbstractItemView.ScrollHint.PositionAtTop
            )
            self.view.setCurrentIndex(index)
        self.view.setFocus()

    # ------------------------------------------------------------ selecting
    def _on_clicked(self, index: QtCore.QModelIndex) -> None:
        node = self._node_at(index)
        if node is not None:
            self.select_node(node)

    def select_node(self, node: TreeNode | str) -> None:
        """Show what ``node`` points at (as a click on it does)."""
        if isinstance(node, str):
            found = self._by_id.get(node)
            if found is None:
                raise KeyError(node)
            node = found
        if node.kind == NodeKind.INPUT:
            refused = self.selection.request("input", node.payload["stim"])
            if refused:
                self.message.emit(refused)
                self._mark_selection()
        elif node.kind == NodeKind.DATASET:
            field = node.payload["field"]
            if field:
                if field != "any_data":  # e.g. a curve: only the All data view
                    self.selection.set(field, node.payload["name"])
                self.selection.set_any_data(
                    any_data_name(node.payload["name"], node.payload["data_type"])
                )
        elif node.kind == NodeKind.NETWORK:
            self.selection.set_network_id(node.payload["network_id"])

    def _on_double_clicked(self, index: QtCore.QModelIndex) -> None:
        node = self._node_at(index)
        if node is not None and Action.MAKE_ACTIVE in node.actions:
            self.make_active(node)

    def _on_selection_changed(self, _field: str, _value: str | None) -> None:
        self._mark_selection()

    # -------------------------------------------------------------- actions
    def _show_context_menu(self, position: QtCore.QPoint) -> None:
        node = self._node_at(self.view.indexAt(position))
        if node is None:
            return
        if not self.view.selectionModel().isSelected(self.view.indexAt(position)):
            self.view.setCurrentIndex(self.view.indexAt(position))
        menu = self.context_menu(node)
        if not menu.isEmpty():
            menu.exec(self.view.viewport().mapToGlobal(position))

    def context_menu(self, node: TreeNode) -> QtWidgets.QMenu:
        """The context menu of ``node`` (built fresh; tests trigger its actions)."""
        if Action.INPUT_OPERATIONS in node.actions and self.input_menu is not None:
            self.select_node(node)
            return self.input_menu
        menu = QtWidgets.QMenu(self)
        menu.setToolTipsVisible(True)

        def add(text: str, slot) -> QtGui.QAction:
            action = menu.addAction(text)
            assert action is not None
            action.triggered.connect(lambda _checked=False: slot())
            return action

        if Action.ADD_NETWORK in node.actions:
            add_menu = menu.addMenu("Add network")
            assert add_menu is not None
            for kind, gui in addable_substrate_guis().items():
                action = add_menu.addAction(icons.icon(gui.icon), gui.label)
                assert action is not None
                reason = (
                    add_unavailable_reason(self.project, kind) if self.project else ""
                )
                action.setEnabled(reason is None)
                if reason:
                    action.setToolTip(reason)
                action.triggered.connect(lambda _c=False, k=kind: self.add_network(k))
            add_menu.setToolTipsVisible(True)
        if Action.COMPARE_BROADCAST in node.actions:
            add(
                "Compare broadcast",
                lambda: self.compare_broadcast_requested.emit(
                    node.payload["broadcast_id"]
                ),
            )
        if Action.MAKE_ACTIVE in node.actions:
            add("Make active", lambda: self.make_active(node))
        if Action.RENAME in node.actions:
            add("Rename…", lambda: self.rename(node))
        if Action.DESCRIBE in node.actions:
            add("Edit description…", lambda: self.describe(node))
        if Action.EDIT_NETWORK in node.actions:
            action = add("Edit…", lambda: self.edit_network(node))
            edit_gui = substrate_guis().get(node.payload["substrate"])
            action.setEnabled(edit_gui is not None and edit_gui.edit is not None)
        if Action.ATTACH_TO in node.actions and self.project is not None:
            attach_menu = menu.addMenu("Attach to network")
            assert attach_menu is not None
            for network in self.project.networks.values():
                action = attach_menu.addAction(network.name)
                assert action is not None
                action.triggered.connect(
                    lambda _c=False, n=network.id: self.attach(node, n)
                )
            if attach_menu.isEmpty():
                action = attach_menu.addAction("No networks")
                assert action is not None
                action.setEnabled(False)
        if Action.FILTER_BY_NETWORK in node.actions:
            add(
                "Show data from this network",
                lambda: self.set_network_filter(node.payload["network_id"]),
            )
        if Action.DELETE in node.actions:
            menu.addSeparator()
            add("Delete…", self.delete_selected)
        if Action.REMOVE_NETWORK in node.actions:
            menu.addSeparator()
            add("Remove network…", lambda: self.remove_network(node))
        return menu

    def _changed(self, networks: bool = False) -> None:
        self.refresh()
        if networks:
            self.networks_changed.emit()
        self.project_changed.emit()

    def add_network(self, kind: str) -> NeuralNetwork | None:
        if self.project is None:
            return None
        reason = add_unavailable_reason(self.project, kind)
        if reason is not None:
            QtWidgets.QMessageBox.information(self, "Add network", reason)
            return None
        try:
            add = substrate_guis()[kind].add
            if add is None:
                return None
            active_before = self.project.active_network_id
            network = add(self.project, self)
            locked = self.active_lock()
            if locked is not None and self.project.active_network_id != active_before:
                # A routine runs on the active network: the new one is added
                # but does not take its place.
                self.project.set_active_network(active_before)  # type: ignore[arg-type]
                self.message.emit(locked)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Add network", str(exc))
            return None
        if network is not None:
            self.selection.set_network_id(network.id)
            self._changed(networks=True)
        return network

    def make_active(self, node: TreeNode) -> None:
        if self.project is None:
            return
        locked = self.active_lock()
        if locked is not None:
            self.message.emit(locked)
            return
        self.project.set_active_network(node.payload["network_id"])
        self._changed(networks=True)

    def rename(self, node: TreeNode) -> None:
        if self.project is None:
            return
        kind = {
            NodeKind.GROUP: "data group",
            NodeKind.DATASET: "data set",
            NodeKind.NETWORK: "network",
        }[node.kind]
        name, ok = QtWidgets.QInputDialog.getText(
            self, f"Rename {kind}", "Name:", text=node.label
        )
        if not ok:
            return
        try:
            data_actions.rename(self.project, node, name)
        except (KeyError, ValueError) as error:
            message = error.args[0] if error.args else str(error)
            QtWidgets.QMessageBox.warning(self, "Cannot rename", str(message))
            return
        self._changed(networks=node.kind == NodeKind.NETWORK)

    def describe(self, node: TreeNode) -> None:
        if self.project is None:
            return
        text, ok = QtWidgets.QInputDialog.getMultiLineText(
            self,
            "Edit description",
            f"Description of '{node.label}':",
            data_actions.description(self.project, node),
        )
        if not ok:
            return
        data_actions.describe(self.project, node, text)
        self._changed()

    def delete_selected(self) -> None:
        if self.project is None:
            return
        deletion = data_actions.plan_deletion(self.selected_nodes())
        if not deletion:
            return
        reply = QtWidgets.QMessageBox.question(
            self,
            "Confirm Deletion",
            deletion.question(),
            QtWidgets.QMessageBox.StandardButton.Yes
            | QtWidgets.QMessageBox.StandardButton.No,
            QtWidgets.QMessageBox.StandardButton.No,
        )
        if reply != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        data_actions.delete(self.project, deletion)
        self._changed()

    def attach(self, node: TreeNode, network_id: str | None) -> None:
        if self.project is None:
            return
        data_actions.attach(self.project, node, network_id)
        self._changed(networks=True)

    def edit_network(self, node: TreeNode) -> None:
        if self.project is None:
            return
        network = self.project.networks.get(node.payload["network_id"])
        gui = substrate_guis().get(node.payload["substrate"])
        if network is None or gui is None or gui.edit is None:
            return
        if gui.edit(network, self.project, self):
            self._changed(networks=True)

    # ---------------------------------------------- the Network menu's target
    def menu_network_node(self) -> TreeNode | None:
        """The network the Network menu acts on: the one selected in the
        tree, else the active one."""
        if self.project is None:
            return None
        network_id = self.selection.network_id
        if network_id not in self.project.networks:
            active = self.project.active_network()
            network_id = active.id if active is not None else None
        return self.node(f"network:{network_id}")

    def act_on_menu_network(self, action: str) -> None:
        """Network ▸ Rename… / Remove… / Make active."""
        node = self.menu_network_node()
        if node is not None:
            {
                "rename": self.rename,
                "remove": self.remove_network,
                "make_active": self.make_active,
            }[action](node)

    def show_links(self) -> None:
        """Network ▸ Links… (until a link editor exists: lists the links)."""
        lines = [
            node.label
            for root in self.nodes
            for node in root.walk()
            if node.kind == NodeKind.LINK
        ]
        QtWidgets.QMessageBox.information(
            self,
            "Links",
            "\n".join(lines)
            or "No links. Links say which neurons of two networks are the same cells.",
        )

    def remove_network(self, node: TreeNode) -> None:
        if self.project is None:
            return
        answer = QtWidgets.QMessageBox.question(
            self,
            "Remove network",
            f"Remove the network '{node.label}'? Its data groups stay in the "
            "project. This cannot be undone.",
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        locked = self.active_lock()
        if locked is not None and node.payload["network_id"] == (
            self.project.active_network_id
        ):
            # A routine runs on it.
            self.message.emit(locked)
            return
        self.project.remove_network(node.payload["network_id"])
        self._changed(networks=True)
