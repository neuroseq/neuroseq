"""Editing a Python model's parameters (the parameter-tree schema)."""

from __future__ import annotations

import copy
import logging
from typing import TYPE_CHECKING
from typing import Any

from pyqtgraph.parametertree import Parameter
from pyqtgraph.parametertree import ParameterTree
from qtpy import QtCore
from qtpy import QtGui
from qtpy import QtWidgets

from neuroseq.substrates.python_model.network import PythonModelNetwork

if TYPE_CHECKING:
    from neuroseq.project import Project


class PythonModelParamsTree(ParameterTree):
    """Tree for the flat parameter schema ``{name: {value, default, type,
    group, description}}`` (see ``neuroseq.python_models.pynn_demo.DEFAULT_PARAMS``).

    Top-level rows are the unique ``group`` values; leaves are typed
    (int/float/bool/str) and edits write through to ``params_dict[name]["value"]``.
    The schema is fixed: no rows are added or removed.
    """

    def __init__(
        self,
        params_dict: dict[str, dict],
        parent: QtWidgets.QWidget | None = None,
        showHeader: bool = False,
    ) -> None:
        super().__init__(parent=parent, showHeader=showHeader)
        self.params_dict = params_dict
        self.logger = logging.getLogger(__name__)
        self.name = "python_model_params"
        self._build_tree()

    @staticmethod
    def _param_type(entry_type: str) -> str:
        return {"int": "int", "float": "float", "bool": "bool", "str": "str"}.get(
            entry_type, "str"
        )

    def _build_tree(self, expanded: bool = True) -> None:
        # Preserve insertion order of params_dict for stable group ordering.
        groups: dict[str, list[dict]] = {}
        for name, entry in self.params_dict.items():
            group = entry.get("group", "Other")
            groups.setdefault(group, []).append(
                {
                    "name": name,
                    "type": self._param_type(entry.get("type", "str")),
                    "value": entry["value"],
                    "default": entry.get("default", entry["value"]),
                    "tip": entry.get("description", ""),
                    "removable": False,
                    "renamable": False,
                }
            )
        children = [
            {
                "name": group_name,
                "type": "group",
                "children": child_params,
                "expanded": expanded,
                "removable": False,
                "renamable": False,
            }
            for group_name, child_params in groups.items()
        ]
        self.root = Parameter.create(name=self.name, type="group", children=children)
        self.setParameters(self.root, showTop=False)
        for group in self.root.children():
            if group.type() != "group":
                continue
            for leaf in group.children():
                self._connect_leaf(leaf)

    def _connect_leaf(self, leaf: Parameter) -> None:
        name = leaf.name()

        # sigValueChanged emits (parameter, value): bind the name in a closure
        # so the second positional argument cannot overwrite it.
        def _handler(_param: Any, value: Any, _name: str = name) -> None:
            self._on_value_changed(_name, value)

        leaf.sigValueChanged.connect(_handler)

    def _on_value_changed(self, name: str, value: Any) -> None:
        if name in self.params_dict:
            self.params_dict[name]["value"] = value
            self.logger.debug(f"Python model parameter '{name}' set to {value!r}")

    def contextMenuEvent(self, ev: QtCore.QEvent) -> None:  # type: ignore[override]
        """Schema is fixed: no add/delete; pass clicks on items through."""
        if self.itemAt(ev.pos()):  # type: ignore[attr-defined]
            ParameterTree.contextMenuEvent(self, ev)


class PythonModelParamsDialog(QtWidgets.QDialog):
    """Edits a copy of a Python-model network's parameters; on accept the
    caller copies ``params`` back (``network.params = dialog.params``)."""

    def __init__(
        self, network: PythonModelNetwork, parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__(parent=parent)
        self.setWindowTitle("Model Editor")
        self.network = network
        self.params: dict[str, dict] = copy.deepcopy(network.params)

        layout = QtWidgets.QVBoxLayout()
        nameplate = QtWidgets.QLabel("External Simulation Parameters", parent=self)
        bold_font = QtGui.QFont()
        bold_font.setBold(True)
        nameplate.setFont(bold_font)
        layout.addWidget(nameplate)
        path_label = QtWidgets.QLabel(
            f"Simulate function: {network.source}", parent=self
        )
        path_label.setStyleSheet("color: #888;")
        layout.addWidget(path_label)
        self.params_tree = PythonModelParamsTree(self.params, parent=self)
        layout.addWidget(self.params_tree)
        self.button_box = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        layout.addWidget(self.button_box)
        self.setLayout(layout)
        self.resize(700, 600)


def edit_python_model_params(
    network: PythonModelNetwork,
    project: Project,
    parent: QtWidgets.QWidget | None = None,
) -> bool:
    """Edit a Python-model network's parameters and mark the project changed."""
    dialog = PythonModelParamsDialog(network, parent=parent)
    if not dialog.exec():
        return False
    network.params = dialog.params
    project.mark_dirty()
    return True
