"""GUI contributions of the network substrates (Qt; not in core).

Each substrate registers a :class:`SubstrateGui` saying how the Project
tree adds a network of its kind, edits one and which icon shows it. The built-in substrates
register here; a plugin substrate may call :func:`register_substrate_gui`.
"""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from qtpy import QtWidgets

from neuroseq.core.network import NeuralNetwork
from neuroseq.core.substrates import substrate
from neuroseq.core.substrates import unavailable_substrates

if TYPE_CHECKING:
    from neuroseq.project import Project


DEFAULT_NETWORK_ICON = "mdi6.graph-outline"


@dataclass(frozen=True)
class SubstrateGui:
    kind: str
    #: Label of the "Add network" menu entry.
    label: str
    #: Asks what it needs and adds a network to the project; returns it, or
    #: None when the user cancelled.
    add: Callable[[Project, QtWidgets.QWidget], NeuralNetwork | None]
    #: Opens the network's configuration editor (None: nothing to edit).
    edit: Callable[[NeuralNetwork, Project, QtWidgets.QWidget], bool] | None = None
    #: qtawesome icon name of the substrate's networks.
    icon: str = DEFAULT_NETWORK_ICON


_registry: dict[str, SubstrateGui] = {}


def register_substrate_gui(gui: SubstrateGui) -> None:
    _registry[gui.kind] = gui


def substrate_guis() -> dict[str, SubstrateGui]:
    _register_builtins()
    return dict(_registry)


def substrate_icon(kind: str) -> str:
    gui = substrate_guis().get(kind)
    return gui.icon if gui is not None else DEFAULT_NETWORK_ICON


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


def _add_brian2(project: Project, parent: QtWidgets.QWidget) -> NeuralNetwork | None:
    from neuroseq.substrates.brian2.adapter import add_brian2_network

    return add_brian2_network(project)


def _add_python_model(
    project: Project, parent: QtWidgets.QWidget
) -> NeuralNetwork | None:
    from neuroseq.substrates.python_model.adapter import add_python_model_network
    from neuroseq.substrates.python_model.adapter import default_name

    filename, _ = QtWidgets.QFileDialog.getOpenFileName(
        parent, "Python model with a simulate() function", "", "Python (*.py)"
    )
    if not filename:
        return None
    source = str(pathlib.Path(filename).resolve())
    network = add_python_model_network(project, source, name=default_name(source))
    if network.simulate_function is None:
        project.remove_network(network.id)
        QtWidgets.QMessageBox.critical(
            parent,
            "Error loading simulate function",
            f"Could not load a simulate function from {source}: "
            f"{network.fault_message}",
        )
        return None
    # A model just loaded is what the user wants to run next.
    project.set_active_network(network.id)
    return network


def _edit_python_model(
    network: NeuralNetwork, project: Project, parent: QtWidgets.QWidget
) -> bool:
    from neuroseq.substrates.python_model.gui.params_editor import (
        PythonModelParamsDialog,
    )

    dialog = PythonModelParamsDialog(network, parent=parent)  # type: ignore[arg-type]
    if not dialog.exec():
        return False
    network.params = dialog.params  # type: ignore[attr-defined]
    project.mark_dirty()
    return True


def _add_bss2(project: Project, parent: QtWidgets.QWidget) -> NeuralNetwork | None:
    from neuroseq.substrates.bss2.adapter import Bss2Network

    network = Bss2Network(name=_unique(project, "BrainScaleS-2"))
    project.add_network(network)
    return network


def _add_slice(project: Project, parent: QtWidgets.QWidget) -> NeuralNetwork | None:
    from neuroseq.substrates.slice.adapter import SliceNetwork

    name, ok = QtWidgets.QInputDialog.getText(
        parent,
        "Add slice network",
        "Name of the slice field of view (one slice, one field of view):",
        text=_unique(project, "Slice"),
    )
    if not ok or not name.strip():
        return None
    network = SliceNetwork(name=name.strip())
    project.add_network(network)
    return network


def _edit_slice(
    network: NeuralNetwork, project: Project, parent: QtWidgets.QWidget
) -> bool:
    dialog = SlicePreparationDialog(network.slice_state.preparation, parent)  # type: ignore[attr-defined]
    if not dialog.exec():
        return False
    network.slice_state.preparation = dialog.preparation()  # type: ignore[attr-defined]
    project.mark_dirty()
    return True


class SlicePreparationDialog(QtWidgets.QDialog):
    """Biological metadata of a slice network (makes later links possible)."""

    FIELDS = (
        ("slice_id", "Slice id"),
        ("div", "Days in vitro"),
        ("indicator", "Calcium indicator"),
        ("opsins", "Opsin(s), comma separated"),
        ("notes", "Notes"),
    )

    def __init__(self, preparation: dict, parent: QtWidgets.QWidget | None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Slice preparation")
        form = QtWidgets.QFormLayout(self)
        self.edits: dict[str, QtWidgets.QLineEdit] = {}
        for key, label in self.FIELDS:
            value = preparation.get(key, "")
            if isinstance(value, list | tuple):
                value = ", ".join(str(v) for v in value)
            edit = QtWidgets.QLineEdit(str(value), self)
            self.edits[key] = edit
            form.addRow(label, edit)
        self._extra = {k: v for k, v in preparation.items() if k not in self.edits}
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def preparation(self) -> dict:
        result = dict(self._extra)
        for key, edit in self.edits.items():
            text = edit.text().strip()
            if not text:
                continue
            if key == "opsins":
                result[key] = [part.strip() for part in text.split(",") if part.strip()]
            elif key == "div" and text.isdigit():
                result[key] = int(text)
            else:
                result[key] = text
        return result


def _unique(project: Project, base: str) -> str:
    from neuroseq.data_names import unique_name

    return unique_name(base, (n.name for n in project.networks.values()))


def _register_builtins() -> None:
    if "brian2" in _registry:
        return
    register_substrate_gui(
        SubstrateGui("brian2", "Brian2 model", _add_brian2, icon="mdi6.brain")
    )
    register_substrate_gui(
        SubstrateGui(
            "python_model",
            "Python model (.py)…",
            _add_python_model,
            _edit_python_model,
            icon="mdi6.language-python",
        )
    )
    register_substrate_gui(
        SubstrateGui("bss2", "BrainScaleS-2 chip", _add_bss2, icon="mdi6.chip")
    )
    register_substrate_gui(
        SubstrateGui(
            "slice",
            "Slice field of view…",
            _add_slice,
            _edit_slice,
            icon="mdi6.microscope",
        )
    )
