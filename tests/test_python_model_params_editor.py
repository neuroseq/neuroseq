"""Tests for the Python-model parameter tree and dialog."""

from __future__ import annotations

import pytest
from pyqtgraph.parametertree import Parameter
from pytestqt.qtbot import QtBot
from qtpy import QtCore
from qtpy import QtGui

from neuroseq.network_gui_registry import NetworkPanelContext
from neuroseq.project import Project
from neuroseq.substrates.python_model.gui.params_editor import PythonModelParamsDialog
from neuroseq.substrates.python_model.gui.params_editor import PythonModelParamsTree
from neuroseq.substrates.python_model.gui.params_editor import edit_python_model_params
from neuroseq.substrates.python_model.gui.setup_panel import PythonModelSetupPanel
from neuroseq.substrates.python_model.network import PythonModelNetwork


@pytest.fixture
def sample_params() -> dict[str, dict]:
    return {
        "num_lat": {
            "value": 50,
            "default": 50,
            "type": "int",
            "group": "Network",
            "description": "Latent neurons.",
        },
        "C_v": {
            "value": 1.0,
            "default": 1.0,
            "type": "float",
            "group": "Neuron",
            "description": "Dendritic capacitance.",
        },
        "E_l": {
            "value": -70.0,
            "default": -70.0,
            "type": "float",
            "group": "Neuron",
            "description": "Leak reversal.",
        },
        "learn": {
            "value": True,
            "default": True,
            "type": "bool",
            "group": "Simulation",
            "description": "Enable plasticity.",
        },
    }


def _find_leaf(tree: PythonModelParamsTree, name: str):
    for group in tree.root.children():
        for leaf in group.children():
            if leaf.name() == name:
                return leaf
    raise AssertionError(f"Parameter {name!r} not found in tree")


def test_tree_groups_and_types(qtbot: QtBot, sample_params):
    tree = PythonModelParamsTree(sample_params)
    qtbot.addWidget(tree)

    group_names = [g.name() for g in tree.root.children()]
    # Groups appear in insertion order of params_dict.
    assert group_names == ["Network", "Neuron", "Simulation"]

    assert _find_leaf(tree, "num_lat").type() == "int"
    assert _find_leaf(tree, "C_v").type() == "float"
    assert _find_leaf(tree, "learn").type() == "bool"


def test_tree_edit_writes_back_to_dict(qtbot: QtBot, sample_params):
    tree = PythonModelParamsTree(sample_params)
    qtbot.addWidget(tree)

    leaf = _find_leaf(tree, "num_lat")
    leaf.setValue(12)
    assert sample_params["num_lat"]["value"] == 12

    bool_leaf = _find_leaf(tree, "learn")
    bool_leaf.setValue(False)
    assert sample_params["learn"]["value"] is False


def test_dialog_edits_a_copy_of_the_network_params(qtbot: QtBot, sample_params):
    network = PythonModelNetwork("module:tests.python_model_stub", sample_params)
    dialog = PythonModelParamsDialog(network)
    qtbot.addWidget(dialog)

    assert dialog.params == network.params
    assert dialog.params is not network.params
    leaf = _find_leaf(dialog.params_tree, "num_lat")
    leaf.setValue(7)
    assert dialog.params["num_lat"]["value"] == 7
    assert network.params["num_lat"]["value"] == 50


@pytest.mark.parametrize("accepted", [True, False])
def test_shared_edit_operation_only_applies_accepted_changes(
    monkeypatch, sample_params, accepted
) -> None:
    network = PythonModelNetwork("module:tests.python_model_stub", sample_params)
    project = Project()

    def exec_dialog(dialog):
        dialog.params["num_lat"]["value"] = 12
        return accepted

    monkeypatch.setattr(PythonModelParamsDialog, "exec", exec_dialog)

    assert edit_python_model_params(network, project, None) is accepted
    if accepted:
        assert network.params["num_lat"]["value"] == 12
        assert project.dirty
    else:
        assert network.params["num_lat"]["value"] == 50
        assert not project.dirty


def test_python_model_setup_panel_supports_substrate_specific_presentation(
    qtbot: QtBot, sample_params
) -> None:
    network = PythonModelNetwork("module:tests.python_model_stub", sample_params)
    panel = PythonModelSetupPanel(
        network,
        Project(),
        NetworkPanelContext(),
        source_label="ELiSe rate network",
        show_reload=False,
    )
    qtbot.addWidget(panel)

    assert panel.lbl_source.text() == "ELiSe rate network"
    assert panel.btn_reload.isHidden()


def test_context_menu_event_passes_through_on_item_hit(
    qtbot: QtBot, sample_params, monkeypatch
) -> None:
    tree = PythonModelParamsTree(sample_params)
    qtbot.addWidget(tree)

    calls: list[object] = []
    monkeypatch.setattr(tree, "itemAt", lambda pos: object())
    monkeypatch.setattr(
        Parameter,
        "contextMenuEvent",
        lambda self, ev: calls.append(ev),
        raising=False,
    )
    monkeypatch.setattr(
        "pyqtgraph.parametertree.ParameterTree.contextMenuEvent",
        lambda self, ev: calls.append(ev),
    )

    event = QtGui.QContextMenuEvent(
        QtGui.QContextMenuEvent.Reason.Mouse,
        QtCore.QPoint(1, 1),
    )
    tree.contextMenuEvent(event)
    assert calls == [event]
