"""Recorded networks, attaching data to networks, plugin kind checks
(refactor phase 12)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from neuroseq.analysis_plugins import AnalysisPlugin
from neuroseq.analysis_plugins import discover_analysis_plugins
from neuroseq.analysis_plugins import kind_problem
from neuroseq.core.capabilities import ObservableKind
from neuroseq.data import Experiment
from neuroseq.data import SpikeData
from neuroseq.data import TraceData
from neuroseq.data_kinds import infer_kind
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.substrates.recorded.network import RecordedNetwork

ALL = SaveLoadOptions(True, True, True, True)


def _voltage() -> TraceData:
    return TraceData("Vm", np.zeros((3, 10)), np.arange(3), "mV", 0.001)


def test_kinds_are_inferred_from_units_and_names() -> None:
    assert infer_kind(_voltage()) == ObservableKind.MEMBRANE_VOLTAGE
    dff = TraceData("dF/F", np.zeros((1, 3)), np.arange(1), "dF/F", 1 / 30)
    assert infer_kind(dff) == ObservableKind.DFF
    deconvolved = SpikeData("Deconvolved spikes", np.array([0]), np.array([0.1]))
    assert infer_kind(deconvolved) == ObservableKind.DECONVOLVED_SPIKES
    assert infer_kind(SpikeData("s", np.array([0]), np.array([0.1]))) == (
        ObservableKind.SPIKES
    )
    assert infer_kind(TraceData("x", np.zeros((1, 2)), np.arange(1), "", 1)) is None


def test_attaching_a_group_fills_its_kinds_and_grows_the_network(tmp_path) -> None:
    project = Project()
    project.add_experiment(Experiment("cell 1", 0.01, [], [_voltage()]))
    assert project.unattached_groups() == ["cell 1"]
    network = RecordedNetwork(name="Patch rig", source="cell1.ibw")
    project.add_network(network)
    project.attach_group("cell 1", network.id)
    group = project.experiments["cell 1"]
    assert group.network_id == network.id
    assert group.kinds == {"Vm": "membrane_voltage"}
    assert len(network.neurons()) == 3
    assert network.capabilities().observable(ObservableKind.MEMBRANE_VOLTAGE)
    assert not network.capabilities().controllable
    assert project.unattached_groups() == []
    # Never the network Run falls back to.
    assert project.active_network() is None

    project.save(tmp_path / "rec.nseq", SaveLoadOptions(True, False, True, True))
    loaded = Project(tmp_path / "rec.nseq")
    (again,) = loaded.networks.values()
    assert isinstance(again, RecordedNetwork)
    assert (again.n_neurons, again.kinds, again.source) == (
        3,
        ("membrane_voltage",),
        "cell1.ibw",
    )
    assert loaded.experiments["cell 1"].network_id == again.id
    project.history.undo()
    assert project.experiments["cell 1"].network_id is None


def test_legacy_groups_load_unattached(tmp_path) -> None:
    import shutil

    archives = Path(__file__).resolve().parent / "data" / "archives"
    shutil.copyfile(archives / "v2_bio_only.nseq", tmp_path / "bio.nseq")
    project = Project(tmp_path / "bio.nseq")
    assert set(project.unattached_groups()) == set(project.experiments)


def _plugin(requires=frozenset()) -> AnalysisPlugin:
    return AnalysisPlugin("p", "Membrane fit", "", lambda *a: None, requires=requires)


def test_plugins_refuse_data_of_another_kind() -> None:
    voltage_only = _plugin(frozenset({ObservableKind.MEMBRANE_VOLTAGE}))
    assert kind_problem(voltage_only, ObservableKind.MEMBRANE_VOLTAGE) is None
    problem = kind_problem(voltage_only, ObservableKind.DFF)
    assert problem is not None and "membrane voltage" in problem and "dff" in problem
    # Unknown kinds (legacy data) and undeclared plugins are allowed.
    assert kind_problem(voltage_only, None) is None
    assert kind_problem(_plugin(), ObservableKind.DFF) is None


def test_bundled_voltage_plugins_declare_what_they_need() -> None:
    plugins = {p.id: p for p in discover_analysis_plugins()}
    for plugin_id in ("membrane_parameters", "epsp_amplitudes"):
        assert plugins[plugin_id].requires == {ObservableKind.MEMBRANE_VOLTAGE}
    assert plugins["mean_activity"].requires == frozenset()


@pytest.fixture
def gui(qtbot):
    from neuroseq.project_workspace import ProjectWorkspace

    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    widget.update_project(Project())
    yield widget
    widget.close()


def test_an_import_can_start_a_recorded_network(gui) -> None:
    from neuroseq.add_experiment_data_dialog import NEW_RECORDED_NETWORK
    from neuroseq.add_experiment_data_dialog import AddExperimentDataDialog

    experiment = Experiment("cell 2", 0.01, [], [_voltage()])
    dialog = AddExperimentDataDialog(experiment, gui.project)
    labels = [dialog.cmb_network.itemText(i) for i in range(dialog.cmb_network.count())]
    assert labels == ["None", "New recorded network…"]
    dialog.cmb_network.setCurrentIndex(1)
    assert dialog.network_choice == NEW_RECORDED_NETWORK
    gui.project.add_experiment(experiment)
    gui._attach_imported_group("cell 2", dialog.network_choice)
    (network,) = gui.project.networks.values()
    assert network.substrate == "recorded" and network.name == "cell 2"
    assert gui.project.experiments["cell 2"].network_id == network.id


def test_the_tree_attaches_unattached_groups(gui) -> None:
    gui.project.add_experiment(Experiment("old", 0.01, [], [_voltage()]))
    network = RecordedNetwork(name="Rig")
    gui.project.add_network(network)
    tree = gui.project_tree
    tree.refresh()
    menu = tree.context_menu(tree.require_node("group:old"))
    attach = next(a for a in menu.actions() if a.text() == "Attach to network")
    rig = next(a for a in attach.menu().actions() if a.text() == "Rig")
    rig.trigger()
    assert gui.project.experiments["old"].network_id == network.id


def test_a_plugin_refuses_the_wrong_data_in_the_workspace(
    gui, qmessagebox_calls
) -> None:
    calls: list = []
    plugin = AnalysisPlugin(
        "p",
        "Membrane fit",
        "",
        lambda *a: calls.append(a),
        open_dialog=lambda *a: calls.append(a),
        requires=frozenset({ObservableKind.MEMBRANE_VOLTAGE}),
    )
    dff = TraceData("dF/F", np.zeros((1, 3)), np.arange(1), "dF/F", 1 / 30)
    gui._custom_analysis(dff, plugin, False, None, None)
    assert not calls
    assert "membrane voltage" in qmessagebox_calls[-1]["text"]
    gui._custom_analysis(_voltage(), plugin, False, None, None)
    assert len(calls) == 1
