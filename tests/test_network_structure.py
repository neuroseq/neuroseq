"""What a network is made of (UI phase 05): core contract, adapters, view."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from neuroseq.core.neurons import NeuronEntry
from neuroseq.core.neurons import NeuronId
from neuroseq.core.neurons import NeuronLocator
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.core.structure import NetworkStructure
from neuroseq.core.structure import groups_from_tags
from neuroseq.core.structure import network_structure
from neuroseq.core.structure import positions_from_locators
from neuroseq.data import SynapseData
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.segmentation import Segmentation
from neuroseq.substrates.biological_network.adapter import BiologicalNetwork
from tests.fake_network import FakeNetwork
from tests.wait_timeout import WAIT_TIMEOUT_MS


def _registry() -> NeuronRegistry:
    return NeuronRegistry(
        [
            NeuronEntry(
                NeuronId(0),
                "a",
                NeuronLocator("roi", {"x": 1, "y": 2}),
                frozenset({"opsin+"}),
            ),
            NeuronEntry(NeuronId(1), "b", NeuronLocator("roi", {"x": 3, "y": 4})),
        ]
    )


def test_core_helpers() -> None:
    registry = _registry()
    np.testing.assert_array_equal(positions_from_locators(registry), [[1, 2], [3, 4]])
    assert groups_from_tags(registry) == {"opsin+": (NeuronId(0),)}
    structure = NetworkStructure(registry, groups=groups_from_tags(registry))
    assert structure.group_of(NeuronId(0)) == "opsin+"
    assert structure.group_of(NeuronId(1)) == ""
    no_positions = NeuronRegistry.range(2, "x")
    assert positions_from_locators(no_positions) is None
    partial = NeuronRegistry(
        [
            NeuronEntry(NeuronId(0), "a", NeuronLocator("roi", {"roi": 0})),
            NeuronEntry(NeuronId(1), "b", NeuronLocator("roi", {"x": 3, "y": 4})),
        ]
    )
    positions = positions_from_locators(partial)
    assert positions is not None and np.isnan(positions[0]).all()
    np.testing.assert_array_equal(positions[1], [3, 4])


def test_a_network_without_structure_reports_its_neurons() -> None:
    fake = FakeNetwork(n_neurons=3)
    structure = network_structure(fake)
    assert len(structure.neurons) == 3
    assert structure.connectivity is None and structure.positions is None


def test_brian2_structure_has_groups_and_connectivity_after_a_run(qtbot: QtBot) -> None:
    from neuroseq.core.runs import RunStatus
    from neuroseq.example_projects import default_project

    project = default_project()
    network = project.network_of_kind("brian2")
    assert network is not None
    structure = network_structure(network)
    assert {k: len(v) for k, v in structure.groups.items()} == {
        "P": 10,
        "Pe": 8,
        "Pi": 2,
    }
    assert structure.connectivity is not None
    assert structure.connectivity.static() is None  # not built yet: nothing invented
    assert structure.connectivity.over_time == "Cee / wee"
    handle = project.submit_block(
        project.compile_block(network.id, project.prepare_run(network.id, 0.02, 0))
    )
    qtbot.waitUntil(
        lambda: handle.status not in (RunStatus.PENDING, RunStatus.RUNNING),
        timeout=WAIT_TIMEOUT_MS * 4,
    )
    matrix = network_structure(network).connectivity.static()  # type: ignore[union-attr]
    assert matrix is not None and matrix.shape == (10, 10)
    assert np.count_nonzero(matrix) > 0


def _cellpose() -> Segmentation:
    segmentation = np.zeros((20, 20), np.int32)
    segmentation[2:6, 2:6] = 1
    segmentation[10:14, 12:16] = 2
    return Segmentation(
        Path("fov.png"),
        segmentation,
        np.zeros((20, 20, 3), np.uint8),
        None,
        None,
        np.array([1, 2], np.int32),
        None,
    )


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget._close_confirmed = True


def test_the_view_shows_a_biological_network_layout_without_connectivity(
    gui: ProjectWorkspace,
) -> None:
    project = Project()
    network = BiologicalNetwork(name="Network A")
    network.biological_network_state.cell_segmentation = _cellpose()
    project.add_network(network)
    gui.update_project(project)
    gui.selection.set_network_id(network.id)
    view = gui.network_structure_view
    assert view.tab_titles() == ["Neurons", "Layout"]
    assert view.neuron_table.rowCount() == 2
    (points,) = view.scatter_items
    x, y = points.getData()
    expected = positions_from_locators(network.neurons())
    assert expected is not None
    assert sorted(zip(x, y, strict=True)) == sorted(map(tuple, expected))


def test_a_network_with_neurons_only_shows_the_neurons_tab(
    gui: ProjectWorkspace,
) -> None:
    project = Project()
    fake = FakeNetwork(n_neurons=4, name="Chip")
    project.add_network(fake)
    gui.update_project(project)
    gui.selection.set_network_id(fake.id)
    assert gui.network_structure_view.tab_titles() == ["Neurons"]
    gui.selection.set_network_id(None)
    assert gui.network_structure_view.title.text() == "No network selected"


def test_brian2_connectivity_is_the_runs_synapse_data(
    gui: ProjectWorkspace, qtbot: QtBot
) -> None:
    from neuroseq.example_projects import default_project

    gui.update_project(default_project())
    network = gui.project.network_of_kind("brian2")
    assert network is not None
    gui.run_controller.run_on_network(0.02, network.id)
    qtbot.waitUntil(lambda: not gui._background_job.busy, timeout=WAIT_TIMEOUT_MS * 4)
    gui.selection.set_network_id(network.id)
    view = gui.network_structure_view
    assert "Connectivity" in view.tab_titles()
    selected = gui.selection.data(gui.project, "synapse")
    assert isinstance(selected, SynapseData)
    # Same data as the heatmap showed before this view existed.
    np.testing.assert_array_equal(gui.heatmap_widget.data, selected.values.T)
    # Without a selected data set: the network's own weights over time.
    gui.selection.set_synapse(None)
    gui.data_views.show_network_structure()
    assert view.connectivity_source == "over_time"
    # The Heatmap view action still shows it (now in the structure view).
    gui._auto_show_widget(gui.heatmap_widget)
    assert view.tabs.currentWidget() is gui.heatmap_widget
    assert not view.isHidden()


def test_clicking_a_neuron_in_the_layout_reports_it(qtbot: QtBot) -> None:
    from neuroseq.visualization.heatmap_widget import HeatmapWidget
    from neuroseq.visualization.network_structure_view import NetworkStructureView

    view = NetworkStructureView(HeatmapWidget())
    qtbot.addWidget(view)
    project = Project()
    network = BiologicalNetwork(name="S")
    network.biological_network_state.cell_segmentation = _cellpose()
    project.add_network(network)
    view.show_network(project, network)
    clicked: list[int] = []
    view.neuron_clicked.connect(clicked.append)
    item = view.scatter_items[0]
    view._on_points_clicked(item, item.points()[:1])
    assert clicked == [int(item.points()[0].data())]


def test_a_python_model_may_report_its_structure() -> None:
    from types import SimpleNamespace

    from neuroseq.core.structure import ConnectivitySource
    from neuroseq.substrates.python_model.adapter import PythonModelNetwork

    network = PythonModelNetwork("neuroseq:sinus_offset", name="Sinus")
    assert network_structure(network).connectivity is None
    matrix = np.eye(len(network.neurons()))
    network.simulator = SimpleNamespace(
        structure=lambda neurons: NetworkStructure(
            neurons, connectivity=ConnectivitySource(static=lambda: matrix)
        )
    )
    reported = network_structure(network).connectivity
    assert reported is not None and reported.static() is matrix
