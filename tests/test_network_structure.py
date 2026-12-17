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
from neuroseq.core.structure import positions_from_locators
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.segmentation import Segmentation
from neuroseq.substrates.biological_network.adapter import BiologicalNetwork
from tests.fake_network import FakeNetwork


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


def test_a_network_without_its_own_structure_reports_its_neurons() -> None:
    fake = FakeNetwork(n_neurons=3)
    structure = fake.structure()
    assert len(structure.neurons) == 3
    assert structure.connectivity is None and structure.positions is None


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
    from neuroseq.substrates.python_model.network import PythonModelNetwork

    network = PythonModelNetwork("neuroseq:sinus_offset", name="Sinus")
    assert network.structure().connectivity is None
    matrix = np.eye(len(network.neurons()))
    network.simulator = SimpleNamespace(
        structure=lambda neurons: NetworkStructure(
            neurons, connectivity=ConnectivitySource(static=lambda: matrix)
        )
    )
    reported = network.structure().connectivity
    assert reported is not None and reported.static() is matrix
