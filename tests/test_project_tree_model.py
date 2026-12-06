"""build_tree (Qt-free): inputs, networks, data by network, links."""

from __future__ import annotations

import numpy as np

from neuroseq.core.links import LinkKind
from neuroseq.data import Experiment
from neuroseq.project import Project
from neuroseq.project_tree_model import SECTION_DATA
from neuroseq.project_tree_model import SECTION_LINKS
from neuroseq.project_tree_model import SECTION_NETWORKS
from neuroseq.project_tree_model import UNATTACHED_FOLDER
from neuroseq.project_tree_model import Action
from neuroseq.project_tree_model import NodeKind
from neuroseq.project_tree_model import build_tree
from neuroseq.project_tree_model import find_node
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.biological_network.adapter import BiologicalNetwork
from neuroseq.substrates.brian2.adapter import add_brian2_network
from neuroseq.substrates.recorded.adapter import RecordedNetwork


def _three_network_project(test_experiments: list[Experiment]) -> Project:
    project = Project()
    project.add_stim_array(
        StimArray("stim", StimType.Excitation, np.ones((10, 3)), "mW", 0.01)
    )
    brian2 = add_brian2_network(project)
    biological_network = BiologicalNetwork(name="Network A")
    project.add_network(biological_network)
    recorded = RecordedNetwork(name="Patch rig")
    project.add_network(recorded)
    first, second = test_experiments
    project.add_experiment(first)
    project.add_experiment(second)
    project.attach_group("e1", biological_network.id)
    gone = Experiment("old run", 0.1, [0.0], [])
    gone.network_id = "removed-id"
    gone.runs = [{"network_name": "Old chip"}]
    project.experiments["old run"] = gone
    project.add_link(LinkKind.SAME_TISSUE, biological_network.id, recorded.id)
    assert brian2 is not None
    return project


def test_sections_networks_and_data_by_network(
    test_experiments: list[Experiment],
) -> None:
    project = _three_network_project(test_experiments)
    nodes = build_tree(project)
    assert [n.label for n in nodes] == ["Inputs", "Networks", "Data", "Links"]
    inputs, networks, data, links = nodes
    assert [n.label for n in inputs.children] == ["stim"]
    assert inputs.children[0].payload == {"stim": "stim"}

    assert [n.label for n in networks.children] == [
        "Brian2 model",
        "Network A",
        "Patch rig",
    ]
    brian2, biological_network_node, recorded = networks.children
    assert (
        brian2.bold and not biological_network_node.bold
    )  # Brian2 is active (runnable, first)
    assert Action.MAKE_ACTIVE not in brian2.actions
    assert Action.MAKE_ACTIVE in biological_network_node.actions
    # Recorded data cannot run blocks: it can never become active.
    assert Action.MAKE_ACTIVE not in recorded.actions
    assert "data only" in recorded.tooltip
    assert brian2.icon == "substrate:brian2"
    assert networks.actions == (Action.ADD_NETWORK,)

    folders = {n.label: n for n in data.children}
    assert list(folders) == ["Network A", "(removed network Old chip)", "Unattached"]
    assert [g.label for g in folders["Network A"].children] == ["e1"]
    assert Action.ATTACH_TO not in folders["Network A"].children[0].actions
    assert [g.label for g in folders["Unattached"].children] == ["e2"]
    assert Action.ATTACH_TO in folders["Unattached"].children[0].actions
    assert folders["Unattached"].id == UNATTACHED_FOLDER

    group = folders["Network A"].children[0]
    datasets = group.children
    assert [d.payload["data_kind"] for d in datasets] == ["trace", "spike"]
    trace = datasets[0]
    assert trace.kind == NodeKind.DATASET
    assert trace.payload["name"] == f"e1 :: {trace.label}"
    assert trace.payload["field"] == "trace"

    assert [n.label for n in links.children] == ["Network A ⇄ Patch rig · same tissue"]


def test_empty_project_has_inputs_networks_and_data_but_no_links() -> None:
    nodes = build_tree(Project())
    assert [n.id for n in nodes] == [
        "section:inputs",
        SECTION_NETWORKS,
        SECTION_DATA,
    ]
    assert all(not n.children for n in nodes)
    assert find_node(nodes, SECTION_LINKS) is None


def test_group_state_counts_runs(test_experiments: list[Experiment]) -> None:
    project = Project()
    first = test_experiments[0]
    first.runs = [{"network_name": "x"}, {"network_name": "x"}]
    project.add_experiment(first)
    node = find_node(build_tree(project), "group:e1")
    assert node is not None and node.state == "2 runs"
