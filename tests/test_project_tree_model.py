"""build_tree (Qt-free): inputs, networks, data by network, links."""

from __future__ import annotations

from neuroseq.data import Experiment
from neuroseq.project import Project
from neuroseq.project_tree_model import SECTION_DATA
from neuroseq.project_tree_model import SECTION_LINKS
from neuroseq.project_tree_model import SECTION_NETWORKS
from neuroseq.project_tree_model import build_tree
from neuroseq.project_tree_model import find_node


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
