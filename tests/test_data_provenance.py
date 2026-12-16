"""Where data came from (UI phase 06): colours, badges, filters, broadcasts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from neuroseq.data import Experiment
from neuroseq.data import TraceData
from neuroseq.data_badges import badge
from neuroseq.data_badges import broadcast_traces
from neuroseq.data_badges import stim_header
from neuroseq.network_colors import NO_NETWORK
from neuroseq.network_colors import PALETTE_DARK
from neuroseq.network_colors import PALETTE_LIGHT
from neuroseq.network_colors import network_color
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.biological_network.adapter import BiologicalNetwork
from neuroseq.substrates.brian2.adapter import add_brian2_network
from neuroseq.substrates.recorded.network import RecordedNetwork


def _trace(name: str = "v") -> TraceData:
    return TraceData(name, np.zeros((2, 10)), np.arange(2), "mV", 0.001)


def _run(network, mode: str = "direct", **extra: Any) -> dict:
    return {
        "run_id": "r1",
        "network_id": network.id,
        "network_name": network.name,
        "substrate": network.substrate,
        "execution_mode": mode,
        "stim_arrays": ["probe"],
        "window_s": [0.0, 1.2],
        **extra,
    }


def _group(project: Project, name: str, network=None, runs=(), kinds=None) -> None:
    experiment = Experiment(name, 1.0, [], [_trace()])
    experiment.network_id = network.id if network is not None else None
    experiment.runs = list(runs)
    experiment.kinds = dict(kinds or {})
    project.experiments[name] = experiment


def test_badges_say_where_data_came_from() -> None:
    project = Project()
    brian2 = add_brian2_network(project)
    biological_network_a = BiologicalNetwork(name="Network A")
    project.add_network(biological_network_a)
    rig = RecordedNetwork(name="Rig")
    project.add_network(rig)
    _group(project, "sim", brian2, [_run(brian2)], {"v": "membrane_voltage"})
    _group(
        project,
        "handoff",
        biological_network_a,
        [_run(biological_network_a, "handoff"), _run(biological_network_a, "handoff")],
    )
    _group(
        project,
        "direct",
        biological_network_a,
        [_run(biological_network_a, accepted_issues=["w1"])],
    )
    _group(project, "patch", rig)
    _group(project, "loose")
    _group(project, "orphan", None, [{"network_name": "Old chip"}])
    project.experiments["orphan"].network_id = "gone"

    sim = badge(project, "sim", "v")
    assert sim.label == "Brian2 model" and sim.network_id == brian2.id
    assert sim.lines[0] == "Brian2 model · brian2 · simulated"
    assert sim.lines[1] == "1 run · input 'probe' · 0–1.2 s"
    assert sim.lines[-1] == "membrane voltage" and sim.kind == "membrane_voltage"
    assert sim.color == network_color(project, brian2.id)

    handoff = badge(project, "handoff")
    assert handoff.lines[0] == "Network A · biological_network · hand-off run"
    assert handoff.lines[1].startswith("run 2")
    direct = badge(project, "direct")
    assert direct.lines[0] == "Network A · biological_network · delivered"
    assert "accepted warnings: w1" in direct.lines
    assert badge(project, "patch").lines[0] == "Rig · recorded · imported"
    loose = badge(project, "loose")
    assert (loose.label, loose.color, loose.icon) == (
        "imported",
        NO_NETWORK,
        "imported",
    )
    orphan = badge(project, "orphan")
    assert orphan.label == "removed network Old chip" and orphan.icon == "removed"


def test_a_broadcast_badge_names_the_other_networks() -> None:
    project = Project()
    brian2 = add_brian2_network(project)
    biological_network_a = BiologicalNetwork(name="Network A")
    project.add_network(biological_network_a)
    _group(project, "b", brian2, [_run(brian2, broadcast_id="4f2abcdef")])
    _group(
        project,
        "s",
        biological_network_a,
        [_run(biological_network_a, broadcast_id="4f2abcdef")],
    )
    line = badge(project, "b").lines[2]
    assert line == "broadcast 4f2abcd with: Network A"
    assert [name for name, _ in broadcast_traces(project, "4f2abcdef")] == [
        "b :: v",
        "s :: v",
    ]


def test_colours_are_stable_across_save_load_and_removal(tmp_path) -> None:
    project = Project()
    first = BiologicalNetwork(name="A")
    second = BiologicalNetwork(name="B")
    third = BiologicalNetwork(name="C")
    for network in (first, second, third):
        project.add_network(network)
    colors = {n.id: network_color(project, n.id) for n in (first, second, third)}
    assert list(colors.values()) == list(PALETTE_LIGHT[:3])
    assert network_color(project, first.id, "dark") == PALETTE_DARK[0]
    project.remove_network(second.id)
    assert network_color(project, third.id) == colors[third.id]
    path = tmp_path / "colors.nseq"
    project.save(path, SaveLoadOptions(True, True, True, True))
    loaded = Project(path)
    assert network_color(loaded, third.id) == colors[third.id]
    fourth = BiologicalNetwork(name="D")
    loaded.add_network(fourth)
    assert network_color(loaded, fourth.id) == PALETTE_LIGHT[1]  # the freed slot
    assert network_color(loaded, None) == NO_NETWORK


def test_the_input_header_names_the_networks_that_read_it() -> None:
    from neuroseq.example_projects import default_project

    project = default_project()
    brian2 = project.network_of_kind("brian2")
    assert brian2 is not None
    stim = project.stim_arrays["stimulus"]
    # The active network leads, with what 1 a.u. is there (D2).
    assert (
        stim_header(project, stim)
        == f"stimulus · in 1 · runs on {brian2.name} (active)"
    )
    drive = StimArray("stimulus", StimType.Excitation, stim.values, "a.u.", stim.dt)
    # What 1 a.u. is on the active network (its port's calibration).
    assert (
        stim_header(project, drive)
        == f"stimulus · a.u. = 1 (dimensionless) on {brian2.name} (active)"
    )
    project.remove_network(brian2.id)
    assert stim_header(project, drive).endswith("read by: no network")


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget._close_confirmed = True


def test_tree_badges_filters_and_compare_broadcast(gui: ProjectWorkspace) -> None:
    project = Project()
    brian2 = add_brian2_network(project)
    biological_network_a = BiologicalNetwork(name="Network A")
    project.add_network(biological_network_a)
    _group(
        project,
        "b",
        brian2,
        [_run(brian2, broadcast_id="bc1")],
        {"v": "membrane_voltage"},
    )
    _group(
        project,
        "s",
        biological_network_a,
        [_run(biological_network_a, broadcast_id="bc1")],
        {"v": "dff"},
    )
    gui.update_project(project)
    tree = gui.project_tree
    group = tree.require_node("group:b")
    assert group.color == network_color(project, brian2.id)
    assert "Brian2 model · brian2 · simulated" in group.tooltip
    dataset = group.children[0]
    assert dataset.state == "membrane voltage"

    def hidden(node_id: str) -> bool:
        index = tree.index_of(node_id)
        return tree.view.isRowHidden(index.row(), index.parent())

    tree.set_network_filter(biological_network_a.id)
    assert hidden("group:b") and not hidden("group:s")
    assert tree.btn_network_filter.text().startswith("Data of Network A")
    tree.set_network_filter(None)
    assert not hidden("group:b")
    assert [tree.cmb_kind.itemText(i) for i in range(tree.cmb_kind.count())] == [
        "All kinds",
        "ΔF/F",
        "membrane voltage",
    ]
    tree.set_kind_filter("dff")
    assert hidden("group:b") and not hidden("group:s")
    tree.set_kind_filter(None)

    texts = [
        a.text() for a in tree.context_menu(tree.require_node("group:s")).actions()
    ]
    assert texts[0] == "Compare broadcast"
    network_menu = tree.context_menu(
        tree.require_node(f"network:{biological_network_a.id}")
    )
    assert "Show data from this network" in [a.text() for a in network_menu.actions()]

    window: Any = gui.data_views.compare_broadcast("bc1")
    assert window is not None
    assert len(window.comparison.legend) == 2  # one per network
    window.close()


def test_views_wear_the_badge_of_their_data(gui: ProjectWorkspace) -> None:
    project = Project()
    brian2 = add_brian2_network(project)
    _group(project, "b", brian2, [_run(brian2)], {"v": "membrane_voltage"})
    project.add_stim_array(
        StimArray("stimulus", StimType.Excitation, np.zeros((5, 2)), "a.u.", 0.001)
    )
    gui.update_project(project)
    gui.selection.set_trace("b :: v")
    label = gui.data_views.badges["trace"]
    assert label.text().endswith("Brian2 model · brian2 · simulated")
    assert "membrane voltage" in label.toolTip()
    assert gui.data_views.input_header.text().startswith("stimulus · a.u. · read by:")
