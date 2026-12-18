"""Where data came from (UI phase 06): colours, badges, filters, broadcasts."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from neuroseq.data import Experiment
from neuroseq.data import TraceData
from neuroseq.network_colors import NO_NETWORK
from neuroseq.network_colors import PALETTE_DARK
from neuroseq.network_colors import PALETTE_LIGHT
from neuroseq.network_colors import network_color
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.substrates.biological_network.adapter import BiologicalNetwork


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


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget._close_confirmed = True
