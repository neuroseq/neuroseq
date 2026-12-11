""" "Run on…" and "Run on several networks…" (refactor phases 10, 11)."""

from __future__ import annotations

import numpy as np
import pytest
from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.substrates.brian2.adapter import require_brian2_network
from tests.fake_network import FakeNetwork
from tests.fake_network import spiking_capabilities
from tests.fake_network import threshold_readout
from tests.test_gui_python_model_runs import _experiment
from tests.test_gui_python_model_runs import _wait_idle
from tests.test_gui_python_model_runs import _wire
from tests.wait_timeout import WAIT_TIMEOUT_MS


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget.close()


def test_the_same_input_runs_on_every_network(
    qtbot: QtBot, gui: ProjectWorkspace, test_project: Project, monkeypatch
) -> None:
    """Manuscript Fig. 3 as a test: one portable input array, three networks
    of different substrates, three session groups naming their network."""
    gui.update_project(test_project)
    brian2 = require_brian2_network(gui.project)
    python = _wire(gui, lambda stims, seconds, params=None: _experiment("p", seconds))
    fake = FakeNetwork(
        n_neurons=2,
        name="Chip",
        capabilities=spiking_capabilities(),
        auto_complete=True,
        readout_factory=threshold_readout(0.5),
    )
    gui.project.add_network(fake)
    gui.project_tree.refresh()
    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getText", lambda *a, **k: ("0.05", True)
    )
    gui.run_controller.fill_run_on_menu()
    entries = [a.text() for a in gui.menu_run_on.actions()]
    assert "Chip (fake)" in entries and f"{brian2.name} (brian2)" in entries
    for network in (brian2, python, fake):
        gui.run_controller.run_for(network.id)
        _wait_idle(qtbot, gui)
        qtbot.waitUntil(
            lambda n=network: (
                gui.project.session_group_name(n.id) in gui.project.experiments
                or n is fake
            ),
            timeout=WAIT_TIMEOUT_MS,
        )
    for network in (brian2, python):
        group = gui.project.experiments[gui.project.session_group_name(network.id)]
        assert group.network_id == network.id
        assert group.runs[-1]["network_name"] == network.name
    assert len(fake.submitted) == 1
    assert np.isclose(fake.submitted[0].request.window_s[1], 0.05)


def test_broadcast_runs_one_network_after_another(
    qtbot: QtBot, gui: ProjectWorkspace, test_project: Project, mocker
) -> None:
    from neuroseq.run_dialogs import BroadcastDialog

    gui.update_project(test_project)
    brian2 = require_brian2_network(gui.project)
    fake = FakeNetwork(
        n_neurons=2,
        name="Chip",
        capabilities=spiking_capabilities(),
        auto_complete=True,
        readout_factory=threshold_readout(0.5),
    )
    gui.project.add_network(fake)
    dialog = BroadcastDialog(gui.project, gui)
    assert dialog.network_ids() == [brian2.id, fake.id]

    def accept(self: BroadcastDialog) -> int:
        self.spn_seconds.setValue(0.05)
        return 1

    mocker.patch.object(BroadcastDialog, "exec", accept)
    gui.run_controller.run_on_several_networks()
    qtbot.waitUntil(lambda: len(fake.submitted) == 1, timeout=WAIT_TIMEOUT_MS)
    _wait_idle(qtbot, gui)
    group = gui.project.experiments[gui.project.session_group_name(brian2.id)]
    fake_group = gui.project.experiments[gui.project.session_group_name(fake.id)]
    broadcast_id = group.runs[-1]["broadcast_id"]
    assert broadcast_id and fake_group.runs[-1]["broadcast_id"] == broadcast_id


def _two_fakes(gui: ProjectWorkspace) -> tuple[FakeNetwork, FakeNetwork]:
    first, second = (
        FakeNetwork(
            n_neurons=2,
            name=name,
            capabilities=spiking_capabilities(),
            readout_factory=threshold_readout(0.5),
        )
        for name in ("First", "Second")
    )
    gui.project.add_network(first)
    gui.project.add_network(second)
    return first, second


def test_a_broadcast_skips_networks_removed_meanwhile(
    qtbot: QtBot, gui: ProjectWorkspace
) -> None:
    first, second = _two_fakes(gui)
    gui.run_controller.broadcast([first.id, second.id], 0.05)
    qtbot.waitUntil(lambda: first.pending is not None, timeout=WAIT_TIMEOUT_MS)
    gui.project.remove_network(second.id)
    first.complete()
    _wait_idle(qtbot, gui)
    assert second.submitted == []


def test_stop_ends_a_broadcast_even_when_the_block_finishes(
    qtbot: QtBot, gui: ProjectWorkspace
) -> None:
    first, second = _two_fakes(gui)
    gui.run_controller.broadcast([first.id, second.id], 0.05)
    qtbot.waitUntil(lambda: first.pending is not None, timeout=WAIT_TIMEOUT_MS)
    gui.cancel_count += 1  # Stop (a network may still finish its block)
    first.complete()
    _wait_idle(qtbot, gui)
    assert second.submitted == []
