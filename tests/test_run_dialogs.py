""" "Run on…" and "Run on several networks…" (refactor phases 10, 11)."""

from __future__ import annotations

import pytest
from pytestqt.qtbot import QtBot

from neuroseq.project_workspace import ProjectWorkspace
from tests.fake_network import FakeNetwork
from tests.fake_network import spiking_capabilities
from tests.fake_network import threshold_readout
from tests.test_gui_python_model_runs import _wait_idle
from tests.wait_timeout import WAIT_TIMEOUT_MS


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget.close()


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
