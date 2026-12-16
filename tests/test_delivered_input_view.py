"""The data view's Delivered input lane, the input designer's own time axis,
Run for… with repeat and Run selection (handoff delivered_input)."""

from __future__ import annotations

import numpy as np
import pytest
from pytestqt.qtbot import QtBot

import neuroseq.run_controller
from neuroseq.core.capabilities import StateContinuity
from neuroseq.data import InputData
from neuroseq.example_projects.networks.default_project import default_project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.substrates.brian2.adapter import require_brian2_network
from tests.fake_network import FakeNetwork
from tests.fake_network import spiking_capabilities
from tests.fake_network import threshold_readout
from tests.wait_timeout import WAIT_TIMEOUT_MS


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget._close_confirmed = True


def _chip(gui: ProjectWorkspace, *, auto_complete: bool) -> FakeNetwork:
    network = FakeNetwork(
        n_neurons=10,
        name="Chip",
        capabilities=spiking_capabilities(StateContinuity.CONTINUOUS),
        auto_complete=auto_complete,
        readout_factory=threshold_readout(0.5),
    )
    gui.project.add_network(network)
    gui.project.set_active_network(network.id)
    gui.update_project(gui.project)
    return network


def test_a_run_stores_its_input_and_the_lane_shows_it(
    qtbot: QtBot, gui: ProjectWorkspace
) -> None:
    gui.update_project(default_project())
    network = require_brian2_network(gui.project)
    gui.run_controller.run_on_network(0.05)
    qtbot.waitUntil(lambda: not gui._background_job.busy, timeout=WAIT_TIMEOUT_MS)
    qtbot.waitUntil(
        lambda: gui.delivered_input_widget.input is not None, timeout=WAIT_TIMEOUT_MS
    )
    group = gui.project.experiments[gui.project.session_group_name(network.id)]
    (stored,) = [d for d in group.data if isinstance(d, InputData)]
    lane = gui.delivered_input_widget
    assert lane.input is stored
    assert lane.group == group.name
    assert "'stimulus'" in lane.label.text() and "1 run(s)" in lane.label.text()
    # The design's first 50 ms, in the network's units (1 a.u. = 1 here).
    np.testing.assert_allclose(
        stored.dense()[:, :10], gui.project.stim_arrays["stimulus"].values[:50]
    )
    # The traces overlay what the network received.
    gui.trace_widget.set_stim_overlay_enabled(True)
    overlay = gui.trace_widget._stim_overlay_array
    assert overlay is not None and overlay.values.shape[0] == 50


def test_the_lane_shows_a_running_block_until_its_data_are_stored(
    qtbot: QtBot, gui: ProjectWorkspace
) -> None:
    network = _chip(gui, auto_complete=False)
    lane = gui.delivered_input_widget
    gui.run_controller.run_on_network(0.2)
    assert len(network.submitted) == 1
    assert lane.pending  # shown (dimmed) before any data arrive
    assert not lane.isHidden()
    network.complete()
    qtbot.waitUntil(lambda: not lane.pending, timeout=WAIT_TIMEOUT_MS)
    qtbot.waitUntil(lambda: lane.input is not None, timeout=WAIT_TIMEOUT_MS)


def test_a_failed_block_clears_the_pending_input(
    qtbot: QtBot, gui: ProjectWorkspace
) -> None:
    network = _chip(gui, auto_complete=False)
    lane = gui.delivered_input_widget
    gui.run_controller.run_on_network(0.2)
    assert lane.pending
    network.fail()
    qtbot.waitUntil(lambda: not lane.pending, timeout=WAIT_TIMEOUT_MS)


def test_the_input_designer_has_its_own_time_axis(gui: ProjectWorkspace) -> None:
    assert gui.trace_widget.default_controller is gui.data_controller
    assert gui.spike_widget.default_controller is gui.data_controller
    assert gui.data_widget.default_controller is gui.data_controller
    assert gui.delivered_input_widget.controller is gui.data_controller
    assert gui.stim_editor.controller is gui.controller
    assert gui.controller is not gui.data_controller
    # The time slider moves through the data, not the protocol.
    assert gui.stim_editor.stim_widget not in gui.time_slider.widgets
    assert gui.delivered_input_widget.stim_widget in gui.time_slider.widgets


def test_view_menu_shows_the_designer_and_the_delivered_input(
    gui: ProjectWorkspace,
) -> None:
    texts = {
        gui._view_actions[gui.stim_editor].text(),
        gui._view_actions[gui.delivered_input_widget].text(),
    }
    assert texts == {"Show &Input designer", "Show Deli&vered input"}


def test_run_for_can_repeat_the_protocol(
    gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    network = _chip(gui, auto_complete=True)
    protocol = gui.project.protocol_duration_seconds()
    seen: list = []

    def ask(_parent, protocol_seconds, repeat=False):
        seen.append((protocol_seconds, repeat))
        return 2 * protocol, True

    monkeypatch.setattr(neuroseq.run_controller, "ask_run_duration", ask)
    gui.run_controller.run_for()
    assert seen == [(pytest.approx(protocol), False)]
    (block,) = network.submitted
    values = np.asarray(block.request.stim_arrays[0].values)
    half = values.shape[0] // 2
    np.testing.assert_array_equal(values[:half], values[half:])
    assert np.any(values[half:])


def test_run_selection_delivers_the_selected_span(gui: ProjectWorkspace) -> None:
    network = _chip(gui, auto_complete=True)
    stim = gui.project.stim_arrays["stimulus"]
    gui.stim_editor.stim_widget.selected_time_slice = slice(100, 300)
    spans: list = []
    gui.stim_editor.run_selection_requested.connect(
        lambda start, stop: spans.append((start, stop))
    )
    gui.stim_editor.run_selection()
    assert spans == [(pytest.approx(0.1), pytest.approx(0.3))]
    (block,) = network.submitted
    assert block.request.protocol_span_s == (pytest.approx(0.1), pytest.approx(0.3))
    assert block.request.duration_s == pytest.approx(0.2)
    np.testing.assert_array_equal(
        np.asarray(block.request.stim_arrays[0].values)[:, :10], stim.values[100:300]
    )
    # The design is not changed by the run.
    assert stim.values.shape[0] == 1180
