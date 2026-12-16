"""Routines run on the active network (UI phase 07)."""

from __future__ import annotations

from typing import Any

import pytest
from pytestqt.qtbot import QtBot

from neuroseq.core.capabilities import StateContinuity
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.stimulation.dynamic_input.active_network import rheobase_requires
from neuroseq.stimulation.dynamic_input.active_network import routine_target
from neuroseq.stimulation.dynamic_input.active_network import stdp_requires
from neuroseq.stimulation.dynamic_input.active_network import tuning_requires
from neuroseq.substrates.biological_network.adapter import BiologicalNetwork
from tests.fake_network import FakeNetwork
from tests.fake_network import spiking_capabilities


def test_requirements_say_why_a_network_does_not_qualify() -> None:
    episodic = FakeNetwork(name="Chip", capabilities=spiking_capabilities())
    continuous = FakeNetwork(
        name="Model", capabilities=spiking_capabilities(StateContinuity.CONTINUOUS)
    )
    assert rheobase_requires(episodic) is None
    reason = stdp_requires(episodic)
    assert reason is not None and "episodic" in reason
    assert "membrane voltage" in (stdp_requires(continuous) or "")
    biological_network = BiologicalNetwork(name="Network")
    assert stdp_requires(biological_network) is None
    assert rheobase_requires(biological_network) is None
    assert tuning_requires(biological_network) is not None
    project = Project()
    target = routine_target(project, rheobase_requires)
    assert target.network is None and target.why_not is not None
    project.add_network(biological_network)
    assert (
        routine_target(project, rheobase_requires).text
        == "Network (biological_network, hand-off)"
    )


@pytest.fixture
def gui(qtbot: QtBot, test_project: Project):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    widget.update_project(test_project)
    yield widget
    widget._close_confirmed = True


def _open(gui: ProjectWorkspace, routine: str) -> Any:
    controller = gui.dynamic_input_controller
    controller._open_routine_dialog_for(routine)
    attr = {
        controller.RHEOBASE_ROUTINE: "_rheobase_dialog",
        controller.STDP_WINDOW_ROUTINE: "_stdp_window_dialog",
        controller.STDP_SYNAPTIC_TUNING_ROUTINE: "_stdp_synaptic_tuning_dialog",
    }[routine]
    return getattr(controller, attr)


def test_dialogs_follow_the_active_network(gui: ProjectWorkspace) -> None:
    """One path for every network: the dialog says where it runs and whether
    it can, from the network's capabilities."""
    controller = gui.dynamic_input_controller
    dialog = _open(gui, controller.RHEOBASE_ROUTINE)
    brian2 = gui.project.network_of_kind("brian2")
    assert brian2 is not None
    assert dialog.runs_on.label.text() == f"{brian2.name} (brian2)"
    assert dialog.btn_start.isEnabled()

    biological_network = BiologicalNetwork(name="Network A")
    gui.project.add_network(biological_network)
    gui.project.set_execution_mode(biological_network.id, "handoff")
    gui.run_controller.set_active_network(biological_network.id)
    assert dialog.runs_on.label.text() == "Network A (biological_network, hand-off)"
    gui.project.set_execution_mode(biological_network.id, "direct")
    gui.update_project(gui.project, preserve_dynamic_input=True)
    assert dialog.runs_on.label.text() == "Network A (biological_network, direct)"

    chip = FakeNetwork(n_neurons=2, name="Chip", capabilities=spiking_capabilities())
    gui.project.add_network(chip)
    gui.run_controller.set_active_network(chip.id)
    assert dialog.runs_on.label.text() == "Chip (fake)"
    assert dialog.btn_start.isEnabled()


def test_stdp_refuses_an_episodic_network(gui: ProjectWorkspace) -> None:
    controller = gui.dynamic_input_controller
    chip = FakeNetwork(n_neurons=2, name="Chip", capabilities=spiking_capabilities())
    gui.project.add_network(chip)
    gui.run_controller.set_active_network(chip.id)
    window = _open(gui, controller.STDP_WINDOW_ROUTINE)
    assert not window.btn_start.isEnabled()
    assert "episodic" in window.runs_on.reason.text()
    window.start()
    assert "episodic" in window.log.toPlainText()
    tuning = _open(gui, controller.STDP_SYNAPTIC_TUNING_ROUTINE)
    assert not tuning.btn_start.isEnabled()
    assert "episodic" in tuning.runs_on.reason.text()


def test_the_active_network_is_locked_while_a_routine_runs(
    gui: ProjectWorkspace,
) -> None:
    controller = gui.dynamic_input_controller
    dialog = _open(gui, controller.RHEOBASE_ROUTINE)
    other = BiologicalNetwork(name="Network A")
    gui.project.add_network(other)
    gui.update_project(gui.project, preserve_dynamic_input=True)
    active = gui.project.active_network_id
    controller._routine_running_changed(dialog, True)
    picker = gui.run_bar.cmb_network
    assert not picker.isEnabled()
    assert "A routine is running on" in picker.toolTip()
    gui.run_controller.set_active_network(other.id)
    assert gui.project.active_network_id == active
    messages: list[str] = []
    gui.project_tree.message.connect(messages.append)
    gui.project_tree.make_active(gui.project_tree.require_node(f"network:{other.id}"))
    assert gui.project.active_network_id == active and messages
    controller._routine_running_changed(dialog, False)
    assert picker.isEnabled()
    gui.run_controller.set_active_network(other.id)
    assert gui.project.active_network_id == other.id


def test_change_opens_the_network_picker(gui: ProjectWorkspace, monkeypatch) -> None:
    controller = gui.dynamic_input_controller
    dialog = _open(gui, controller.RHEOBASE_ROUTINE)
    shown: list[bool] = []
    monkeypatch.setattr(
        gui.run_bar.cmb_network, "showPopup", lambda: shown.append(True)
    )
    dialog.runs_on.link.linkActivated.emit("change")
    assert shown == [True]


def test_a_routines_data_group_is_shown_once_its_first_block_is_in(
    gui: ProjectWorkspace, qtbot: QtBot
) -> None:
    """A routine stores its blocks in a data group of its own (not the
    network's session group): the views show it once its data arrives."""
    import numpy as np

    from neuroseq.core.capabilities import ObservableKind
    from neuroseq.core.runs import Readout
    from neuroseq.data import SpikeData
    from neuroseq.stimulation.dynamic_input.routine_session import RoutineSession
    from tests.wait_timeout import WAIT_TIMEOUT_MS

    def spikes(block):
        return Readout(
            [SpikeData("spikes", np.array([1], np.uint32), np.array([0.001]))],
            {"spikes": ObservableKind.SPIKES},
            t0_s=block.request.window_s[0],
        )

    chip = FakeNetwork(
        n_neurons=2,
        name="Chip",
        capabilities=spiking_capabilities(),
        auto_complete=True,
        readout_factory=spikes,
    )
    gui.project.add_network(chip)
    gui.update_project(gui.project, preserve_dynamic_input=True)
    assert gui.selection.spike is None
    session = RoutineSession(gui.project, chip.id, group="Chip rheobase")
    stim = next(iter(gui.project.stim_arrays.values()))
    session.queue_block(stim, np.ones((10, 2), np.float32))
    assert session.deliver().finished
    shown = "Chip rheobase :: spikes"
    qtbot.waitUntil(lambda: gui.selection.spike == shown, timeout=WAIT_TIMEOUT_MS)
    # The input it delivered is stored with it and shown in the input lane.
    qtbot.waitUntil(
        lambda: gui.delivered_input_widget.group == "Chip rheobase",
        timeout=WAIT_TIMEOUT_MS,
    )
    assert gui.delivered_input_widget.input is not None


def test_a_running_block_shows_its_input_where_its_data_will_land(
    gui: ProjectWorkspace, qtbot: QtBot
) -> None:
    """A block's input is known when it is submitted: the input lane shows it
    (dimmed) at once, the data panels follow its time range together, and it
    clears once the block's data are stored."""
    import numpy as np

    from neuroseq.stimulation.dynamic_input.routine_session import RoutineSession
    from tests.wait_timeout import WAIT_TIMEOUT_MS

    chip = FakeNetwork(
        n_neurons=2,
        name="Chip",
        capabilities=spiking_capabilities(StateContinuity.CONTINUOUS),
    )
    chip._clock = 1.0
    gui.project.add_network(chip)
    gui.update_project(gui.project, preserve_dynamic_input=True)
    session = RoutineSession(gui.project, chip.id, group="Chip routine")
    stim = next(iter(gui.project.stim_arrays.values()))
    rows = int(round(0.5 / float(stim.dt)))
    session.queue_block(stim, np.ones((rows, 2), np.float32))
    session.deliver()
    assert chip.pending is not None
    assert gui.delivered_input_widget.pending
    trace = gui.trace_controller.current_time_range()
    spike = gui.spike_controller.current_time_range()
    assert trace is not None and spike == pytest.approx(trace)
    assert trace[0] <= 1.0 + 1e-6 and trace[1] >= 1.5 - 1e-6
    chip.complete()
    qtbot.waitUntil(
        lambda: not gui.delivered_input_widget.pending, timeout=WAIT_TIMEOUT_MS
    )


def test_an_episodic_network_gets_each_routine_block_after_the_last() -> None:
    """An episodic network starts every block from rest and keeps its clock
    at 0: its routine blocks follow one another in the routine's data group
    instead of replacing each other."""
    import numpy as np

    from neuroseq.data import InputData
    from neuroseq.data import SpikeData
    from neuroseq.stimulation.dynamic_input.routine_session import RoutineSession
    from neuroseq.stimulation.stim import StimArray
    from neuroseq.stimulation.stim import StimType
    from tests.fake_network import threshold_readout

    project = Project()
    stim = StimArray(
        "stimulus", StimType.Excitation, np.zeros((5, 4), np.float32), "a.u.", 0.001
    )
    project.add_stim_array(stim)
    chip = FakeNetwork(
        name="Chip",
        capabilities=spiking_capabilities(),
        auto_complete=True,
        readout_factory=threshold_readout(0.5),
    )
    project.add_network(chip, activate=True)
    session = RoutineSession(project, chip.id, group="Chip rheobase")
    starts = []
    for amplitude in (1.0, 2.0, 3.0):
        block = np.zeros((10, 4), np.float32)
        block[2:5, 1] = amplitude
        starts.append(session.queue_block(stim, block))
        handle = session.deliver(label="probe")
        assert handle.finished, handle.error
    assert starts == [0, 10, 20]
    assert chip.clock_head_s() == 0.0
    assert [b.request.window_s[0] for b in chip.submitted] == pytest.approx(
        [0.0, 0.01, 0.02]
    )
    group = project.experiments["Chip rheobase"]
    (delivered,) = [d for d in group.data if isinstance(d, InputData)]
    assert [s.t0_s for s in delivered.segments] == pytest.approx([0.0, 0.01, 0.02])
    assert [float(s.values.max()) for s in delivered.segments] == [1.0, 2.0, 3.0]
    (spikes,) = [d for d in group.data if isinstance(d, SpikeData)]
    assert len(spikes.spike_times) == 3
    assert np.asarray(stim.values).sum() == 0  # the design is unchanged
