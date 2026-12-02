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
from neuroseq.substrates.slice.adapter import SliceNetwork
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
    slice_network = SliceNetwork(name="Slice")
    assert stdp_requires(slice_network) is None
    assert rheobase_requires(slice_network) is None
    assert tuning_requires(slice_network) is not None
    project = Project()
    target = routine_target(project, rheobase_requires)
    assert target.network is None and target.why_not is not None
    project.add_network(slice_network)
    assert routine_target(project, rheobase_requires).text == "Slice (slice, hand-off)"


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
    controller = gui.dynamic_input_controller
    dialog = _open(gui, controller.RHEOBASE_ROUTINE)
    brian2 = gui.project.network_of_kind("brian2")
    assert brian2 is not None
    assert dialog.cmb_target.currentText() == dialog.SIMULATION_TARGET
    assert dialog.runs_on.label.text() == f"{brian2.name} (brian2)"
    assert not dialog.cmb_target.isVisible()

    slice_network = SliceNetwork(name="Slice A")
    gui.project.add_network(slice_network)
    gui.project.set_execution_mode(slice_network.id, "direct")
    gui.run_controller.set_active_network(slice_network.id)
    assert dialog.cmb_target.currentText() == dialog.SYSCON2_TARGET
    assert dialog.hardware.chk_automatic.isChecked()  # direct = automatic
    assert not dialog.hardware.chk_automatic.isEnabled()  # follows the network
    gui.project.set_execution_mode(slice_network.id, "handoff")
    gui.update_project(gui.project, preserve_dynamic_input=True)
    assert not dialog.hardware.chk_automatic.isChecked()  # hand-off = manual
    assert dialog.runs_on.label.text() == "Slice A (slice, hand-off)"

    chip = FakeNetwork(n_neurons=2, name="Chip", capabilities=spiking_capabilities())
    gui.project.add_network(chip)
    gui.run_controller.set_active_network(chip.id)
    assert dialog.cmb_target.currentData() == chip.id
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
    assert "Brian2" in tuning.runs_on.reason.text()


def test_the_active_network_is_locked_while_a_routine_runs(
    gui: ProjectWorkspace,
) -> None:
    controller = gui.dynamic_input_controller
    dialog = _open(gui, controller.RHEOBASE_ROUTINE)
    other = SliceNetwork(name="Slice A")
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
