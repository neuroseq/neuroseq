"""Running Python-model networks (external simulate functions) from the GUI.

Before the substrate refactor these ran through a dedicated worker and the
"add experiment data" dialog; now they use the same run path as Brian2
(ProjectWorkspace._run_on_network) and store results in the network's data
group.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest
from pytest import MonkeyPatch
from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

import neuroseq
import neuroseq.network_gui_registry
import neuroseq.run_controller
import neuroseq.substrates.brian2.gui.editing
import neuroseq.substrates.python_model.gui.params_editor
from neuroseq.data import Experiment
from neuroseq.data import TraceData
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.brian2.adapter import require_brian2_network
from neuroseq.substrates.python_model.adapter import add_python_model_network
from neuroseq.substrates.python_model.adapter import python_model_network
from neuroseq.substrates.python_model.network import PythonModelNetwork
from tests.wait_timeout import WAIT_TIMEOUT_MS


def _experiment(name: str, seconds: float) -> Experiment:
    n = max(2, round(seconds / 0.01))
    trace = TraceData("v", np.ones((1, n), np.float32), np.arange(1), "mV", 0.01)
    return Experiment(name, seconds, [0.0, seconds], [trace])


def _wire(gui: ProjectWorkspace, simulate) -> PythonModelNetwork:
    network = add_python_model_network(
        gui.project, "neuroseq:sinus_offset", activate=True
    )
    network.simulator, network.simulate_function = None, simulate
    return network


def _blocking(block: threading.Event, name: str, calls: list | None = None):
    def simulate(stims_dict, simulation_time, params, progress):
        if calls is not None:
            calls.append(1)
        progress(0.0)
        while not block.is_set():
            time.sleep(0.05)
            progress(0.0)
        return _experiment(name, simulation_time)

    return simulate


def _set_simulation_time(
    monkeypatch: MonkeyPatch, seconds: float, repeat: bool = False
) -> None:
    monkeypatch.setattr(
        neuroseq.run_controller,
        "ask_run_duration",
        lambda *a, **k: (seconds, repeat),
    )


def _wait_idle(qtbot: QtBot, gui: ProjectWorkspace) -> None:
    qtbot.waitUntil(lambda: not gui._background_job.busy, timeout=WAIT_TIMEOUT_MS)


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    try:
        widget.close()
    except RuntimeError:
        return
    qtbot.waitUntil(
        lambda: (
            widget._background_job.worker_thread is None
            or not widget._background_job.worker_thread.isRunning()
        ),
        timeout=WAIT_TIMEOUT_MS,
    )


# Dispatch ---------------------------------------------------------------------------
def test_run_button_runs_the_python_model_on_a_worker_thread(
    qtbot: QtBot, gui: ProjectWorkspace, monkeypatch: MonkeyPatch
) -> None:
    threads: list[int | None] = []
    seen: dict = {}

    def simulate(stims_dict, simulation_time, params=None):
        threads.append(threading.current_thread().ident)
        seen.update(seconds=simulation_time, params=params)
        return _experiment("run", simulation_time)

    network = _wire(gui, simulate)
    network.params = {"amp": {"value": 2.0, "default": 1.0, "type": "float"}}
    _set_simulation_time(monkeypatch, 0.5)
    gui.run_controller.run_for()
    _wait_idle(qtbot, gui)

    assert threads and threads[0] != threading.main_thread().ident
    assert seen == {"seconds": pytest.approx(0.5), "params": {"amp": 2.0}}
    group = gui.project.experiments[gui.project.session_group_name(network.id)]
    assert group.network_id == network.id


def test_run_on_runs_the_python_model_even_if_not_active(
    qtbot: QtBot, gui: ProjectWorkspace, monkeypatch: MonkeyPatch, test_project: Project
) -> None:
    gui.update_project(test_project)
    calls: list[float] = []

    def simulate(stims_dict, seconds, params=None):
        calls.append(seconds)
        return _experiment("x", seconds)

    network = _wire(gui, simulate)
    gui.project.set_active_network(require_brian2_network(gui.project).id)
    _set_simulation_time(monkeypatch, 0.2)
    gui.run_controller.run_for(network.id)  # Run ▸ Run on ▸ <model>
    _wait_idle(qtbot, gui)
    assert calls == [pytest.approx(0.2)]
    assert gui.project.session_group_name(network.id) in gui.project.experiments


def test_run_without_a_network_says_so(
    gui: ProjectWorkspace, qmessagebox_calls: list
) -> None:
    from neuroseq.project import Project

    gui.update_project(Project())
    assert not gui.run_bar.action_run.isEnabled()
    assert "no network" in gui.run_bar.action_run.toolTip()
    gui.run_controller.run_on_network(1.0)
    assert qmessagebox_calls[-1]["title"] == "Nothing to run"


def test_progress_is_passed_when_the_simulator_takes_it(
    qtbot: QtBot, gui: ProjectWorkspace
) -> None:
    values: list[float] = []

    def simulate(stims_dict, simulation_time, params=None, progress=None):
        assert progress is not None
        progress(0.25)
        values.append(0.25)
        return _experiment("p", simulation_time)

    _wire(gui, simulate)
    gui.run_controller.run_on_network(0.1)
    _wait_idle(qtbot, gui)
    assert values == [0.25]


def test_old_style_simulators_get_no_progress(
    qtbot: QtBot, gui: ProjectWorkspace
) -> None:
    def simulate(stims_dict, simulation_time, params=None):
        return _experiment("old", simulation_time)

    network = _wire(gui, simulate)
    gui.run_controller.run_on_network(0.1)
    _wait_idle(qtbot, gui)
    assert gui.project.session_group_name(network.id) in gui.project.experiments


def test_run_for_offers_the_protocol_length_and_repeats_for_python_models(
    gui: ProjectWorkspace, monkeypatch: MonkeyPatch
) -> None:
    """Run for… starts at the protocol's length; a Python model repeats its
    (periodic) protocol by default."""
    _wire(gui, lambda *a, **k: None)
    seen: list = []
    monkeypatch.setattr(
        neuroseq.run_controller,
        "ask_run_duration",
        lambda parent, protocol_seconds, repeat=False: seen.append(
            (protocol_seconds, repeat)
        ),
    )
    gui.run_controller.run_for()
    assert seen == [(pytest.approx(gui.project.protocol_duration_seconds()), True)]


def test_a_run_past_the_protocol_repeats_it_without_changing_the_design(
    qtbot: QtBot, gui: ProjectWorkspace, monkeypatch: MonkeyPatch
) -> None:
    gui.project.add_stim_array(
        StimArray("offset", StimType.External, np.arange(10.0)[:, None], "1", 0.1)
    )
    arrays: list[np.ndarray] = []

    def simulate(stims_dict, simulation_time, params=None):
        arrays.append(np.asarray(stims_dict["offset"]["array"])[:, 0].copy())
        return _experiment("tiled", simulation_time)

    _wire(gui, simulate)
    _set_simulation_time(monkeypatch, 2.5, repeat=True)
    gui.run_controller.run_for()
    _wait_idle(qtbot, gui)
    assert len(arrays) == 1 and len(arrays[0]) == 25
    np.testing.assert_array_equal(arrays[0][10:20], np.arange(10.0))
    # The design keeps its own length.
    assert gui.project.stim_arrays["offset"].values.shape[0] == 10


def test_a_run_past_the_protocol_without_repeat_gets_no_input_after_it(
    qtbot: QtBot, gui: ProjectWorkspace, monkeypatch: MonkeyPatch
) -> None:
    gui.project.add_stim_array(
        StimArray("offset", StimType.External, np.ones((10, 1)), "1", 0.1)
    )
    arrays: list[np.ndarray] = []

    def simulate(stims_dict, simulation_time, params=None):
        arrays.append(np.asarray(stims_dict["offset"]["array"])[:, 0].copy())
        return _experiment("padded", simulation_time)

    _wire(gui, simulate)
    _set_simulation_time(monkeypatch, 2.5, repeat=False)
    gui.run_controller.run_for()
    _wait_idle(qtbot, gui)
    np.testing.assert_array_equal(arrays[0][:10], np.ones(10))
    np.testing.assert_array_equal(arrays[0][10:], np.zeros(15))


# Editing and loading ---------------------------------------------------------------
def test_edit_button_writes_the_params_back(
    gui: ProjectWorkspace, monkeypatch: MonkeyPatch
) -> None:
    network = _wire(gui, lambda *a, **k: None)
    network.params = {"n": {"value": 1, "default": 1, "type": "int", "group": "G"}}

    def accept(dialog) -> bool:
        dialog.params["n"]["value"] = 5
        return True

    monkeypatch.setattr(
        neuroseq.substrates.python_model.gui.params_editor.PythonModelParamsDialog,
        "exec",
        accept,
    )
    gui.selection.set_network_id(network.id)  # Network ▸ Edit acts on it
    gui.btn_edit_clicked()
    assert network.params["n"]["value"] == 5
    assert gui.project.dirty


def _choose_file(monkeypatch: MonkeyPatch, path: Path) -> None:
    monkeypatch.setattr(
        neuroseq.network_gui_registry.QtWidgets.QFileDialog,
        "getOpenFileName",
        lambda *a, **k: (str(path), "Python (*.py)"),
    )


def test_loading_a_simulate_file_adds_an_active_network(
    gui: ProjectWorkspace, qmessagebox_calls: list, monkeypatch: MonkeyPatch
) -> None:
    sim_path = (
        Path(neuroseq.__file__).parent.parent.parent
        / "external_simulation_example"
        / "simulate.py"
    )
    _choose_file(monkeypatch, sim_path)
    gui.project_tree.add_network("python_model")  # Network ▸ Add ▸ Python model
    network = python_model_network(gui.project)
    assert network is not None and network.simulate_function is not None
    assert gui.project.active_network() is network


def test_a_broken_simulate_file_adds_nothing(
    tmp_path: Path,
    gui: ProjectWorkspace,
    qmessagebox_calls: list,
    monkeypatch: MonkeyPatch,
) -> None:
    broken = tmp_path / "broken.py"
    broken.write_text("this is not python(")
    _choose_file(monkeypatch, broken)
    gui.project_tree.add_network("python_model")
    assert python_model_network(gui.project) is None
    assert qmessagebox_calls[-1]["title"] == "Error loading simulate function"


# Background-job behaviour -------------------------------------------------------------
def test_cancel_stores_nothing_and_says_so(
    qtbot: QtBot, gui: ProjectWorkspace, qmessagebox_calls: list
) -> None:
    block = threading.Event()
    network = _wire(gui, _blocking(block, "should_not_finish"))
    gui.run_controller.run_on_network(1.0)
    assert gui._background_job.busy
    gui.progress_dialog.canceled.emit()
    try:
        _wait_idle(qtbot, gui)
    finally:
        block.set()
    assert gui.project.session_group_name(network.id) not in gui.project.experiments
    assert any(c["title"] == "Run cancelled" for c in qmessagebox_calls)
    assert gui.run_bar.action_run.isEnabled()
    assert gui.run_bar.action_run_for.isEnabled()
    assert QtWidgets.QApplication.overrideCursor() is None


def test_simulation_actions_are_disabled_while_running(
    qtbot: QtBot, gui: ProjectWorkspace
) -> None:
    block = threading.Event()
    _wire(gui, _blocking(block, "disabled"))
    gui.run_controller.run_on_network(1.0)
    qtbot.waitUntil(lambda: gui.progress_dialog.isVisible(), timeout=WAIT_TIMEOUT_MS)
    assert not gui.run_bar.action_run.isEnabled()
    assert not gui.run_bar.action_run_for.isEnabled()
    block.set()
    _wait_idle(qtbot, gui)
    assert gui.run_bar.action_run.isEnabled()


def test_a_second_run_while_running_is_refused(
    qtbot: QtBot, gui: ProjectWorkspace, qmessagebox_calls: list
) -> None:
    block = threading.Event()
    calls: list[int] = []
    _wire(gui, _blocking(block, "once", calls))
    gui.run_controller.run_on_network(1.0)
    qtbot.waitUntil(lambda: calls == [1], timeout=WAIT_TIMEOUT_MS)
    worker = gui._background_job.worker
    gui.run_controller.run_on_network(1.0)
    assert gui._background_job.worker is worker
    assert calls == [1]
    assert qmessagebox_calls[-1]["title"] == "Busy"
    block.set()
    _wait_idle(qtbot, gui)


def test_closing_cancels_a_running_model(qtbot: QtBot, gui: ProjectWorkspace) -> None:
    def simulate(stims_dict, simulation_time, params, progress):
        for i in range(1_000_000):
            progress(i / 1_000_000)
        return _experiment("should_not_finish", simulation_time)

    _wire(gui, simulate)
    gui.run_controller.run_on_network(1.0)
    assert gui._background_job.busy
    gui.close()
    qtbot.waitUntil(
        lambda: (
            gui._background_job.worker_thread is None
            or not gui._background_job.worker_thread.isRunning()
        ),
        timeout=WAIT_TIMEOUT_MS,
    )


def test_results_go_to_the_workspace_that_ran_them(
    qtbot: QtBot, gui: ProjectWorkspace
) -> None:
    block = threading.Event()
    network = _wire(gui, _blocking(block, "dispatched"))
    original = gui.project
    gui.run_controller.run_on_network(1.0)
    other_project = Project()
    other = ProjectWorkspace(other_project)
    qtbot.addWidget(other)
    block.set()
    _wait_idle(qtbot, gui)
    assert original.session_group_name(network.id) in original.experiments
    assert not other_project.experiments


def test_cancel_button_shows_only_while_running(
    qtbot: QtBot, gui: ProjectWorkspace
) -> None:
    block = threading.Event()
    _wire(gui, _blocking(block, "lifecycle"))
    button = gui.progress_dialog.findChild(QtWidgets.QPushButton)
    assert button is None or not button.isVisible()
    gui.run_controller.run_on_network(1.0)
    qtbot.waitUntil(lambda: gui.progress_dialog.isVisible(), timeout=WAIT_TIMEOUT_MS)
    button = gui.progress_dialog.findChild(QtWidgets.QPushButton)
    assert button is not None and button.isEnabled()
    block.set()
    _wait_idle(qtbot, gui)
    button = gui.progress_dialog.findChild(QtWidgets.QPushButton)
    assert button is None or not button.isVisible()


def test_brian2_edit_button_adds_or_replaces_the_model(
    gui: ProjectWorkspace, monkeypatch: MonkeyPatch
) -> None:
    class _Replacement:
        # Stand-in for the edited B2Model; btn_edit_clicked asks its size.
        def get_defined_neuron_count(self) -> int:
            return 0

    replacement = _Replacement()

    class _Dialog:
        def __init__(self, *args, **kwargs):
            self.b2model = replacement

        def exec(self) -> bool:
            return True

    monkeypatch.setattr(
        neuroseq.substrates.brian2.gui.editing, "ModelEditorDialog", _Dialog
    )
    monkeypatch.setattr(gui, "update_project", lambda project: None)
    monkeypatch.setattr(gui.project, "update_limits", lambda: None)
    gui.btn_edit_clicked()
    assert require_brian2_network(gui.project).model is replacement
