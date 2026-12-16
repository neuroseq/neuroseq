"""GUI-level tests for the threaded save / load / import flow."""

from __future__ import annotations

import threading

import pytest
from pytest import MonkeyPatch
from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

import neuroseq
from neuroseq.background_jobs import SimulationGuard
from neuroseq.example_projects import default_project
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.substrates.python_model.adapter import add_python_model_network
from tests.wait_timeout import WAIT_TIMEOUT_MS


class _MockSaveLoadOptionsDialog:
    options = SaveLoadOptions(
        include_stim_arrays=True,
        include_model=True,
        include_simulation_data=False,
        include_experimental_data=False,
    )

    def __init__(self, *args, **kwargs):
        pass

    def exec(self):
        return True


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
        lambda: widget._background_job.worker_thread is None, timeout=WAIT_TIMEOUT_MS
    )


def _patch_save_dialog(monkeypatch: MonkeyPatch, filename: str) -> None:
    monkeypatch.setattr(
        neuroseq.project_workspace, "SaveLoadOptionsDialog", _MockSaveLoadOptionsDialog
    )
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *args: (filename, True),
    )


def _patch_open_dialog(monkeypatch: MonkeyPatch, filename: str) -> None:
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        lambda *args: (filename, True),
    )


@pytest.mark.parametrize("workflow", ["io", "brian2", "external", "plugin"])
def test_running_job_keeps_progress_and_ownership_when_another_is_requested(
    qtbot: QtBot, gui: ProjectWorkspace, monkeypatch: MonkeyPatch, workflow: str
) -> None:
    release = threading.Event()
    assert gui._dispatch_io_task(
        lambda report: release.wait(WAIT_TIMEOUT_MS / 1000),
        "Original operation",
        lambda _: None,
    )
    original_worker = gui._background_job.worker
    original_label = gui.progress_dialog.labelText()
    try:
        if workflow == "io":
            assert not gui._dispatch_io_task(
                lambda report: pytest.fail("overlapping job started"),
                "Another operation",
                lambda _: None,
            )
        elif workflow == "brian2":
            gui.run_controller.run_on_network(0.1)
        elif workflow == "external":
            network = add_python_model_network(gui.project, "neuroseq:sinus_offset")
            network.simulate_function = lambda *a, **kw: pytest.fail(
                "overlapping external simulation started"
            )
            gui.run_controller.run_on_network(0.1, network.id)
        else:
            # A plugin's long task (e.g. a model's protocol) waits its turn.
            assert not gui.run_progress_task(
                "Plugin task",
                "Running…",
                lambda **_: pytest.fail("overlapping plugin task started"),
                {},
                lambda _result: None,
            )
        assert gui._background_job.worker is original_worker
        assert gui.progress_dialog.labelText() == original_label
        assert not gui.menu_file.isEnabled()
    finally:
        release.set()
        qtbot.waitUntil(lambda: not gui._background_job.busy, timeout=WAIT_TIMEOUT_MS)


def test_close_keeps_window_open_when_worker_cannot_stop(
    qtbot: QtBot, gui: ProjectWorkspace, monkeypatch: MonkeyPatch
) -> None:
    release = threading.Event()
    assert gui._dispatch_io_task(
        lambda report: release.wait(WAIT_TIMEOUT_MS / 1000),
        "Original operation",
        lambda _: None,
    )
    gui._close_confirmed = True
    try:
        with monkeypatch.context() as patch:
            patch.setattr(gui._background_job, "stop", lambda timeout_ms: False)
            assert not gui.close()
        assert gui.isVisible()
        assert gui._background_job.busy
        assert not gui._close_confirmed
    finally:
        release.set()
        qtbot.waitUntil(lambda: not gui._background_job.busy, timeout=WAIT_TIMEOUT_MS)


def test_save_runs_on_worker_thread(
    qtbot: QtBot, gui: ProjectWorkspace, monkeypatch: MonkeyPatch, tmp_path
):
    gui.load_project(default_project())
    save_thread_ids: list[int | None] = []

    original_save = Project.save

    def _spy_save(self, filepath, options):
        save_thread_ids.append(threading.current_thread().ident)
        return original_save(self, filepath, options)

    monkeypatch.setattr(Project, "save", _spy_save)

    out = tmp_path / "saved.nseq"
    _patch_save_dialog(monkeypatch, str(out))

    gui.btn_save_clicked()
    qtbot.waitUntil(lambda: gui._background_job.worker is None, timeout=WAIT_TIMEOUT_MS)

    assert out.exists()
    assert save_thread_ids
    assert save_thread_ids[0] != threading.main_thread().ident


def test_file_menu_disabled_during_save(
    qtbot: QtBot, gui: ProjectWorkspace, monkeypatch: MonkeyPatch, tmp_path
):
    gui.load_project(default_project())

    block = threading.Event()
    original_save = Project.save

    def _blocking_save(self, filepath, options):
        block.wait(timeout=WAIT_TIMEOUT_MS / 1000)
        return original_save(self, filepath, options)

    monkeypatch.setattr(Project, "save", _blocking_save)
    out = tmp_path / "saved.nseq"
    _patch_save_dialog(monkeypatch, str(out))

    gui.btn_save_clicked()
    qtbot.waitUntil(
        lambda: gui._background_job.worker is not None, timeout=WAIT_TIMEOUT_MS
    )

    assert not gui.menu_file.isEnabled()
    assert not gui.toolbar_file.isEnabled()
    assert not gui.run_bar.action_run.isEnabled()

    block.set()
    qtbot.waitUntil(lambda: gui._background_job.worker is None, timeout=WAIT_TIMEOUT_MS)

    assert gui.menu_file.isEnabled()
    assert gui.toolbar_file.isEnabled()
    assert gui.run_bar.action_run.isEnabled()


def test_save_failure_surfaces_error_and_keeps_ui_unfrozen(
    qtbot: QtBot,
    gui: ProjectWorkspace,
    monkeypatch: MonkeyPatch,
    tmp_path,
    qmessagebox_calls,
):
    gui.load_project(default_project())

    def _failing_save(self, filepath, options):
        raise OSError("simulated permission denied")

    monkeypatch.setattr(Project, "save", _failing_save)
    out = tmp_path / "saved.nseq"
    _patch_save_dialog(monkeypatch, str(out))

    gui.btn_save_clicked()
    qtbot.waitUntil(lambda: gui._background_job.worker is None, timeout=WAIT_TIMEOUT_MS)

    assert not out.exists()
    # UI restored to enabled state after the failure.
    assert gui.menu_file.isEnabled()
    assert gui.toolbar_file.isEnabled()
    # The user got a critical error dialog.
    assert any(
        call["name"] == "critical" and "permission denied" in call["text"].lower()
        for call in qmessagebox_calls
    )


def test_load_runs_on_worker_thread(
    qtbot: QtBot, gui: ProjectWorkspace, monkeypatch: MonkeyPatch, tmp_path
):
    # First save a project synchronously via Project.save (worker test
    # already covers async save).
    src_project = default_project()
    src_path = tmp_path / "src.nseq"
    src_project.save(
        src_path,
        SaveLoadOptions(
            include_stim_arrays=True,
            include_model=True,
            include_simulation_data=False,
            include_experimental_data=False,
        ),
    )

    load_thread_ids: list[int | None] = []
    original_init = Project.__init__

    def _spy_init(self, *args, **kwargs):
        load_thread_ids.append(threading.current_thread().ident)
        return original_init(self, *args, **kwargs)

    monkeypatch.setattr(Project, "__init__", _spy_init)

    _patch_open_dialog(monkeypatch, str(src_path))
    gui.btn_open_clicked()
    qtbot.waitUntil(lambda: gui._background_job.worker is None, timeout=WAIT_TIMEOUT_MS)

    # First Project() call is from the file-path-driven load_project →
    # _load_task on the worker thread. (Any subsequent Project() calls
    # the load flow triggers — e.g. inside update_project — run on the
    # main thread and are not the one we care about.)
    assert load_thread_ids
    worker_init_seen = any(
        tid != threading.main_thread().ident for tid in load_thread_ids
    )
    assert worker_init_seen
    assert gui.project.filepath == src_path


def _record_history_threads(project: Project) -> list[tuple[str, bool]]:
    events: list[tuple[str, bool]] = []
    project.history.subscribe(
        lambda event: events.append(
            (event, threading.current_thread() is threading.main_thread())
        )
    )
    return events


def test_a_run_past_the_protocol_leaves_the_design_and_its_history(
    qtbot: QtBot, gui: ProjectWorkspace
) -> None:
    """Runs deliver a copy of the protocol from the clock: a run longer than
    the protocol neither pads the input arrays nor clears their history."""
    project = default_project()
    gui.load_project(project)
    events = _record_history_threads(project)
    lengths = {n: s.values.shape for n, s in project.stim_arrays.items()}
    longest = max(s.values.shape[0] * s.dt for s in project.stim_arrays.values())

    gui.run_controller.run_on_network(longest + 0.01)
    qtbot.waitUntil(lambda: gui._background_job.worker is None, timeout=WAIT_TIMEOUT_MS)

    assert {n: s.values.shape for n, s in project.stim_arrays.items()} == lengths
    assert ("clear", True) not in events
    assert all(on_main for _event, on_main in events)


def test_import_clears_history_on_the_gui_thread(
    qtbot: QtBot, gui: ProjectWorkspace, monkeypatch: MonkeyPatch, tmp_path
) -> None:
    src_path = tmp_path / "src.nseq"
    default_project().save(src_path, _MockSaveLoadOptionsDialog.options)
    project = default_project()
    gui.load_project(project)
    events = _record_history_threads(project)
    monkeypatch.setattr(
        neuroseq.project_workspace, "SaveLoadOptionsDialog", _MockSaveLoadOptionsDialog
    )
    _patch_open_dialog(monkeypatch, str(src_path))

    gui._import_project_dialog()
    qtbot.waitUntil(lambda: gui._background_job.worker is None, timeout=WAIT_TIMEOUT_MS)

    assert ("clear", True) in events
    assert all(on_main for _event, on_main in events)
    assert project.dirty is True


def test_simulation_that_cannot_be_prepared_is_reported_and_releases_the_guard(
    gui: ProjectWorkspace,
    monkeypatch: MonkeyPatch,
    qmessagebox_calls: list[dict[str, str]],
) -> None:
    project = default_project()
    gui.load_project(project)

    def _fail(*_args: object) -> None:
        raise ValueError("bad stim arrays")

    monkeypatch.setattr(project, "delivery_request", _fail)
    gui.run_controller.run_on_network(0.01)

    assert [call["name"] for call in qmessagebox_calls] == ["critical"]
    assert SimulationGuard.held_by() is None
    assert gui._background_job.worker is None
