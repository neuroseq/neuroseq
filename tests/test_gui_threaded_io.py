"""GUI-level tests for the threaded save / load / import flow."""

from __future__ import annotations

import threading

import pytest
from pytest import MonkeyPatch
from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

import neuroseq
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.save_load_options import SaveLoadOptions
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


def _record_history_threads(project: Project) -> list[tuple[str, bool]]:
    events: list[tuple[str, bool]] = []
    project.history.subscribe(
        lambda event: events.append(
            (event, threading.current_thread() is threading.main_thread())
        )
    )
    return events
