from __future__ import annotations

import threading

from pytestqt.qtbot import QtBot
from qtpy import QtCore

from neuroseq.background_jobs import returns_to_main_thread
from neuroseq.project_workspace import ProjectWorkspace
from tests.wait_timeout import WAIT_TIMEOUT_MS


class _Worker(QtCore.QObject):
    done = QtCore.Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.thread_during_run: QtCore.QThread | None = None

    @QtCore.Slot()
    @returns_to_main_thread
    def run(self) -> None:
        self.thread_during_run = QtCore.QThread.currentThread()
        self.done.emit(1)


def test_worker_is_back_on_the_main_thread_after_run(qtbot: QtBot) -> None:
    """A worker that stays on its finished thread is destroyed there by
    deleteLater, which can deadlock against the GIL (see returns_to_main_thread)."""
    thread = QtCore.QThread()
    worker = _Worker()
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    worker.done.connect(thread.quit)

    thread.start()
    qtbot.waitUntil(thread.isFinished, timeout=WAIT_TIMEOUT_MS)

    assert worker.thread_during_run is thread
    assert worker.thread() == QtCore.QCoreApplication.instance().thread()


def test_worker_returns_to_main_thread_even_when_run_raises(qtbot: QtBot) -> None:
    class _Failing(QtCore.QObject):
        @QtCore.Slot()
        @returns_to_main_thread
        def run(self) -> None:
            raise RuntimeError("boom")

    thread = QtCore.QThread()
    worker = _Failing()
    worker.moveToThread(thread)
    thread.started.connect(worker.run)

    with qtbot.captureExceptions() as exceptions:
        thread.start()
        # The raising slot never calls quit(); the finally has already run by
        # the time the worker is back on the main thread.
        qtbot.waitUntil(
            lambda: worker.thread() == QtCore.QCoreApplication.instance().thread(),
            timeout=WAIT_TIMEOUT_MS,
        )
    thread.quit()
    assert thread.wait(WAIT_TIMEOUT_MS)
    assert len(exceptions) == 1 and exceptions[0][0] is RuntimeError


def test_gui_io_worker_ends_up_on_the_main_thread(qtbot: QtBot) -> None:
    """Checked at thread.finished - the moment deleteLater is queued - since
    the worker is deleted shortly afterwards and can't be inspected later."""
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    release = threading.Event()

    def task(report):
        # Hold the task open until the test has hooked thread.finished.
        release.wait(WAIT_TIMEOUT_MS / 1000)
        return 1

    assert gui._dispatch_io_task(task, "t", lambda _r: None)
    worker = gui._background_job.worker
    thread = gui._background_job.worker_thread
    assert worker is not None and thread is not None
    worker_thread_at_finish: list[QtCore.QThread] = []
    thread.finished.connect(lambda: worker_thread_at_finish.append(worker.thread()))
    release.set()

    qtbot.waitUntil(lambda: bool(worker_thread_at_finish), timeout=WAIT_TIMEOUT_MS)
    qtbot.waitUntil(lambda: gui._background_job.worker is None, timeout=WAIT_TIMEOUT_MS)

    assert worker_thread_at_finish[0] == QtCore.QCoreApplication.instance().thread()
