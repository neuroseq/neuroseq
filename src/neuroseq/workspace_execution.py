"""Runs network tasks (simulations) on the workspace's background job."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from qtpy import QtCore

from neuroseq.core.runs import TaskExecutor

if TYPE_CHECKING:
    from neuroseq.project_workspace import ProjectWorkspace


class WorkspaceTaskExecutor(TaskExecutor):
    """Runs a network's task through ``ProjectWorkspace._dispatch_io_task``:
    worker thread, progress dialog with Cancel, the shared failure dialog,
    and the application-wide simulation guard (released when the job ends)."""

    def __init__(
        self,
        workspace: ProjectWorkspace,
        label: str = "Preparing…",
        running_label: str = "Running…",
        failure_title: str = "Simulation error",
        failure_prefix: str = "Could not run simulation:",
    ) -> None:
        self._workspace = workspace
        self.label = label
        #: Shown once the task first reports progress (the run has started).
        self.running_label = running_label
        self.failure_title = failure_title
        self.failure_prefix = failure_prefix

    def run(
        self,
        task: Callable[[Callable[[float], None]], object],
        *,
        on_done: Callable[[object], None],
        on_failed: Callable[[str], None],
        on_progress: Callable[[float], None] | None = None,
        cancel: Callable[[], None] | None = None,
    ) -> Callable[[], None]:
        workspace = self._workspace
        if not workspace.acquire_simulation_guard():
            on_failed("another project is simulating")
            return lambda: None

        running_label = self.running_label
        dialog = workspace.progress_dialog

        def io_task(report: Callable[[int], None]) -> object:
            # Runs on the worker thread: only thread-safe calls here (the
            # dialog's queued label change and report), never the run handle.
            first: list[bool] = []

            def progress(fraction: float) -> None:
                if not first:
                    first.append(True)
                    QtCore.QMetaObject.invokeMethod(
                        dialog,
                        "setLabelText",
                        QtCore.Qt.ConnectionType.QueuedConnection,
                        QtCore.Q_ARG(str, running_label),
                    )
                report(int(100 * fraction))

            return task(progress)

        dispatched = workspace._dispatch_io_task(
            io_task,
            self.label,
            on_done,
            failure_title=self.failure_title,
            failure_prefix=self.failure_prefix,
            cancel_callback=cancel,
            on_failure=on_failed,
        )
        if not dispatched:
            workspace.release_simulation_guard()
            on_failed("another operation is already in progress")
        return cancel or (lambda: None)
