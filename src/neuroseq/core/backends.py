"""How a substrate's compiled plans run (Qt-free).

A network's ``_submit_native`` hands its plan to a ``Backend`` together with
``to_readout``, which turns the backend's native result into a Readout. The
backend returns a RunHandle at once and finishes it when the run ends:

- ``InlineBackend``: runs in the calling thread (tiny models, tests);
- ``ExecutorBackend``: runs on a TaskExecutor (the workspace's background
  job in the app, SynchronousExecutor elsewhere);
- ``HandoffBackend``: writes the plan for another program and leaves the
  run AWAITING_IMPORT until the recording is attached (``complete``);
- ``neuroseq.substrate_support.helper_process.HelperProcessBackend``: a
  separate process speaking JSON lines (Qt; not in core).

Networks whose only execution mode is NONE need no backend.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

from neuroseq.core.runs import Readout
from neuroseq.core.runs import RunHandle
from neuroseq.core.runs import SynchronousExecutor
from neuroseq.core.runs import TaskExecutor

logger = logging.getLogger(__name__)

#: Returned by an ``execute`` function that stopped early because the run
#: was cancelled: the handle ends CANCELLED.
CANCELLED = object()

#: Native result -> Readout (None: nothing recorded). Raising fails the run.
ToReadout = Callable[[Any], Readout | None]
#: Reports progress as a fraction 0-1.
Progress = Callable[[float], None]


class Backend:
    """Runs compiled plans. Subclasses implement ``run``; the rest has
    defaults for backends with nothing to start or stop."""

    #: "idle", "running", or a backend's own states (e.g. "connected").
    state: str = "idle"

    def __init__(self) -> None:
        self._log_listeners: list[Callable[[str], None]] = []

    def start(self, config: Any = None) -> RunHandle:
        """Get ready (connect, boot, ...); the handle finishes when ready."""
        return RunHandle.done()

    def run(self, payload: Any, to_readout: ToReadout) -> RunHandle:
        raise NotImplementedError

    def cancel(self, handle: RunHandle) -> None:
        handle.cancel()

    def stop(self) -> None:
        """Release what start() acquired."""
        return None

    def on_log(self, callback: Callable[[str], None]) -> None:
        """Diagnostics the backend reports (e.g. a helper's stderr)."""
        self._log_listeners.append(callback)

    def _log(self, text: str) -> None:
        for callback in list(self._log_listeners):
            try:
                callback(text)
            except Exception:
                logger.exception("Backend log listener raised")


def _finish(handle: RunHandle, result: Any, to_readout: ToReadout) -> None:
    if result is CANCELLED:
        handle._cancelled()
        return
    try:
        readout = to_readout(result)
    except Exception as exc:
        handle._fail(str(exc) or type(exc).__name__)
        return
    handle._finish(readout)


class InlineBackend(Backend):
    """Runs ``execute(payload, progress, cancelled)`` in the calling thread."""

    def __init__(
        self, execute: Callable[[Any, Progress, Callable[[], bool]], Any]
    ) -> None:
        super().__init__()
        self.execute = execute

    def run(self, payload: Any, to_readout: ToReadout) -> RunHandle:
        handle = RunHandle()
        handle._running()
        try:
            result = self.execute(payload, lambda _fraction: None, lambda: False)
        except Exception as exc:
            handle._fail(str(exc) or type(exc).__name__)
            return handle
        _finish(handle, result, to_readout)
        return handle


class ExecutorBackend(Backend):
    """Runs ``execute(payload, progress, cancelled)`` on a TaskExecutor.

    ``cancelled()`` turns True when the user cancels; ``execute`` then
    returns early, with CANCELLED (the run ends CANCELLED) or a partial
    result (it ends DONE with what was recorded). ``request_cancel`` is also
    called on cancel, for engines that are stopped from outside (Brian2).
    """

    def __init__(
        self,
        execute: Callable[[Any, Progress, Callable[[], bool]], Any],
        executor: TaskExecutor | None = None,
        *,
        request_cancel: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self.execute = execute
        self.executor: TaskExecutor = executor or SynchronousExecutor()
        self.request_cancel = request_cancel

    def set_executor(self, executor: TaskExecutor) -> None:
        self.executor = executor

    def run(self, payload: Any, to_readout: ToReadout) -> RunHandle:
        cancelled = threading.Event()

        def cancel() -> None:
            cancelled.set()
            if self.request_cancel is not None:
                self.request_cancel()

        handle = RunHandle(canceller=cancel)
        handle._running()
        self.state = "running"

        def task(progress: Progress) -> Any:
            return self.execute(payload, progress, cancelled.is_set)

        def done(result: Any) -> None:
            self.state = "idle"
            _finish(handle, result, to_readout)

        def failed(message: str) -> None:
            self.state = "idle"
            handle._fail(message)

        self.executor.run(task, on_done=done, on_failed=failed, cancel=cancel)
        return handle


class HandoffBackend(Backend):
    """Writes each plan with ``write(payload)`` for a person to run, and
    keeps the run AWAITING_IMPORT until ``complete(run_id, readout)``.

    ``write`` returns what the person needs (e.g. the file to run); it is
    kept in ``pending`` with the handle's run id. ``instructions(written)``
    is the progress message the handle shows.
    """

    def __init__(
        self,
        write: Callable[[Any], Any],
        instructions: Callable[[Any], str] | None = None,
    ) -> None:
        super().__init__()
        self.write = write
        self.instructions = instructions
        #: run id -> what write() returned, for runs awaiting their recording.
        self.pending: dict[str, Any] = {}
        self._handles: dict[str, RunHandle] = {}

    def run(self, payload: Any, to_readout: ToReadout) -> RunHandle:
        try:
            written = self.write(payload)
        except Exception as exc:
            return RunHandle.failed(f"Could not write the block: {exc}")
        handle = RunHandle()
        self.pending[handle.run_id] = written
        self._handles[handle.run_id] = handle
        handle._await_import()
        if self.instructions is not None:
            handle._report_progress(self.instructions(written))
        return handle

    def complete(self, run_id: str, readout: Readout | None) -> Any:
        """The recording of ``run_id`` was imported: finish its handle (if
        it is still alive) and return what write() returned."""
        written = self.pending.pop(run_id, None)
        handle = self._handles.pop(run_id, None)
        if handle is not None and not handle.finished:
            handle._finish(readout)
        return written
