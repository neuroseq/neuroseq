"""The Qt-free backends a substrate runs its plans on (core.backends)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from neuroseq.core.backends import CANCELLED
from neuroseq.core.backends import Backend
from neuroseq.core.backends import ExecutorBackend
from neuroseq.core.backends import HandoffBackend
from neuroseq.core.backends import InlineBackend
from neuroseq.core.runs import Readout
from neuroseq.core.runs import RunStatus
from neuroseq.core.runs import TaskExecutor


def _readout(result: Any) -> Readout:
    return Readout(notes=[str(result)])


def test_an_inline_backend_finishes_at_once() -> None:
    backend = InlineBackend(lambda payload, progress, cancelled: payload * 2)
    handle = backend.run(21, _readout)
    assert handle.status == RunStatus.DONE
    assert handle.readout is not None and handle.readout.notes == ["42"]


def test_failures_and_bad_results_fail_the_run() -> None:
    def explode(payload, progress, cancelled):
        raise RuntimeError("no chip")

    assert InlineBackend(explode).run(1, _readout).error == "no chip"

    def bad(result: Any) -> Readout:
        raise ValueError("not an Experiment")

    handle = InlineBackend(lambda p, progress, cancelled: p).run(1, bad)
    assert handle.status == RunStatus.FAILED and handle.error == "not an Experiment"


class _ManualExecutor(TaskExecutor):
    """Keeps the task until the test runs it (like a background job)."""

    def __init__(self) -> None:
        self.pending: list[tuple[Callable, Callable, Callable]] = []

    def run(self, task, *, on_done, on_failed, on_progress=None, cancel=None):
        self.pending.append((task, on_done, on_failed))
        return cancel or (lambda: None)

    def finish(self) -> None:
        task, on_done, on_failed = self.pending.pop()
        try:
            result = task(lambda fraction: None)
        except Exception as exc:
            on_failed(str(exc))
        else:
            on_done(result)


def test_an_executor_backend_runs_in_the_background_and_can_be_cancelled() -> None:
    executor = _ManualExecutor()
    stopped: list[bool] = []

    def execute(payload, progress, cancelled):
        return CANCELLED if cancelled() else payload

    backend = ExecutorBackend(
        execute, executor, request_cancel=lambda: stopped.append(True)
    )
    handle = backend.run("result", _readout)
    assert handle.status == RunStatus.RUNNING and backend.state == "running"
    executor.finish()
    assert handle.status == RunStatus.DONE and backend.state == "idle"

    second = backend.run("result", _readout)
    second.cancel()
    executor.finish()
    assert second.status == RunStatus.CANCELLED and stopped == [True]


def test_a_partial_result_after_cancel_still_finishes_done() -> None:
    """Engines that keep what they computed (Brian2) return it instead of
    CANCELLED."""
    executor = _ManualExecutor()
    backend = ExecutorBackend(lambda payload, progress, cancelled: "partial", executor)
    handle = backend.run(None, _readout)
    handle.cancel()
    executor.finish()
    assert handle.status == RunStatus.DONE


def test_the_executor_can_be_replaced() -> None:
    executor = _ManualExecutor()
    backend = ExecutorBackend(lambda payload, progress, cancelled: payload)
    assert backend.run(1, _readout).status == RunStatus.DONE  # synchronous default
    backend.set_executor(executor)
    assert backend.run(1, _readout).status == RunStatus.RUNNING


def test_a_handoff_waits_for_its_recording() -> None:
    backend = HandoffBackend(
        lambda payload: f"{payload}.seq", lambda written: f"Run {written}."
    )
    handle = backend.run("block", _readout)
    assert handle.status == RunStatus.AWAITING_IMPORT
    assert handle.progress_message == "Run block.seq."
    assert backend.pending == {handle.run_id: "block.seq"}
    recording = Readout(notes=["imported"])
    assert backend.complete(handle.run_id, recording) == "block.seq"
    assert handle.status == RunStatus.DONE and handle.readout is recording
    assert backend.pending == {}


def test_a_handoff_that_cannot_write_fails() -> None:
    def write(payload):
        raise OSError("disk full")

    handle = HandoffBackend(write).run("block", _readout)
    assert handle.status == RunStatus.FAILED and "disk full" in (handle.error or "")


def test_the_base_backend_starts_at_once_and_logs() -> None:
    backend = Backend()
    assert backend.start().status == RunStatus.DONE
    lines: list[str] = []
    backend.on_log(lines.append)
    backend._log("hello")
    assert lines == ["hello"]
    with pytest.raises(NotImplementedError):
        backend.run(None, _readout)
