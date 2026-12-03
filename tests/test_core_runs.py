from __future__ import annotations

import json
from collections.abc import Callable

import pytest

from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.runs import Readout
from neuroseq.core.runs import RunHandle
from neuroseq.core.runs import RunProvenance
from neuroseq.core.runs import RunStatus
from neuroseq.core.runs import SynchronousExecutor


def test_callbacks_in_order_and_late_subscription() -> None:
    handle = RunHandle()
    seen: list[str] = []
    handle.on_done(lambda r: seen.append("a"))
    handle.on_done(lambda r: seen.append("b"))
    handle._running()
    handle._report_progress("half")
    readout = Readout()
    handle._finish(readout)
    handle.on_done(lambda r: seen.append("late" if r is readout else "?"))
    assert seen == ["a", "b", "late"]
    assert handle.status == RunStatus.DONE and handle.finished


def test_failing_callback_does_not_block_others() -> None:
    handle = RunHandle()
    seen: list[str] = []

    def boom(_r: object) -> None:
        raise RuntimeError("x")

    handle.on_done(boom)
    handle.on_done(lambda r: seen.append("ok"))
    handle._finish(None)
    assert seen == ["ok"]


def test_double_terminal_is_an_error() -> None:
    handle = RunHandle()
    handle._fail("x")
    with pytest.raises(RuntimeError):
        handle._finish(None)


def test_failed_and_cancelled_paths() -> None:
    failed = RunHandle()
    errors: list[str] = []
    failed.on_failed(errors.append)
    failed._fail("boom")
    failed.on_failed(errors.append)
    assert errors == ["boom", "boom"] and failed.error == "boom"

    calls: list[int] = []
    cancelled = RunHandle(canceller=lambda: calls.append(1))
    seen: list[str] = []
    cancelled.on_cancelled(lambda: seen.append("c"))
    cancelled.cancel()
    cancelled.cancel()
    assert calls == [1]
    cancelled._cancelled()
    assert seen == ["c"] and cancelled.status == RunStatus.CANCELLED


def test_await_import_is_not_terminal() -> None:
    handle = RunHandle()
    statuses: list[RunStatus] = []
    handle.on_status(statuses.append)
    handle._running()
    handle._await_import()
    assert not handle.finished
    handle._finish(None)
    assert statuses == [RunStatus.RUNNING, RunStatus.AWAITING_IMPORT, RunStatus.DONE]


def test_provenance_round_trip() -> None:
    provenance = RunProvenance(
        "r",
        "n",
        "Net",
        "brian2",
        "1",
        ExecutionMode.DIRECT,
        ("s",),
        "h",
        (0.0, 0.2),
        "2026-12-01T00:00:00Z",
        None,
        ("x",),
        1e-3,
    )
    assert (
        RunProvenance.from_dict(json.loads(json.dumps(provenance.to_dict())))
        == provenance
    )


def test_synchronous_executor() -> None:
    results: list[object] = []
    progress: list[float] = []

    def task(report: Callable[[float], None]) -> int:
        report(0.5)
        return 42

    SynchronousExecutor().run(
        task,
        on_done=results.append,
        on_failed=results.append,
        on_progress=progress.append,
    )
    SynchronousExecutor().run(
        lambda p: 1 / 0, on_done=results.append, on_failed=results.append
    )
    assert results[0] == 42 and "division" in str(results[1]) and progress == [0.5]


def test_late_progress_subscribers_get_the_latest_message() -> None:
    """A network may report while submitting (e.g. hand-off instructions),
    before anyone could subscribe."""
    handle = RunHandle()
    handle._report_progress("written: run it on the rig")
    seen: list[str] = []
    handle.on_progress(seen.append)
    assert seen == ["written: run it on the rig"]
    assert handle.progress_message == "written: run it on the rig"
