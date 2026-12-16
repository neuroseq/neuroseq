"""Runs: the handle a submit returns, what comes back, and where it came from."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from enum import StrEnum
from typing import Any

from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.capabilities import ObservableKind

logger = logging.getLogger(__name__)


class RunStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_IMPORT = "awaiting_import"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL = frozenset({RunStatus.DONE, RunStatus.FAILED, RunStatus.CANCELLED})


@dataclass
class Readout:
    """What a run returns: canonical datasets (TraceData/SpikeData/SynapseData)."""

    datasets: list[Any] = field(default_factory=list)
    kinds: dict[str, ObservableKind] = field(default_factory=dict)
    t0_s: float = 0.0
    time_scale: float = 1.0
    notes: list[str] = field(default_factory=list)
    #: The data group already holding these datasets (e.g. an imported
    #: recording of a handed-off block): not stored again.
    stored_group: str | None = None
    #: Dataset name -> the network's neuron group it observes, when the
    #: network has groups (see NeuralNetwork groups_driven_by).
    groups: dict[str, str] = field(default_factory=dict)
    #: Dataset name -> index of its first row within that group, for a
    #: dataset recording part of the group (its indices are local to it).
    group_offsets: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class RunProvenance:
    run_id: str
    network_id: str
    network_name: str
    substrate: str
    #: Version of the package that ran it (NeuroSeq, or a substrate
    #: plugin's distribution); "" when unknown, e.g. in older files.
    code_version: str
    execution_mode: ExecutionMode
    stim_arrays: tuple[str, ...]
    content_hash: str
    window_s: tuple[float, float]
    started_at: str
    finished_at: str | None = None
    accepted_issues: tuple[str, ...] = ()
    time_scale: float = 1.0
    #: Ties together the runs of one broadcast (one input, several networks).
    broadcast_id: str | None = None
    #: The inputs it delivered (InputData names in its data group).
    inputs: tuple[str, ...] = ()
    #: The protocol span delivered (``stim_arrays`` are the protocols).
    protocol_span_s: tuple[float, float] = (0.0, 0.0)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "run_id": self.run_id,
            "network_id": self.network_id,
            "network_name": self.network_name,
            "substrate": self.substrate,
            "code_version": self.code_version,
            "execution_mode": str(self.execution_mode),
            "stim_arrays": list(self.stim_arrays),
            "content_hash": self.content_hash,
            "window_s": [float(t) for t in self.window_s],
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "accepted_issues": list(self.accepted_issues),
            "time_scale": self.time_scale,
            "inputs": list(self.inputs),
            "protocol_span_s": [float(t) for t in self.protocol_span_s],
        }
        if self.broadcast_id is not None:
            payload["broadcast_id"] = self.broadcast_id
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RunProvenance:
        window = payload["window_s"]
        return cls(
            str(payload["run_id"]),
            str(payload["network_id"]),
            str(payload["network_name"]),
            str(payload["substrate"]),
            str(payload.get("code_version", "")),
            ExecutionMode(payload.get("execution_mode", "direct")),
            tuple(payload.get("stim_arrays", ())),
            str(payload.get("content_hash", "")),
            (float(window[0]), float(window[1])),
            str(payload["started_at"]),
            payload.get("finished_at"),
            tuple(payload.get("accepted_issues", ())),
            float(payload.get("time_scale", 1.0)),
            payload.get("broadcast_id"),
            tuple(payload.get("inputs", ())),
            tuple(float(t) for t in payload.get("protocol_span_s", (0.0, 0.0))),  # type: ignore[arg-type]
        )


class RunHandle:
    """Completion object for prepare() and submit().

    Not thread-safe by design: the adapter calls the underscore methods on
    the thread that owns the network (the GUI thread in the app), and the
    callbacks run synchronously there. Subscribing after completion calls
    the callback at once. AWAITING_IMPORT is not terminal.
    """

    def __init__(
        self,
        *,
        canceller: Callable[[], None] | None = None,
        run_id: str | None = None,
    ) -> None:
        self.run_id = run_id or uuid.uuid4().hex
        self.status = RunStatus.PENDING
        self.readout: Readout | None = None
        self.error: str | None = None
        self._canceller = canceller
        self._cancel_requested = False
        self._progress: list[Callable[[str], None]] = []
        #: The latest progress message (late subscribers get it at once).
        self.progress_message: str | None = None
        self._done: list[Callable[[Readout | None], None]] = []
        self._failed: list[Callable[[str], None]] = []
        self._cancelled_cbs: list[Callable[[], None]] = []
        self._status_cbs: list[Callable[[RunStatus], None]] = []

    @property
    def finished(self) -> bool:
        return self.status in TERMINAL

    # subscriptions ------------------------------------------------------
    def on_progress(self, callback: Callable[[str], None]) -> None:
        """Called with each progress message; a message reported before
        subscribing (e.g. during submit) is passed on at once."""
        self._progress.append(callback)
        if self.progress_message is not None:
            _call(callback, self.progress_message)

    def on_done(self, callback: Callable[[Readout | None], None]) -> None:
        if self.status == RunStatus.DONE:
            _call(callback, self.readout)
        elif not self.finished:
            self._done.append(callback)

    def on_failed(self, callback: Callable[[str], None]) -> None:
        if self.status == RunStatus.FAILED:
            _call(callback, self.error or "")
        elif not self.finished:
            self._failed.append(callback)

    def on_cancelled(self, callback: Callable[[], None]) -> None:
        if self.status == RunStatus.CANCELLED:
            _call(callback)
        elif not self.finished:
            self._cancelled_cbs.append(callback)

    def on_status(self, callback: Callable[[RunStatus], None]) -> None:
        """Called on every status change (used by networks for their state)."""
        self._status_cbs.append(callback)

    def cancel(self) -> None:
        if self.finished or self._cancel_requested:
            return
        self._cancel_requested = True
        if self._canceller is not None:
            self._canceller()

    # adapter side -------------------------------------------------------
    def _set_status(self, status: RunStatus) -> None:
        if self.finished:
            raise RuntimeError(f"Run {self.run_id} already finished ({self.status}).")
        self.status = status
        for callback in list(self._status_cbs):
            _call(callback, status)

    def _running(self) -> None:
        self._set_status(RunStatus.RUNNING)

    def _await_import(self) -> None:
        self._set_status(RunStatus.AWAITING_IMPORT)

    def _report_progress(self, message: str) -> None:
        self.progress_message = message
        for callback in list(self._progress):
            _call(callback, message)

    def _finish(self, readout: Readout | None) -> None:
        self.readout = readout
        self._set_status(RunStatus.DONE)
        for callback in self._take(self._done):
            _call(callback, readout)

    def _fail(self, message: str) -> None:
        self.error = message
        self._set_status(RunStatus.FAILED)
        for callback in self._take(self._failed):
            _call(callback, message)

    def _cancelled(self) -> None:
        self._set_status(RunStatus.CANCELLED)
        for callback in self._take(self._cancelled_cbs):
            _call(callback)

    def _take(self, callbacks: list) -> list:
        taken = list(callbacks)
        for bucket in (self._done, self._failed, self._cancelled_cbs):
            bucket.clear()
        return taken

    @classmethod
    def done(cls, readout: Readout | None = None) -> RunHandle:
        handle = cls()
        handle._finish(readout)
        return handle

    @classmethod
    def failed(cls, message: str) -> RunHandle:
        handle = cls()
        handle._fail(message)
        return handle


def _call(callback: Callable[..., Any], *args: Any) -> None:
    try:
        callback(*args)
    except Exception:
        logger.exception("Run callback %r raised", callback)


class TaskExecutor:
    """Runs a task and reports back; the workspace supplies a Qt one.

    ``run(task, on_done, on_failed, on_progress, cancel)`` returns a cancel
    function. ``task`` receives a progress callback taking a fraction 0-1;
    ``cancel`` is what a user's Cancel should call (the task then returns
    early on its own).
    """

    def run(
        self,
        task: Callable[[Callable[[float], None]], object],
        *,
        on_done: Callable[[object], None],
        on_failed: Callable[[str], None],
        on_progress: Callable[[float], None] | None = None,
        cancel: Callable[[], None] | None = None,
    ) -> Callable[[], None]:
        raise NotImplementedError


class SynchronousExecutor(TaskExecutor):
    """Runs the task inline (tests, scripts, a project without a workspace)."""

    def run(
        self,
        task: Callable[[Callable[[float], None]], object],
        *,
        on_done: Callable[[object], None],
        on_failed: Callable[[str], None],
        on_progress: Callable[[float], None] | None = None,
        cancel: Callable[[], None] | None = None,
    ) -> Callable[[], None]:
        def progress(fraction: float) -> None:
            if on_progress is not None:
                on_progress(fraction)

        try:
            result = task(progress)
        except Exception as exc:
            logger.exception("Task failed")
            on_failed(str(exc) or type(exc).__name__)
        else:
            on_done(result)
        return lambda: None
