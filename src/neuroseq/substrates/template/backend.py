"""Template role: which backend runs a plan, and what it sends (Qt-free
unless the helper process is chosen).

``TemplateRunner`` picks the backend from the config: the engine in the
calling thread (``inline``), on the app's background job (``executor``),
or in a separate helper program over JSON lines (``helper``, see
helper/template_helper.py). The network only calls ``start`` and ``run``.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from neuroseq.core.backends import CANCELLED
from neuroseq.core.backends import Backend
from neuroseq.core.backends import ExecutorBackend
from neuroseq.core.backends import InlineBackend
from neuroseq.core.backends import Progress
from neuroseq.core.backends import ToReadout
from neuroseq.core.runs import RunHandle
from neuroseq.core.runs import TaskExecutor
from neuroseq.substrates.template import engine
from neuroseq.substrates.template.compile import TemplatePlan

#: Steps simulated between progress reports and cancel checks.
CHUNK_STEPS = 2000
HELPER = Path(__file__).parent / "helper" / "template_helper.py"


@dataclass(frozen=True)
class Job:
    """Everything one run needs: the plan and the state it starts from."""

    plan: TemplatePlan
    v: np.ndarray
    refractory_steps: np.ndarray
    params: dict[str, Any]

    def to_arguments(self) -> dict[str, Any]:
        """The job as the helper's JSON ``run`` arguments."""
        from neuroseq.substrate_support.helper_loop import encode_array

        return {
            "drive_mv": encode_array(self.plan.drive_mv, "<f8"),
            "v": encode_array(self.v, "<f8"),
            "refractory_steps": encode_array(self.refractory_steps, "<i8"),
            "params": self.params,
        }


def execute(job: Job, progress: Progress, cancelled: Any) -> Any:
    """Run ``job`` with the engine in chunks; CANCELLED when cancelled."""
    drive = job.plan.drive_mv
    v, left = job.v, job.refractory_steps
    parts: list[dict[str, np.ndarray]] = []
    for start in range(0, max(1, drive.shape[0]), CHUNK_STEPS):
        if cancelled():
            return CANCELLED
        part = engine.simulate(v, left, drive[start : start + CHUNK_STEPS], job.params)
        part["spike_steps"] = part["spike_steps"] + start
        parts.append(part)
        v, left = part["v"], part["refractory_steps"]
        progress(min(1.0, (start + CHUNK_STEPS) / max(1, drive.shape[0])))
    return {
        "v": v,
        "refractory_steps": left,
        "spike_neurons": np.concatenate([p["spike_neurons"] for p in parts]),
        "spike_steps": np.concatenate([p["spike_steps"] for p in parts]),
        "trace": np.concatenate([p["trace"] for p in parts], axis=1),
    }


def decode_result(raw: dict[str, Any]) -> dict[str, Any]:
    """The helper's answer with its arrays decoded."""
    from neuroseq.substrate_support.helper_loop import decode_array

    return {key: decode_array(value) for key, value in raw.items()}


class TemplateRunner:
    """``on_lost(reason)``: the helper process ended; ``reason`` is None when
    that was on purpose (a cancelled run, stop()), else why it failed."""

    def __init__(
        self,
        kind: str,
        executor: TaskExecutor | None = None,
        on_lost: Callable[[str | None], None] | None = None,
    ) -> None:
        self.kind = kind
        self.executor = executor
        self.on_lost = on_lost
        self._backend: Backend | None = None

    @property
    def backend(self) -> Backend:
        if self._backend is None:
            self._backend = self._make()
        return self._backend

    def _make(self) -> Backend:
        if self.kind == "inline":
            return InlineBackend(execute)
        if self.kind == "helper":
            from neuroseq.substrate_support.helper_process import HelperProcessBackend

            helper = HelperProcessBackend()
            helper.disconnected.connect(lambda reason: self._lost(helper, reason))
            return helper
        if self.kind == "executor":
            return ExecutorBackend(execute, self.executor)
        raise ValueError(f"Unknown backend {self.kind!r}.")

    def _lost(self, helper: Any, reason: str) -> None:
        if self.on_lost is not None:
            self.on_lost(None if helper.expected_disconnect else reason)

    def set_executor(self, executor: TaskExecutor) -> None:
        self.executor = executor
        if isinstance(self._backend, ExecutorBackend):
            self._backend.set_executor(executor)

    def start(self) -> RunHandle:
        """Get the backend ready: start the helper program, if one is used."""
        if self.kind != "helper":
            return RunHandle.done()
        from neuroseq.substrate_support import helper_loop
        from neuroseq.substrate_support.helper_process import HelperLaunch
        from neuroseq.substrate_support.helper_process import LaunchCommand

        command = LaunchCommand(
            sys.executable,
            ["-u", str(HELPER), str(Path(helper_loop.__file__).parent)],
        )
        return self.backend.start(HelperLaunch(command))

    def run(self, job: Job, to_readout: ToReadout) -> RunHandle:
        if self.kind == "helper":
            return self.backend.run(
                job.to_arguments(), lambda raw: to_readout(decode_result(raw))
            )
        return self.backend.run(job, to_readout)

    def stop(self) -> None:
        if self._backend is not None:
            self._backend.stop()
