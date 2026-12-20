"""Python-model substrate: how a block runs (template role: backend).

The user's ``simulate()`` runs on an ExecutorBackend (the app's background
job); a Cancel ends the run CANCELLED at the next progress report.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any

from neuroseq.background_jobs import SimulationCancelledError
from neuroseq.core.backends import CANCELLED
from neuroseq.substrates.python_model.loading import accepts_progress

if TYPE_CHECKING:
    from neuroseq.substrates.python_model.network import PythonRunPlan


@dataclass(frozen=True)
class SimulateJob:
    simulate: Callable[..., Any]
    plan: PythonRunPlan
    params: Mapping[str, Any]


def simulate_block(
    job: SimulateJob, report: Callable[[float], None], cancelled: Callable[[], bool]
) -> object:
    """Run a block with the user's simulate(); CANCELLED when cancelled."""

    def progress(fraction: float) -> None:
        if cancelled():
            raise SimulationCancelledError("user cancelled")
        report(float(fraction))

    plan = job.plan
    try:
        if accepts_progress(job.simulate):
            return job.simulate(
                plan.stims_dict, plan.seconds, params=job.params, progress=progress
            )
        return job.simulate(plan.stims_dict, plan.seconds, params=job.params)
    except SimulationCancelledError:
        return CANCELLED
