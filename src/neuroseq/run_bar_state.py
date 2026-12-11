"""What the run bar shows for the active network (Qt-free).

:meth:`RunBarState.from_project` answers: which network Run acts on, whether
it can run now and why not, which execution modes it offers, its clock, its
checkpoints and its hand-off runs still waiting for a recording.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.extensions import AwaitsImports
from neuroseq.core.extensions import Checkpointable
from neuroseq.core.extensions import SwitchesExecutionMode
from neuroseq.core.network import NetworkState

if TYPE_CHECKING:
    from neuroseq.core.network import NeuralNetwork
    from neuroseq.project import Project

NO_NETWORK = "The project has no network to run; add one in the Project tree."
NOT_RUNNABLE = "Blocks cannot run on this network (it holds recorded data only)."
BUSY = "Another operation is in progress."

#: Labels of the execution modes in the mode picker.
MODE_LABELS = {
    ExecutionMode.DIRECT: "direct",
    ExecutionMode.HANDOFF: "hand-off",
}


def network_mode(network: NeuralNetwork) -> ExecutionMode | None:
    """The mode the network's next block runs in (None: it cannot run)."""
    modes = network.capabilities().execution_modes - {ExecutionMode.NONE}
    if not modes:
        return None
    current = (
        network.execution_mode if isinstance(network, SwitchesExecutionMode) else None
    )
    if current is not None:
        try:
            return ExecutionMode(current)
        except ValueError:
            pass
    return ExecutionMode.DIRECT if ExecutionMode.DIRECT in modes else next(iter(modes))


def unavailable_reason(network: NeuralNetwork) -> str | None:
    """Why ``network`` cannot run blocks at all (independent of busy)."""
    if not network.capabilities().execution_modes - {ExecutionMode.NONE}:
        return NOT_RUNNABLE
    if network.state() == NetworkState.UNAVAILABLE:
        return network.fault_message or f"{network.name} is unavailable."
    return None


@dataclass(frozen=True)
class NetworkChoice:
    network_id: str
    label: str
    #: None: it can be made active; else why not.
    reason: str | None


@dataclass(frozen=True)
class PendingRun:
    network_id: str
    run_id: str
    label: str
    seq_path: str

    @property
    def text(self) -> str:
        return f"{self.label} ({pathlib.Path(self.seq_path).name})"


@dataclass(frozen=True)
class RunBarState:
    network_id: str | None
    network_name: str
    substrate: str
    state: str
    clock_head_s: float
    fault: str | None
    #: None: Run is possible now; else the reason shown on the disabled control.
    why_not: str | None
    #: Modes offered in the picker (only when the network offers more than one).
    modes: tuple[ExecutionMode, ...]
    mode: ExecutionMode | None
    checkpointable: bool
    pending: tuple[PendingRun, ...]
    suggested_s: float
    choices: tuple[NetworkChoice, ...]

    @property
    def can_run(self) -> bool:
        return self.why_not is None

    @property
    def clock_text(self) -> str:
        return f"clock {self.clock_head_s:.3g} s" if self.network_id else ""

    @classmethod
    def from_project(
        cls, project: Project, *, busy: bool = False, busy_reason: str = BUSY
    ) -> RunBarState:
        choices = tuple(
            NetworkChoice(
                n.id,
                f"{n.name} ({n.substrate})",
                NOT_RUNNABLE if unavailable_reason(n) == NOT_RUNNABLE else None,
            )
            for n in project.networks.values()
        )
        network = project.active_network()
        if network is None:
            return cls(
                None,
                "",
                "",
                "",
                0.0,
                None,
                NO_NETWORK,
                (),
                None,
                False,
                (),
                project.suggested_simulation_time_seconds(),
                choices,
            )
        capabilities = network.capabilities()
        offered = tuple(
            mode
            for mode in (ExecutionMode.DIRECT, ExecutionMode.HANDOFF)
            if mode in capabilities.execution_modes
        )
        fault = network.fault_message or None
        why_not = unavailable_reason(network)
        if why_not is None and busy:
            why_not = busy_reason
        pending = tuple(
            PendingRun(
                network.id,
                str(run["run_id"]),
                str(run.get("label", run["run_id"])),
                str(run.get("seq_path", "")),
            )
            for run in (
                network.pending_runs() if isinstance(network, AwaitsImports) else []
            )
        )
        return cls(
            network.id,
            network.name,
            network.substrate,
            str(network.state()),
            float(network.clock_head_s()),
            fault,
            why_not,
            offered if len(offered) > 1 else (),
            network_mode(network),
            isinstance(network, Checkpointable),
            pending,
            project.suggested_simulation_time_seconds(),
            choices,
        )
