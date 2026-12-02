"""Where a data group or data set came from (Qt-free).

:func:`badge` names the network, how the data was made (simulated,
delivered, handed off, imported), the run, the input, the window, the
broadcast, the kind and any accepted compile warnings. The tree, the data
views and the trace comparison show it; names are never changed (badges
only).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any

from neuroseq.network_colors import NO_NETWORK
from neuroseq.network_colors import network_color

if TYPE_CHECKING:
    from neuroseq.core.network import NeuralNetwork
    from neuroseq.project import Project
    from neuroseq.stimulation.stim import StimArray

#: How an observable kind reads in a badge.
KIND_LABELS = {
    "membrane_voltage": "membrane voltage",
    "current": "current",
    "fluorescence": "fluorescence",
    "dff": "ΔF/F",
    "deconvolved_spikes": "deconvolved spikes",
    "spikes": "spikes",
    "synaptic_weight": "synaptic weight",
    "other": "other",
}
#: Substrates whose direct runs are computed rather than delivered.
_COMPUTED = {"brian2", "python_model"}


@dataclass(frozen=True)
class Badge:
    #: Short text: the network's name, "imported" or "removed network X".
    label: str
    #: Hex colour of the network (grey without one).
    color: str
    #: Icon key: "network", "imported" or "removed".
    icon: str
    #: Lines for the tooltip, most important first.
    lines: tuple[str, ...]
    network_id: str | None = None
    #: The data set's observable kind ("dff", ...), if known.
    kind: str | None = None
    broadcast_id: str | None = None

    @property
    def text(self) -> str:
        """One line: how the data was made (the first tooltip line)."""
        return self.lines[0] if self.lines else self.label

    @property
    def tooltip(self) -> str:
        return "\n".join(self.lines)


def _how(substrate: str, mode: str) -> str:
    if mode == "handoff":
        return "hand-off run"
    if substrate in _COMPUTED:
        return "simulated"
    if substrate == "recorded":
        return "recorded"
    return "delivered"


def _removed_name(runs: list[dict], network_id: str) -> str:
    for run in reversed(runs):
        if run.get("network_name"):
            return str(run["network_name"])
    return network_id


def badge(
    project: Project,
    group: str,
    dataset: str | None = None,
    theme: str = "light",
) -> Badge:
    """The badge of data group ``group`` (and of its data set ``dataset``)."""
    experiment = project.experiments[group]
    runs = list(experiment.runs)
    network_id = experiment.network_id
    network = project.networks.get(network_id or "")
    kind = experiment.kinds.get(dataset) if dataset else None
    lines: list[str] = []
    broadcast_id = None
    if network is not None:
        label, icon = network.name, "network"
        color = network_color(project, network.id, theme)
        if runs:
            last = runs[-1]
            how = _how(network.substrate, str(last.get("execution_mode", "direct")))
            lines.append(f"{network.name} · {network.substrate} · {how}")
            window = last.get("window_s") or (0.0, 0.0)
            stims = ", ".join(f"'{s}'" for s in last.get("stim_arrays", ()) if s)
            detail = [f"run {len(runs)}" if len(runs) > 1 else "1 run"]
            if stims:
                detail.append(f"input {stims}")
            detail.append(f"{float(window[0]):g}–{float(window[1]):g} s")
            lines.append(" · ".join(detail))
            broadcast_id = last.get("broadcast_id")
            if broadcast_id:
                others = _broadcast_partners(project, group, broadcast_id)
                lines.append(
                    f"broadcast {str(broadcast_id)[:7]}"
                    + (f" with: {', '.join(others)}" if others else "")
                )
            accepted = sorted(
                {c for run in runs for c in run.get("accepted_issues", ())}
            )
            if accepted:
                lines.append("accepted warnings: " + ", ".join(accepted))
        elif network.substrate == "recorded":
            lines.append(f"{network.name} · recorded · imported")
        else:
            lines.append(f"{network.name} · {network.substrate} · imported")
    elif network_id is not None:
        name = _removed_name(runs, network_id)
        label, icon, color = f"removed network {name}", "removed", NO_NETWORK
        lines.append(f"from the removed network '{name}'")
    else:
        label, icon, color = "imported", "imported", NO_NETWORK
        lines.append("imported · not attached to a network")
    if kind:
        lines.append(KIND_LABELS.get(kind, kind))
    return Badge(
        label,
        color,
        icon,
        tuple(lines),
        network.id if network is not None else None,
        kind,
        broadcast_id,
    )


def _broadcast_partners(project: Project, group: str, broadcast_id: str) -> list[str]:
    names = []
    for key in broadcast_groups(project, broadcast_id):
        if key == group:
            continue
        network = project.networks.get(project.experiments[key].network_id or "")
        names.append(network.name if network is not None else key)
    return names


def broadcast_groups(project: Project, broadcast_id: str) -> list[str]:
    """Data groups holding a run of the broadcast ``broadcast_id``."""
    return [
        key
        for key, experiment in project.experiments.items()
        if any(run.get("broadcast_id") == broadcast_id for run in experiment.runs)
    ]


def broadcast_traces(project: Project, broadcast_id: str) -> list[tuple[str, Any]]:
    """("group :: data set", TraceData) of every group of the broadcast, one
    per group (its first trace data set)."""
    from neuroseq.data import TraceData

    arrays = []
    for key in broadcast_groups(project, broadcast_id):
        experiment = project.experiments[key]
        trace = next((d for d in experiment.data if isinstance(d, TraceData)), None)
        if trace is not None:
            arrays.append((f"{experiment.name} :: {trace.name}", trace))
    return arrays


def drive_header(project: Project, stim: StimArray) -> str:
    """ "stimulus · drive 0–1 · read by: Brian2 (1 = 2 nS), Slice A (1 = 23 mW)"."""
    from neuroseq.core.calibration import DRIVE_UNIT
    from neuroseq.core.capabilities import modality_for_stim_type

    is_drive = stim.units == DRIVE_UNIT
    unit = "drive 0–1" if is_drive else f"in {stim.units}"
    readers = []
    for network in project.networks.values():
        if not _reads(network, stim.name):
            continue
        hint = ""
        if not is_drive:  # used as they are: no calibration involved
            readers.append(network.name)
            continue
        try:
            calibration = network.calibration().lookup(
                modality_for_stim_type(int(stim.stim_type)), None
            )
        except Exception:
            calibration = None
        if calibration is not None:
            hint = f" (1 = {calibration.gain:g} {calibration.native_unit})"
        readers.append(network.name + hint)
    text = f"{stim.name} · {unit}"
    return text + (
        f" · read by: {', '.join(readers)}" if readers else " · read by: no network"
    )


def _reads(network: NeuralNetwork, stim_name: str) -> bool:
    from neuroseq.core.capabilities import ExecutionMode

    if not network.capabilities().execution_modes - {ExecutionMode.NONE}:
        return False
    consumes = getattr(network, "consumes", None)
    return bool(consumes(stim_name)) if callable(consumes) else True
