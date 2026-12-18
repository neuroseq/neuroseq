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

from neuroseq.core.calibration import PortCalibrations
from neuroseq.core.capabilities import ExecutionMode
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


def _how(network: NeuralNetwork, mode: str) -> str:
    """How a run of ``network`` made its data, from what the network says."""
    if mode == ExecutionMode.HANDOFF:
        return "hand-off run"
    capabilities = network.capabilities()
    if capabilities.simulated:
        return "simulated"
    if not capabilities.execution_modes - {ExecutionMode.NONE}:
        return "recording"  # a data-only network: its runs were recordings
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
            how = _how(network, str(last.get("execution_mode", "direct")))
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


def stim_header(project: Project, stim: StimArray) -> str:
    """What the input means where it runs, the active network first:
    "stimulus · a.u. = 1 nS on simulator model (active) · also read by: Slice A
    (1 a.u. = 23 mW)"."""
    from neuroseq.core.calibration import ARBITRARY_UNIT
    from neuroseq.core.capabilities import modality_for_stim_type

    is_arbitrary = stim.units == ARBITRARY_UNIT

    def native(network: NeuralNetwork) -> str:
        if not is_arbitrary:
            return ""  # used as they are: no calibration involved
        try:
            calibration = network.calibration().lookup(
                modality_for_stim_type(int(stim.stim_type)), stim.name
            )
        except Exception:
            calibration = None
        if calibration is None:
            return ""
        unit = calibration.native_unit
        return f"{calibration.gain:g} " + (
            "(dimensionless)" if unit in ("", "1") else unit
        )

    active = project.active_network()
    readers = [n for n in project.networks.values() if _reads(n, stim.name)]
    text = f"{stim.name} · " + ("a.u." if is_arbitrary else f"in {stim.units}")
    if active is not None and active in readers:
        unit = native(active)
        text += (
            f" = {unit} on {active.name} (active)"
            if unit
            else f" · runs on {active.name} (active)"
        )
        readers = [n for n in readers if n is not active]
        label = "also read by"
    else:
        label = "read by"
    others = [
        n.name + (f" (1 a.u. = {native(n)})" if native(n) else "") for n in readers
    ]
    if others:
        return text + f" · {label}: {', '.join(others)}"
    return text if label == "also read by" else text + " · read by: no network"


def _reads(network: NeuralNetwork, stim_name: str) -> bool:
    if not network.capabilities().execution_modes - {ExecutionMode.NONE}:
        return False
    if isinstance(network, PortCalibrations):
        return network.consumes(stim_name)
    return True
