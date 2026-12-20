"""The Overview section of the Network panel (Qt-free): what a network is,
what it can do and what the project holds from it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.extensions import Checkpointable
from neuroseq.run_bar_state import MODE_LABELS

if TYPE_CHECKING:
    from neuroseq.core.network import NeuralNetwork
    from neuroseq.project import Project


def _calibration_lines(network: NeuralNetwork) -> list[str]:
    """ "1 a.u. = 2 nS" per calibrated input (defaults only)."""
    try:
        calibration = network.calibration()
    except Exception:
        return []
    lines = []
    for (modality, port), channel in calibration.defaults.items():
        where = f"{modality}" + (f" ({port})" if port else "")
        lines.append(f"{where}: 1 a.u. = {channel.gain:g} {channel.native_unit}")
    return lines


def overview_rows(project: Project, network: NeuralNetwork) -> list[tuple[str, str]]:
    """(label, value) rows, in display order."""
    capabilities = network.capabilities()
    state = str(network.state())
    reason = network.fault_message
    if reason:
        state += f" — {reason}"
    active = project.active_network()
    rows = [
        ("Name", network.name),
        ("Substrate", network.substrate),
        ("State", state),
        ("Active", "yes (Run acts on it)" if network is active else "no"),
        ("Clock", f"{network.clock_head_s():g} s"),
        ("Neurons", str(len(network.neurons()))),
    ]
    inputs = [
        f"{i.modality}" + (f" ({i.port})" if i.port else "") + f" in {i.native_unit}"
        for i in capabilities.inputs
    ]
    rows.append(("Inputs", ", ".join(inputs) or "none"))
    calibration = _calibration_lines(network)
    if calibration:
        rows.append(("Calibration", "; ".join(calibration)))
    observables = [
        f"{o.kind}" + (f" ({o.unit})" if o.unit else "")
        for o in capabilities.observables
    ]
    rows.append(("Observables", ", ".join(observables) or "none"))
    rows.append(("Continuity", str(capabilities.state_continuity)))
    modes = [
        MODE_LABELS[m]
        for m in (ExecutionMode.DIRECT, ExecutionMode.HANDOFF)
        if m in capabilities.execution_modes
    ]
    rows.append(("Runs", ", ".join(modes) if modes else "cannot run (data only)"))
    if isinstance(network, Checkpointable):
        rows.append(("Checkpoints", ", ".join(network.checkpoints()) or "none yet"))
    groups = [e for e in project.experiments.values() if e.network_id == network.id]
    runs = sum(len(e.runs) for e in groups)
    rows.append(("Data", f"{len(groups)} data group(s), {runs} run(s)"))
    links = project.links_of(network.id)
    if links:
        rows.append(("Links", str(len(links))))
    for note in capabilities.notes:
        rows.append(("Note", note))
    return rows
