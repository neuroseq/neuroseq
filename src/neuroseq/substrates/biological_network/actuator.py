"""The biological network's stimulator, whichever device it is (Qt-free).

A biological network delivers one input array per block; the stimulator device adapter
(core.devices, role STIMULATOR) checks and writes it. This module names no
device.
"""

from __future__ import annotations

from typing import Any

from neuroseq.core import roles as core_roles
from neuroseq.core.compile import BlockRequest
from neuroseq.core.compile import CompileIssue
from neuroseq.core.compile import CompileReport
from neuroseq.core.compile import Severity
from neuroseq.stimulation.stim import StimArray
from neuroseq.substrates.biological_network.roles import plugin_of
from neuroseq.substrates.biological_network.roles import why_unavailable
from neuroseq.substrates.biological_network.state import BiologicalNetworkState


def stimulator_of(state: BiologicalNetworkState) -> Any:
    """The stimulator of a biological network (None: none, or unavailable)."""
    return plugin_of(state, core_roles.STIMULATOR)


def imager_of(state: BiologicalNetworkState) -> Any:
    """The imager of a biological network (None: none, or unavailable)."""
    return plugin_of(state, core_roles.IMAGER)


def _error(code: str, message: str) -> CompileReport:
    return CompileReport((CompileIssue(Severity.ERROR, code, message),))


def check_block(
    state: BiologicalNetworkState, request: BlockRequest
) -> tuple[Any, CompileReport]:
    """The stimulator's block for ``request`` and its compile report."""
    stims = [s for s in request.stim_arrays if isinstance(s, StimArray)]
    if len(stims) != 1:
        return None, _error(
            "one_input_array",
            "A biological network delivers one input array per block.",
        )
    stimulator = stimulator_of(state)
    if stimulator is None:
        return None, _error(
            "no_stimulator",
            why_unavailable(state, core_roles.STIMULATOR)
            or "The network has no stimulator.",
        )
    return stimulator.check_block(state, request, stims[0])


def recording_payload_datasets(payload: Any) -> tuple[Any, Any]:
    """(ΔF/F trace, deconvolved spikes) of a recorded block's payload."""
    if not isinstance(payload, dict):
        return None, None
    return payload.get("block_trace"), payload.get("block_spikes")
