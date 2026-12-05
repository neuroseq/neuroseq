"""Feeding NeuroSeq stim arrays into Brian2."""

from __future__ import annotations

import brian2 as b2

from neuroseq.stimulation.stim import StimArray
from neuroseq.substrates.brian2.units import value_unit_str_to_quantity


def as_timed_array(stim_array: StimArray) -> b2.TimedArray:
    """Convert a StimArray to a brian2 TimedArray for use in simulations.

    Returns:
        TimedArray: A brian2 TimedArray representing the stimuli.
    """
    return b2.TimedArray(
        values=value_unit_str_to_quantity(stim_array.values, stim_array.units),
        dt=stim_array.dt * b2.second,
        name=stim_array.name,
    )
