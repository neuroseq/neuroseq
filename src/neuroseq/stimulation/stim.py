from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

from neuroseq.core.calibration import ARBITRARY_UNIT
from neuroseq.core.calibration import normalized_unit


class StimType(IntEnum):
    Excitation = 1
    Inhibition = 2
    External = 3

    def __str__(self) -> str:
        return self.name


@dataclass
class StimArray:
    """A data class representing a set of stimuli.

    Attributes:
        name (str): The name of the data set.
        stim_type (StimType): The type of the stimuli (Excitation, Inhibition, External).
        values (np.ndarray): A 2D array of stimuli values where the first index is the time index and the second index is the neuron index.
            A 1D time signal is normalized to one channel, shape (time, 1).
        units (str): The unit of the stimuli (e.g., 'mV', 'pA').
        dt (float): The time step in seconds between consecutive timestamps.
    """

    name: str
    stim_type: StimType
    values: NDArray[np.floating]  # stored as float32 by __post_init__
    units: str
    dt: float

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=np.float32)
        if self.values.ndim == 1:
            self.values = self.values[:, None]
        self.units = normalized_unit(self.units)

    @property
    def portable(self) -> bool:
        """Whether the values are in arbitrary units (a.u.), which every
        network translates through its own calibration; otherwise they are in
        ``units`` and only run where that unit is native."""
        return self.units == ARBITRARY_UNIT


class DrawStimType(IntEnum):
    Constant = 1
    Linear = 2
    Logarithmic = 3
    Random = 4

    def __str__(self) -> str:
        return self.name


@dataclass
class DrawStim:
    draw_stim_type: DrawStimType
    value1: float
    value2: float
