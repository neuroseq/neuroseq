import brian2 as b2
import numpy as np
from brian2 import second

from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.brian2.stim_input import as_timed_array


def test_as_timed_array_accepts_symbol_unit_aliases() -> None:
    stim_array = StimArray(
        "stim",
        StimType.External,
        np.array([[1.0], [2.0]], dtype=np.float32),
        "V",
        0.001,
    )

    timed_array = as_timed_array(stim_array)

    assert timed_array.values.shape == (2, 1)
    assert np.allclose(timed_array.values, np.array([[1.0], [2.0]], dtype=np.float32))
    assert timed_array(0 * second, 0) == 1 * b2.volt
    assert timed_array(1 * b2.ms, 0) == 2 * b2.volt
