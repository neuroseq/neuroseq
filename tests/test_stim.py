import numpy as np

from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType


def test_one_dimensional_control_input_keeps_one_channel():
    values = np.array([0, 1, 1, 0])
    control = StimArray("plasticity", StimType.External, values, "1", 0.002)
    assert control.values.shape == (4, 1)
    assert control.values.dtype == np.float32
    np.testing.assert_array_equal(control.values[:, 0], values)
