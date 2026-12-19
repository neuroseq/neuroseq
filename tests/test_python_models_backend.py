from __future__ import annotations

from typing import Any
from typing import cast

import numpy as np
import pytest

from neuroseq.data import TraceData
from neuroseq.python_models.sinus_offset import DEFAULT_PARAMS
from neuroseq.python_models.sinus_offset import SinusOffset
from neuroseq.python_models.sinus_offset import _float_param as sinus_float_param
from neuroseq.python_models.sinus_offset import _stim_as_unit_time_series


def test_sinus_offset_continues_across_chunks() -> None:
    simulator = SinusOffset()
    progress: list[float] = []
    first = simulator.simulate({}, 0.02, progress=progress.append)
    second = simulator.simulate({}, 0.03)
    whole = SinusOffset().simulate({}, 0.05)

    np.testing.assert_allclose(
        np.concatenate(
            [
                cast(TraceData, first.data[0]).traces,
                cast(TraceData, second.data[0]).traces,
            ],
            axis=1,
        ),
        cast(TraceData, whole.data[0]).traces,
    )
    assert simulator.simulated_time_seconds == pytest.approx(0.05)
    assert progress == [0.0, 1.0]
    simulator.reset()
    assert simulator.simulated_time_seconds == 0.0


def test_sinus_offset_parameter_changes_reset_the_waveform() -> None:
    simulator = SinusOffset()
    params = {"frequency_hz": 7.0}
    simulator.simulate({}, 0.02, params=params)
    simulator.simulate({}, 0.02, params=params)
    assert simulator.simulated_time_seconds == pytest.approx(0.04)

    changed = simulator.simulate({}, 0.02, params={"frequency_hz": 9.0})
    fresh = SinusOffset().simulate({}, 0.02, params={"frequency_hz": 9.0})
    np.testing.assert_array_equal(
        cast(TraceData, changed.data[0]).traces, cast(TraceData, fresh.data[0]).traces
    )
    assert simulator.simulated_time_seconds == pytest.approx(0.02)

    defaults = simulator.simulate({}, 0.02)
    fresh_defaults = SinusOffset().simulate({}, 0.02)
    np.testing.assert_array_equal(
        cast(TraceData, defaults.data[0]).traces,
        cast(TraceData, fresh_defaults.data[0]).traces,
    )
    assert DEFAULT_PARAMS["frequency_hz"]["default"] == 3.0


def test_sinus_offset_helper_branches_and_validation() -> None:
    assert sinus_float_param({"x": True}, "x") == 1.0
    assert sinus_float_param({"x": 2}, "x") == 2.0
    assert sinus_float_param({"x": "2.5"}, "x") == 2.5
    with pytest.raises(TypeError):
        sinus_float_param(cast(Any, {"x": object()}), "x")

    sample_indices = np.array([0, 1], dtype=np.int64)
    one_dim = _stim_as_unit_time_series(np.array([1.0, 2.0]), sample_indices, 3)
    assert np.allclose(one_dim, [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])

    with pytest.raises(ValueError, match="must be 1D or 2D"):
        _stim_as_unit_time_series(np.zeros((0, 1), dtype=np.float32), sample_indices, 3)

    exact = _stim_as_unit_time_series(
        np.arange(10, dtype=np.float32).reshape(2, 5), sample_indices, 5
    )
    assert exact.shape == (2, 5)

    truncated = _stim_as_unit_time_series(
        np.arange(12, dtype=np.float32).reshape(2, 6), sample_indices, 5
    )
    assert truncated.shape == (2, 5)
    assert np.allclose(
        truncated,
        np.arange(12, dtype=np.float32).reshape(2, 6)[:, :5],
    )

    padded = _stim_as_unit_time_series(
        np.arange(6, dtype=np.float32).reshape(2, 3), sample_indices, 5
    )
    assert padded.shape == (2, 5)
    assert np.allclose(padded[:, :3], np.arange(6, dtype=np.float32).reshape(2, 3))
    assert np.allclose(padded[:, 3:], 0.0)

    sim = SinusOffset()
    with pytest.raises(ValueError, match="dt_ms must be > 0"):
        sim.simulate({}, 0.1, params={"dt_ms": 0.0})
    with pytest.raises(ValueError, match="simulation_time too short"):
        sim.simulate({}, 0.0001, params={"dt_ms": 1.0})
    with pytest.raises(ValueError, match="Input dt must be > 0"):
        sim.simulate(
            {"offset": {"array": np.zeros((2, 1), dtype=np.float32), "dt": 0.0}},
            0.01,
            params={"dt_ms": 1.0},
        )
