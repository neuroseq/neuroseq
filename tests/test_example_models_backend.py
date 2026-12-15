from __future__ import annotations

from typing import Any
from typing import cast

import numpy as np
import pytest

from neuroseq.data import Experiment
from neuroseq.example_models.sinus_offset import SinusOffset
from neuroseq.example_models.sinus_offset import _float_param as sinus_float_param
from neuroseq.example_models.sinus_offset import _stim_as_unit_time_series
from neuroseq.substrates.python_model.simulator import NN


class _DummyBackend(NN):
    def __init__(self) -> None:
        super().__init__(
            {
                "alpha": {
                    "value": 1,
                    "default": 1,
                    "type": "int",
                    "group": "G",
                    "description": ".",
                }
            }
        )
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1
        self._simulated_time_s = 0.0

    def simulate(
        self,
        stims_dict: dict,
        simulation_time: float,
        params=None,
        progress=None,
    ) -> Experiment:
        self._simulated_time_s += simulation_time
        if progress is not None:
            progress(1.0)
        return Experiment("dummy", simulation_time, [], [])


def test_nn_base_helpers_and_not_implemented() -> None:
    backend = _DummyBackend()

    schema_copy = backend.default_params_schema()
    flat_copy = backend.flat_default_params()
    assert schema_copy["alpha"]["default"] == 1
    assert flat_copy == {"alpha": 1}

    schema_copy["alpha"]["default"] = 99
    flat_copy["alpha"] = 99
    assert backend.default_params_schema()["alpha"]["default"] == 1
    assert backend.flat_default_params() == {"alpha": 1}

    backend.update_params({"alpha": 2})
    assert backend.reset_calls == 1
    assert backend.flat_default_params() == {"alpha": 1}

    backend.update_params({"alpha": 2})
    assert backend.reset_calls == 1

    base = NN(schema_copy)
    with pytest.raises(NotImplementedError, match="NN.reset"):
        base.reset()
    with pytest.raises(NotImplementedError, match="NN.simulate"):
        base.simulate({}, 0.1)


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
