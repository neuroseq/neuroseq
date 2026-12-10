from __future__ import annotations

import json

import pytest

from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.capabilities import InputCapability
from neuroseq.core.capabilities import InputModality
from neuroseq.core.capabilities import ObservableCapability
from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.capabilities import StateContinuity
from neuroseq.core.capabilities import modality_for_stim_type
from neuroseq.core.neurons import NeuronId
from neuroseq.stimulation.stim import StimType


def test_modality_follows_stim_type() -> None:
    assert modality_for_stim_type(StimType.Excitation) == InputModality.EXCITATORY
    assert modality_for_stim_type(StimType.Inhibition) == InputModality.INHIBITORY
    assert modality_for_stim_type(StimType.External) == InputModality.CURRENT
    with pytest.raises(ValueError):
        modality_for_stim_type(9)


def _capabilities() -> Capabilities:
    return Capabilities(
        inputs=(
            InputCapability(
                InputModality.EXCITATORY,
                "mW",
                frozenset({NeuronId(1)}),
                0.001,
                0.0166,
                10,
                None,
                ("spiral",),
            ),
            InputCapability(InputModality.CURRENT, "amp", port="I_external"),
        ),
        observables=(
            ObservableCapability(ObservableKind.DFF, "dF/F", None, None, 1 / 30),
        ),
        state_continuity=StateContinuity.EPISODIC,
        time_scale=1e-3,
        execution_modes=frozenset({ExecutionMode.DIRECT, ExecutionMode.HANDOFF}),
        checkpointable=True,
        max_block_s=900.0,
        notes=("note",),
    )


def test_lookups() -> None:
    caps = _capabilities()
    assert caps.input_for(InputModality.EXCITATORY) is not None
    assert caps.input_for(InputModality.CURRENT, "I_external") is not None
    assert caps.input_for(InputModality.CURRENT, "other_port") is None
    assert caps.input_for(InputModality.INHIBITORY) is None
    assert caps.observable(ObservableKind.DFF) is not None
    assert caps.observable(ObservableKind.SPIKES) is None


def test_controllable() -> None:
    assert _capabilities().controllable
    assert not Capabilities().controllable
    only_none = Capabilities(
        inputs=_capabilities().inputs, execution_modes=frozenset({ExecutionMode.NONE})
    )
    assert not only_none.controllable


def test_round_trip_through_json() -> None:
    caps = _capabilities()
    assert Capabilities.from_dict(json.loads(json.dumps(caps.to_dict()))) == caps


def test_runnable_and_unit_flag_round_trip() -> None:
    from dataclasses import replace

    assert Capabilities().runnable
    assert not Capabilities(execution_modes=frozenset({ExecutionMode.NONE})).runnable
    caps = replace(_capabilities(), checks_units_itself=True)
    assert Capabilities.from_dict(json.loads(json.dumps(caps.to_dict()))) == caps
    assert not Capabilities.from_dict({}).checks_units_itself
