from __future__ import annotations

import json

import numpy as np
import pytest

from neuroseq.core.calibration import Calibration
from neuroseq.core.calibration import ChannelCalibration
from neuroseq.core.capabilities import InputModality
from neuroseq.core.neurons import NeuronId

EXC = InputModality.EXCITATORY


def test_to_native_and_back() -> None:
    cal = ChannelCalibration(EXC, "mW", gain=23.0, offset=0.5)
    drive = np.linspace(0, 1, 11)
    native = cal.to_native(drive)
    assert native.dtype == np.float32
    np.testing.assert_allclose(native, 0.5 + 23.0 * drive, rtol=1e-6)
    np.testing.assert_allclose(cal.from_native(native), drive, atol=1e-6)


def test_gain_zero_cannot_be_inverted() -> None:
    with pytest.raises(ValueError):
        ChannelCalibration(EXC, "mW", gain=0.0).from_native([1.0])


def test_lookup_precedence() -> None:
    general = ChannelCalibration(EXC, "mW", 1.0)
    port = ChannelCalibration(EXC, "mV", 2.0)
    neuron = ChannelCalibration(EXC, "mW", 3.0)
    port_neuron = ChannelCalibration(EXC, "mV", 4.0)
    cal = (
        Calibration()
        .with_default((EXC, None), general)
        .with_default((EXC, "opto"), port)
        .with_neuron((EXC, None), NeuronId(1), neuron)
        .with_neuron((EXC, "opto"), NeuronId(1), port_neuron)
    )
    assert cal.lookup(EXC, "opto", NeuronId(1)) is port_neuron
    assert cal.lookup(EXC, "opto", NeuronId(2)) is port
    assert cal.lookup(EXC, None, NeuronId(1)) is neuron
    assert cal.lookup(EXC, "other", NeuronId(1)) is neuron
    assert cal.lookup(EXC, None) is general
    assert cal.lookup(InputModality.CURRENT, None) is None


def test_two_ports_of_one_modality_keep_their_units() -> None:
    cal = (
        Calibration()
        .with_default((EXC, "Exc_mV"), ChannelCalibration(EXC, "mV", 1.0))
        .with_default((EXC, "Exc_opto"), ChannelCalibration(EXC, "opto", 1.0))
    )
    mv, opto = cal.lookup(EXC, "Exc_mV"), cal.lookup(EXC, "Exc_opto")
    assert mv is not None and mv.native_unit == "mV"
    assert opto is not None and opto.native_unit == "opto"


def test_functional_updates_leave_the_original() -> None:
    base = Calibration()
    updated = base.with_default((EXC, None), ChannelCalibration(EXC, "mW", 1.0))
    assert base.lookup(EXC, None) is None and updated.lookup(EXC, None) is not None


def test_round_trip_through_json() -> None:
    cal = (
        Calibration()
        .with_default((EXC, None), ChannelCalibration(EXC, "mW", 23.0, 0.0, 0.0, 40.0))
        .with_default((EXC, "opto"), ChannelCalibration(EXC, "mV", 2.0))
        .with_neuron((EXC, None), NeuronId(3), ChannelCalibration(EXC, "mW", 30.0))
    )
    assert Calibration.from_dict(json.loads(json.dumps(cal.to_dict()))) == cal
