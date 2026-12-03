"""BrainScaleS-2 as a NeuralNetwork (refactor phase 07)."""

from __future__ import annotations

import numpy as np
import pytest

from neuroseq.core.calibration import ARBITRARY_UNIT
from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.capabilities import StateContinuity
from neuroseq.core.compile import BlockRequest
from neuroseq.core.network import NeuralNetwork
from neuroseq.core.runs import RunStatus
from neuroseq.core.substrates import substrate
from neuroseq.data import SpikeData
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.bss2 import protocol as bp
from neuroseq.substrates.bss2.adapter import Bss2Network
from neuroseq.substrates.bss2.adapter import bss2_network
from neuroseq.substrates.bss2.adapter import ensure_bss2_network
from tests.test_bss2_panel import _connect
from tests.test_bss2_panel import devices  # noqa: F401 - fixture
from tests.test_bss2_panel import panel  # noqa: F401 - fixture
from tests.wait_timeout import WAIT_TIMEOUT_MS


def _stim(units: str = ARBITRARY_UNIT) -> StimArray:
    values = np.zeros((40, 3), np.float32)
    values[20:30, 1] = 0.5
    return StimArray("probe", StimType.Excitation, values, units, 0.01)


def _request(stim: StimArray) -> BlockRequest:
    from neuroseq.core.id_assignment import IdAssignment

    return BlockRequest((stim,), (0.0, 0.4), IdAssignment.identity(3), "probe")


def test_describes_the_chip() -> None:
    network = Bss2Network(bp.Bss2Settings(max_neurons=8, speedup=1000.0))
    assert isinstance(network, NeuralNetwork)
    assert len(network.neurons()) == 8
    capabilities = network.capabilities()
    assert capabilities.state_continuity == StateContinuity.EPISODIC
    assert capabilities.time_scale == pytest.approx(1e-3)
    voltage = capabilities.observable(ObservableKind.MEMBRANE_VOLTAGE)
    assert voltage is not None and voltage.max_concurrent == 1
    first = capabilities.input_for(capabilities.inputs[0].modality)
    assert first is not None and first.native_unit == "i_offset"
    calibration = network.calibration().lookup(capabilities.inputs[0].modality, None)
    assert calibration is not None and calibration.gain == 500


def test_drive_arrays_are_fractions_of_full_scale() -> None:
    network = Bss2Network(bp.Bss2Settings(i_offset_max=400))
    block = network.compile(_request(_stim()))
    assert block.report.ok
    offsets = bp.decode_array(block.payload.arguments["segments"]["offset"])  # type: ignore[attr-defined]
    assert offsets[:, 1].max() == 200  # 0.5 drive of 400


def test_native_arrays_still_run_with_a_warning() -> None:
    network = Bss2Network()
    block = network.compile(_request(_stim("nS")))
    assert block.report.ok
    assert "native_units_as_fraction" in {i.code for i in block.report.warnings}


def test_chip_limits_are_reported() -> None:
    network = Bss2Network(bp.Bss2Settings(madc_neuron=7))
    block = network.compile(_request(_stim()))
    assert not block.report.ok
    assert "recorded neuron 7" in block.report.summary()


def test_without_a_session_a_block_fails_with_the_reason() -> None:
    network = Bss2Network()
    handle = network.submit(network.compile(_request(_stim())))
    assert handle.status == RunStatus.FAILED
    assert "Connect to BrainScaleS-2" in (handle.error or "")


def test_settings_round_trip_without_credentials(tmp_path) -> None:
    project = Project()
    ensure_bss2_network(project, bp.Bss2Settings(i_offset_max=321, speedup=500.0))
    project.save(tmp_path / "chip.nseq", SaveLoadOptions(True, True, True, True))
    loaded = bss2_network(Project(tmp_path / "chip.nseq"))
    assert loaded is not None
    assert loaded.settings.i_offset_max == 321 and loaded.settings.speedup == 500.0
    payload = substrate("bss2").to_archive(loaded)  # type: ignore[union-attr]
    assert "token" not in str(payload.manifest).lower()


def test_a_delivery_runs_on_the_network_and_records_provenance(
    qtbot,
    panel,  # noqa: F811
    mocker,
) -> None:
    from qtpy import QtWidgets

    project = Project()
    project.add_stim_array(_stim())
    panel.set_project(project)
    panel.set_current_stim_provider(lambda: project.stim_arrays["probe"])
    _connect(qtbot, panel)
    mocker.patch.object(
        QtWidgets.QMessageBox,
        "question",
        return_value=QtWidgets.QMessageBox.StandardButton.Yes,
    )
    with qtbot.waitSignal(panel.experiment_added, timeout=WAIT_TIMEOUT_MS) as added:
        panel.deliver()
    group = project.experiments[added.args[0]]
    network = bss2_network(project)
    assert network is not None and group.network_id == network.id
    assert group.runs[0]["substrate"] == "bss2"
    assert group.runs[0]["time_scale"] == pytest.approx(1 / network.settings.speedup)
    assert any(isinstance(d, SpikeData) for d in group.data)
    assert group.kinds and "spikes" in group.kinds.values()
