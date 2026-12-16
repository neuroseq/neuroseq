"""End-to-end STDP window sweep on a real Brian2 model."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from neuroseq.data import InputData
from neuroseq.example_projects import two_hh_neurons_with_plasticity
from neuroseq.stimulation.dynamic_input.stdp_window_dialog import StdpWindowDialog
from neuroseq.substrates.brian2.adapter import require_brian2_network

# Real Hodgkin-Huxley sweeps run several Brian2 simulation segments using the
# NumPy backend. Allow slower CI runners more than the default 60 seconds.
pytestmark = pytest.mark.timeout(300)


class _BrianEditor:
    """The input designer as a routine sees it: the selected input array (the
    template of the routine's blocks); routines never write into it."""

    def __init__(self, project) -> None:
        self.project = project
        self.routine_running = False
        self.routine_stim_name: str | None = None
        self.stimulation_host = None
        self.current_stim_modifier = SimpleNamespace(
            stim_array=project.stim_arrays["Exc_stimulation"]
        )

    @property
    def calls(self) -> list[np.ndarray]:
        """The blocks the routine delivered, as its data group recorded them."""
        stim = self.current_stim_modifier.stim_array
        blocks: list[np.ndarray] = []
        for group in self.project.experiments.values():
            for datum in group.data:
                if isinstance(datum, InputData) and datum.name == stim.name:
                    blocks.extend(segment.values for segment in datum.segments)
        return blocks

    def window(self) -> SimpleNamespace:
        return SimpleNamespace(raise_=lambda: None, activateWindow=lambda: None)


def test_stdp_window_closed_loop_measures_ltd_and_ltp_on_real_model(
    qtbot, monkeypatch
) -> None:
    project = two_hh_neurons_with_plasticity()
    b2_model = require_brian2_network(project).model
    b2_model.define_init("P", "v", "El")
    b2_model.define_init("P", "ge", "0*nS")
    b2_model.define_init("P", "gi", "0*nS")
    b2_model.define_init("Ce", "we", "6*nS")

    editor = _BrianEditor(project)
    dialog = StdpWindowDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    # The fixture ships a stim array with pre-authored content; the sweep's
    # blocks are its own, so that content is neither delivered nor changed.
    kept = project.stim_arrays["Exc_stimulation"].values.copy()

    # Continuous mode: append-and-run-forward, no checkpoints.
    dialog.cmb_sweep_mode.setCurrentText(dialog.CONTINUOUS_MODE)
    dialog.spn_presynaptic.setValue(0)
    dialog.spn_postsynaptic.setValue(1)
    dialog.spn_dt_min_ms.setValue(-30.0)
    dialog.spn_dt_max_ms.setValue(30.0)
    dialog.spn_dt_points.setValue(3)
    dialog.chk_include_zero.setChecked(False)
    dialog.spn_pairings_per_point.setValue(1)
    dialog.spn_recovery_ms.setValue(150.0)
    dialog.spn_response_ms.setValue(50.0)
    dialog.spn_pulse_ms.setValue(5.0)
    dialog.spn_amplitude.setValue(100.0)

    dialog.start()

    assert not dialog._running
    result_by_delta = dict(dialog._results)
    assert result_by_delta[-30.0] < 0.0
    assert result_by_delta[30.0] > 0.0
    # The readouts came from the model, into the run's own data group.
    network = require_brian2_network(project)
    assert any(
        name.startswith(f"{network.name} STDP window ") for name in project.experiments
    )
    np.testing.assert_array_equal(project.stim_arrays["Exc_stimulation"].values, kept)
    # Its data group recorded every block it delivered.
    assert len(editor.calls) == 1 + 2 * (1 + 1)
    assert b2_model.checkpoints == ["Initial state"]


def test_stdp_window_weight_readout_measures_ltd_and_ltp(qtbot, monkeypatch) -> None:
    """The direct-weight readout traces the window without needing an EPSP."""
    project = two_hh_neurons_with_plasticity()
    b2_model = require_brian2_network(project).model
    b2_model.define_init("P", "v", "El")
    b2_model.define_init("P", "ge", "0*nS")
    b2_model.define_init("P", "gi", "0*nS")
    b2_model.define_init("Ce", "we", "6*nS")

    editor = _BrianEditor(project)
    dialog = StdpWindowDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    # Reset mode (the default): each Δt is measured from the baseline weight via
    # a store/restore checkpoint, giving a clean window on the real synapse.
    dialog.cmb_readout.setCurrentText(dialog.WEIGHT_READOUT)
    dialog.refresh()
    dialog.spn_presynaptic.setValue(0)
    dialog.spn_postsynaptic.setValue(1)
    dialog.spn_dt_min_ms.setValue(-30.0)
    dialog.spn_dt_max_ms.setValue(30.0)
    dialog.spn_dt_points.setValue(3)
    dialog.spn_pairings_per_point.setValue(1)
    dialog.spn_recovery_ms.setValue(150.0)
    dialog.spn_pulse_ms.setValue(2.0)
    dialog.spn_amplitude.setValue(100.0)

    dialog.start()

    assert not dialog._running
    result_by_delta = dict(dialog._results)
    assert result_by_delta[-30.0] < 0.0  # post-before-pre depresses (LTD)
    assert result_by_delta[30.0] > 0.0  # pre-before-post potentiates (LTP)
    # Weight mode reads the monitor, so no pre-only probe blocks are delivered
    # (the idle run reading the baseline weight is all zeros).
    assert editor.calls
    for block in editor.calls:
        if not np.any(block):
            continue
        assert np.count_nonzero(block[:, 0]) > 0
        assert np.count_nonzero(block[:, 1]) > 0
    # Reset mode stored a baseline checkpoint and restored it before each point.
    assert any("STDP window baseline" in name for name in b2_model.checkpoints)
