from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.colors import to_hex
from qtpy import QtCore
from qtpy import QtGui
from qtpy import QtWidgets

from neuroseq import theme
from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import InputCapability
from neuroseq.core.capabilities import InputModality
from neuroseq.core.capabilities import ObservableCapability
from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.capabilities import StateContinuity
from neuroseq.core.runs import Readout
from neuroseq.data import TraceData
from neuroseq.project import Project
from neuroseq.stimulation.dynamic_input.stdp_synaptic_tuning_dialog import (
    EPSPMeasurement,
)
from neuroseq.stimulation.dynamic_input.stdp_synaptic_tuning_dialog import (
    StdpSynapticTuningDialog,
)
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from tests.fake_network import FakeNetwork
from tests.wait_timeout import WAIT_TIMEOUT_MS


def _voltage_readout(block) -> Readout:
    """A membrane-voltage readout of the block (the tests measure EPSPs
    through a patched _measure_epsps)."""
    start, stop = block.request.window_s
    n = max(1, int(round((stop - start) / 0.001)))
    trace = TraceData("v", np.zeros((2, n), np.float32), np.array([0, 1]), "mV", 0.001)
    return Readout([trace], {"v": ObservableKind.MEMBRANE_VOLTAGE}, t0_s=start)


class _FakeProject(Project):
    """A project whose active network keeps its state and reports membrane
    voltage; ``trace`` is a voltage trace for measuring EPSPs directly."""

    def __init__(self) -> None:
        super().__init__()
        self.trace = TraceData(
            "Simulation :: P / v",
            np.zeros((2, 2000), dtype=np.float32),
            np.array([0, 1]),
            "mV",
            0.001,
        )
        self.model = FakeNetwork(
            n_neurons=2,
            name="Model",
            capabilities=Capabilities(
                inputs=(InputCapability(InputModality.EXCITATORY, "mwatt / um2"),),
                observables=(
                    ObservableCapability(ObservableKind.MEMBRANE_VOLTAGE, "mV"),
                ),
                state_continuity=StateContinuity.CONTINUOUS,
            ),
            readout_factory=_voltage_readout,
        )
        self.add_network(self.model)
        self.set_active_network(self.model.id)


def _complete(dialog) -> None:
    """The network finishes the block in flight."""
    network = dialog.project.active_network()
    assert network.pending is not None, "no block in flight"
    network.complete()


class _FakeEditor:
    def __init__(self, project: _FakeProject) -> None:
        self.project = project
        self.routine_running = False
        self.routine_stim_name: str | None = None
        stim = StimArray(
            "Exc_stimulation",
            StimType.Excitation,
            np.zeros((10, 2)),
            "mwatt / um2",
            0.001,
        )
        self.current_stim_modifier = SimpleNamespace(stim_array=stim)
        project.stim_arrays = {stim.name: stim}
        self.calls: list[np.ndarray] = []
        self.time_slices: list[slice] = []
        self.cleared = 0
        self.pad_calls: list[float] = []
        self.focused_ranges: list[tuple[float, float]] = []
        self.controller = SimpleNamespace(
            focus_time_range=lambda start, stop: self.focused_ranges.append(
                (start, stop)
            )
        )

    def focus_time_range(self, start: float, stop: float) -> None:
        self.controller.focus_time_range(start, stop)

    def clear_stim_array(self) -> None:
        self.cleared += 1

    def zero_current_stim_array(self) -> None:
        self.cleared += 1
        stim = self.current_stim_modifier.stim_array
        stim.values = np.zeros_like(stim.values)

    def reset_stim_array(self) -> None:
        self.reset_count = getattr(self, "reset_count", 0) + 1

    def trim_stim_array_after(self, end_seconds: float) -> None:
        self.trimmed_after = end_seconds

    def current_stim_array_has_any_data(self) -> bool:
        return bool(np.any(self.current_stim_modifier.stim_array.values))

    def current_stim_array_last_stimulus_sample(self) -> int:
        values = self.current_stim_modifier.stim_array.values
        nonzero_rows = np.flatnonzero(np.any(values != 0, axis=1))
        if nonzero_rows.size == 0:
            return 0
        return int(nonzero_rows[-1]) + 1

    def window(self) -> SimpleNamespace:
        return SimpleNamespace(raise_=lambda: None, activateWindow=lambda: None)

    def _ensure_len(self, n_samples: int) -> None:
        stim = self.current_stim_modifier.stim_array
        if stim.values.shape[0] < n_samples:
            pad = n_samples - stim.values.shape[0]
            stim.values = np.pad(stim.values, ((0, pad), (0, 0)))

    def pad_stim_array_to(self, total_length_secs: float) -> None:
        self.pad_calls.append(total_length_secs)
        stim = self.current_stim_modifier.stim_array
        self._ensure_len(round(total_length_secs / stim.dt))

    def apply_pattern(
        self, neuron_slice: slice, time_slice: slice, values: np.ndarray
    ) -> None:
        del neuron_slice
        self.time_slices.append(time_slice)
        self.calls.append(values.copy())
        stim = self.current_stim_modifier.stim_array
        self._ensure_len(time_slice.stop)
        stim.values[time_slice.start : time_slice.stop, :] = values


def test_stdp_synaptic_tuning_runs_probe_pairing_probe_and_reaches_target(
    qtbot, monkeypatch
) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    amplitudes = iter([2.0, 2.5])
    measured_neurons: list[int] = []

    def measure(trace: TraceData) -> EPSPMeasurement:
        del trace
        measured_neurons.append(dialog.spn_postsynaptic.value())
        amplitude = next(amplitudes)
        return EPSPMeasurement(amplitude, (amplitude,) * 5)

    monkeypatch.setattr(dialog, "_measure_epsps", measure)
    dialog.spn_target.setValue(120.0)
    dialog.spn_tolerance.setValue(10.0)

    dialog.start()
    assert len(editor.calls) == 1
    assert np.count_nonzero(editor.calls[0][:, 0]) == 5 * 5
    assert np.count_nonzero(editor.calls[0][:, 1]) == 0

    _complete(dialog)
    assert len(editor.calls) == 2
    pairing = editor.calls[1]
    pre_sample = int(np.flatnonzero(pairing[:, 0])[0])
    post_sample = int(np.flatnonzero(pairing[:, 1])[0])
    assert post_sample - pre_sample == 30

    _complete(dialog)
    assert len(editor.calls) == 3
    # The camera is only refocused when the array is padded ahead again, not
    # once per block; this routine alternates long probe blocks and short
    # pairing blocks, so the running-average pad width itself varies a lot
    # between pads - just check padding (and therefore focusing) happened.
    assert editor.focused_ranges
    _complete(dialog)

    assert not dialog._running
    assert dialog._epsp_percentages == [100.0, 125.0]
    assert "target achieved" in dialog.log.toPlainText()
    assert "absolute 5.000%" in dialog.lbl_relative_difference.text()
    assert measured_neurons[0] == 1
    # record_measurement() called self.finish() on the backend directly,
    # bypassing the dialog's own stop()/_finish() - _on_backend_finished,
    # wired as RoutineBackend.on_finished, is what actually ran the cleanup.
    assert dialog._array_cursor is None
    assert hasattr(editor, "trimmed_after")  # padding after the last block trimmed


def test_stdp_synaptic_tuning_uses_post_pre_pairing_for_depression(
    qtbot, monkeypatch
) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    monkeypatch.setattr(
        dialog,
        "_measure_epsps",
        lambda trace: EPSPMeasurement(2.0, (2.0,) * 5),
    )
    dialog.spn_target.setValue(80.0)
    dialog.spn_tolerance.setValue(5.0)

    dialog.start()
    _complete(dialog)

    pairing = editor.calls[1]
    assert np.flatnonzero(pairing[:, 1])[0] < np.flatnonzero(pairing[:, 0])[0]
    assert "depression" in dialog.log.toPlainText()


def test_stdp_synaptic_tuning_no_warning_when_stim_array_is_empty(
    qtbot, monkeypatch
) -> None:
    """An all-zero array needs no start-routine prompt at all -
    confirm_start_routine() itself short-circuits to "continue" without
    showing any dialog, so a routine starts immediately."""
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    monkeypatch.setattr(
        dialog, "_measure_epsps", lambda trace: EPSPMeasurement(2.0, (2.0,) * 5)
    )

    dialog.start()

    assert editor.calls


def test_stdp_synaptic_tuning_cancel_keeps_existing_input(qtbot, monkeypatch) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    editor.current_stim_modifier.stim_array.values[5, 0] = 1.0
    monkeypatch.setattr(
        "neuroseq.stimulation.dynamic_input.stdp_synaptic_tuning_dialog.confirm_start_routine",
        lambda *args, **kwargs: "cancel",
    )

    dialog.start()

    assert not dialog._running
    assert editor.calls == []
    assert "cancelled" in dialog.log.toPlainText()


def test_stdp_synaptic_tuning_continue_after_existing_input(qtbot, monkeypatch) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    editor.current_stim_modifier.stim_array.values[5, 0] = 1.0
    monkeypatch.setattr(
        "neuroseq.stimulation.dynamic_input.stdp_synaptic_tuning_dialog.confirm_start_routine",
        lambda *args, **kwargs: "continue",
    )
    monkeypatch.setattr(
        dialog, "_measure_epsps", lambda trace: EPSPMeasurement(2.0, (2.0,) * 5)
    )

    dialog.start()

    # "Continue" never trims - unlike "clear" it does not touch the array
    # before appending; a network keeping its state runs from its clock, so
    # the existing stimulus is delivered with the first block.
    assert getattr(editor, "reset_count", 0) == 0
    assert editor.calls
    assert project.model.submitted[0].request.window_s[0] == pytest.approx(0.0)
    assert editor.current_stim_modifier.stim_array.values[5, 0] == 1.0
    assert editor.time_slices[0].start == 6  # right after the last stimulus


def test_stdp_synaptic_tuning_clear_zeroes_existing_input_before_start(
    qtbot, monkeypatch
) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    editor.current_stim_modifier.stim_array.values[5, 0] = 1.0
    monkeypatch.setattr(
        "neuroseq.stimulation.dynamic_input.stdp_synaptic_tuning_dialog.confirm_start_routine",
        lambda *args, **kwargs: "clear",
    )
    monkeypatch.setattr(
        dialog, "_measure_epsps", lambda trace: EPSPMeasurement(2.0, (2.0,) * 5)
    )

    dialog.start()

    assert editor.calls
    assert editor.cleared == 1
    # Trimmed back afterwards: nothing real is left once the array is
    # zeroed, and the probes start at its beginning.
    assert getattr(editor, "reset_count", 0) == 1
    assert editor.time_slices[0].start == 0


def test_stdp_synaptic_tuning_pads_ahead_and_focuses_camera_once_on_first_probe(
    qtbot,
) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)

    dialog.start()

    assert len(editor.pad_calls) == 1
    assert len(editor.focused_ranges) == 1
    stim = editor.current_stim_modifier.stim_array
    # The initial pad estimate is based on a pairing block's length
    # (pairing_interval_ms + pulse_ms), not a probe's - the first block is
    # always a probe, which is much longer (5 pulses), so it commonly
    # exceeds that first pad on its own; apply_pattern's own safety-net
    # padding (ResizableReversibleAction._ensure_padded) covers the rest,
    # same as it always has.
    assert stim.values.shape[0] >= editor.time_slices[0].stop


def test_stdp_synaptic_tuning_protocol_defaults(qtbot) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)

    assert dialog.spn_pairing_interval_ms.value() == 30.0
    assert dialog.cmb_pairing_strategy.currentText() == dialog.FIXED_PAIRING_STRATEGY
    assert not dialog.spn_pairing_interval_ms.isHidden()
    assert dialog.spn_initial_pairing_time_ms.isHidden()
    assert dialog.spn_pairing_increment_ms.isHidden()
    assert dialog.spn_tolerance.value() == 1.0
    assert dialog.spn_amplitude.value() == 100.0
    assert dialog.spn_pulse_ms.value() == 5.0
    assert not dialog.chk_run_all_iterations.isChecked()
    assert dialog.windowFlags() & QtCore.Qt.WindowType.WindowMinimizeButtonHint


def test_stdp_synaptic_tuning_adaptive_strategy_updates_signed_pairing_time(
    qtbot, monkeypatch
) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    dialog.cmb_pairing_strategy.setCurrentText(dialog.ADAPTIVE_PAIRING_STRATEGY)
    dialog.spn_initial_pairing_time_ms.setValue(10.0)
    dialog.spn_pairing_increment_ms.setValue(5.0)
    dialog.spn_target.setValue(120.0)
    dialog.spn_tolerance.setValue(1.0)
    monkeypatch.setattr(
        dialog,
        "_measure_epsps",
        lambda trace: EPSPMeasurement(2.0, (2.0,) * 5),
    )

    assert dialog.spn_pairing_interval_ms.isHidden()
    assert not dialog.spn_initial_pairing_time_ms.isHidden()
    assert not dialog.spn_pairing_increment_ms.isHidden()

    dialog.start()
    _complete(dialog)
    first_pairing = editor.calls[1]
    assert (
        np.flatnonzero(first_pairing[:, 0])[0] < np.flatnonzero(first_pairing[:, 1])[0]
    )
    _complete(dialog)
    _complete(dialog)

    assert dialog._pairing_times_ms == [10.0, 5.0]
    assert list(dialog.pairing_time_axes.lines[-1].get_ydata()) == [10.0, 5.0]


def test_stdp_synaptic_tuning_adaptive_strategy_increases_time_and_changes_sign(
    qtbot, monkeypatch
) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    dialog.cmb_pairing_strategy.setCurrentText(dialog.ADAPTIVE_PAIRING_STRATEGY)
    dialog.spn_initial_pairing_time_ms.setValue(10.0)
    dialog.spn_pairing_increment_ms.setValue(5.0)
    dialog.spn_target.setValue(120.0)
    dialog.spn_tolerance.setValue(1.0)
    amplitudes = iter([2.0, 2.6])
    monkeypatch.setattr(
        dialog,
        "_measure_epsps",
        lambda trace: EPSPMeasurement(next(amplitudes), (2.0,) * 5),
    )

    dialog.start()
    _complete(dialog)
    _complete(dialog)
    _complete(dialog)

    assert dialog._pairing_times_ms == [10.0, -15.0]
    second_pairing = editor.calls[3]
    assert (
        np.flatnonzero(second_pairing[:, 1])[0]
        < np.flatnonzero(second_pairing[:, 0])[0]
    )


def test_stdp_synaptic_tuning_can_hide_parameters(qtbot) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    qtbot.addWidget(dialog.plot_window)
    dialog.show()
    expanded_size = dialog.size()

    assert dialog.parameters_panel.isVisible()
    assert dialog.btn_toggle_parameters.text() == "Hide parameters"

    qtbot.mouseClick(dialog.btn_toggle_parameters, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()

    collapsed_size = dialog.size()
    assert not dialog.parameters_panel.isVisible()
    assert collapsed_size.width() >= expanded_size.width()
    assert collapsed_size.height() < expanded_size.height()
    assert dialog.btn_toggle_parameters.text() == "Show parameters"
    assert dialog.btn_toggle_parameters.arrowType() == QtCore.Qt.ArrowType.RightArrow

    qtbot.mouseClick(dialog.btn_toggle_parameters, QtCore.Qt.MouseButton.LeftButton)
    QtWidgets.QApplication.processEvents()

    assert dialog.parameters_panel.isVisible()
    assert dialog.width() >= expanded_size.width()
    assert dialog.height() == expanded_size.height()
    assert dialog.btn_toggle_parameters.text() == "Hide parameters"
    assert dialog.btn_toggle_parameters.arrowType() == QtCore.Qt.ArrowType.DownArrow


def test_stdp_synaptic_tuning_can_continue_after_convergence(
    qtbot, monkeypatch
) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    dialog.spn_target.setValue(100.0)
    dialog.spn_tolerance.setValue(1.0)
    dialog.spn_max_iterations.setValue(1)
    dialog.chk_run_all_iterations.setChecked(True)
    monkeypatch.setattr(
        dialog,
        "_measure_epsps",
        lambda trace: EPSPMeasurement(2.0, (2.0,) * 5),
    )

    dialog.start()
    _complete(dialog)

    assert dialog._running
    assert dialog._phase == "pairing"
    assert dialog._iteration == 1
    assert "configured to run through the last iteration" in dialog.log.toPlainText()


def test_stdp_synaptic_tuning_positions_native_minimized_window_without_moving_restore(
    qtbot, monkeypatch
) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    host = QtWidgets.QMainWindow()
    host.resize(900, 700)
    qtbot.addWidget(host)
    host.show()
    dialog = StdpSynapticTuningDialog(editor, parent=host)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    dialog.move(240, 180)
    original_position = dialog.pos()
    placements: list[tuple[int, int, int]] = []

    def record_placement(hwnd: int, x: int, y: int) -> bool:
        placements.append((hwnd, x, y))
        return True

    monkeypatch.setattr(
        "neuroseq.stimulation.dynamic_input.stdp_synaptic_tuning_dialog.set_native_minimized_position",
        record_placement,
    )

    dialog._position_minimized_window()

    available = dialog.screen().availableGeometry()
    assert placements == [
        (
            int(dialog.winId()),
            available.left() + 12,
            available.bottom() - 32 - 12 + 1,
        )
    ]
    assert dialog.pos() == original_position


def test_stdp_synaptic_tuning_reuses_epsp_plugin_detection(qtbot) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    pulse_samples = [50, 150, 250, 350, 450]
    x = np.arange(project.trace.traces.shape[1])
    project.trace.traces[1] = -70.0
    for center in pulse_samples:
        project.trace.traces[1] += 5.0 * np.exp(-(((x - center) / 4.0) ** 2))
    dialog._probe_pulse_times = [sample * project.trace.dt for sample in pulse_samples]

    measurement = dialog._measure_epsps(project.trace)

    # The shared plugin's local-baseline window includes the early Gaussian
    # rise, so its measured prominence is slightly below the injected 5 mV.
    assert measurement.amplitude == pytest.approx(4.62, abs=0.05)
    assert len(measurement.pulse_amplitudes) == 5


def test_stdp_synaptic_tuning_reports_when_selected_trace_ends_before_probe(
    qtbot,
) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    dialog._probe_pulse_times = [2.244]

    with pytest.raises(ValueError, match="selected trace ends at 2000.000 ms"):
        dialog._measure_epsps(project.trace)


def test_stdp_synaptic_tuning_matplotlib_plots_follow_theme(qtbot) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)

    dialog.apply_theme(theme.DARK)
    assert to_hex(dialog.epsp_axes.get_facecolor()) == "#1e1e1e"
    assert to_hex(dialog.difference_axes.get_facecolor()) == "#1e1e1e"
    assert to_hex(dialog.pairing_time_axes.get_facecolor()) == "#1e1e1e"

    dialog.apply_theme(theme.LIGHT)
    assert to_hex(dialog.epsp_axes.get_facecolor()) == "#ffffff"
    assert to_hex(dialog.difference_axes.get_facecolor()) == "#ffffff"
    assert to_hex(dialog.pairing_time_axes.get_facecolor()) == "#ffffff"
    assert dialog.epsp_plot is dialog.difference_plot
    assert dialog.epsp_plot.minimumHeight() == 500
    assert dialog.epsp_axes.get_ylabel() == "EPSP\namplitude (%)"

    dialog._epsp_percentages = [100.0, 101.0, 102.0]
    dialog.spn_target.setValue(101.0)
    dialog.spn_tolerance.setValue(2.0)
    dialog._update_plots()
    visible_ticks = [
        tick for tick in dialog.difference_axes.get_xticks() if 0.5 <= tick <= 3.5
    ]
    assert visible_ticks == [1.0, 2.0, 3.0]
    epsp_patch = dialog.epsp_axes.patches[0]
    epsp_deadband_y = dialog.epsp_axes.transData.inverted().transform(
        epsp_patch.get_transform().transform(epsp_patch.get_path().vertices)
    )[:, 1]
    difference_patch = dialog.difference_axes.patches[0]
    difference_deadband_y = dialog.difference_axes.transData.inverted().transform(
        difference_patch.get_transform().transform(difference_patch.get_path().vertices)
    )[:, 1]
    assert (min(epsp_deadband_y), max(epsp_deadband_y)) == pytest.approx((99.0, 103.0))
    assert (min(difference_deadband_y), max(difference_deadband_y)) == pytest.approx(
        (-2.0, 2.0)
    )
    assert dialog.difference_axes.get_ylabel() == "Δ target\n(%)"


def test_stdp_synaptic_tuning_stops_routine_when_closed(qtbot, monkeypatch) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    monkeypatch.setattr(
        dialog, "_measure_epsps", lambda trace: EPSPMeasurement(2.0, (2.0,) * 5)
    )
    dialog.start()
    assert dialog._running
    assert dialog._awaiting_simulation

    dialog.close()

    assert not dialog._running
    assert not dialog._awaiting_simulation
    assert "dialog closed" in dialog.log.toPlainText()


def test_stdp_synaptic_tuning_adaptive_magnitude_clamped_to_maximum(
    qtbot, monkeypatch
) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    dialog.cmb_pairing_strategy.setCurrentText(dialog.ADAPTIVE_PAIRING_STRATEGY)
    dialog.spn_initial_pairing_time_ms.setMaximum(12.0)
    dialog.spn_initial_pairing_time_ms.setValue(10.0)
    dialog.spn_pairing_increment_ms.setValue(5.0)
    dialog.spn_target.setValue(120.0)
    dialog.spn_tolerance.setValue(1.0)
    amplitudes = iter([2.0, 2.6])
    monkeypatch.setattr(
        dialog,
        "_measure_epsps",
        lambda trace: EPSPMeasurement(next(amplitudes), (2.0,) * 5),
    )

    dialog.start()
    _complete(dialog)  # baseline -> pairing +10
    _complete(dialog)  # probe 130% -> increase would be 15, clamp to 12
    _complete(dialog)

    # Without the clamp the second magnitude would be 15; the spinbox max is 12.
    assert dialog._pairing_times_ms == [10.0, -12.0]


def test_stdp_synaptic_tuning_adaptive_magnitude_floored_above_zero(
    qtbot, monkeypatch
) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    dialog.cmb_pairing_strategy.setCurrentText(dialog.ADAPTIVE_PAIRING_STRATEGY)
    dialog.spn_initial_pairing_time_ms.setValue(10.0)
    dialog.spn_pairing_increment_ms.setValue(5.0)
    dialog.spn_target.setValue(200.0)  # never reached, so magnitude keeps shrinking
    dialog.spn_tolerance.setValue(1.0)
    dialog.spn_max_iterations.setValue(6)
    monkeypatch.setattr(
        dialog, "_measure_epsps", lambda trace: EPSPMeasurement(2.0, (2.0,) * 5)
    )

    dialog.start()
    for _ in range(14):
        if not dialog._running:
            break
        _complete(dialog)

    # dt = 0.001 s -> one-sample floor of 1 ms; magnitude shrinks 10 -> 5 -> 1
    # and never collapses to 0.
    assert dialog._pairing_times_ms[:3] == [10.0, 5.0, 1.0]
    assert 0.0 not in dialog._pairing_times_ms
    assert min(abs(t) for t in dialog._pairing_times_ms) >= 1.0 - 1e-9


def test_stdp_synaptic_tuning_measures_dominant_epsp_not_earlier_blip(qtbot) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    x = np.arange(project.trace.traces.shape[1])
    project.trace.traces[1] = -70.0
    onset = 100
    # A small spurious bump just after the probe, then the real, larger EPSP.
    project.trace.traces[1] += 2.0 * np.exp(-(((x - (onset + 5)) / 2.0) ** 2))
    project.trace.traces[1] += 6.0 * np.exp(-(((x - (onset + 18)) / 3.0) ** 2))
    dialog._probe_pulse_times = [onset * project.trace.dt]

    measurement = dialog._measure_epsps(project.trace)

    # The larger EPSP (~6 mV) is selected, not the ~2 mV early blip.
    assert measurement.amplitude > 4.0


def test_stdp_synaptic_tuning_pulse_amplitude_minimum_is_positive(qtbot) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)

    assert dialog.spn_amplitude.minimum() > 0.0
    # The spin box must clamp an attempt to set zero up to its positive minimum.
    dialog.spn_amplitude.setValue(0.0)
    assert dialog.spn_amplitude.value() > 0.0


def test_stdp_synaptic_tuning_parameters_are_scrollable(qtbot) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)

    assert dialog.parameters_scroll.widget() is dialog.parameters_panel
    assert dialog.parameters_scroll.widgetResizable()
    # The panel can shrink below its natural height, forcing a scrollbar.
    assert (
        dialog.parameters_scroll.minimumHeight()
        < dialog.parameters_panel.sizeHint().height()
    )


def test_stdp_synaptic_tuning_wheel_over_field_does_not_change_value(qtbot) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)

    spin = dialog.spn_max_iterations
    before = spin.value()
    wheel = QtGui.QWheelEvent(
        QtCore.QPointF(5.0, 5.0),
        QtCore.QPointF(5.0, 5.0),
        QtCore.QPoint(0, 0),
        QtCore.QPoint(0, -120),
        QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
        QtCore.Qt.ScrollPhase.NoScrollPhase,
        False,
    )

    # The filter intercepts the wheel (routes it to the scroll area) ...
    assert dialog._wheel_filter.eventFilter(spin, wheel) is True
    # ... so delivering a wheel scroll to the field leaves its value unchanged.
    QtWidgets.QApplication.sendEvent(spin, wheel)
    assert spin.value() == before


def test_stdp_synaptic_tuning_plots_open_in_separate_window(qtbot) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    qtbot.addWidget(dialog.plot_window)

    # The plot canvas lives in its own top-level window, not the dialog itself.
    assert dialog.plot_window is not dialog
    assert dialog.plot_window.isWindow()
    assert dialog.epsp_plot.window() is dialog.plot_window

    # So a short screen scrolls the plots instead of squeezing the figure
    # until axis labels overlap or get clipped off.
    scroll_areas = dialog.plot_window.findChildren(QtWidgets.QScrollArea)
    assert len(scroll_areas) == 1
    assert scroll_areas[0].widget() is dialog.epsp_plot
    assert scroll_areas[0].widgetResizable()

    # Showing the dialog brings up the plot window; closing it hides the plots.
    dialog.show()
    qtbot.waitUntil(lambda: dialog.plot_window.isVisible(), timeout=WAIT_TIMEOUT_MS)
    dialog.close()
    qtbot.waitUntil(lambda: not dialog.plot_window.isVisible(), timeout=WAIT_TIMEOUT_MS)


def test_stdp_synaptic_tuning_shows_stim_array_info_and_clear_button(qtbot) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)

    # refresh() (run in __init__) fills the top info from the current array.
    assert dialog.lbl_stim_name.text() == "Exc_stimulation"
    assert dialog.lbl_stim_units.text() == "mwatt / um2"
    assert dialog.lbl_stim_dt.text() == "1 ms"  # dt = 0.001 s
    assert dialog.lbl_stim_neurons.text() == "2"

    # The Clear input array button delegates to the editor.
    assert dialog.btn_clear.text() == "Clear input array"
    dialog.btn_clear.click()
    assert editor.cleared == 1


def test_stdp_synaptic_tuning_pulse_duration_controls_probe_width(qtbot) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)

    assert dialog.spn_pulse_ms.value() == 5.0

    # dt = 1 ms, so a 3 ms pulse spans 3 samples; five probe pulses -> 15 samples.
    dialog.spn_pulse_ms.setValue(3.0)
    dialog.start()
    probe = editor.calls[0]
    assert np.count_nonzero(probe[:, 0]) == 5 * 3


def test_stdp_synaptic_tuning_pairing_time_recorded_as_effective_grid_value(
    qtbot, monkeypatch
) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    dialog.cmb_pairing_strategy.setCurrentText(dialog.ADAPTIVE_PAIRING_STRATEGY)
    dialog.spn_initial_pairing_time_ms.setValue(10.0)
    dialog.spn_pairing_increment_ms.setValue(0.25)
    dialog.spn_target.setValue(120.0)
    dialog.spn_tolerance.setValue(1.0)
    amplitudes = iter([2.0, 2.6])
    monkeypatch.setattr(
        dialog,
        "_measure_epsps",
        lambda trace: EPSPMeasurement(next(amplitudes), (2.0,) * 5),
    )

    dialog.start()
    _complete(dialog)
    _complete(dialog)
    _complete(dialog)

    assert dialog._pairing_times_ms == [10.0, -10.0]
    assert "pairing times are snapped" in dialog.log.toPlainText()


def test_plot_window_is_deleted_with_the_dialog(qtbot) -> None:
    dialog = StdpSynapticTuningDialog(_FakeEditor(_FakeProject()))  # type: ignore[arg-type]
    destroyed: list[bool] = []
    dialog.plot_window.destroyed.connect(lambda: destroyed.append(True))

    dialog.deleteLater()
    del dialog
    for _ in range(2):  # the dialog, then its plot window
        QtCore.QCoreApplication.sendPostedEvents(
            None, QtCore.QEvent.Type.DeferredDelete
        )
    assert destroyed


def test_stdp_synaptic_tuning_pause_defers_the_next_block_and_resets_on_finish(
    qtbot, monkeypatch
) -> None:
    project = _FakeProject()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    monkeypatch.setattr(
        dialog, "_measure_epsps", lambda trace: EPSPMeasurement(2.0, (2.0,) * 5)
    )
    dialog.start()
    assert len(project.model.submitted) == 1

    dialog.toggle_pause()
    _complete(dialog)  # the block in flight finishes and is measured
    assert dialog._paused and dialog._pending_simulation_seconds is not None
    assert project.model.pending is None

    dialog.toggle_pause()
    assert project.model.pending is not None
    dialog._finish("done")
    assert project.model.pending is None  # finishing cancels the block in flight
    assert not dialog._paused
    assert dialog._pending_simulation_seconds is None
    assert not dialog.btn_pause.isEnabled()
    assert dialog.btn_pause.text() == "Pause"


def test_stdp_synaptic_tuning_needs_membrane_voltage(qtbot) -> None:
    project = _FakeProject()
    project.model._capabilities = Capabilities(
        inputs=project.model._capabilities.inputs,
        observables=(ObservableCapability(ObservableKind.DFF, "dF/F"),),
        state_continuity=StateContinuity.CONTINUOUS,
    )
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    dialog.refresh()
    assert not dialog.btn_start.isEnabled()
    assert "reports no membrane voltage" in dialog.runs_on.reason.text()


def test_stdp_synaptic_tuning_stops_when_the_readout_lacks_voltage(qtbot) -> None:
    project = _FakeProject()
    project.model.readout_factory = lambda block: Readout()
    editor = _FakeEditor(project)
    dialog = StdpSynapticTuningDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    dialog.start()
    _complete(dialog)
    assert not dialog._running
    assert "has no membrane voltage" in dialog.log.toPlainText()
