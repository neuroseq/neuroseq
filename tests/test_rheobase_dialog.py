import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.colors import to_hex
from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq import theme
from neuroseq.core.capabilities import ObservableCapability
from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.capabilities import StateContinuity
from neuroseq.core.network import NetworkState
from neuroseq.core.runs import Readout
from neuroseq.data import SpikeData
from neuroseq.data import TraceData
from neuroseq.project import Project
from neuroseq.stimulation.dynamic_input.rheobase_dialog import RheobaseDialog
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from tests.fake_network import FakeNetwork
from tests.fake_network import FakePortNetwork
from tests.fake_network import spiking_capabilities
from tests.fake_network import threshold_readout
from tests.wait_timeout import WAIT_TIMEOUT_MS


class _FakeEditor:
    def __init__(self, project: Project) -> None:
        self.project = project
        self.routine_running = False
        self.routine_stim_name: str | None = None
        self.stimulation_host = None
        self.followed_run_groups: set[str] = set()
        stim = StimArray(
            "Exc_stimulation",
            StimType.Excitation,
            np.zeros((10, 2)),
            "mwatt / um2",
            0.001,
        )
        self.current_stim_modifier = SimpleNamespace(stim_array=stim)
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

    def add_empty_stim_array_like_current(self, name: str) -> str:
        stim = self.current_stim_modifier.stim_array
        new = dataclasses.replace(stim, name=name, values=np.zeros_like(stim.values))
        self.project.stim_arrays[name] = new
        self.current_stim_modifier = SimpleNamespace(stim_array=new)
        return name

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


# Every probe runs as a block on the project's active network (here a fake
# one that completes a block when the test says so): the routine reads the
# probe's response from the block's readout.


def _make_dialog(
    qtbot,
    continuity: StateContinuity = StateContinuity.CONTINUOUS,
    readout_factory=None,
    capabilities=None,
) -> tuple[Project, _FakeEditor, RheobaseDialog]:
    project = Project()
    editor = _FakeEditor(project)
    stim = editor.current_stim_modifier.stim_array
    project.stim_arrays = {stim.name: stim}
    network = FakeNetwork(
        n_neurons=2,
        name="Model",
        capabilities=capabilities or spiking_capabilities(continuity),
        readout_factory=readout_factory,
    )
    project.add_network(network)
    project.set_active_network(network.id)
    dialog = RheobaseDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    return project, editor, dialog


def _network(project: Project | None) -> FakeNetwork:
    assert project is not None
    network = project.active_network()
    assert isinstance(network, FakeNetwork)
    return network


def _complete(dialog: RheobaseDialog) -> None:
    """The network finishes the block in flight."""
    network = _network(dialog.project)
    assert network.pending is not None, "no block in flight"
    network.complete()


def _finish_search(dialog: RheobaseDialog, limit: int = 200) -> None:
    for _ in range(limit):
        if not dialog._running:
            return
        _complete(dialog)
    raise AssertionError("Rheobase search did not finish.")


def _use_fixed_duration_strategy(dialog: RheobaseDialog) -> None:
    dialog.cmb_sweeping_strategy.setCurrentText(
        dialog.FIXED_DURATION_VARYING_AMPLITUDE_STRATEGY
    )


def test_rheobase_brackets_then_bisects_to_threshold(qtbot, monkeypatch) -> None:
    _project, editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    tested: list[float] = []

    def measure(trace: TraceData) -> int:
        del trace
        amplitude = dialog._pending_amplitude
        tested.append(amplitude)
        return int(amplitude >= 2.6)

    monkeypatch.setattr(dialog, "_probe_response", measure)
    dialog.spn_tolerance.setValue(0.1)

    dialog.start()
    _finish_search(dialog)

    assert dialog._rheobase is not None
    assert 2.6 <= dialog._rheobase <= 2.6 + dialog.spn_tolerance.value()
    assert tested[:2] == [
        dialog.spn_max_amplitude.value(),
        dialog.spn_min_amplitude.value(),
    ]
    assert len(editor.calls) == len(tested)
    for block in editor.calls:
        assert np.count_nonzero(block[:, 1]) == 0


def test_rheobase_appends_each_probe_forward(qtbot, monkeypatch) -> None:
    _project, editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    monkeypatch.setattr(
        dialog, "_probe_response", lambda trace: int(dialog._pending_amplitude >= 2.6)
    )
    dialog.spn_tolerance.setValue(0.1)

    dialog.start()
    _finish_search(dialog)

    starts = [time_slice.start for time_slice in editor.time_slices]
    # Each probe is appended after the previous one (STDP-style), never
    # overwriting a fixed region, so block starts strictly increase.
    assert starts == sorted(starts)
    assert len(set(starts)) == len(starts)
    # The fixture's stim array is 10 samples but entirely zero, so there is
    # no "last stimulus" to continue after - probes start at sample 0.
    assert starts[0] == 0


def test_rheobase_pads_ahead_and_focuses_camera_once_on_first_probe(
    qtbot, monkeypatch
) -> None:
    _project, editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    monkeypatch.setattr(dialog, "_probe_response", lambda trace: 1)

    dialog.start()

    # One pad call (ahead of the first block) and one matching camera focus -
    # the array-cursor plumbing is exercised, not just a bare append.
    assert len(editor.pad_calls) == 1
    assert len(editor.focused_ranges) == 1
    stim = editor.current_stim_modifier.stim_array
    assert stim.values.shape[0] > editor.time_slices[0].stop


def test_rheobase_trims_leftover_padding_when_search_converges_on_its_own(
    qtbot, monkeypatch
) -> None:
    """The backend can call finish() on itself (search converged) without
    going through the dialog's own stop()/_finish() path; _on_backend_finished
    - wired as RoutineBackend.on_finished - must still run and trim any
    padding placed ahead of the last block."""
    _project, editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    monkeypatch.setattr(
        dialog, "_probe_response", lambda trace: int(dialog._pending_amplitude >= 2.6)
    )
    dialog.spn_tolerance.setValue(0.1)

    dialog.start()
    _finish_search(dialog)

    assert not dialog._running
    assert dialog._array_cursor is None
    # The delivered blocks stay; the padding after the last one goes.
    stim = editor.current_stim_modifier.stim_array
    assert editor.trimmed_after == pytest.approx(dialog._delivered_end_sample * stim.dt)


def test_rheobase_sweeping_strategy_controls(qtbot) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)

    assert dialog.cmb_sweeping_strategy.currentText() == (
        dialog.AMPLITUDE_AND_DURATION_STRATEGY
    )
    # Starting values that span the default Brian2 network's
    # strength-duration curve.
    assert dialog.spn_pulse_ms.value() == 1.0
    assert dialog.spn_max_pulse_ms.value() == 200.0
    assert dialog.spn_duration_tolerance_ms.value() == 5.0
    assert dialog.spn_min_amplitude.value() == 0.1
    assert dialog.spn_max_amplitude.value() == 30.0
    assert dialog.lbl_amplitude_range.text() == "Pulse amplitude range/tolerance:"
    assert not dialog.spn_min_amplitude.isHidden()
    assert not dialog.spn_max_amplitude.isHidden()
    assert not dialog.spn_tolerance.isHidden()
    assert dialog.spn_fixed_amplitude.isHidden()

    dialog.cmb_sweeping_strategy.setCurrentText(
        dialog.FIXED_AMPLITUDE_VARYING_DURATION_STRATEGY
    )
    assert dialog.spn_min_amplitude.isHidden()
    assert dialog.spn_max_amplitude.isHidden()
    assert dialog.spn_tolerance.isHidden()
    assert not dialog.spn_fixed_amplitude.isHidden()
    assert not dialog.spn_max_pulse_ms.isHidden()
    assert not dialog.spn_duration_tolerance_ms.isHidden()

    dialog.cmb_sweeping_strategy.setCurrentText(
        dialog.FIXED_DURATION_VARYING_AMPLITUDE_STRATEGY
    )
    assert not dialog.spn_min_amplitude.isHidden()
    assert not dialog.spn_max_amplitude.isHidden()
    assert not dialog.spn_tolerance.isHidden()
    assert dialog.spn_fixed_amplitude.isHidden()
    assert dialog.spn_max_pulse_ms.isHidden()
    assert dialog.spn_duration_tolerance_ms.isHidden()


def test_rheobase_reports_when_no_spike_at_max(qtbot, monkeypatch) -> None:
    _project, editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    monkeypatch.setattr(dialog, "_probe_response", lambda trace: 0)

    dialog.start()
    _complete(dialog)

    assert not dialog._running
    assert len(editor.calls) == 1
    assert "Increase the maximum amplitude." in dialog.log.toPlainText()


def test_rheobase_reports_when_spikes_at_min(qtbot, monkeypatch) -> None:
    _project, editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    monkeypatch.setattr(dialog, "_probe_response", lambda trace: 1)

    dialog.start()
    _complete(dialog)
    _complete(dialog)

    assert not dialog._running
    assert len(editor.calls) == 2
    assert dialog._rheobase == pytest.approx(dialog.spn_min_amplitude.value())
    assert "threshold <= minimum" in dialog.log.toPlainText()


def test_rheobase_stops_when_dialog_closed(qtbot, monkeypatch) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    monkeypatch.setattr(dialog, "_probe_response", lambda trace: 1)
    dialog.start()
    assert dialog._running
    assert dialog._awaiting_simulation

    dialog.close()

    assert not dialog._running
    assert not dialog._awaiting_simulation
    assert "dialog closed" in dialog.log.toPlainText()


def test_rheobase_plot_marks_converged_rheobase(qtbot, monkeypatch) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    monkeypatch.setattr(
        dialog, "_probe_response", lambda trace: int(dialog._pending_amplitude >= 2.6)
    )
    dialog.spn_tolerance.setValue(0.1)

    dialog.start()
    _finish_search(dialog)

    assert dialog._rheobase is not None
    guide_lines = [
        line for line in dialog.rheobase_axes.lines if line.get_linestyle() == "--"
    ]
    assert any(np.allclose(line.get_ydata(), dialog._rheobase) for line in guide_lines)
    assert any(
        np.allclose(line.get_ydata(), 2.0 * dialog._rheobase) for line in guide_lines
    )
    assert dialog.rheobase_axes.lines[0].get_color() == "#000000"
    assert dialog.rheobase_axes.get_xlabel() == "Input duration (ms)"
    assert dialog.rheobase_axes.get_ylabel() == "Input strength\n(mwatt / um2)"
    assert dialog.rheobase_axes.get_title() == ""
    assert dialog.search_axes.get_title() == ""
    assert "Rheobase ~=" in dialog.lbl_status.text()


def test_rheobase_plot_is_drawn_once_per_event_loop_pass(qtbot, monkeypatch) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    monkeypatch.setattr(
        dialog, "_probe_response", lambda trace: int(dialog._pending_amplitude >= 2.6)
    )
    draws: list[object] = []
    dialog.rheobase_plot.canvas.mpl_connect("draw_event", draws.append)
    # matplotlib also redraws when the plot is first shown and sized
    with qtbot.waitExposed(dialog.plot_window, timeout=WAIT_TIMEOUT_MS):
        dialog.plot_window.show()
    qtbot.waitUntil(lambda: bool(draws), timeout=WAIT_TIMEOUT_MS)
    draws.clear()

    dialog.start()
    _finish_search(dialog)

    assert draws == []
    qtbot.waitUntil(lambda: bool(draws), timeout=WAIT_TIMEOUT_MS)
    assert len(draws) == 1


def test_rheobase_sweeps_duration_range_and_marks_chronaxie(qtbot, monkeypatch) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    dialog.spn_pulse_ms.setValue(10.0)
    dialog.spn_max_pulse_ms.setValue(30.0)
    dialog.spn_duration_tolerance_ms.setValue(0.5)
    dialog.spn_tolerance.setValue(0.1)

    def measure(trace: TraceData) -> int:
        del trace
        threshold = 30.0 / dialog._current_duration_ms
        return int(dialog._pending_amplitude >= threshold)

    monkeypatch.setattr(dialog, "_probe_response", measure)

    dialog.start()
    _finish_search(dialog)

    threshold_pairs = sorted(dialog._thresholds, key=lambda item: item[0])
    durations = [duration for duration, _threshold in threshold_pairs]
    thresholds = [threshold for _duration, threshold in threshold_pairs]
    assert min(durations) == pytest.approx(10.0)
    assert max(durations) == pytest.approx(30.0)
    assert any(14.0 < duration < 16.0 for duration in durations)
    assert thresholds == sorted(thresholds, reverse=True)
    assert dialog._rheobase == pytest.approx(min(thresholds))
    assert dialog._chronaxie_ms is not None
    assert 10.0 < dialog._chronaxie_ms < 30.0
    guide_lines = [
        line for line in dialog.rheobase_axes.lines if line.get_linestyle() == "--"
    ]
    assert any(
        np.allclose(line.get_xdata(), dialog._chronaxie_ms) for line in guide_lines
    )
    assert "chronaxie ~=" in dialog.lbl_status.text()


def test_rheobase_fixed_amplitude_varies_duration(qtbot, monkeypatch) -> None:
    _project, editor, dialog = _make_dialog(qtbot)
    dialog.cmb_sweeping_strategy.setCurrentText(
        dialog.FIXED_AMPLITUDE_VARYING_DURATION_STRATEGY
    )
    dialog.spn_fixed_amplitude.setValue(2.0)
    dialog.spn_pulse_ms.setValue(10.0)
    dialog.spn_max_pulse_ms.setValue(30.0)
    dialog.spn_duration_tolerance_ms.setValue(1.0)

    monkeypatch.setattr(
        dialog,
        "_probe_response",
        lambda trace: int(dialog._current_duration_ms >= 20.0),
    )

    dialog.start()
    _finish_search(dialog)

    assert len(editor.calls) > 3
    assert dialog._thresholds == []
    assert dialog._rheobase is None
    assert dialog._fixed_spiking_duration_ms == pytest.approx(20.0)
    sampled_durations = [sample[0] for sample in dialog._samples]
    assert sampled_durations[:3] == pytest.approx([30.0, 10.0, 20.0])
    assert [sample[1] for sample in dialog._samples] == pytest.approx(
        [2.0] * len(dialog._samples)
    )
    assert "first spiking duration" in dialog.log.toPlainText()
    guide_lines = [
        line for line in dialog.rheobase_axes.lines if line.get_linestyle() == "--"
    ]
    assert any(
        np.allclose(line.get_xdata(), dialog._fixed_spiking_duration_ms)
        for line in guide_lines
    )


def test_rheobase_fixed_duration_varies_amplitude(qtbot, monkeypatch) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    dialog.cmb_sweeping_strategy.setCurrentText(
        dialog.FIXED_DURATION_VARYING_AMPLITUDE_STRATEGY
    )
    dialog.spn_pulse_ms.setValue(12.0)
    dialog.spn_max_pulse_ms.setValue(30.0)
    dialog.spn_duration_tolerance_ms.setValue(1.0)
    monkeypatch.setattr(
        dialog, "_probe_response", lambda trace: int(dialog._pending_amplitude >= 2.6)
    )
    dialog.spn_tolerance.setValue(0.1)

    dialog.start()
    _finish_search(dialog)

    assert [duration for duration, _threshold in dialog._thresholds] == [12.0]
    assert dialog._rheobase is not None
    assert 2.6 <= dialog._rheobase <= 2.6 + dialog.spn_tolerance.value()


def test_rheobase_pulse_only_on_target_column(qtbot, monkeypatch) -> None:
    _project, editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    monkeypatch.setattr(dialog, "_probe_response", lambda trace: 1)
    dialog.spn_neuron.setValue(1)
    dialog.spn_max_amplitude.setValue(4.0)

    dialog.start()

    block = editor.calls[0]
    recovery_n = round(dialog.spn_recovery_ms.value() / 1000.0 / 0.001)
    pulse_n = round(dialog.spn_pulse_ms.value() / 1000.0 / 0.001)
    assert np.count_nonzero(block[:, 0]) == 0
    assert np.all(block[:recovery_n, 1] == 0.0)
    assert np.all(block[recovery_n : recovery_n + pulse_n, 1] == 4.0)
    assert np.all(block[recovery_n + pulse_n :, 1] == 0.0)


def test_rheobase_plots_open_in_separate_window(qtbot) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    qtbot.addWidget(dialog.plot_window)

    assert dialog.plot_window is not dialog
    assert dialog.plot_window.isWindow()
    assert dialog.rheobase_plot.window() is dialog.plot_window


def test_rheobase_matplotlib_plots_follow_theme(qtbot) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)

    dialog.apply_theme(theme.DARK)
    assert to_hex(dialog.rheobase_axes.get_facecolor()) == "#1e1e1e"
    assert to_hex(dialog.search_axes.get_facecolor()) == "#1e1e1e"

    dialog.apply_theme(theme.LIGHT)
    assert to_hex(dialog.rheobase_axes.get_facecolor()) == "#ffffff"
    assert to_hex(dialog.search_axes.get_facecolor()) == "#ffffff"


def test_rheobase_no_warning_when_stim_array_is_empty(qtbot, monkeypatch) -> None:
    """An all-zero array needs no start-routine prompt at all -
    confirm_start_routine() itself short-circuits to "continue" without
    showing any dialog, so a routine starts immediately."""
    _project, editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    monkeypatch.setattr(dialog, "_probe_response", lambda trace: 1)

    dialog.start()

    assert len(editor.calls) >= 1


def test_rheobase_continue_preserves_existing_stimulus_and_catches_up_simulation(
    qtbot, monkeypatch
) -> None:
    """ "Continue" keeps existing stimulus content - even content that has
    never been simulated (e.g. an example project's pre-authored pattern) -
    rather than discarding it as an "unsimulated tail". When the simulation
    has not run over that content yet, it is caught up first so the network
    actually experiences it before probes are appended after it."""
    _project, editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    editor.current_stim_modifier.stim_array.values[0, 0] = 1.0
    monkeypatch.setattr(
        "neuroseq.stimulation.dynamic_input.rheobase_dialog.confirm_start_routine",
        lambda *args, **kwargs: "continue",
    )
    monkeypatch.setattr(dialog, "_probe_response", lambda trace: 1)

    dialog.start()

    # "Continue" never trims - unlike "clear" it does not touch the array
    # before appending, and the first probe goes right after the last stimulus.
    assert getattr(editor, "reset_count", 0) == 0
    assert editor.time_slices[0].start == 1
    # A network that keeps its state runs from its clock, so the existing
    # stimulus is delivered with the first probe (it is caught up).
    network = _network(dialog.project)
    assert network.submitted[0].request.window_s[0] == pytest.approx(0.0)

    _finish_search(dialog)

    assert editor.current_stim_modifier.stim_array.values[0, 0] == 1.0


def test_rheobase_cancel_keeps_existing_input(qtbot, monkeypatch) -> None:
    _project, editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    editor.current_stim_modifier.stim_array.values[5, 0] = 1.0
    monkeypatch.setattr(
        "neuroseq.stimulation.dynamic_input.rheobase_dialog.confirm_start_routine",
        lambda *args, **kwargs: "cancel",
    )
    monkeypatch.setattr(dialog, "_probe_response", lambda trace: 1)

    dialog.start()

    assert not dialog._running
    assert editor.calls == []
    assert "cancelled" in dialog.log.toPlainText()


def test_rheobase_clear_zeroes_existing_input_before_start(qtbot, monkeypatch) -> None:
    _project, editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    editor.current_stim_modifier.stim_array.values[5, 0] = 1.0
    monkeypatch.setattr(
        "neuroseq.stimulation.dynamic_input.rheobase_dialog.confirm_start_routine",
        lambda *args, **kwargs: "clear",
    )
    monkeypatch.setattr(dialog, "_probe_response", lambda trace: 1)

    dialog.start()

    assert len(editor.calls) >= 1
    assert editor.cleared == 1
    # Trimmed back afterwards: there is nothing real left to lose once the
    # array is zeroed, and the probes start at its beginning.
    assert getattr(editor, "reset_count", 0) == 1
    assert editor.time_slices[0].start == 0


def test_rheobase_estimate_updates_with_settings(qtbot) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    dialog.spn_min_amplitude.setValue(0.0)
    dialog.spn_max_amplitude.setValue(8.0)
    dialog.spn_tolerance.setValue(1.0)

    # span 8, tol 1 -> 3 bisections + 2 bracket probes.
    assert dialog._estimated_probe_count() == 5
    assert "~5" in dialog.lbl_estimate.text()

    dialog.spn_max_amplitude.setValue(16.0)  # span 16 -> 4 bisections.
    assert dialog._estimated_probe_count() == 6
    assert "~6" in dialog.lbl_estimate.text()


def test_rheobase_estimate_scales_with_duration_sweep(qtbot) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    dialog.cmb_sweeping_strategy.setCurrentText(dialog.AMPLITUDE_AND_DURATION_STRATEGY)
    dialog.spn_min_amplitude.setValue(0.0)
    dialog.spn_max_amplitude.setValue(8.0)
    dialog.spn_tolerance.setValue(1.0)
    dialog.spn_pulse_ms.setValue(0.0)
    dialog.spn_max_pulse_ms.setValue(8.0)
    dialog.spn_duration_tolerance_ms.setValue(1.0)

    # A full amplitude search (5) per duration stage (2 + 3 bisections).
    assert dialog._estimated_probe_count() == (2 + 3) * 5


def test_strength_duration_points_snap_to_dt_grid(qtbot, monkeypatch) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    dialog.spn_pulse_ms.setValue(15.4)
    monkeypatch.setattr(dialog, "_probe_response", lambda trace: 1)

    dialog.start()
    _finish_search(dialog)

    assert {duration for duration, _amp, _count in dialog._samples} == {15.0}
    assert dialog._thresholds == [(15.0, dialog.spn_min_amplitude.value())]


def test_duration_bisection_stops_at_one_sample(qtbot, monkeypatch) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    dialog.spn_pulse_ms.setValue(10.0)
    dialog.spn_max_pulse_ms.setValue(12.0)
    dialog.spn_duration_tolerance_ms.setValue(0.01)
    dialog.spn_tolerance.setValue(0.5)
    dialog.spn_min_amplitude.setValue(0.1)
    dialog.spn_max_amplitude.setValue(8.0)

    def measure(trace: TraceData) -> int:
        del trace
        threshold = 20.0 / dialog._current_duration_ms
        return int(dialog._pending_amplitude >= threshold)

    monkeypatch.setattr(dialog, "_probe_response", measure)

    dialog.start()
    _finish_search(dialog)

    threshold_durations = {duration for duration, _threshold in dialog._thresholds}
    assert threshold_durations <= {10.0, 11.0, 12.0}
    assert "durations are snapped" in dialog.log.toPlainText()


def test_rheobase_plot_window_is_scrollable(qtbot) -> None:
    """So a short screen scrolls the plots instead of squeezing the figure
    until axis labels overlap or get clipped off."""
    _, _, dialog = _make_dialog(qtbot)

    scroll_areas = dialog.plot_window.findChildren(QtWidgets.QScrollArea)
    assert len(scroll_areas) == 1
    assert scroll_areas[0].widget() is dialog.rheobase_plot
    assert scroll_areas[0].widgetResizable()


def test_summary_reports_a_chronaxie_bound_as_a_bound(qtbot) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    backend = dialog._backend
    backend.rheobase = 0.381
    backend.chronaxie_ms = None
    backend.chronaxie_upper_bound_ms = 10.0
    summary = dialog._final_summary()
    assert "chronaxie <= 10 ms" in summary
    assert "lower the minimum pulse duration" in summary
    backend.chronaxie_upper_bound_ms = None
    backend.chronaxie_range = (10.0, 12.5)
    backend.chronaxie_ms = 11.25
    assert "chronaxie between 10 and 12.5 ms" in dialog._final_summary()
    backend.chronaxie_range = None
    assert "chronaxie ~= 11.25 ms" in dialog._final_summary()


def test_plot_window_is_deleted_with_the_dialog(qtbot) -> None:
    dialog = RheobaseDialog(_FakeEditor(Project()))  # type: ignore[arg-type]
    destroyed: list[bool] = []
    dialog.plot_window.destroyed.connect(lambda: destroyed.append(True))

    dialog.deleteLater()
    del dialog
    for _ in range(2):  # the dialog, then its plot window
        QtCore.QCoreApplication.sendPostedEvents(
            None, QtCore.QEvent.Type.DeferredDelete
        )
    assert destroyed


@pytest.mark.parametrize("choice", ["continue", "clear"])
def test_rheobase_invalid_settings_leave_input_untouched(
    qtbot, monkeypatch, choice
) -> None:
    """Settings that cannot start a search are refused before the array is
    cleared, trimmed or the dialog minimized - nothing ran, so nothing changes."""
    _project, editor, dialog = _make_dialog(qtbot)
    editor.current_stim_modifier.stim_array.values[5, 0] = 1.0
    confirmations: list[str] = []

    def confirm(*args, **kwargs) -> str:
        confirmations.append(choice)
        return choice

    monkeypatch.setattr(
        "neuroseq.stimulation.dynamic_input.rheobase_dialog.confirm_start_routine",
        confirm,
    )
    dialog.spn_max_amplitude.setValue(dialog.spn_min_amplitude.value())

    dialog.start()

    assert not dialog._running
    assert confirmations == []
    assert editor.cleared == 0
    assert getattr(editor, "reset_count", 0) == 0
    assert editor.current_stim_modifier.stim_array.values[5, 0] == 1.0
    assert not dialog.isMinimized()
    assert "Maximum amplitude must be greater" in dialog.log.toPlainText()


# --- any network (refactor phase 09): the same search on every substrate


def _network_dialog(qtbot, continuity=None, threshold: float = 0.5, auto=True):
    """A dialog on a fake chip that spikes once at ``threshold`` (a.u.)."""
    project, editor, dialog = _make_dialog(
        qtbot,
        continuity or StateContinuity.EPISODIC,
        readout_factory=threshold_readout(threshold),
    )
    network = _network(project)
    network.name = "Chip"
    network.auto_complete = auto
    editor.current_stim_modifier.stim_array.units = "a.u."
    dialog.refresh()
    _use_fixed_duration_strategy(dialog)
    dialog.spn_neuron.setValue(1)
    dialog.spn_min_amplitude.setValue(0.1)
    dialog.spn_max_amplitude.setValue(1.0)
    dialog.spn_tolerance.setValue(0.05)
    dialog.spn_recovery_ms.setValue(100.0)
    dialog.spn_repeats.setValue(1)
    return project, editor, dialog, network


def _previous_run(editor, monkeypatch, choice: str):
    """An earlier run left stimulus in the array; the user picks ``choice``."""
    previous = editor.current_stim_modifier.stim_array
    previous.values[5, 1] = 0.7
    kept = previous.values.copy()
    monkeypatch.setattr(
        "neuroseq.stimulation.dynamic_input.rheobase_dialog.confirm_start_routine",
        lambda *args, **kwargs: choice,
    )
    return previous, kept


@pytest.mark.parametrize("continuity", ["episodic", "continuous"])
def test_rheobase_converges_on_any_network(qtbot, continuity) -> None:
    """The routine is substrate-agnostic (manuscript Fig. 4): the same search
    finds a synthetic threshold whether the network restarts per block or
    carries its state over."""
    from neuroseq.core.capabilities import StateContinuity

    project, _editor, dialog, network = _network_dialog(
        qtbot, StateContinuity(continuity), threshold=0.42
    )
    assert dialog.runs_on.label.text() == "Chip (fake)"
    dialog.start()
    assert not dialog._running
    assert 0.42 <= dialog._rheobase <= 0.42 + dialog.spn_tolerance.value()
    assert "Spikes after the probe on Chip: 1." in dialog.log.toPlainText()
    # One data group for the run, with provenance per probe.
    (group,) = [g for g in project.experiments.values() if g.network_id == network.id]
    assert group.name.startswith("Chip rheobase ")
    assert len(group.runs) == len(network.submitted)
    if continuity == "continuous":
        # Each block runs from the network's clock: no gaps in its timeline.
        windows = [b.request.window_s for b in network.submitted]
        assert all(
            a[1] == pytest.approx(b[0])
            for a, b in zip(windows, windows[1:], strict=False)
        )


def test_the_result_is_kept_in_the_runs_data_group(qtbot) -> None:
    """The strength-duration curve becomes a dataset of the run's data group
    and the summary its description (saved with the project, one undoable
    step)."""
    project, _editor, dialog, network = _network_dialog(qtbot, threshold=0.42)
    dialog.start()
    assert not dialog._running and dialog._rheobase is not None
    (group,) = [g for g in project.experiments.values() if g.network_id == network.id]
    from neuroseq.data import CurveData

    (curve,) = [d for d in group.data if isinstance(d, CurveData)]
    assert curve.name == "Strength-duration"
    assert (curve.x_units, curve.y_units) == ("ms", "a.u.")
    pairs = sorted(dialog._thresholds)
    assert curve.x.tolist() == [d for d, _ in pairs]
    assert curve.y.tolist() == [t for _, t in pairs]
    text = group.description
    assert text.startswith("Rheobase routine: ")
    assert f"rheobase ~= {dialog._rheobase:.6g} a.u." in text
    assert "Thresholds by pulse duration (a.u.):" in text
    for duration, threshold in dialog._thresholds:
        assert f"{duration:.6g} ms: {threshold:.6g}" in text
    assert f"and the description of '{group.name}'" in dialog.log.toPlainText()
    project.history.undo()  # one step: the curve and the note
    restored = project.experiments[group.name]
    assert restored.description == ""
    assert not any(isinstance(d, CurveData) for d in restored.data)


def test_network_target_amplitudes_are_arbitrary_units(qtbot) -> None:
    """a.u. have no upper limit, but a probe must have a positive amplitude."""
    _project, _editor, dialog, network = _network_dialog(qtbot)
    assert dialog.lbl_units.text() == "a.u."
    dialog.spn_max_amplitude.setValue(5.0)
    assert dialog._settings_problem() is None
    dialog.spn_min_amplitude.setValue(0.0)
    dialog.start()
    assert not network.submitted and not dialog._running
    assert "amplitudes must be above 0" in dialog.log.toPlainText()


def test_network_failure_or_empty_readout_stops_the_routine(qtbot) -> None:
    from neuroseq.core.runs import Readout

    _project, _editor, dialog, network = _network_dialog(qtbot, auto=False)
    dialog.start()
    assert dialog._running and network.pending is not None
    network.fail("chip went away")
    assert not dialog._running
    assert "Chip failed: chip went away" in dialog.log.toPlainText()
    _project, _editor, dialog, network = _network_dialog(qtbot, auto=False)
    dialog.start()
    network.complete(Readout())
    assert not dialog._running
    assert "has no spikes or membrane voltage" in dialog.log.toPlainText()


def test_network_stop_cancels_its_block_and_drops_it(qtbot) -> None:
    _project, editor, dialog, network = _network_dialog(qtbot, auto=False)
    dialog.start()
    assert not dialog.runs_on.link.isVisibleTo(dialog)  # fixed while running
    dialog.stop()
    assert network.pending is None
    assert dialog.runs_on.link.isVisibleTo(dialog)
    assert editor.trimmed_after == 0.0


def test_network_repeats_each_probe_and_takes_the_majority(qtbot) -> None:
    from neuroseq.core.runs import Readout

    _project, _editor, dialog, network = _network_dialog(qtbot, auto=False)
    dialog.spn_repeats.setValue(3)
    dialog.spn_tolerance.setValue(0.3)
    dialog.start()
    factory = network.readout_factory
    for i in range(80):
        if not dialog._running:
            break
        readout = factory(network._pending_block)
        if i % 3 == 2:  # every third trial disagrees
            fired = len(readout.datasets[0].spike_times) > 0
            readout = (
                Readout(
                    t0_s=readout.t0_s,
                    kinds=readout.kinds,
                    datasets=[
                        type(readout.datasets[0])(
                            "spikes", np.array([], np.uint32), np.array([])
                        )
                    ],
                )
                if fired
                else factory_fire(network._pending_block, dialog)
            )
        network.complete(readout)
    assert not dialog._running
    assert 0.5 <= dialog._rheobase <= 0.5 + dialog.spn_tolerance.value()
    assert len(network.submitted) == 3 * len(dialog._samples)


def factory_fire(block, dialog):
    from neuroseq.core.capabilities import ObservableKind
    from neuroseq.core.runs import Readout

    onset = dialog._pulse_onset_seconds - block.request.window_s[0]
    spikes = SpikeData(
        "spikes", np.ones(2, np.uint32), np.array([onset, onset + 0.002])
    )
    return Readout(
        [spikes], {"spikes": ObservableKind.SPIKES}, t0_s=block.request.window_s[0]
    )


def test_network_new_arrays_use_the_runs_data_group_name(qtbot, monkeypatch) -> None:
    _project, editor, dialog, network = _network_dialog(qtbot, auto=False)
    previous, kept = _previous_run(editor, monkeypatch, "new")
    dialog.start()
    stim = editor.current_stim_modifier.stim_array
    group = dialog._session.group
    assert stim.name == f"Exc_stimulation {group}"
    np.testing.assert_array_equal(previous.values, kept)
    assert network.submitted[0].request.window_s[0] == 0.0
    assert network.submitted[0].request.stim_arrays[0] is stim


def test_rheobase_pause_defers_the_next_block_and_resets_on_finish(
    qtbot, monkeypatch
) -> None:
    _project, editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    # The maximum spikes, so the search goes on to the minimum.
    monkeypatch.setattr(dialog, "_probe_response", lambda readout: 1)
    network = _network(dialog.project)
    dialog.start()
    assert len(network.submitted) == 1

    dialog.toggle_pause()
    _complete(dialog)  # the probe in flight still finishes and is measured
    assert dialog._paused
    assert dialog._pending_simulation_seconds is not None
    assert network.pending is None and len(network.submitted) == 1

    dialog.toggle_pause()
    assert network.pending is not None and len(network.submitted) == 2
    dialog._finish("done")
    assert not dialog._paused
    assert dialog._pending_simulation_seconds is None
    assert not dialog.btn_pause.isEnabled()
    assert dialog.btn_pause.text() == "Pause"


def test_a_block_finishing_after_stop_is_ignored(qtbot, monkeypatch) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    measured: list[object] = []
    monkeypatch.setattr(dialog, "_probe_response", lambda readout: measured.append(1))
    network = _network(dialog.project)
    dialog.start()
    dialog.stop()
    assert network.pending is None  # stopping cancels the block in flight
    assert measured == []


def _voltage_readout(dialog: RheobaseDialog, crossings_ms: list[float]):
    """Readout of a network reporting membrane voltage: neuron 1 crosses
    0 mV at ``crossings_ms`` after the probe's pulse onset."""

    def factory(block):
        start, stop = block.request.window_s
        dt = 0.001
        n = max(1, int(round((stop - start) / dt)))
        traces = np.full((2, n), -70.0, dtype=np.float32)
        onset = dialog._pulse_onset_seconds - start
        for ms in crossings_ms:
            i = int(round((onset + ms / 1000.0) / dt))
            traces[1, i : i + 2] = 20.0
        trace = TraceData("v", traces, np.array([0, 1]), "mV", dt)
        return Readout([trace], {"v": ObservableKind.MEMBRANE_VOLTAGE}, t0_s=start)

    return factory


def test_voltage_crossings_within_the_window_count_as_spikes(qtbot) -> None:
    """A network reporting membrane voltage: upward crossings of the spike
    threshold within the pulse plus the post-pulse window count; later ones
    do not."""
    project, _editor, dialog = _make_dialog(
        qtbot,
        capabilities=dataclasses.replace(
            spiking_capabilities(StateContinuity.CONTINUOUS),
            observables=(ObservableCapability(ObservableKind.MEMBRANE_VOLTAGE, "mV"),),
        ),
    )
    _use_fixed_duration_strategy(dialog)
    dialog.spn_neuron.setValue(1)
    dialog.spn_pulse_ms.setValue(10.0)
    dialog.spn_response_ms.setValue(20.0)
    dialog.spn_threshold_mv.setValue(0.0)
    _network(project).readout_factory = _voltage_readout(dialog, [5.0, 15.0, 60.0])
    dialog.start()
    _complete(dialog)
    assert "Spikes after the probe on Model: 2." in dialog.log.toPlainText()


def _dff_readout(dialog: RheobaseDialog, rise: float):
    """Readout of a network reporting ΔF/F: neuron 0 rises by ``rise`` after
    each probe's pulse."""

    def factory(block):
        start, stop = block.request.window_s
        dt = 1 / 30
        n = max(2, int(round((stop - start) / dt)))
        traces = np.zeros((2, n), dtype=np.float32)
        onset = int((dialog._pulse_onset_seconds - start) / dt)
        traces[0, onset + 1 :] = rise
        trace = TraceData("dff", traces, np.array([0, 1]), "dF/F", dt)
        # Imported recordings may not say what they observe: from the units.
        return Readout([trace], {}, t0_s=start)

    return factory


@pytest.mark.parametrize(("rise", "response"), [(0.5, 1), (0.05, 0)])
def test_a_calcium_rise_counts_as_a_response(qtbot, rise, response) -> None:
    project, _editor, dialog = _make_dialog(
        qtbot,
        capabilities=dataclasses.replace(
            spiking_capabilities(StateContinuity.CONTINUOUS),
            observables=(
                ObservableCapability(ObservableKind.DFF, "dF/F"),
                ObservableCapability(ObservableKind.DECONVOLVED_SPIKES, ""),
            ),
        ),
    )
    _use_fixed_duration_strategy(dialog)
    dialog.cmb_response.setCurrentText(dialog.RISE_RESPONSE)
    assert dialog.spn_rise.isVisibleTo(dialog)
    dialog.spn_recovery_ms.setValue(500.0)
    dialog.spn_response_ms.setValue(300.0)
    _network(project).readout_factory = _dff_readout(dialog, rise)
    results: list[int] = []
    dialog._backend.record_probe_result = results.append  # type: ignore[method-assign,assignment]
    dialog.start()
    assert not dialog.cmb_response.isEnabled()  # fixed while running
    _complete(dialog)
    assert results == [response]
    assert "Calcium rise after the probe" in dialog.log.toPlainText()


def test_a_rise_response_needs_a_network_reporting_dff(qtbot) -> None:
    """The requirement follows the chosen response: spikes for counting,
    ΔF/F for a calcium rise."""
    _project, _editor, dialog = _make_dialog(
        qtbot, readout_factory=threshold_readout(0.5)
    )
    _use_fixed_duration_strategy(dialog)
    dialog.refresh()
    assert dialog.btn_start.isEnabled()
    dialog.cmb_response.setCurrentText(dialog.RISE_RESPONSE)
    assert not dialog.btn_start.isEnabled()
    assert "needs ΔF/F" in dialog.runs_on.reason.text()
    dialog.start()
    assert not dialog._running


def test_the_routine_needs_a_network_reporting_a_response(qtbot) -> None:
    _project, _editor, dialog = _make_dialog(
        qtbot,
        capabilities=dataclasses.replace(
            spiking_capabilities(StateContinuity.CONTINUOUS), observables=()
        ),
    )
    dialog.refresh()
    assert not dialog.btn_start.isEnabled()
    assert "neither spikes nor membrane voltage" in dialog.runs_on.reason.text()


def test_the_first_probe_never_starts_before_the_networks_clock(
    qtbot, monkeypatch
) -> None:
    """A network that keeps its state has run up to its clock: "clear and
    start over" places the first probe there, not at the array's start."""
    project, editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    network = _network(project)
    network._clock = 0.25
    editor.current_stim_modifier.stim_array.values[5, 0] = 1.0
    monkeypatch.setattr(
        "neuroseq.stimulation.dynamic_input.rheobase_dialog.confirm_start_routine",
        lambda *args, **kwargs: "clear",
    )
    monkeypatch.setattr(dialog, "_probe_response", lambda readout: 1)
    dialog.start()
    assert editor.time_slices[0].start == 250
    assert network.submitted[0].request.window_s[0] == pytest.approx(0.25)


def test_new_arrays_are_offered_only_to_networks_reading_any_array(
    qtbot, monkeypatch
) -> None:
    offers: list[bool] = []

    def confirm(*args, **kwargs):
        offers.append(kwargs.get("offer_new", False))
        return "cancel"

    monkeypatch.setattr(
        "neuroseq.stimulation.dynamic_input.rheobase_dialog.confirm_start_routine",
        confirm,
    )
    project, _editor, dialog = _make_dialog(qtbot)
    dialog.start()
    # A model reading named input arrays would never read a new one.
    model = FakePortNetwork(
        ports=("Exc_stimulation",),
        n_neurons=2,
        capabilities=spiking_capabilities(StateContinuity.CONTINUOUS),
    )
    project.add_network(model)
    project.set_active_network(model.id)
    dialog.start()
    assert offers == [True, False]


def test_a_cancelled_probe_stops_the_routine(qtbot, monkeypatch) -> None:
    project, _editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    dialog.start()
    assert dialog._running
    assert dialog._block_handle is not None
    dialog._block_handle._cancelled()
    assert not dialog._running
    assert "cancelled" in dialog.log.toPlainText()


def test_a_stopped_runs_late_result_does_not_reach_the_next_routine(
    qtbot, monkeypatch
) -> None:
    project, _editor, dialog = _make_dialog(qtbot)
    _use_fixed_duration_strategy(dialog)
    measured: list[object] = []
    monkeypatch.setattr(dialog, "_probe_response", lambda readout: measured.append(1))
    # Like a simulation that cannot be interrupted: it completes after all.
    monkeypatch.setattr(_network(project), "_cancel", lambda: None)
    monkeypatch.setattr(
        "neuroseq.stimulation.dynamic_input.rheobase_dialog.confirm_start_routine",
        lambda *args, **kwargs: "continue",
    )
    dialog.start()
    stale = dialog._block_handle
    dialog.stop()
    network = _network(project)
    network.pending = None
    network._set_state(NetworkState.READY)  # free for the next routine
    dialog.start()
    assert stale is not None
    stale._finish(Readout())  # the stopped run completes after all
    assert measured == []
    assert dialog._running


def test_the_readout_dataset_holding_the_neuron_is_measured() -> None:
    from neuroseq.data import SpikeData
    from neuroseq.stimulation.dynamic_input.routine_session import readout_spike_count

    other = SpikeData("input", np.array([0, 0], np.uint32), np.array([0.01, 0.02]))
    probed = SpikeData("cells", np.array([3, 1], np.uint32), np.array([0.01, 0.015]))
    readout = Readout(
        [other, probed],
        {"input": ObservableKind.SPIKES, "cells": ObservableKind.SPIKES},
    )
    assert readout_spike_count(readout, 1, 0.0, 50.0) == 1
    assert readout_spike_count(readout, 0, 0.0, 50.0) == 2


def test_the_driven_groups_readouts_are_measured() -> None:
    """Group-local monitor indices: neuron 0 exists in every group, so the
    group the probe drives decides which dataset counts."""
    from neuroseq.data import SpikeData
    from neuroseq.stimulation.dynamic_input.routine_session import readout_spike_count

    inputs = SpikeData(
        "A / spikes", np.array([0, 0], np.uint32), np.array([0.01, 0.02])
    )
    target = SpikeData("B / spikes", np.array([1], np.uint32), np.array([0.01]))
    readout = Readout(
        [inputs, target],
        {"A / spikes": ObservableKind.SPIKES, "B / spikes": ObservableKind.SPIKES},
        groups={"A / spikes": "A", "B / spikes": "B"},
    )
    assert readout_spike_count(readout, 0, 0.0, 50.0, groups=("B",)) == 0
    assert readout_spike_count(readout, 0, 0.0, 50.0) == 2


def test_a_subgroup_dataset_is_read_at_its_local_index() -> None:
    """Input channel 85 of group P is index 5 of a monitor on P[80:100]."""
    from neuroseq.data import SpikeData
    from neuroseq.stimulation.dynamic_input.routine_session import readout_spike_count

    excitatory = SpikeData("Pe / spikes", np.array([5], np.uint32), np.array([0.01]))
    inhibitory = SpikeData(
        "Pi / spikes", np.array([5, 5], np.uint32), np.array([0.01, 0.02])
    )
    readout = Readout(
        [excitatory, inhibitory],
        {
            "Pe / spikes": ObservableKind.SPIKES,
            "Pi / spikes": ObservableKind.SPIKES,
        },
        groups={"Pe / spikes": "P", "Pi / spikes": "P"},
        group_offsets={"Pi / spikes": 80},
    )
    assert readout_spike_count(readout, 85, 0.0, 50.0, groups=("P",)) == 2
    assert readout_spike_count(readout, 5, 0.0, 50.0, groups=("P",)) == 1
