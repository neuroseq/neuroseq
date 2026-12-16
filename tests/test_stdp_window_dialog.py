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
from neuroseq.data import TraceData
from neuroseq.project import Project
from neuroseq.stimulation.dynamic_input.stdp_synaptic_tuning_dialog import (
    EPSPMeasurement,
)
from neuroseq.stimulation.dynamic_input.stdp_window_dialog import StdpWindowDialog
from neuroseq.stimulation.dynamic_input.stdp_window_dialog import _NoEpspDetected
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from tests.fake_network import FakeNetwork


class _FakeEditor:
    """The input designer as a routine sees it: the selected input array (the
    template of the routine's blocks); routines never write into it."""

    def __init__(self, project: Project) -> None:
        self.project = project
        self.routine_running = False
        self.routine_stim_name: str | None = None
        self.stimulation_host = None
        stim = StimArray(
            "Exc_stimulation",
            StimType.Excitation,
            np.zeros((10, 3)),
            "mwatt / um2",
            0.001,
        )
        self.current_stim_modifier = SimpleNamespace(stim_array=stim)

    def _submitted(self) -> list:
        network = self.project.active_network()
        return list(getattr(network, "submitted", []))

    @property
    def calls(self) -> list[np.ndarray]:
        """The blocks the routine delivered (block-local)."""
        return [np.asarray(b.request.stim_arrays[0].values) for b in self._submitted()]

    @property
    def time_slices(self) -> list[slice]:
        """Where each delivered block ran, in samples of the network's clock."""
        slices = []
        for block in self._submitted():
            stim = block.request.stim_arrays[0]
            start = round(float(block.request.window_s[0]) / float(stim.dt))
            slices.append(slice(start, start + np.asarray(stim.values).shape[0]))
        return slices

    def window(self) -> SimpleNamespace:
        return SimpleNamespace(raise_=lambda: None, activateWindow=lambda: None)


class _ModelWithoutCheckpoints(FakeNetwork):
    """A network that keeps its state and reports membrane voltage, a
    calcium response and synaptic weights; its readouts are empty (the
    tests measure through _measure_readout)."""

    def __init__(self, **kwargs) -> None:
        super().__init__(
            n_neurons=3,
            name="Model",
            capabilities=Capabilities(
                inputs=(InputCapability(InputModality.EXCITATORY, "mwatt / um2"),),
                observables=(
                    ObservableCapability(ObservableKind.MEMBRANE_VOLTAGE, "mV"),
                    ObservableCapability(ObservableKind.DFF, "dF/F"),
                    ObservableCapability(ObservableKind.SYNAPTIC_WEIGHT, ""),
                ),
                state_continuity=StateContinuity.CONTINUOUS,
            ),
            **kwargs,
        )
        self.stored_checkpoints: list[str] = []
        self.restored_checkpoints: list[str] = []
        self._clocks: dict[str, float] = {}


class _ModelNetwork(_ModelWithoutCheckpoints):
    """The model network that can also be reset to a checkpoint."""

    def checkpoints(self) -> tuple[str, ...]:
        return tuple(self._clocks)

    def checkpoint(self, name: str) -> None:
        self.stored_checkpoints.append(name)
        self._clocks[name] = self._clock

    def restore(self, name: str) -> None:
        # Restoring rewinds the network, clock included.
        self.restored_checkpoints.append(name)
        self._clock = self._clocks[name]


def _make_dialog(
    qtbot, network: _ModelWithoutCheckpoints | None = None
) -> tuple[_ModelWithoutCheckpoints, _FakeEditor, StdpWindowDialog]:
    """A dialog on a project whose active network is ``network``. Returns the
    network (its checkpoints and blocks), the editor and the dialog."""
    project = Project()
    editor = _FakeEditor(project)
    stim = editor.current_stim_modifier.stim_array
    project.stim_arrays = {stim.name: stim}
    network = network or _ModelNetwork()
    project.add_network(network)
    project.set_active_network(network.id)
    dialog = StdpWindowDialog(editor)  # type: ignore[arg-type]
    qtbot.addWidget(dialog)
    return network, editor, dialog


def _complete(dialog: StdpWindowDialog) -> None:
    """The network finishes the block in flight."""
    assert dialog.project is not None
    network = dialog.project.active_network()
    assert isinstance(network, FakeNetwork) and network.pending is not None
    network.complete()


def _finish_sweep(dialog: StdpWindowDialog, limit: int = 400) -> None:
    for _ in range(limit):
        if not dialog._running:
            return
        _complete(dialog)
    raise AssertionError("STDP window sweep did not finish.")


def _patch_measure(monkeypatch, dialog: StdpWindowDialog, measure) -> None:
    """Measure each probe with ``measure(trace)`` (an EPSPMeasurement, or
    _NoEpspDetected for an undetectable one) instead of the readout."""

    def from_readout(readout):
        del readout
        try:
            return (measure(None),)
        except _NoEpspDetected:
            return (None,)

    monkeypatch.setattr(dialog, "_measure_readout", from_readout)


def _use_weight_readout(dialog) -> None:
    dialog.cmb_readout.setCurrentText(dialog.WEIGHT_READOUT)
    dialog.refresh()


def _real_blocks(editor: "_FakeEditor") -> list[np.ndarray]:
    """The probe/pairing blocks delivered, without the idle (all-zero) run
    that reads the baseline weight."""
    return [block for block in editor.calls if np.any(block)]


def _patch_directional_measurement(
    monkeypatch, dialog: StdpWindowDialog, baseline: float = 2.0
) -> list[str]:
    # Reset-mode friendly: the measured EPSP depends only on the current Δt
    # (each point is independent), so LTP/LTD signs hold regardless of order.
    phases: list[str] = []

    def measure(trace: TraceData) -> EPSPMeasurement:
        del trace
        phases.append(dialog._phase)
        if dialog._phase == "baseline_probe":
            value = baseline
        elif dialog._pending_delta_t > 0.0:
            value = baseline + 0.2
        elif dialog._pending_delta_t < 0.0:
            value = baseline - 0.2
        else:
            value = baseline
        return EPSPMeasurement(value, (value,) * 5)

    _patch_measure(monkeypatch, dialog, measure)
    return phases


def test_sweeps_all_delta_t_points_and_builds_window(qtbot, monkeypatch) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    dialog.spn_dt_min_ms.setValue(-100.0)
    dialog.spn_dt_max_ms.setValue(100.0)
    dialog.spn_dt_points.setValue(5)
    _patch_directional_measurement(monkeypatch, dialog)

    dialog.start()
    _finish_sweep(dialog)

    assert [delta_t for delta_t, _percent in dialog._results] == [
        -100.0,
        -50.0,
        50.0,
        100.0,
    ]
    for delta_t, percent in dialog._results:
        assert percent > 0.0 if delta_t > 0.0 else percent < 0.0


def test_baseline_probe_measured_before_first_pairing(qtbot, monkeypatch) -> None:
    _project, editor, dialog = _make_dialog(qtbot)
    phases = _patch_directional_measurement(monkeypatch, dialog)

    dialog.start()
    assert np.count_nonzero(editor.calls[0][:, 1]) == 0
    _complete(dialog)

    assert phases == ["baseline_probe"]
    assert dialog._phase == "pair"
    assert dialog._baseline_epsp == pytest.approx(2.0)


def test_pairings_per_point_applies_n_pairings_then_one_probe(
    qtbot, monkeypatch
) -> None:
    _project, editor, dialog = _make_dialog(qtbot)
    dialog.spn_dt_min_ms.setValue(-100.0)
    dialog.spn_dt_max_ms.setValue(100.0)
    dialog.spn_dt_points.setValue(5)
    dialog.spn_pairings_per_point.setValue(3)
    _patch_directional_measurement(monkeypatch, dialog)

    dialog.start()
    _finish_sweep(dialog)

    assert len(dialog._results) == 4
    assert len(_real_blocks(editor)) == 1 + 4 * (3 + 1)
    assert "pairing 3/3" in dialog.log.toPlainText()


def test_continuous_mode_appends_each_block_forward(qtbot, monkeypatch) -> None:
    _project, editor, dialog = _make_dialog(qtbot)
    dialog.cmb_sweep_mode.setCurrentText(dialog.CONTINUOUS_MODE)
    dialog.spn_dt_points.setValue(3)
    _patch_directional_measurement(monkeypatch, dialog)

    dialog.start()
    _finish_sweep(dialog)

    starts = [time_slice.start for time_slice in editor.time_slices]
    assert starts == sorted(starts)
    assert len(starts) == len(set(starts))
    # No checkpoints in continuous mode.
    assert _project.stored_checkpoints == []
    # The blocks are delivered on their own: the input array is unchanged.
    assert not np.any(editor.current_stim_modifier.stim_array.values)


def test_reset_mode_restores_baseline_and_overwrites_region(qtbot, monkeypatch) -> None:
    project, editor, dialog = _make_dialog(qtbot)  # reset is the default
    dialog.spn_dt_points.setValue(3)
    _patch_directional_measurement(monkeypatch, dialog)

    dialog.start()
    _finish_sweep(dialog)

    # A baseline checkpoint is stored once and restored before each Δt point.
    assert len(project.stored_checkpoints) == 1
    assert len(project.restored_checkpoints) == len(dialog._results)
    # Each point rewinds the network to the baseline, so the pairing blocks
    # run from a small set of clock times rather than marching forward.
    starts = [time_slice.start for time_slice in editor.time_slices]
    assert min(starts) == 0
    assert max(starts) < sum(block.shape[0] for block in editor.calls)


def test_pairing_only_on_pre_and_post_columns(qtbot, monkeypatch) -> None:
    _project, editor, dialog = _make_dialog(qtbot)
    dialog.spn_presynaptic.setValue(0)
    dialog.spn_postsynaptic.setValue(1)
    dialog.spn_dt_min_ms.setValue(20.0)
    dialog.spn_dt_max_ms.setValue(30.0)
    dialog.spn_dt_points.setValue(2)
    _patch_directional_measurement(monkeypatch, dialog)

    dialog.start()
    _complete(dialog)
    pairing = _real_blocks(editor)[1]  # [0] is the baseline probe

    assert np.count_nonzero(pairing[:, 0]) > 0
    assert np.count_nonzero(pairing[:, 1]) > 0
    assert np.count_nonzero(pairing[:, 2]) == 0


def test_probe_only_on_pre_column(qtbot) -> None:
    _project, editor, dialog = _make_dialog(qtbot)

    dialog.start()
    probe = editor.calls[0]

    assert np.count_nonzero(probe[:, 0]) > 0
    assert np.count_nonzero(probe[:, 1]) == 0
    assert np.count_nonzero(probe[:, 2]) == 0


def test_reports_saturation_warning_when_epsp_drifts_far(qtbot, monkeypatch) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    values = iter([2.0, 10.0])

    def measure(trace: TraceData) -> EPSPMeasurement:
        del trace
        value = next(values)
        return EPSPMeasurement(value, (value,) * 5)

    _patch_measure(monkeypatch, dialog, measure)
    dialog.spn_dt_min_ms.setValue(20.0)
    dialog.spn_dt_max_ms.setValue(30.0)
    dialog.spn_dt_points.setValue(2)

    dialog.start()
    _complete(dialog)
    _complete(dialog)
    _complete(dialog)

    assert "synaptic saturation" in dialog.log.toPlainText()


def test_estimate_matches_run_count(qtbot) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    dialog.spn_dt_min_ms.setValue(-100.0)
    dialog.spn_dt_max_ms.setValue(100.0)
    dialog.spn_dt_points.setValue(5)
    dialog.spn_pairings_per_point.setValue(2)

    assert dialog._estimated_probe_count() == 1 + 4 * (2 + 1)
    assert "~13" in dialog.lbl_estimate.text()


def test_existing_input_is_neither_delivered_nor_changed(qtbot, monkeypatch) -> None:
    """The sweep's blocks are its own: content of the selected input array
    is not delivered with them, and stays as it was."""
    _project, editor, dialog = _make_dialog(qtbot)
    editor.current_stim_modifier.stim_array.values[5, 0] = 1.0
    dialog.cmb_sweep_mode.setCurrentText(dialog.CONTINUOUS_MODE)
    _patch_directional_measurement(monkeypatch, dialog)

    dialog.start()

    assert len(editor.calls) == 1
    assert editor.time_slices[0].start == 0  # from the network's clock
    probe = editor.calls[0]
    assert np.count_nonzero(probe[:, 0]) == np.count_nonzero(
        probe[:, dialog.spn_presynaptic.value()]
    )
    assert editor.current_stim_modifier.stim_array.values[5, 0] == 1.0


def test_stops_when_dialog_closed(qtbot, monkeypatch) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    _patch_directional_measurement(monkeypatch, dialog)

    dialog.start()
    assert dialog._running
    dialog.close()

    assert not dialog._running
    assert "dialog closed" in dialog.log.toPlainText()


def test_plots_open_in_separate_window(qtbot) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    qtbot.addWidget(dialog.plot_window)

    assert dialog.plot_window is not dialog
    assert dialog.plot_window.isWindow()
    assert dialog.window_plot.window() is dialog.plot_window


def test_stdp_window_plot_window_is_scrollable(qtbot) -> None:
    """So a short screen scrolls the plots instead of squeezing the figure
    until axis labels overlap or get clipped off."""
    _project, _editor, dialog = _make_dialog(qtbot)
    qtbot.addWidget(dialog.plot_window)

    scroll_areas = dialog.plot_window.findChildren(QtWidgets.QScrollArea)
    assert len(scroll_areas) == 1
    assert scroll_areas[0].widget() is dialog.window_plot
    assert scroll_areas[0].widgetResizable()


def test_matplotlib_plots_follow_theme(qtbot) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)

    dialog.apply_theme(theme.DARK)
    assert to_hex(dialog.window_axes.get_facecolor()) == "#1e1e1e"
    assert to_hex(dialog.trajectory_axes.get_facecolor()) == "#1e1e1e"

    dialog.apply_theme(theme.LIGHT)
    assert to_hex(dialog.window_axes.get_facecolor()) == "#ffffff"
    assert to_hex(dialog.trajectory_axes.get_facecolor()) == "#ffffff"


def test_weight_readout_sweeps_without_probes(qtbot, monkeypatch) -> None:
    project, editor, dialog = _make_dialog(qtbot)
    _use_weight_readout(dialog)
    dialog.spn_dt_min_ms.setValue(-100.0)
    dialog.spn_dt_max_ms.setValue(100.0)
    dialog.spn_dt_points.setValue(5)

    def read_weight() -> float:
        # Reset mode: weight after one pairing depends only on the current Δt.
        if dialog._pending_delta_t > 0.0:
            return 6.5
        if dialog._pending_delta_t < 0.0:
            return 5.5
        return 6.0  # baseline read (pending Δt still 0)

    monkeypatch.setattr(dialog, "_read_synapse_weight", lambda readout: read_weight())

    dialog.start()
    _finish_sweep(dialog)

    assert [delta_t for delta_t, _p in dialog._results] == [-100.0, -50.0, 50.0, 100.0]
    for delta_t, percent in dialog._results:
        assert percent > 0.0 if delta_t > 0.0 else percent < 0.0
    # Every appended block is a two-column pairing (no pre-only probe blocks).
    for block in _real_blocks(editor):
        assert np.count_nonzero(block[:, 0]) > 0
        assert np.count_nonzero(block[:, 1]) > 0
    assert "% weight" in dialog.log.toPlainText()


def test_undetectable_epsp_point_is_recorded_nan_and_continues(
    qtbot, monkeypatch
) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    dialog.spn_dt_min_ms.setValue(-100.0)
    dialog.spn_dt_max_ms.setValue(100.0)
    dialog.spn_dt_points.setValue(5)
    call = {"n": 0}

    def measure(trace: TraceData) -> EPSPMeasurement:
        del trace
        call["n"] += 1
        if call["n"] == 2:  # first post-pairing probe: undetectable
            raise _NoEpspDetected("no EPSP")
        return EPSPMeasurement(2.0, (2.0,) * 5)

    _patch_measure(monkeypatch, dialog, measure)

    dialog.start()
    _finish_sweep(dialog)

    # All four points recorded; the first is NaN, the rest finite, sweep finished.
    assert len(dialog._results) == 4
    assert dialog._results[0][1] != dialog._results[0][1]  # NaN
    assert all(p == p for _dt, p in dialog._results[1:])
    assert "undetectable" in dialog.log.toPlainText()
    assert "finished" in dialog.log.toPlainText()


def test_no_baseline_epsp_aborts_with_weight_hint(qtbot, monkeypatch) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)

    def measure(trace: TraceData) -> EPSPMeasurement:
        del trace
        raise _NoEpspDetected("no EPSP")

    _patch_measure(monkeypatch, dialog, measure)

    dialog.start()
    _complete(dialog)

    assert not dialog._running
    assert "Synaptic weight" in dialog.log.toPlainText()


def test_delta_t_recorded_as_effective_grid_value(qtbot, monkeypatch) -> None:
    _project, editor, dialog = _make_dialog(qtbot)
    dialog.spn_dt_min_ms.setValue(20.0)
    dialog.spn_dt_max_ms.setValue(20.4)
    dialog.spn_dt_points.setValue(2)
    _patch_directional_measurement(monkeypatch, dialog)

    dialog.start()
    _finish_sweep(dialog)

    assert dialog._results == [(20.0, pytest.approx(10.0))]
    pairing = _real_blocks(editor)[1]  # [0] is the baseline probe
    pre_sample = int(np.flatnonzero(pairing[:, 0])[0])
    post_sample = int(np.flatnonzero(pairing[:, 1])[0])
    assert post_sample - pre_sample == 20


def test_warns_when_delta_t_step_finer_than_dt(qtbot, monkeypatch) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    dialog.spn_dt_min_ms.setValue(20.0)
    dialog.spn_dt_max_ms.setValue(20.4)
    dialog.spn_dt_points.setValue(2)
    _patch_directional_measurement(monkeypatch, dialog)

    dialog.start()

    assert "Δt values are snapped" in dialog.log.toPlainText()


def test_wheel_over_field_does_not_change_value(qtbot) -> None:
    _project, _editor, dialog = _make_dialog(qtbot)
    spin = dialog.spn_dt_points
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

    assert dialog._wheel_filter.eventFilter(spin, wheel) is True
    QtWidgets.QApplication.sendEvent(spin, wheel)
    assert spin.value() == before


def test_plot_window_is_deleted_with_the_dialog(qtbot) -> None:
    dialog = StdpWindowDialog(_FakeEditor(Project()))  # type: ignore[arg-type]
    destroyed: list[bool] = []
    dialog.plot_window.destroyed.connect(lambda: destroyed.append(True))

    dialog.deleteLater()
    del dialog
    for _ in range(2):  # the dialog, then its plot window
        QtCore.QCoreApplication.sendPostedEvents(
            None, QtCore.QEvent.Type.DeferredDelete
        )
    assert destroyed


def test_invalid_settings_leave_input_untouched(qtbot) -> None:
    """Settings that cannot start a sweep are refused before anything runs
    or the dialog is minimized."""
    _project, editor, dialog = _make_dialog(qtbot)
    editor.current_stim_modifier.stim_array.values[5, 0] = 1.0
    dialog.spn_postsynaptic.setValue(dialog.spn_presynaptic.value())

    dialog.start()

    assert not dialog._running
    assert editor.calls == []
    assert editor.current_stim_modifier.stim_array.values[5, 0] == 1.0
    assert not dialog.isMinimized()
    assert "must differ" in dialog.log.toPlainText()


def test_weight_readout_hides_epsp_only_controls(qtbot) -> None:
    _network, _editor, dialog = _make_dialog(qtbot)
    _use_weight_readout(dialog)

    assert not dialog.spn_response_ms.isVisibleTo(dialog.parameters_panel)
    # No probe runs in weight mode: estimate is init + pairings only.
    dialog.spn_dt_min_ms.setValue(-100.0)
    dialog.spn_dt_max_ms.setValue(100.0)
    dialog.spn_dt_points.setValue(5)
    dialog.spn_pairings_per_point.setValue(1)
    assert dialog._estimated_probe_count() == 1 + 4 * 1


def test_stdp_pause_defers_the_next_block_and_resets_on_finish(
    qtbot, monkeypatch
) -> None:
    network, _editor, dialog = _make_dialog(qtbot)
    _patch_directional_measurement(monkeypatch, dialog)
    dialog.start()
    assert len(network.submitted) == 1

    dialog.toggle_pause()
    _complete(dialog)  # the block in flight finishes and is measured
    assert dialog._paused and dialog._pending_simulation_seconds is not None
    assert network.pending is None and len(network.submitted) == 1

    dialog.toggle_pause()
    assert network.pending is not None and len(network.submitted) == 2
    dialog._finish("done")
    assert not dialog._paused
    assert dialog._pending_simulation_seconds is None
    assert not dialog.btn_pause.isEnabled()
    assert dialog.btn_pause.text() == "Pause"


def test_readout_and_sweep_mode_are_locked_while_the_sweep_runs(
    qtbot, monkeypatch
) -> None:
    network, _editor, dialog = _make_dialog(qtbot)
    _patch_directional_measurement(monkeypatch, dialog)
    dialog.start()
    assert dialog._running
    assert not dialog.cmb_readout.isEnabled()
    assert not dialog.cmb_sweep_mode.isEnabled()
    dialog.stop()
    assert network.pending is None  # stopping cancels the block in flight
    assert dialog.cmb_readout.isEnabled()


def test_networks_without_checkpoints_sweep_continuously(qtbot, monkeypatch) -> None:
    """Cells in a dish cannot be rewound: such networks get the continuous
    sweep (no checkpoints stored)."""
    network, _editor, dialog = _make_dialog(qtbot, _ModelWithoutCheckpoints())
    dialog.refresh()
    assert dialog.cmb_sweep_mode.currentText() == dialog.CONTINUOUS_MODE
    assert not dialog.cmb_sweep_mode.isEnabled()
    dialog.spn_dt_points.setValue(3)
    _patch_directional_measurement(monkeypatch, dialog)
    dialog.start()
    _finish_sweep(dialog)
    assert network.stored_checkpoints == []
    assert dialog._results


def test_a_network_without_the_readout_cannot_start(qtbot) -> None:
    network = _ModelNetwork()
    network._capabilities = Capabilities(
        inputs=network._capabilities.inputs,
        observables=(ObservableCapability(ObservableKind.DFF, "dF/F"),),
        state_continuity=StateContinuity.CONTINUOUS,
    )
    _network, _editor, dialog = _make_dialog(qtbot, network)
    dialog.refresh()
    # A ΔF/F-only network starts with the calcium readout ...
    assert dialog.cmb_readout.currentText() == dialog.CALCIUM_READOUT
    assert dialog.btn_start.isEnabled()
    # ... and cannot measure EPSPs.
    dialog.cmb_readout.setCurrentText(dialog.EPSP_READOUT)
    assert not dialog.btn_start.isEnabled()
    assert "needs membrane voltage" in dialog.runs_on.reason.text()


def _calcium_readout(dialog: StdpWindowDialog, amplitude: float):
    """A readout of the postsynaptic cell's ΔF/F rising by ``amplitude``
    after each probe pulse (as an imported recording: kinds from units)."""
    from neuroseq.core.runs import Readout

    def factory(block):
        start, stop = block.request.window_s
        dt = 1 / 30
        n = max(2, int(round((stop - start) / dt)))
        traces = np.zeros((3, n), dtype=np.float32)
        for t in dialog._probe_pulse_times:
            i = int((t - start) / dt) + 1
            traces[1, i : i + 3] = amplitude
        return Readout(
            [TraceData("dff", traces, np.array([0, 1, 2]), "dF/F", dt)], {}, t0_s=start
        )

    return factory


def test_the_calcium_readout_measures_the_dff_response(qtbot) -> None:
    network, _editor, dialog = _make_dialog(qtbot, _ModelWithoutCheckpoints())
    dialog.cmb_readout.setCurrentText(dialog.CALCIUM_READOUT)
    dialog.spn_presynaptic.setValue(0)
    dialog.spn_postsynaptic.setValue(1)
    dialog.spn_recovery_ms.setValue(400.0)
    dialog.spn_response_ms.setValue(150.0)
    network.readout_factory = _calcium_readout(dialog, 0.5)
    dialog.start()
    _complete(dialog)  # the baseline probe
    # Measured from the readout's ΔF/F trace (probe pulses 100 ms apart, so
    # each baseline still holds some of the previous response).
    assert dialog._phase == "pair"
    assert 0.0 < dialog._baseline_epsp <= 0.5
    assert "dF/F" in dialog.log.toPlainText()


def test_weight_mode_places_the_first_pairing_after_the_baseline_run(
    qtbot, monkeypatch
) -> None:
    """The 1 ms run reading the baseline weight moves the clock: the first
    pairing goes after it (a network keeping its state cannot run back)."""
    network, _editor, dialog = _make_dialog(qtbot, _ModelWithoutCheckpoints())
    _use_weight_readout(dialog)
    monkeypatch.setattr(dialog, "_read_synapse_weight", lambda readout: 6.0)
    dialog.start()
    _complete(dialog)  # the baseline run
    clock = network.clock_head_s()
    assert clock > 0.0
    pairing = network.submitted[-1]
    assert pairing.request.window_s[0] >= clock - 1e-9
