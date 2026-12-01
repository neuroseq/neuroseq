"""Running dynamic input blocks on BrainScaleS-2, against the fake chip of the
BrainScaleS-2 tab tests (its enabled neurons spike once in the middle of each
constant-current segment)."""

from __future__ import annotations

import numpy as np
import pytest

from neuroseq.data import SpikeData
from neuroseq.data import TraceData
from neuroseq.device_control import bss2_protocol as bp
from neuroseq.project import Project
from neuroseq.stimulation.dynamic_input.dynamic_input_measurement import (
    measure_calcium_spike_count,
)
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from tests.test_bss2_panel import _connect
from tests.test_bss2_panel import devices  # noqa: F401 - fixture
from tests.test_bss2_panel import panel  # noqa: F401 - fixture
from tests.wait_timeout import WAIT_TIMEOUT_MS


def _probe_array() -> StimArray:
    """Two blocks on 3 neurons: a probe of neuron 1 at 0.5 of i_offset max from
    0.2-0.4 s of the second block (samples 10-20, dt 0.1 s)."""
    values = np.zeros((20, 3), np.float32)
    values[2:5, 0] = 0.9  # an earlier block, not sent
    values[12:14, 1] = 0.5
    return StimArray("probe", StimType.External, values, "a.u.", 0.1)


def test_block_runs_on_the_chip_and_its_spikes_reach_the_project(qtbot, panel):  # noqa: F811
    project = Project()
    host = panel.stimulation_host
    assert "Connect to BrainScaleS-2" in host.unavailable()
    _connect(qtbot, panel)
    assert host.unavailable() is None
    sent: list[dict] = []
    original_run = panel._session.run

    def capture(request_id, arguments):
        sent.append(arguments)
        return original_run(request_id, arguments)

    panel._session.run = capture  # type: ignore[method-assign]
    owner = object()
    panel.set_project(project)
    with (
        qtbot.waitSignal(panel.experiment_added, timeout=WAIT_TIMEOUT_MS) as added,
        qtbot.waitSignal(host.block_completed, timeout=WAIT_TIMEOUT_MS) as completed,
    ):
        assert host.send_block(
            project, _probe_array(), 10, 20, "rheobase", owner=owner, record_neuron=1
        )
        assert host.busy and panel.run_in_progress
        assert "still running" in host.unavailable()
        # The tab's Stop also applies to a routine's run.
        qtbot.waitUntil(panel.btn_stop.isEnabled, timeout=WAIT_TIMEOUT_MS)
    # The workspace and the tab hear of the readback like of a Deliver.
    assert added.args == [completed.args[1]["experiment"]]
    assert panel.experiment_combo.findText(added.args[0]) >= 0
    assert not panel.btn_stop.isEnabled()

    arguments = sent[0]
    assert arguments["n_neurons"] == 3 and arguments["record_v_neuron"] == 1
    # Only the block is sent, and 0.5 means half of i_offset max (500), not the
    # block's own maximum.
    assert arguments["duration_ms"] == pytest.approx(1.0)
    offsets = bp.decode_array(arguments["segments"]["offset"])
    assert offsets[:, 1].tolist() == [0, 250, 0]
    assert offsets[:, 0].tolist() == [0, 0, 0]

    payload_owner, payload = completed.args
    assert payload_owner is owner
    experiment = project.experiments[payload["experiment"]]
    assert payload["experiment"].startswith("BSS-2 rheobase ")
    spikes = project.get_data(payload["spikes"], SpikeData)
    assert spikes is not None and spikes in experiment.data
    assert "trace" in payload
    # The fake chip fires neuron 1 in the middle of the pulse (0.2-0.4 s).
    assert spikes.spike_indices.tolist() == [1]
    assert spikes.spike_times.tolist() == pytest.approx([0.3])
    assert measure_calcium_spike_count(spikes, 1, 0.2, 200.0) == 1
    assert measure_calcium_spike_count(spikes, 0, 0.2, 200.0) == 0
    assert not host.busy


def test_cancelled_block_result_is_ignored(qtbot, panel):  # noqa: F811
    project = Project()
    _connect(qtbot, panel)
    host = panel.stimulation_host
    owner = object()
    completed: list = []
    host.block_completed.connect(lambda *args: completed.append(args))
    host.send_block(project, _probe_array(), 10, 20, owner=owner)
    host.cancel(owner=object())  # someone else's: ignored
    assert host.busy
    host.cancel(owner=owner)
    assert not host.busy
    # The chip still runs it: the workspace must not close, and Stop applies.
    assert panel.run_in_progress
    qtbot.waitUntil(lambda: not panel._session.busy, timeout=WAIT_TIMEOUT_MS)
    assert not panel.run_in_progress
    assert not completed
    assert not project.experiments


def test_failed_run_and_invalid_blocks_fail_the_block(qtbot, panel):  # noqa: F811
    host = panel.stimulation_host
    owner = object()
    with qtbot.waitSignal(host.block_failed, timeout=WAIT_TIMEOUT_MS) as failed:
        assert not host.send_block(Project(), _probe_array(), 0, 5, owner=owner)
    assert failed.args[0] is owner and "Connect" in failed.args[1]
    _connect(qtbot, panel)
    with qtbot.waitSignal(host.block_failed, timeout=WAIT_TIMEOUT_MS) as failed:
        assert not host.send_block(Project(), _probe_array(), 5, 5, owner=owner)
    assert "Invalid sample range" in failed.args[1]
    with qtbot.waitSignal(host.block_failed, timeout=WAIT_TIMEOUT_MS) as failed:
        assert not host.send_block(
            Project(), _probe_array(), 0, 5, owner=owner, record_neuron=7
        )
    assert "recorded neuron 7" in failed.args[1]
    host.send_block(Project(), _probe_array(), 10, 20, owner=owner)
    request_id = host._run.request_id
    with qtbot.waitSignal(host.block_failed, timeout=WAIT_TIMEOUT_MS) as failed:
        panel._session.run_failed.emit("someone-else", "ignored")
        panel._session.run_failed.emit(request_id, "chip went away")
    assert failed.args == [owner, "chip went away"]


def test_any_readback_error_fails_the_block(qtbot, panel, mocker):  # noqa: F811
    """Review: an unexpected exception must not leave the routine waiting."""
    _connect(qtbot, panel)
    host = panel.stimulation_host
    mocker.patch(
        "neuroseq.device_control.bss2_protocol.decode_run_result",
        side_effect=RuntimeError("unexpected"),
    )
    with qtbot.waitSignal(host.block_failed, timeout=WAIT_TIMEOUT_MS) as failed:
        host.send_block(Project(), _probe_array(), 10, 20, owner="routine")
    assert failed.args[0] == "routine" and "unexpected" in failed.args[1]
    assert not host.busy


def test_a_readback_that_cannot_be_stored_fails_the_block(qtbot, panel, mocker):  # noqa: F811
    _connect(qtbot, panel)
    host = panel.stimulation_host
    project = Project()
    mocker.patch.object(project, "store_readout", side_effect=RuntimeError("full"))
    with qtbot.waitSignal(host.block_failed, timeout=WAIT_TIMEOUT_MS) as failed:
        host.send_block(project, _probe_array(), 10, 20, owner="routine")
    assert failed.args[0] == "routine" and "could not be added" in failed.args[1]
    assert not host.busy


def test_routines_can_connect_with_the_tabs_settings(qtbot, panel):  # noqa: F811
    from tests.test_bss2_connection import TOKEN

    host = panel.stimulation_host
    assert host.can_connect
    assert host.connection_status() == "Not connected"
    panel.host_edit.setText("quiggeldy.test")
    panel.token_edit.setText(TOKEN)
    statuses: list[str] = []
    host.connection_changed.connect(statuses.append)
    with qtbot.waitSignal(panel._session.connected, timeout=WAIT_TIMEOUT_MS):
        host.connect_hardware()
    assert not host.can_connect
    assert host.connection_status().startswith("Connected to fakechip")
    assert statuses and statuses[-1] == host.connection_status()
    host.connect_hardware()  # already connected: nothing happens


def test_a_runs_blocks_share_one_data_group(qtbot, panel):  # noqa: F811
    project = Project()
    _connect(qtbot, panel)
    host = panel.stimulation_host
    stim = _probe_array()
    payloads = []
    for start, stop in ((0, 10), (10, 20)):
        with qtbot.waitSignal(
            host.block_completed, timeout=WAIT_TIMEOUT_MS
        ) as completed:
            host.send_block(
                project, stim, start, stop, "rheobase", record_neuron=1, group="Run 1"
            )
        payloads.append(completed.args[1])
    assert list(project.experiments) == ["Run 1"]
    assert {p["experiment"] for p in payloads} == {"Run 1"}
    spikes = project.get_data(payloads[0]["spikes"], SpikeData)
    # Block 1 drives neuron 0 at 0.2-0.5 s, block 2 neuron 1 at 1.2-1.4 s (stim
    # array time); the fake chip fires each in the middle of its pulse.
    assert spikes.spike_indices.tolist() == [0, 1]
    assert spikes.spike_times.tolist() == pytest.approx([0.35, 1.3])
    # Each payload also carries its own block's spikes, timed from the block.
    assert payloads[1]["block_spikes"].spike_times.tolist() == pytest.approx([0.3])
    # The run's voltage is never finer than the input array's time step.
    trace = project.get_data(payloads[0]["trace"], TraceData)
    assert trace.dt >= stim.dt - 1e-12


def test_bin_average_trace_reduces_to_the_input_step():
    from neuroseq.data import TraceData

    fine = TraceData("v", np.arange(10.0)[None, :], np.array([1]), "a.u.", 0.001)
    coarse = bp.bin_average_trace(fine, 0.005)
    assert coarse.dt == 0.005
    np.testing.assert_allclose(coarse.traces, [[2.0, 7.0]])
    assert bp.bin_average_trace(fine, 0.0005) is fine  # never finer
