import json
import sys
from pathlib import Path
from types import ModuleType
from zipfile import ZipFile

import numpy as np
import pytest
import tifffile

from neuroseq.data import Experiment
from neuroseq.devices.scanimage.connection import ScanImageConnection
from neuroseq.devices.scanimage.engine_worker import EngineAdapter
from neuroseq.devices.scanimage.recordings import index_recording
from neuroseq.gui_settings import GuiSettings
from neuroseq.substrates.biological_network import project_ops as biological_network_ops
from tests.wait_timeout import WAIT_TIMEOUT_MS

SYSCON2 = "syscon2"
SCANIMAGE = "scanimage"


@pytest.fixture
def recording(tmp_path, monkeypatch):
    metadata = {
        "FrameData": {
            "SI.hChannels.channelSave": [1, 2],
            "SI.hRoiManager.scanFrameRate": 10,
            "SI.hStackManager.numSlices": 1,
        }
    }
    monkeypatch.setattr(
        tifffile.TiffFile, "scanimage_metadata", property(lambda _: metadata)
    )
    paths = []
    for part in range(2):
        path = tmp_path / f"acquisition_{part}.tif"
        with tifffile.TiffWriter(path) as writer:
            for frame in range(2):
                for channel in range(2):
                    writer.write(
                        np.full((4, 5), frame + channel, dtype=np.int16),
                        description=f"frameTimestamps_sec = {2 + part * 0.2 + frame * 0.1}\n",
                        metadata=None,
                    )
        paths.append(str(path))
    return paths, metadata


def test_scanimage_index_preserves_channels_timestamps_and_raw_pixels(recording):
    paths, _ = recording
    result = index_recording(paths)
    assert result["channels"] == [1, 2]
    assert len(result["frames"]["page"]) == 8
    assert [
        t
        for t, c in zip(
            result["frames"]["time_s"], result["frames"]["channel"], strict=True
        )
        if c == 2
    ] == pytest.approx([0, 0.1, 0.2, 0.3])
    assert result["duration_s"] == pytest.approx(0.4)
    assert tifffile.imread(paths[0]).dtype == np.int16


def test_scanimage_rejects_volume_and_reversed_files(recording):
    paths, meta = recording
    with pytest.raises(ValueError, match="increasing"):
        index_recording(paths[::-1])
    meta["FrameData"]["SI.hStackManager.numSlices"] = 2
    with pytest.raises(ValueError, match="single-plane"):
        index_recording(paths)


@pytest.mark.parametrize(
    "stack",
    [
        # As on the rig: a 25-slice stack is configured but stacks are disabled.
        {"SI.hStackManager.actualNumSlices": 1},
        {"SI.hStackManager.enable": False},
    ],
)
def test_scanimage_disabled_stack_records_one_plane(recording, stack):
    paths, meta = recording
    meta["FrameData"] |= {"SI.hStackManager.numSlices": 25, **stack}
    assert index_recording(paths)["channels"] == [1, 2]


def test_scanimage_rejects_an_active_stack(recording):
    paths, meta = recording
    meta["FrameData"] |= {
        "SI.hStackManager.numSlices": 25,
        "SI.hStackManager.actualNumSlices": 25,
    }
    with pytest.raises(ValueError, match="single-plane"):
        index_recording(paths)


def test_engine_connect_requires_exact_running_session(mocker):
    matlab = ModuleType("matlab")
    engine = ModuleType("matlab.engine")
    matlab.engine = engine
    engine.find_matlab = mocker.Mock(return_value=("OtherSession",))
    engine.connect_matlab = mocker.Mock()
    mocker.patch.dict(sys.modules, {"matlab": matlab, "matlab.engine": engine})
    with pytest.raises(ValueError, match="Named MATLAB session not found"):
        EngineAdapter().dispatch("connect", {"session": "NeuroSeqScanImage"})
    engine.connect_matlab.assert_not_called()


def test_engine_does_not_expose_arbitrary_eval():
    with pytest.raises(ValueError, match="Unknown"):
        EngineAdapter().dispatch("eval", {"code": "anything"})


def test_engine_indexes_recording_with_relocated_worker(recording):
    paths, _ = recording
    result = EngineAdapter().dispatch("index", {"paths": paths})
    assert result["channels"] == [1, 2]
    assert len(result["frames"]["page"]) == 8


def test_engine_connect_adds_existing_matlab_resources(mocker):
    matlab = ModuleType("matlab")
    engine = ModuleType("matlab.engine")
    matlab.engine = engine
    engine.find_matlab = mocker.Mock(return_value=("NeuroSeqScanImage",))
    session = mocker.Mock()
    session.neuroseq_scanimage.return_value = "{}"
    engine.connect_matlab = mocker.Mock(return_value=session)
    mocker.patch.dict(sys.modules, {"matlab": matlab, "matlab.engine": engine})
    EngineAdapter().dispatch("connect", {"session": "NeuroSeqScanImage"})
    resources = Path(session.addpath.call_args.args[0])
    assert (resources / "neuroseq_scanimage.m").is_file()
    assert (resources / "neuroseq_scanimage_event.m").is_file()


@pytest.fixture
def connection(qtbot, mocker):
    conn = ScanImageConnection()
    mocker.patch.object(conn.process, "write")
    yield conn
    conn.shutdown()
    with qtbot.waitSignal(conn.destroyed, timeout=WAIT_TIMEOUT_MS):
        conn.deleteLater()


def test_poll_is_bounded_and_abort_has_priority(connection):
    connection.connected = True
    connection._poll()
    connection._poll()
    assert connection.process.write.call_count == 1
    assert connection.command("abort")
    connection._reply({"id": 1, "result": {}})
    connection._poll()
    assert connection._pending[1] == "abort"


def test_stale_reply_cannot_complete_new_request(connection):
    connection._send("status")
    connection._reply({"id": 0, "result": {}})
    assert connection._pending == (1, "status")


def test_finalization_requires_matching_run_and_stable_files(
    connection, recording, mocker
):
    paths, _ = recording
    connection.run_id = "our-run"
    status = {
        "run": {"id": "other-run", "state": "completed"},
        "acq_state": "idle",
        "files": paths,
    }
    connection._send("status")
    connection._reply({"id": 1, "result": status})
    assert connection._pending is None
    status["run"]["id"] = "our-run"
    for request in (2, 3):
        connection._send("status")
        connection._reply({"id": request, "result": status})
    assert connection._pending[1] == "index"
    ready = mocker.Mock()
    finished = mocker.Mock()
    connection.recording_ready.connect(ready)
    connection.run_finished.connect(finished)
    connection._reply({"id": 4, "result": index_recording(paths)})
    assert ready.call_args.args[0]["run_id"] == "our-run"
    finished.assert_called_once_with("our-run")
    assert ready.call_args.args[0]["status"] == "completed"
    assert connection.run_id is None


@pytest.mark.parametrize(
    ("expected_frames", "status"), [(4, "completed"), (5, "aborted")]
)
def test_aborted_run_holding_every_requested_frame_is_completed(
    connection, recording, mocker, expected_frames, status
):
    """ScanImage can fire acqAbort at the end of a triggered Grab."""
    paths, _ = recording
    connection.run_id = "our-run"
    connection._expected_frames = expected_frames
    connection._last_status = {"run": {"id": "our-run", "state": "aborted"}}
    ready = mocker.Mock()
    connection.recording_ready.connect(ready)
    connection._send("index", {"paths": paths})
    connection._reply({"id": 1, "result": index_recording(paths)})
    assert ready.call_args.args[0]["status"] == status


def test_record_request_waits_for_poll_and_abort_cancels_it(connection):
    connection.connected = True
    connection._poll()
    assert connection.command("record", {"run_id": "queued"})
    assert connection.command("abort")
    connection._reply({"id": 1, "result": {}})
    connection._poll()
    assert connection.run_id is None
    assert connection._queued is None
    assert connection.process.write.call_count == 1


def test_acquisition_persistence_marks_unfinished_runs_interrupted(tmp_path, recording):
    from neuroseq.project import Project
    from neuroseq.save_load_options import SaveLoadOptions

    project = Project()
    index = index_recording(recording[0])
    index["run_id"] = "two"
    biological_network_ops.set_biological_network_field(
        project,
        "imaging_acquisitions",
        [
            {"run_id": "one", "status": "recording", "directory": "C:/recordings/one"},
            {"run_id": "two", "status": "completed", "recording": index},
        ],
    )
    biological_network_ops.add_calcium_video(
        project, [Path(p) for p in recording[0]], 10, run_id="two"
    )
    path = tmp_path / "recording.nseq"
    project.save(path, SaveLoadOptions(True, True, False, False))
    loaded = Project(path)
    assert (
        biological_network_ops.biological_network_state(loaded).imaging_acquisitions[0][
            "status"
        ]
        == "interrupted"
    )
    assert (
        biological_network_ops.biological_network_state(loaded).imaging_acquisitions[0][
            "directory"
        ]
        == "C:/recordings/one"
    )
    assert biological_network_ops.calcium_recording_index(
        loaded
    ) == biological_network_ops.calcium_recording_index(project)


def test_recording_stays_with_originating_project(qtbot, mocker, recording, tmp_path):
    from neuroseq.gui import Gui
    from neuroseq.project import Project

    window = Gui()
    qtbot.addWidget(window)
    gui = window.active_workspace
    original = gui.project
    mocker.patch.object(
        gui.devices.connection("scanimage"), "command", return_value=True
    )
    gui.device_tools["scanimage"].tool.start_scanimage_recording(
        {
            "run_id": "one",
            "name": "Test",
            "directory": str(tmp_path),
            "stem": "2026-10-22",
            "counter": 1,
            "frames": 4,
        }
    )
    assert (
        biological_network_ops.biological_network_state(original).imaging_acquisitions[
            0
        ]["status"]
        == "requested"
    )
    other = window._add_workspace(Project())
    result = index_recording(recording[0])
    result.update(run_id="one", status="completed")
    window.devices.connection("scanimage").recording_ready.emit(result)
    assert "Test" in original.experiments
    assert not biological_network_ops.biological_network_state(
        other.project
    ).imaging_acquisitions
    assert biological_network_ops.calcium_video_paths(original)
    original.dirty = False


def test_controls_trigger_timeout_and_foreign_acquisition(
    qtbot, connection, mocker, tmp_config_dir
):
    from neuroseq.devices.scanimage.gui.controls import ScanImageControls

    panel = ScanImageControls(connection, GuiSettings())
    qtbot.addWidget(panel)
    command = mocker.patch.object(connection, "command", return_value=True)
    panel._status({"acq_state": "grab", "run": {}, "can_abort": False})
    assert not panel.abort_button.isEnabled()
    assert not panel.record_button.isEnabled()
    connection.run_id = "run"
    mocker.patch(
        "neuroseq.devices.scanimage.gui.controls.time.monotonic", return_value=100
    )
    panel._status(
        {
            "acq_state": "grab",
            "run": {"id": "run", "state": "waiting_for_first_frame"},
            "can_abort": True,
        }
    )
    panel._waiting_since = 1
    panel._check_first_frame_timeout()
    command.assert_called_once_with("abort")
    assert "timeout" in panel.status_label.text()


def test_controls_remember_python_and_folder_across_sessions(
    qtbot, connection, mocker, tmp_config_dir, tmp_path
):
    from neuroseq.devices.scanimage.gui.controls import ScanImageControls

    python = tmp_path / "python.exe"
    python.write_text("")
    panel = ScanImageControls(connection, GuiSettings())
    qtbot.addWidget(panel)
    mocker.patch(
        "neuroseq.devices.scanimage.gui.controls.QtWidgets.QFileDialog.getOpenFileName",
        return_value=(str(python), ""),
    )
    panel._browse_python()
    mocker.patch(
        "neuroseq.devices.scanimage.gui.controls.QtWidgets.QFileDialog.getExistingDirectory",
        return_value=str(tmp_path),
    )
    panel._browse_directory()

    # A new session reads them back from the config file as the defaults.
    reopened = ScanImageControls(connection, GuiSettings())
    qtbot.addWidget(reopened)
    assert reopened.python_edit.text() == str(python)
    assert reopened.directory_edit.text() == str(tmp_path)

    connect = mocker.patch.object(connection, "connect_session")
    other = tmp_path / "other-python.exe"
    other.write_text("")
    reopened.python_edit.setText(str(other))
    reopened.connect_button.click()
    connect.assert_called_once_with(str(other), "NeuroSeqScanImage")
    assert GuiSettings().plugin_setting("scanimage", "python_path") == str(other)


def test_controls_start_at_channel_1_and_grab_300_fov_frames(
    qtbot, connection, tmp_config_dir
):
    from neuroseq.devices.scanimage.gui.controls import ScanImageControls

    panel = ScanImageControls(connection, GuiSettings())
    qtbot.addWidget(panel)
    assert panel.channel_spin.value() == 1
    assert panel.fov_frames_spin.value() == 300
    panel.channel_spin.setValue(2)

    reopened = ScanImageControls(connection, GuiSettings())
    qtbot.addWidget(reopened)
    assert reopened.channel_spin.value() == 1


def test_controls_messages_are_selectable(qtbot, connection, tmp_config_dir):
    from qtpy import QtCore

    from neuroseq.devices.scanimage.gui.controls import ScanImageControls

    panel = ScanImageControls(connection, GuiSettings())
    qtbot.addWidget(panel)
    for label in (panel.message_label, panel.status_label):
        assert (
            label.textInteractionFlags()
            & QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )


def test_record_failure_releases_run_and_timeout_stops_only_helper(connection, mocker):
    connection.connected = True
    connection.command("record", {"run_id": "run"})
    error = mocker.Mock()
    finished = mocker.Mock()
    connection.error.connect(error)
    connection.run_finished.connect(finished)
    connection._reply({"id": 1, "error": "unsupported volume"})
    assert connection.run_id is None
    finished.assert_called_once_with("run")
    error.assert_called_with("unsupported volume")
    kill = mocker.patch.object(connection.process, "kill")
    connection._timed_out()
    kill.assert_called_once()
    assert not connection.connected
    assert "unknown" in error.call_args.args[0]


def test_worker_writes_metadata_next_to_the_recording_before_starting(tmp_path, mocker):
    adapter = EngineAdapter()
    call = mocker.patch.object(adapter, "_call", return_value={})
    arguments = {"directory": str(tmp_path / "rec"), "stem": "2026-10-22", "counter": 3}
    adapter.dispatch("record", {**arguments, "manifest": {"run_id": "run"}})
    sidecar = tmp_path / "rec" / "2026-10-22_00003.json"
    # Human-readable, beside the TIFF ScanImage will write (#628).
    assert json.loads(sidecar.read_text()) == {"run_id": "run"}
    assert "\n  " in sidecar.read_text()
    assert "manifest" not in call.call_args.args[1]
    assert adapter.dispatch("status", {})["manifest_path"] == str(sidecar)
    with pytest.raises(FileExistsError):
        adapter.dispatch("record", {**arguments, "manifest": {}})
    assert call.call_count == 2


def test_worker_removes_metadata_when_scanimage_refuses(tmp_path, mocker):
    adapter = EngineAdapter()
    adapter.manifest_path = tmp_path / "earlier.json"
    mocker.patch.object(adapter, "_call", side_effect=RuntimeError("busy"))
    arguments = {"directory": str(tmp_path), "stem": "2026-10-22", "counter": 1}
    with pytest.raises(RuntimeError):
        adapter.dispatch("record", {**arguments, "manifest": {}})
    assert not (tmp_path / "2026-10-22_00001.json").exists()
    # A later status must not report the previous run's metadata.
    assert adapter.manifest_path is None


def test_reconnect_releases_untracked_run_without_claiming_completion(
    connection, mocker
):
    connection.run_id = "lost"
    states = mocker.Mock()
    finished = mocker.Mock()
    connection.status_changed.connect(states)
    connection.run_finished.connect(finished)
    connection._send("connect")
    connection._reply(
        {
            "id": 1,
            "result": {
                "acq_state": "idle",
                "run": {"id": "other", "state": "completed"},
            },
        }
    )
    assert connection.connected
    assert connection.run_id is None
    assert states.call_args_list[0].args[0]["run"]["state"] == "interrupted"
    finished.assert_called_once_with("lost")


def test_completed_count_mismatch_does_not_attach_recording(
    connection, recording, mocker
):
    connection.run_id = "run"
    connection._expected_frames = 100
    connection._last_status = {"run": {"id": "run", "state": "completed"}}
    connection._finalize_since = 0
    mocker.patch(
        "neuroseq.devices.scanimage.connection.time.monotonic", return_value=100
    )
    ready = mocker.Mock()
    connection.recording_ready.connect(ready)
    connection._send("index")
    connection._reply({"id": 1, "result": index_recording(recording[0])})
    ready.assert_not_called()
    assert connection.run_id is None


def test_recording_completion_attaches_and_reopens_movie(
    qtbot, mocker, recording, tmp_path
):
    from neuroseq.project_workspace import ProjectWorkspace

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    mocker.patch.object(
        gui.devices.connection("scanimage"), "command", return_value=True
    )
    gui.device_tools["scanimage"].tool.start_scanimage_recording(
        {
            "run_id": "one",
            "name": "Test",
            "directory": str(tmp_path),
            "stem": "2026-10-22",
            "counter": 1,
            "frames": 4,
        }
    )
    gui.devices.connection("scanimage").run_id = "one"
    gui.device_tools["scanimage"].tool.scanimage_status(
        {
            "run": {"id": "one", "state": "recording"},
            "matlab_version": "2023a",
            "settings": {"saved_channels": [1, 2]},
        }
    )
    record = biological_network_ops.biological_network_state(
        gui.project
    ).imaging_acquisitions[0]
    assert record["matlab_version"] == "2023a"
    gui.devices.connection("scanimage").error.emit("temporary error")
    assert "error" not in record
    assert record["status"] == "recording"
    result = index_recording(recording[0])
    result.update(run_id="one", status="completed")
    gui.devices.connection("scanimage").run_id = None
    gui.imager_tool().connection_widget.channel_spin.setValue(2)
    # A deleted group with the recording's name must not be resurrected over it.
    old_group = Experiment(name="Test", duration=1.0, timepoints=[], data=[])
    gui.project.add_experiment(old_group)
    gui.project.remove_experiments(["Test"])
    gui.device_tools["scanimage"].tool.scanimage_recording_ready(result)
    recorded = gui.project.experiments["Test"]
    assert recorded is not old_group
    assert gui.project.history.undo_label == "Add data group"
    assert gui.calcium_video_widget.recorded_channel == 2
    assert biological_network_ops.calcium_recording_index(gui.project) == result
    assert len(gui.calcium_video_widget._frame_refs) == 4
    assert (
        len(biological_network_ops.biological_network_state(gui.project).calcium_videos)
        == 1
    )
    assert biological_network_ops.selected_calcium_video(gui.project)["name"] == "Test"
    gui.project.history.undo()
    assert "Test" not in gui.project.experiments
    gui.project.history.undo()
    assert gui.project.experiments["Test"] is old_group
    gui._close_confirmed = True


def test_helper_process_connects_and_disconnects_named_session(qtbot, tmp_path):
    from qtpy import QtCore

    package = tmp_path / "matlab"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "engine.py").write_text("""
import json
def find_matlab():
    return ('Named',)
def connect_matlab(name):
    assert name == 'Named'
    print('engine diagnostic')
    return Engine()
class Engine:
    def addpath(self, *args, **kwargs):
        pass
    def neuroseq_scanimage(self, operation, payload, **kwargs):
        return json.dumps({'acq_state': 'idle', 'run': {'id': '', 'state': 'idle'}})
""")
    conn = ScanImageConnection()
    environment = QtCore.QProcessEnvironment.systemEnvironment()
    environment.insert("PYTHONPATH", str(tmp_path))
    conn.process.setProcessEnvironment(environment)
    try:
        conn.connect_session(sys.executable, "Named")
        qtbot.waitUntil(lambda: conn.connected, timeout=WAIT_TIMEOUT_MS)
        assert "engine diagnostic" in conn._stderr
        assert conn.command("disconnect")
        qtbot.waitUntil(lambda: not conn.connected, timeout=WAIT_TIMEOUT_MS)
        assert conn.process.state() == QtCore.QProcess.ProcessState.NotRunning
    finally:
        conn.shutdown()
        with qtbot.waitSignal(conn.destroyed, timeout=WAIT_TIMEOUT_MS):
            conn.deleteLater()


def test_standard_two_channel_run_has_compact_transport_and_metadata(
    tmp_path, recording
):
    from neuroseq.project import Project
    from neuroseq.save_load_options import SaveLoadOptions

    _, metadata = recording
    metadata["FrameData"]["SI.hRoiManager.scanFrameRate"] = 30
    path = tmp_path / "short.tif"
    pixels = np.zeros((4, 4), dtype=np.int16)
    with tifffile.TiffWriter(path) as writer:
        for frame in range(30):
            for _ in range(2):
                writer.write(
                    pixels,
                    metadata=None,
                    description=(
                        f"frameTimestamps_sec = {frame / 30}\nframeNumbers = {frame}\n"
                        "auxTrigger0 = []\n" + "x" * 1000
                    ),
                )
    index = index_recording([str(path)])
    assert set(index["frames"]) == {
        "file",
        "page",
        "channel",
        "time_s",
        "scanimage_time_s",
    }
    # Writing 54,000 real TIFF pages takes minutes under coverage tracing, so
    # extend the real index's columns to the standard 15 min, 30 Hz protocol.
    frames = 27000
    index["frames"] = {
        "file": [0] * (2 * frames),
        "page": list(range(2 * frames)),
        "channel": [1, 2] * frames,
        "time_s": [frame / 30 for frame in range(frames) for _ in range(2)],
        "scanimage_time_s": [frame / 30 for frame in range(frames) for _ in range(2)],
    }
    index["duration_s"] = frames / 30
    index.update(run_id="long", status="completed")
    assert len(json.dumps({"id": 1, "result": index}).encode()) < 5_000_000
    project = Project()
    biological_network_ops.set_biological_network_field(
        project,
        "imaging_acquisitions",
        [{"run_id": "long", "status": "completed", "recording": index}],
    )
    biological_network_ops.add_calcium_video(
        project, [Path("long.tif")], 30, run_id="long"
    )
    archive = tmp_path / "long.nseq"
    project.save(archive, SaveLoadOptions(True, True, False, False))
    with ZipFile(archive) as zf:
        raw = zf.read(_biological_network_manifest_name(zf))
    assert len(raw) < 5_000_000
    state = json.loads(raw)["state"]
    assert state["calcium_videos"][0]["run_id"] == "long"
    assert "index" not in state["calcium_videos"][0]
    loaded = Project(archive)
    assert (
        biological_network_ops.calcium_recording_index(loaded)
        is biological_network_ops.biological_network_state(loaded).imaging_acquisitions[
            0
        ]["recording"]
    )
    assert biological_network_ops.calcium_recording_index(loaded) == index


def test_recorded_channel_uses_file_indices_through_symlink(qtbot, recording, tmp_path):
    from neuroseq.visualization.calcium_video_widget import CalciumVideoWidget

    paths, _ = recording
    link = tmp_path / "linked"
    link.symlink_to(tmp_path, target_is_directory=True)
    linked_paths = [str(link / Path(p).name) for p in paths]
    widget = CalciumVideoWidget()
    qtbot.addWidget(widget)
    widget.set_video_paths(
        [Path(p) for p in linked_paths],
        10,
        warn_if_missing_segmentation=False,
        recording_index=index_recording(linked_paths),
        channel=2,
    )
    assert widget.recorded_channel == 2
    assert len(widget._frame_refs) == 4
    for frame, expected in enumerate((1, 2, 1, 2)):
        np.testing.assert_array_equal(
            widget._read_frame(frame), np.full((4, 5), expected)
        )


@pytest.mark.parametrize("switch_project", [False, True])
def test_new_recording_preserves_imported_movie(
    qtbot, mocker, recording, switch_project, tmp_path
):
    from neuroseq.gui import Gui
    from neuroseq.project import Project

    window = Gui()
    qtbot.addWidget(window)
    gui = window.active_workspace
    project = gui.project
    imported = Path(recording[0][0])
    biological_network_ops.add_calcium_video(project, [imported], 20, name="Imported")
    mocker.patch.object(
        gui.devices.connection("scanimage"), "command", return_value=True
    )
    gui.device_tools["scanimage"].tool.start_scanimage_recording(
        {
            "run_id": "new",
            "name": "New",
            "directory": str(tmp_path),
            "stem": "2026-10-22",
            "counter": 1,
            "frames": 4,
        }
    )
    if switch_project:
        window._add_workspace(Project())
    result = index_recording(recording[0])
    result.update(run_id="new", status="completed")
    window.devices.connection("scanimage").recording_ready.emit(result)
    assert [
        video["name"]
        for video in biological_network_ops.biological_network_state(
            project
        ).calcium_videos
    ] == [
        "Imported",
        "New",
    ]
    assert biological_network_ops.biological_network_state(project).calcium_videos[0][
        "paths"
    ] == [str(imported)]
    assert (
        biological_network_ops.biological_network_state(project).calcium_videos[0][
            "fps"
        ]
        == 20
    )
    assert biological_network_ops.calcium_recording_index(project) == result
    assert (
        biological_network_ops.biological_network_state(project).imaging_acquisitions[
            0
        ]["recording"]
        == result
    )
    if switch_project:
        window.project_tabs.setCurrentWidget(gui)
    assert [
        v["name"]
        for v in biological_network_ops.biological_network_state(
            gui.project
        ).calcium_videos
    ] == [
        "Imported",
        "New",
    ]
    gui.biological_network_views.select_video(
        biological_network_ops.biological_network_state(gui.project).calcium_videos[0][
            "id"
        ]
    )
    assert biological_network_ops.calcium_video_paths(project) == [imported]
    assert biological_network_ops.calcium_recording_index(project) is None
    gui.imager_tool().connection_widget.channel_spin.setValue(2)
    gui.biological_network_views.select_video(
        biological_network_ops.biological_network_state(gui.project).calcium_videos[1][
            "id"
        ]
    )
    assert gui.calcium_video_widget.recorded_channel == 2
    gui.imager_tool().connection_widget.channel_spin.setValue(3)
    assert gui.calcium_video_widget.recorded_channel == 1
    # Only the display falls back; routines still measure the chosen channel.
    assert gui.imager_tool().connection_widget.channel_spin.value() == 3
    assert "was not saved" in gui.imager_tool().connection_widget.message_label.text()
    project.dirty = False


def test_transport_failure_is_run_scoped_but_ui_errors_are_not(connection, mocker):
    states = mocker.Mock()
    connection.status_changed.connect(states)
    connection.run_id = "owned"
    connection.error.emit("A command is already queued")
    states.assert_not_called()
    connection._timed_out()
    assert states.call_args.args[0]["run"]["id"] == "owned"
    assert states.call_args.args[0]["run"]["state"] == "unknown"
    assert "30 seconds" in states.call_args.args[0]["run"]["error"]
    assert connection.run_id == "owned"  # Reconnect can reconcile this run.
    finished = mocker.Mock()
    connection.run_finished.connect(finished)
    connection._end_run()
    finished.assert_called_once_with("owned")


def test_empty_imaging_experiment_is_safe_in_gui_and_import_selector(qtbot):
    from neuroseq.add_experiment_data_dialog import AddExperimentDataDialog
    from neuroseq.data import Experiment
    from neuroseq.project_workspace import ProjectWorkspace

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    gui.project.experiments["Imaging"] = Experiment("Imaging", 10, [], [])
    gui.update_project(gui.project)
    for field in ("trace", "spike", "synapse", "any_data"):
        options = gui.selection.options(gui.project, field)
        assert all("Imaging" not in name for name in options)
    group = gui.project_tree.require_node("group:Imaging")
    assert group is not None
    assert group.children == []
    dialog = AddExperimentDataDialog(Experiment("Import", 1, [], []), gui.project)
    qtbot.addWidget(dialog)
    dialog.cmb_experiments.setCurrentText("Imaging")
    assert dialog.cmb_offset.count() == 0
    assert dialog.offset == 0
    gui._close_confirmed = True


def test_early_project_indexes_upgrade_without_descriptions(tmp_path, recording):
    from neuroseq.project import Project
    from neuroseq.save_load_options import SaveLoadOptions

    index = index_recording(recording[0])
    columns = index["frames"]
    legacy = {
        **index,
        "run_id": "old",
        "frames": [
            {
                "path": index["paths"][file],
                "description": "legacy metadata",
                **{
                    key: columns[key][i]
                    for key in ("page", "channel", "time_s", "scanimage_time_s")
                },
            }
            for i, file in enumerate(columns["file"])
        ],
    }
    project = Project()
    # Simulate the initial PR's archive format, including its duplicate index.
    archive = tmp_path / "old.nseq"
    project.save(archive, SaveLoadOptions(True, True, False, False))
    with ZipFile(archive) as source:
        entries = {name: source.read(name) for name in source.namelist()}
    metadata = json.loads(entries["project_metadata.json"])
    metadata.update(
        imaging_acquisitions=[{"run_id": "old", "recording": legacy}],
        calcium_scanimage_index=legacy,
    )
    entries["project_metadata.json"] = json.dumps(metadata).encode()
    with ZipFile(archive, "w") as dest:
        for name, data in entries.items():
            dest.writestr(name, data)
    loaded = Project(archive)
    assert biological_network_ops.calcium_recording_index(loaded)["frames"] == columns
    assert (
        biological_network_ops.biological_network_state(loaded).imaging_acquisitions[0][
            "recording"
        ]["frames"]
        == columns
    )
    saved = tmp_path / "new.nseq"
    loaded.save(saved, SaveLoadOptions(True, True, False, False))
    with ZipFile(saved) as zf:
        metadata = json.loads(zf.read(_biological_network_manifest_name(zf)))["state"]
    assert metadata["calcium_videos"][0]["run_id"] == "old"
    assert "index" not in metadata["calcium_videos"][0]
    assert "calcium_scanimage_index" not in metadata
    assert "description" not in json.dumps(metadata["imaging_acquisitions"])


def test_image_acquisition_opens_the_scanimage_device_popover(qtbot):
    from neuroseq.project_workspace import ProjectWorkspace
    from neuroseq.substrates.biological_network.adapter import BiologicalNetwork

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    popover = gui.device_status.popovers[SCANIMAGE]
    # Not above the Video tab's canvas, which must keep mirroring the Cell
    # segmentation tab.
    assert popover.isAncestorOf(gui.imager_tool().connection_widget)
    assert not gui.calcium_video_widget.isAncestorOf(
        gui.imager_tool().connection_widget
    )
    assert popover.isHidden()
    # A biological network's Imaging section records through the ScanImage controls.
    network = BiologicalNetwork(name="Network A")
    gui.project.add_network(network)
    gui.update_project(gui.project)
    gui.selection.set_network_id(network.id)
    panel = gui.network_panel.setup_panels[network.id]
    panel.btn_record.click()
    assert not popover.isHidden() and not gui.imager_tool().connection_widget.isHidden()
    popover.close()
    gui._close_confirmed = True


def test_video_tab_canvas_overlays_cell_segmentation_canvas(qtbot, recording):
    from qtpy import QtCore

    from neuroseq.project_workspace import ProjectWorkspace
    from tests.test_spatial_footprint_widget import _cellpose_result

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui, timeout=WAIT_TIMEOUT_MS):
        gui.show()
    footprint = gui.spatial_footprint_widget
    biological_network_ops.add_calcium_video(
        gui.project, [Path(p) for p in recording[0]], 10
    )
    gui.biological_network_views.refresh_videos()
    # The imaging views show the field of view of the selected network.
    gui._auto_show_widget(gui.calcium_video_widget)
    footprint.set_data(_cellpose_result())

    def canvas_rect(canvas):
        top_left = canvas.mapTo(footprint.tabs, QtCore.QPoint(0, 0))
        return QtCore.QRect(top_left, canvas.size())

    footprint.tabs.setCurrentIndex(0)
    qtbot.waitUntil(
        lambda: (
            footprint.overlay_widget.isVisible()
            and not footprint.overlay_widget.size().isEmpty()
        ),
        timeout=WAIT_TIMEOUT_MS,
    )
    cell_rect = canvas_rect(footprint.overlay_widget)
    footprint.tabs.setCurrentIndex(1)
    qtbot.waitUntil(
        lambda: gui.calcium_video_widget.widget.isVisible(), timeout=WAIT_TIMEOUT_MS
    )
    assert canvas_rect(gui.calcium_video_widget.widget) == cell_rect
    gui._close_confirmed = True


def test_multiple_videos_are_selectable_and_persist(qtbot, tmp_path, recording):
    from neuroseq.project import Project
    from neuroseq.project_workspace import ProjectWorkspace
    from neuroseq.save_load_options import SaveLoadOptions

    first, second = (Path(p) for p in recording[0])
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    biological_network_ops.add_calcium_video(gui.project, [first], 10)
    biological_network_ops.add_calcium_video(gui.project, [second], 20)
    gui.biological_network_views.refresh_videos()
    assert (
        len(biological_network_ops.biological_network_state(gui.project).calcium_videos)
        == 2
    )
    assert (
        biological_network_ops.biological_network_state(
            gui.project
        ).selected_calcium_video_id
        == biological_network_ops.biological_network_state(gui.project).calcium_videos[
            1
        ]["id"]
    )
    gui.biological_network_views.select_video(
        biological_network_ops.biological_network_state(gui.project).calcium_videos[0][
            "id"
        ]
    )
    assert biological_network_ops.calcium_video_paths(gui.project) == [first]
    assert gui.calcium_video_widget._paths == [first]

    archive = tmp_path / "videos.nseq"
    gui.project.save(archive, SaveLoadOptions(True, True, False, False))
    loaded = Project(archive)
    assert [
        v["paths"]
        for v in biological_network_ops.biological_network_state(loaded).calcium_videos
    ] == [
        [str(first)],
        [str(second)],
    ]
    assert biological_network_ops.calcium_video_paths(loaded) == [first]
    assert biological_network_ops.calcium_video_fps(loaded) == 10

    gui.biological_network_views.remove_video()
    assert biological_network_ops.calcium_video_paths(gui.project) == [second]
    assert (
        len(biological_network_ops.biological_network_state(gui.project).calcium_videos)
        == 1
    )
    gui._close_confirmed = True


def test_a_video_with_missing_files_is_selected_and_can_be_located(
    qtbot, tmp_path, qmessagebox_calls
):
    from neuroseq.project_workspace import ProjectWorkspace

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    moved = tmp_path / "moved" / "video.tif"
    moved.parent.mkdir()
    tifffile.imwrite(
        moved, np.zeros((3, 4, 5), dtype=np.uint16), photometric="minisblack"
    )
    biological_network_ops.add_calcium_video(
        gui.project, [Path("/missing/video.tif")], 10
    )
    biological_network_ops.add_calcium_video(gui.project, [moved], 10)
    gui.biological_network_views.refresh_videos()
    gui.biological_network_views.select_video(
        biological_network_ops.biological_network_state(gui.project).calcium_videos[0][
            "id"
        ]
    )
    assert biological_network_ops.calcium_video_paths(gui.project) == [
        Path("/missing/video.tif")
    ]
    widget = gui.calcium_video_widget
    assert not widget.missing_state_widget.isHidden()
    assert widget.widget.isHidden()
    assert str(Path("/missing/video.tif")) in widget.missing_label.text()

    gui.project.dirty = False
    gui.biological_network_views.locate_video(path=moved)
    assert biological_network_ops.calcium_video_paths(gui.project) == [moved]
    assert gui.project.dirty
    assert widget.missing_state_widget.isHidden()
    assert widget.frame_count() == 3
    assert not [c for c in qmessagebox_calls if c["title"] == "Imaging files missing"]
    gui._close_confirmed = True


def test_locating_a_file_of_another_movie_is_refused(
    qtbot, tmp_path, qmessagebox_calls
):
    from neuroseq.project_workspace import ProjectWorkspace

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    paths = [Path("/missing/part_0.tif"), Path("/missing/part_1.tif")]
    biological_network_ops.add_calcium_video(gui.project, paths, 10)
    gui.biological_network_views.refresh_videos()
    gui.biological_network_views.locate_video(path=tmp_path / "other.tif")
    assert biological_network_ops.calcium_video_paths(gui.project) == paths
    assert [c["title"] for c in qmessagebox_calls] == ["Wrong imaging file"]
    assert not gui.calcium_video_widget.missing_state_widget.isHidden()
    gui._close_confirmed = True


def test_single_video_projects_from_main_load_as_a_one_item_list(tmp_path):
    from neuroseq.project import Project
    from neuroseq.save_load_options import SaveLoadOptions

    archive = tmp_path / "old.nseq"
    Project().save(archive, SaveLoadOptions(True, True, False, False))
    with ZipFile(archive) as source:
        entries = {name: source.read(name) for name in source.namelist()}
    metadata = json.loads(entries["project_metadata.json"])
    metadata.update(calcium_video_paths=["/data/movie.tif"], calcium_video_fps=30)
    entries["project_metadata.json"] = json.dumps(metadata).encode()
    with ZipFile(archive, "w") as dest:
        for name, data in entries.items():
            dest.writestr(name, data)
    loaded = Project(archive)
    assert (
        len(biological_network_ops.biological_network_state(loaded).calcium_videos) == 1
    )
    assert biological_network_ops.calcium_video_paths(loaded) == [
        Path("/data/movie.tif")
    ]
    assert biological_network_ops.calcium_video_fps(loaded) == 30
    assert not loaded.dirty


@pytest.mark.parametrize("suffix", [".tif", ".gif"])
def test_exported_imaging_keeps_the_recording_orientation(qtbot, tmp_path, suffix):
    from PIL import Image

    from neuroseq.visualization.calcium_video_widget import CalciumVideoWidget

    raw = np.zeros((20, 30), dtype=np.uint16)
    raw[:4, :6] = 1000  # bright block at the top-left of the recording
    movie = tmp_path / "movie.tif"
    tifffile.imwrite(movie, np.stack([raw, raw]))
    widget = CalciumVideoWidget()
    qtbot.addWidget(widget)
    widget.set_video_paths([movie], 10, warn_if_missing_segmentation=False)
    export = tmp_path / f"export{suffix}"
    widget.export_labeled_video(export)
    if suffix == ".gif":
        with Image.open(export) as image:
            exported = np.asarray(image.convert("RGB"))
    else:
        exported = tifffile.imread(export)
    bright = exported[..., 0] > 127
    assert bright[:4, :6].all()
    assert not bright[4:].any()


def test_record_saves_the_channels_ticked_in_the_dialog(
    qtbot, connection, tmp_path, tmp_config_dir
):
    """Several channels can be saved in one recording; the checkboxes start
    as ScanImage's own selection."""
    from neuroseq.devices.scanimage.gui.controls import ScanImageControls

    panel = ScanImageControls(connection, GuiSettings())
    qtbot.addWidget(panel)
    requests: list[dict] = []
    panel.record_requested.connect(requests.append)
    panel.directory_edit.setText(str(tmp_path))

    assert panel.channel_spin.value() == 1
    panel._status({"acq_state": "idle", "channels_available": 4, "saved_channels": 2})
    assert [c.text() for c in panel.save_channel_checks] == ["1", "2", "3", "4"]
    assert panel.saved_channels() == [1]  # channel 1, whatever ScanImage saves
    panel._status(
        {"acq_state": "idle", "channels_available": 4, "saved_channels": [2, 3]}
    )
    assert panel.saved_channels() == [1]

    panel.save_channel_checks[2].setChecked(True)
    panel._status({"acq_state": "idle", "channels_available": 4, "saved_channels": 2})
    assert panel.saved_channels() == [1, 3]  # the user's choice is kept

    panel._record()
    assert requests[-1]["channels"] == [1, 3]

    for check in panel.save_channel_checks:
        check.setChecked(False)
    panel._record()
    assert len(requests) == 1
    assert "at least one channel" in panel.message_label.text()


def test_record_request_names_the_file_by_date_and_number(
    qtbot, connection, tmp_path, tmp_config_dir
):
    from neuroseq.devices.scanimage.files import recording_stem
    from neuroseq.devices.scanimage.gui.controls import ScanImageControls

    panel = ScanImageControls(connection, GuiSettings())
    qtbot.addWidget(panel)
    panel.set_directory(str(tmp_path))
    stem = recording_stem()
    (tmp_path / f"{stem}_00001.tif").write_text("")
    panel._update_next_file()
    # A hidden tab does not list the folder; it catches up when shown.
    assert panel._next_file_stale
    panel.show()
    assert panel.next_file_label.text() == f"{stem}_00002.tif"
    requests: list[dict] = []
    panel.record_requested.connect(requests.append)
    panel.name_edit.setText("Slice 3 CA3")
    panel._record()
    request = requests[-1]
    # Directly in the folder (#628), not in a per-run subfolder.
    assert request["directory"] == str(tmp_path)
    assert (request["stem"], request["counter"]) == (stem, 2)
    assert request["name"] == "Slice 3 CA3"  # capitals kept
    panel.name_edit.clear()
    panel._record()
    assert requests[-1]["name"] == f"{stem}_00002"
    with pytest.raises(ValueError, match="recording folder"):
        panel.set_directory(str(tmp_path / "missing"))
        panel.recording_request(frames=1, external_trigger=True)


def test_fov_image_opens_cell_segmentation(qtbot, mocker, tmp_path):
    from neuroseq.project_workspace import ProjectWorkspace

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    segment = mocker.patch.object(gui, "btn_import_segmentation_clicked")
    image = tmp_path / "2026-10-23_00001_mean.tif"
    gui.device_tools["scanimage"].tool.fov_ready.emit(str(image))
    segment.assert_called_once_with(segment=image, auto_brightness=True)
    gui.imager_tool().connection_widget.fov_auto_brightness_check.setChecked(False)
    gui.device_tools["scanimage"].tool.fov_ready.emit(str(image))
    segment.assert_called_with(segment=image, auto_brightness=False)
    gui._close_confirmed = True


def test_new_array_run_data_group_is_shown_on_its_first_block(qtbot, mocker):
    """Only runs started in new arrays are followed; a Continue or Clear run (not
    in followed_run_groups) leaves the user's selection alone."""
    from neuroseq.project_workspace import ProjectWorkspace

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    select = mocker.patch.object(gui, "_select_experiment_data")
    gui.stim_editor.followed_run_groups.update(
        {"rheobase_2026-11-06_120000", "rheobase_2026-11-06_130000"}
    )
    recorded = gui.device_tools["scanimage"].tool.block_recorded
    recorded.emit("r0", {"experiment": "rheobase_2026-11-06_110000"})  # Continue
    recorded.emit("r1", {"experiment": "rheobase_2026-11-06_120000"})
    recorded.emit("r2", {"experiment": "rheobase_2026-11-06_120000"})
    recorded.emit("r3", {"experiment": "rheobase_2026-11-06_130000"})
    recorded.emit("r4", {})
    assert [c.args[0] for c in select.call_args_list] == [
        "rheobase_2026-11-06_120000",
        "rheobase_2026-11-06_130000",
    ]
    gui._close_confirmed = True


def test_block_trace_extraction_shows_in_the_toolbar_progress_bar(qtbot):
    from neuroseq.project_workspace import ProjectWorkspace

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui, timeout=WAIT_TIMEOUT_MS):
        gui.show()
    controller = gui.device_tools["scanimage"].tool
    bar = gui.progress_dialog
    controller.block_extraction_progress.emit("r1", "Converting TIFF to binary", 9)
    assert bar.is_shown()
    assert bar.labelText() == "Extracting traces: Converting TIFF to binary"
    assert bar.value() == 9
    controller.block_extraction_ended.emit("other")  # not the one shown
    assert bar.is_shown()
    controller.block_extraction_ended.emit("r1")
    assert not bar.is_shown()

    # A bar already in use (e.g. a simulation) is left alone, and an extraction
    # whose bar is taken over meanwhile does not hide the new owner's.
    bar.setLabelText("Simulating...")
    bar.show()
    controller.block_extraction_progress.emit("r2", "Extracting", 50)
    assert bar.labelText() == "Simulating..."
    bar.reset()
    controller.block_extraction_progress.emit("r3", "Extracting", 50)
    bar.setLabelText("Simulating...")
    controller.block_extraction_progress.emit("r3", "Extracting", 60)
    controller.block_extraction_ended.emit("r3")
    assert bar.is_shown() and bar.labelText() == "Simulating..."
    bar.reset()
    gui._close_confirmed = True


@pytest.mark.parametrize("acq_state", ["idle", "grab"])
def test_run_the_adapter_marks_interrupted_is_released(connection, mocker, acq_state):
    """The adapter reports a run interrupted when its terminal event was missed,
    even while ScanImage runs a later acquisition that is not the run's."""
    connection.connected = True
    connection.run_id = "run"
    errors = mocker.Mock()
    finished = mocker.Mock()
    connection.error.connect(errors)
    connection.run_finished.connect(finished)
    connection._send("status")
    connection._reply(
        {
            "id": connection._serial,
            "result": {
                "acq_state": acq_state,
                "run": {"id": "run", "state": "interrupted"},
            },
        }
    )
    assert connection.run_id is None
    finished.assert_called_once_with("run")
    assert "without a completion event" in errors.call_args.args[0]


def _biological_network_manifest_name(zf: ZipFile) -> str:
    """The manifest of the archive's biological network (its recordings live there)."""
    meta = json.loads(zf.read("project_metadata.json"))
    entry = next(e for e in meta["networks"] if e["kind"] == "biological_network")
    return f"{entry['dir']}manifest.json"
