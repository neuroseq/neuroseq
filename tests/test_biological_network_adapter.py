"""A biological network as a NeuralNetwork (refactor phase 08a)."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest
from qtpy import QtCore

from neuroseq.core.capabilities import InputModality
from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.devices import BaseDeviceAdapter
from neuroseq.core.extensions import Checkpointable
from neuroseq.core.network import NetworkState
from neuroseq.core.network import NeuralNetwork
from neuroseq.core.roles import ROLES
from neuroseq.core.runs import RunStatus
from neuroseq.devices.syscon2 import biological_network_settings as syscon2_settings
from neuroseq.devices.syscon2.biological_network_settings import settings_of
from neuroseq.devices.syscon2.power_lut import PowerLut
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.segmentation import Segmentation
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.biological_network import project_ops as biological_network_ops
from neuroseq.substrates.biological_network.adapter import DIRECT
from neuroseq.substrates.biological_network.adapter import BiologicalNetwork
from neuroseq.substrates.biological_network.adapter import biological_network
from neuroseq.substrates.biological_network.adapter import biological_networks
from neuroseq.substrates.biological_network.state import BiologicalNetworkState

ARCHIVES = Path(__file__).resolve().parent / "data" / "archives"
ALL = SaveLoadOptions(True, True, True, True)


def _cellpose(mapping: dict[int, int] | None = None) -> Segmentation:
    segmentation = np.zeros((6, 8), dtype=np.int32)
    segmentation[1:3, 1:3] = 1  # centroid (1.5, 1.5)
    segmentation[4, 6] = 2  # centroid (6, 4)
    return Segmentation(
        image_path=Path("fov.png"),
        label_image=segmentation,
        overlay_image=np.zeros((6, 8, 3), dtype=np.uint8),
        trace_data=None,
        spike_data=None,
        roi_ids=np.array([1, 2], dtype=np.int32),
        stimulus_to_roi=mapping,
        mapping_strategy="Custom" if mapping else None,
    )


def test_an_empty_project_has_no_biological_network() -> None:
    project = Project()
    assert (
        biological_network_ops.biological_network_state(project).calcium_videos == []
        and biological_network_ops.biological_network_state(project).cell_segmentation
        is None
    )
    assert (
        biological_network_ops.biological_network_state(project).device_folders == {}
        and settings_of(project).power_luts == {}
    )
    assert biological_networks(project) == []


def test_the_first_biological_network_state_creates_a_biological_network_quietly() -> (
    None
):
    project = Project()
    biological_network_ops.add_calcium_video(project, [Path("movie.tif")], 30.0)
    network = biological_network(project)
    assert isinstance(network, BiologicalNetwork) and isinstance(network, NeuralNetwork)
    assert network.name == "Biological network"
    assert (
        network.biological_network_state.calcium_videos
        == biological_network_ops.biological_network_state(project).calcium_videos
    )
    # Implicit: not chosen as the active network; Run falls back to it only
    # while the project has no other network.
    assert project.active_network_id is None
    assert project.active_network() is network


def test_in_place_changes_reach_a_biological_network() -> None:
    project = Project()
    biological_network_ops.biological_network_state(project).device_folders[
        "syscon_export"
    ] = "/data/seq"
    assert biological_networks(project) == []
    assert biological_network_ops.biological_network_state(project).device_folders == {
        "syscon_export": "/data/seq"
    }
    network = biological_network(project)
    assert network is not None
    assert network.biological_network_state.device_folders == {
        "syscon_export": "/data/seq"
    }


def test_roi_zero_has_a_position() -> None:
    # Stored label images keep cells 0..N-1 with -1 background, so ROI 0
    # is a cell and its neuron gets a centroid too.
    labels = np.full((6, 8), -1, dtype=np.int32)
    labels[1:3, 1:3] = 0  # centroid (1.5, 1.5)
    labels[4, 6] = 1  # centroid (6, 4)
    segmentation = Segmentation(
        image_path=Path("fov.png"),
        label_image=labels,
        overlay_image=np.zeros((6, 8, 3), dtype=np.uint8),
        trace_data=None,
        spike_data=None,
        roi_ids=np.array([0, 1], dtype=np.int32),
        stimulus_to_roi=None,
        mapping_strategy=None,
    )
    network = BiologicalNetwork(BiologicalNetworkState(cell_segmentation=segmentation))
    neurons = list(network.neurons())
    assert [n.locator.data["roi"] for n in neurons] == [0, 1]
    assert (neurons[0].locator.data["x"], neurons[0].locator.data["y"]) == (1.5, 1.5)
    assert (neurons[1].locator.data["x"], neurons[1].locator.data["y"]) == (6.0, 4.0)
    positions = network.structure().positions
    assert positions is not None and not np.isnan(positions).any()


def test_neurons_come_from_the_segmentation() -> None:
    network = BiologicalNetwork(BiologicalNetworkState(cell_segmentation=_cellpose()))
    neurons = list(network.neurons())
    assert [n.locator.data["roi"] for n in neurons] == [1, 2]
    assert neurons[0].locator.kind == "cellpose_roi"
    assert (neurons[0].locator.data["x"], neurons[0].locator.data["y"]) == (1.5, 1.5)
    assert (neurons[1].locator.data["x"], neurons[1].locator.data["y"]) == (6.0, 4.0)
    mapped = BiologicalNetwork(
        BiologicalNetworkState(cell_segmentation=_cellpose({0: 2}))
    )
    assert [n.locator.data["roi"] for n in mapped.neurons()] == [2]


def test_project_limits_count_the_biological_network_neurons() -> None:
    project = Project()
    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", _cellpose()
    )
    project.update_limits()
    assert project.max_neurons == 2


def test_capabilities_follow_the_preparation_and_video() -> None:
    state = BiologicalNetworkState()
    network = BiologicalNetwork(state)
    capabilities = network.capabilities()
    assert [c.modality for c in capabilities.inputs] == [InputModality.EXCITATORY]
    assert capabilities.observable(ObservableKind.DFF) is not None
    assert not isinstance(network, Checkpointable)
    state.preparation["opsins"] = ["ChrimsonR", "somBiPOLES"]
    state.calcium_videos.append({"id": "v", "name": "v", "paths": [], "fps": 30.0})
    state.selected_calcium_video_id = "v"
    capabilities = network.capabilities()
    assert InputModality.INHIBITORY in {c.modality for c in capabilities.inputs}
    assert capabilities.observable(ObservableKind.DFF) is not None


def test_biological_networks_round_trip(tmp_path) -> None:
    project = Project()
    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", _cellpose({0: 2, 1: 1})
    )
    biological_network_ops.add_calcium_video(
        project, [Path("movie.tif")], 15.0, name="FOV 1"
    )
    syscon2_settings.set_power_lut(
        project, 1040, PowerLut.from_serializable(_lut_payload())
    )
    biological_network_ops.set_device_folder(project, "syscon_export", "/data/seq")
    network = biological_network(project)
    assert network is not None
    network.biological_network_state.preparation.update(
        {"preparation_id": "S3", "div": 17}
    )
    project.save(tmp_path / "slice.nseq", ALL)

    with zipfile.ZipFile(tmp_path / "slice.nseq") as zf:
        metadata = json.loads(zf.read("project_metadata.json"))
        manifest = json.loads(zf.read(f"networks/{network.id}/manifest.json"))
    assert [e["kind"] for e in metadata["networks"]] == ["biological_network"]
    assert manifest["state"]["preparation"] == {"preparation_id": "S3", "div": 17}
    # No flat copies for older NeuroSeq versions.
    assert "device_folders" not in metadata
    assert manifest["state"]["device_folders"] == {"syscon_export": "/data/seq"}

    loaded = Project(tmp_path / "slice.nseq")
    assert len(biological_networks(loaded)) == 1
    again = biological_network(loaded)
    assert again is not None and again.id == network.id
    assert again.biological_network_state.preparation == {
        "preparation_id": "S3",
        "div": 17,
    }
    assert biological_network_ops.biological_network_state(
        loaded
    ).cell_segmentation.stimulus_to_roi == {
        0: 2,
        1: 1,
    }
    assert [
        v["name"]
        for v in biological_network_ops.biological_network_state(loaded).calcium_videos
    ] == ["FOV 1"]
    assert set(settings_of(loaded).power_luts) == {1040}
    assert biological_network_ops.biological_network_state(loaded).device_folders == {
        "syscon_export": "/data/seq"
    }


def test_biological_networks_are_saved_without_network_definitions(tmp_path) -> None:
    project = Project()
    biological_network_ops.add_calcium_video(project, [Path("movie.tif")], 15.0)
    project.save(tmp_path / "p.nseq", SaveLoadOptions(True, False, True, True))
    loaded = Project(tmp_path / "p.nseq")
    assert len(biological_networks(loaded)) == 1
    assert (
        len(biological_network_ops.biological_network_state(loaded).calcium_videos) == 1
    )


def test_a_second_biological_network_keeps_its_own_state(tmp_path) -> None:
    project = Project()
    biological_network_ops.add_calcium_video(project, [Path("a.tif")], 30.0, name="A")
    first = biological_network(project)
    second = BiologicalNetwork(name="Network 2")
    project.add_network(second)
    project.set_active_network(second.id)
    assert biological_network_ops.biological_network_state(project).calcium_videos == []
    biological_network_ops.add_calcium_video(project, [Path("b.tif")], 30.0, name="B")
    project.set_active_network(None)
    assert [
        v["name"]
        for v in biological_network_ops.biological_network_state(project).calcium_videos
    ] == ["A"]
    project.save(tmp_path / "two.nseq", ALL)
    loaded = Project(tmp_path / "two.nseq")
    names = {
        n.name: [v["name"] for v in n.biological_network_state.calcium_videos]
        for n in biological_networks(loaded)
    }
    assert first is not None and names == {
        "Biological network": ["A"],
        "Network 2": ["B"],
    }


def test_v2_bio_archive_loads_into_one_biological_network(tmp_path) -> None:
    path = tmp_path / "bio.nseq"
    shutil.copyfile(ARCHIVES / "v2_bio_only.nseq", path)
    project = Project(path)
    networks = biological_networks(project)
    assert len(networks) == 1
    assert (
        networks[0].biological_network_state.calcium_videos
        is biological_network_ops.biological_network_state(project).calcium_videos
    )


def test_flat_biological_network_state_without_biological_networks_is_migrated(
    tmp_path,
) -> None:
    """Version-3 archives written before biological networks."""
    project = Project()
    biological_network_ops.add_calcium_video(project, [Path("movie.tif")], 30.0)
    project.save(tmp_path / "p.nseq", ALL)
    legacy = tmp_path / "legacy.nseq"
    with (
        zipfile.ZipFile(tmp_path / "p.nseq") as source,
        zipfile.ZipFile(legacy, "w") as target,
    ):
        for name in source.namelist():
            if name.startswith("networks/"):
                continue
            data = source.read(name)
            if name == "project_metadata.json":
                # The flat keys such archives kept the network state in.
                metadata = json.loads(data)
                metadata["networks"] = []
                metadata["calcium_videos"] = [
                    {"id": "v1", "name": "movie", "paths": ["movie.tif"], "fps": 30.0}
                ]
                metadata["selected_calcium_video_id"] = "v1"
                data = json.dumps(metadata).encode()
            target.writestr(name, data)
    loaded = Project(legacy)
    assert len(biological_networks(loaded)) == 1
    assert (
        len(biological_network_ops.biological_network_state(loaded).calcium_videos) == 1
    )


def _lut_payload() -> dict:
    return {"description": "test", "tuples": [[0.0, 0.0], [1.0, 40.0]]}


# --- running blocks (phase 08b) -------------------------------------------

SYSCON_DT = 0.0005208125


def _pulse_project(tmp_path) -> Project:
    segmentation = np.zeros((64, 64), np.int32)
    segmentation[5:15, 5:15] = 1
    segmentation[40:50, 40:50] = 2
    project = Project()
    biological_network_ops.set_biological_network_field(
        project,
        "cell_segmentation",
        Segmentation(
            Path("fov.png"),
            segmentation,
            np.zeros((64, 64, 3), np.uint8),
            None,
            None,
            np.array([1, 2], np.int32),
            None,
        ),
    )
    biological_network_ops.set_device_folder(
        project, "syscon_export", str(tmp_path / "exports")
    )
    values = np.zeros((800, 2), np.float32)
    values[50:90, 0] = 1
    values[400:440, 1] = 1
    project.add_stim_array(
        StimArray("pulses", StimType.Excitation, values, "a.u.", SYSCON_DT)
    )
    return project


def _handoff_run(project: Project):
    network = biological_network(project)
    assert network is not None
    project.set_active_network(network.id)
    block = project.compile_run(network.id, 800 * SYSCON_DT)
    assert block.report.ok, block.report.summary()
    return network, block, project.submit_block(block)


def test_a_handed_off_block_writes_the_seq_and_waits(tmp_path) -> None:
    from neuroseq.core.capabilities import ExecutionMode
    from neuroseq.core.runs import RunStatus
    from neuroseq.devices.syscon2.export_service import default_export_settings
    from neuroseq.devices.syscon2.export_service import export_stim_array

    project = _pulse_project(tmp_path)
    network, block, handle = _handoff_run(project)
    assert block.execution_mode == ExecutionMode.HANDOFF
    assert handle.status == RunStatus.AWAITING_IMPORT
    (pending,) = network.pending_runs()
    seq = Path(pending["seq_path"])
    assert seq.parent == tmp_path / "exports" / "Biological network"
    # The exporter is unchanged: same bytes as exporting the array directly.
    direct = export_stim_array(
        project,
        project.stim_arrays["pulses"],
        default_export_settings(project),
        tmp_path / "direct",
        seq.stem,
    )
    assert seq.read_bytes() == direct.seq_path.read_bytes()
    assert network.clock_head_s() == pytest.approx(800 * SYSCON_DT)


def test_pending_runs_survive_a_restart_and_attach_to_an_import(tmp_path) -> None:
    from neuroseq.data import Experiment
    from neuroseq.data import InputData
    from neuroseq.data import TraceData

    project = _pulse_project(tmp_path)
    network, _block, handle = _handoff_run(project)
    project.save(tmp_path / "p.nseq", ALL)
    loaded = Project(tmp_path / "p.nseq")
    again = biological_network(loaded)
    assert again is not None
    (pending,) = again.pending_runs()
    assert pending["run_id"] == handle.run_id
    trace = TraceData("dF/F", np.zeros((2, 30)), np.array([0, 1]), "dF/F", 1 / 30)
    loaded.add_experiment(Experiment("recording", 1.0, [], [trace]))
    loaded.attach_import_to_pending_run(again.id, pending["run_id"], "recording")
    group = loaded.experiments["recording"]
    assert group.network_id == again.id
    assert group.runs[-1]["execution_mode"] == "handoff"
    assert again.pending_runs() == []
    # Within one session the live handle finishes too, with the import as
    # its readout (a routine measures it), timed from the block's start and
    # not stored a second time.
    readouts: list = []
    handle.on_done(readouts.append)
    project.add_experiment(Experiment("recording", 1.0, [], [trace]))
    groups_before = set(project.experiments)
    project.attach_import_to_pending_run(network.id, handle.run_id, "recording")
    assert handle.finished
    (readout,) = readouts
    # The recording is the readout; the input recorded at hand-off moved in.
    recording = project.experiments["recording"].data
    assert readout.datasets == [d for d in recording if not isinstance(d, InputData)]
    (moved,) = [d for d in recording if isinstance(d, InputData)]
    assert moved.units == "mW" and moved.segments[0].run_id == handle.run_id
    assert project.experiments["recording"].runs[-1]["inputs"] == ["pulses"]
    assert readout.stored_group == "recording"
    assert readout.t0_s == pytest.approx(_block.request.window_s[0])
    # The session group held only the handed-off input: it is gone.
    assert set(project.experiments) == groups_before - {
        project.session_group_name(network.id)
    }


def test_sanity_problems_are_compile_issues(tmp_path) -> None:
    project = _pulse_project(tmp_path)
    project.stim_arrays["pulses"].dt = 0.001
    network = biological_network(project)
    assert network is not None
    block = project.compile_run(network.id, 0.2)
    assert not block.report.ok
    assert "syscon2_export" in {i.code for i in block.report.errors}


def _power_project(tmp_path, units: str, level: float, target_mw: float) -> Project:
    from dataclasses import replace

    from neuroseq.devices.syscon2.export_service import default_export_settings

    project = _pulse_project(tmp_path)
    stim = project.stim_arrays["pulses"]
    stim.units = units
    stim.values[stim.values > 0] = level
    settings_of(project).export_settings = replace(
        default_export_settings(project), target_power_mw=target_mw
    )
    return project


def _compile_all(project: Project):
    network = biological_network(project)
    assert network is not None
    return project.compile_run(network.id, 800 * SYSCON_DT)


def test_arrays_in_mw_are_delivered_as_fractions_of_the_target_power(tmp_path) -> None:
    block = _compile_all(_power_project(tmp_path, "mW", 15.0, target_mw=30.0))
    assert block.report.ok, block.report.summary()
    delivered = block.payload.stim
    assert delivered.units == "a.u."
    assert float(delivered.values.max()) == pytest.approx(0.5)
    assert not block.report.warnings


def test_power_above_the_target_is_reported(tmp_path) -> None:
    for units, level in (("mW", 45.0), ("a.u.", 1.5)):
        block = _compile_all(_power_project(tmp_path, units, level, target_mw=30.0))
        assert block.report.ok
        (issue,) = [i for i in block.report.warnings if i.code == "above_target_power"]
        assert "45 mW" in issue.message


def test_arrays_in_other_units_cannot_be_delivered(tmp_path) -> None:
    from neuroseq.core.compile import BlockRequest
    from neuroseq.devices.syscon2.stimulator import check_block

    project = _power_project(tmp_path, "nA", 1.0, target_mw=30.0)
    network = biological_network(project)
    assert network is not None
    request = BlockRequest(
        (project.stim_arrays["pulses"],),
        (0.0, 800 * SYSCON_DT),
        network.default_id_assignment(),
    )
    # The shared check already refuses nA; the stimulator refuses it as well,
    # since its exporter would read the values as intensities.
    assert "native_unit_mismatch" in {
        i.code for i in network.compile(request).report.errors
    }
    block, report = check_block(
        network.biological_network_state, request, project.stim_arrays["pulses"]
    )
    assert block is None
    assert "syscon2_units" in {i.code for i in report.errors}


class _FakeHost(QtCore.QObject):
    block_completed = QtCore.Signal(object, object)
    block_failed = QtCore.Signal(object, str)
    block_note = QtCore.Signal(object, str)

    def __init__(self) -> None:
        super().__init__()
        self.delivered: list = []
        #: None: the rig (SysCon2, and the acquisition when recording) is ready.
        self.rig_problem: str | None = None

    def delivery_unavailable(self, *, recording: bool) -> str | None:
        return self.rig_problem

    def deliver_exported(self, result, duration_s, *, owner, recording, settings):
        self.delivered.append((result, duration_s, owner, recording))
        return True

    def cancel(self, owner=None) -> None:
        self.delivered.clear()


def test_a_direct_block_is_recorded_into_the_session_group(tmp_path, qtbot) -> None:
    from neuroseq.data import SpikeData
    from neuroseq.data import TraceData

    project = _pulse_project(tmp_path)
    network = biological_network(project)
    assert network is not None
    host = _FakeHost()
    network.attach_host(host)
    network.set_execution_mode("direct")
    project.set_active_network(network.id)
    handle = project.submit_block(project.compile_run(network.id, 800 * SYSCON_DT))
    (_result, duration, owner, recording) = host.delivered[0]
    assert owner is handle and recording.store_data is False
    assert duration == pytest.approx(800 * SYSCON_DT)
    trace = TraceData("dF/F", np.ones((2, 12)), np.array([0, 1]), "dF/F", 1 / 30)
    spikes = SpikeData("Deconvolved spikes", np.array([1]), np.array([0.2]))
    host.block_completed.emit(
        handle, {"block_trace": trace, "block_spikes": spikes, "trace": None}
    )
    assert handle.finished and handle.readout is not None
    group = project.experiments[project.session_group_name(network.id)]
    assert group.network_id == network.id
    assert group.kinds == {"dF/F": "dff", "Deconvolved spikes": "deconvolved_spikes"}
    assert group.runs[0]["execution_mode"] == "direct"


def test_a_direct_block_needs_a_host(tmp_path) -> None:
    project = _pulse_project(tmp_path)
    network = biological_network(project)
    assert network is not None
    network.set_execution_mode("direct")
    block = project.compile_run(network.id, 800 * SYSCON_DT)
    # Preparing a direct run checks the rig: without a workspace host it
    # faults, and compile says why.
    assert network.state() == NetworkState.FAULTED
    assert "not_prepared" in {i.code for i in block.report.errors}
    assert "controls of a workspace" in block.report.summary()


def test_preparing_a_direct_run_means_the_rig_is_connected(tmp_path, qtbot) -> None:
    project = _pulse_project(tmp_path)
    network = biological_network(project)
    assert network is not None
    host = _FakeHost()
    host.rig_problem = "Connect to SysCon2 first."
    network.attach_host(host)
    network.set_execution_mode("direct")
    block = project.compile_run(network.id, 800 * SYSCON_DT)
    assert network.state() == NetworkState.FAULTED
    assert network.fault_message == "Connect to SysCon2 first."
    assert "not_prepared" in {i.code for i in block.report.errors}
    # Connecting the rig is enough: the next run prepares again.
    host.rig_problem = None
    block = project.compile_run(network.id, 800 * SYSCON_DT)
    assert network.state() == NetworkState.READY and block.report.ok


def test_a_rig_lost_after_preparing_faults_the_run_and_writes_nothing(
    tmp_path, qtbot
) -> None:
    project = _pulse_project(tmp_path)
    network = biological_network(project)
    assert network is not None
    host = _FakeHost()
    network.attach_host(host)
    network.set_execution_mode("direct")
    block = project.compile_run(network.id, 800 * SYSCON_DT)
    assert network.state() == NetworkState.READY
    host.rig_problem = "Connect to SysCon2 first."
    handle = project.submit_block(block)
    assert handle.status == RunStatus.FAILED
    assert handle.error == "Connect to SysCon2 first."
    assert network.state() == NetworkState.FAULTED and host.delivered == []


def test_hand_off_runs_need_no_rig_and_switching_mode_prepares_again(
    tmp_path,
) -> None:
    project = _pulse_project(tmp_path)
    network = biological_network(project)
    assert network is not None
    assert network.state() == NetworkState.DEFINED
    project.compile_run(network.id, 800 * SYSCON_DT)
    assert network.state() == NetworkState.READY  # hand-off: nothing to connect
    network.set_execution_mode("direct")
    assert network.state() == NetworkState.DEFINED


def test_device_leases_keep_other_tabs_out(qtbot) -> None:
    from neuroseq.device_control.workspace_connections import DeviceLease
    from neuroseq.device_control.workspace_connections import WorkspaceConnections

    devices = WorkspaceConnections()
    try:
        with qtbot.waitSignal(devices.lease_changed, timeout=1000):
            first = devices.lease("syscon2", "tab-a", "project A")
        assert isinstance(first, DeviceLease)
        nested = devices.lease("syscon2", "tab-a")
        assert isinstance(nested, DeviceLease)
        assert devices.lease("syscon2", "tab-b", "project B") == (
            "SysCon2 is busy (project A)."
        )
        first.release()
        assert devices.lease_holder("syscon2") == "tab-a"
        nested.release()
        nested.release()
        assert devices.lease_holder("syscon2") is None
        assert isinstance(devices.lease("syscon2", "tab-b"), DeviceLease)
    finally:
        devices.shutdown()


def test_the_host_fails_fast_when_another_tab_holds_syscon2(tmp_path, qtbot, mocker):
    import neuroseq.devices.syscon2.stimulation_host as host_module
    from neuroseq.devices.syscon2.export_service import SysconExportResult
    from neuroseq.devices.syscon2.export_service import SysconExportSettings
    from neuroseq.devices.syscon2.stimulation_host import SysCon2StimulationHost

    taken: list = []

    def lease(kind: str) -> object:
        if kind == "syscon2" and taken:
            return "SysCon2 is busy (project A)."
        lease = mocker.Mock()
        taken.append(lease)
        return lease

    host = SysCon2StimulationHost(
        lambda name, fn: None,
        settings_provider=lambda: SysconExportSettings(config_text=""),
        target_directory_provider=lambda: "target",
        output_dir=tmp_path,
        lease=lease,
    )
    result = SysconExportResult(
        tmp_path / "b.seq", tmp_path / "b.png", frozenset({0}), mocker.Mock()
    )
    mocker.patch.object(host_module, "export_stim_array", return_value=result)
    stim = StimArray("a", StimType.External, np.ones((10, 2)), "", 0.001)
    assert host.send_block(Project(), stim, 0, 5)
    other = SysCon2StimulationHost(
        lambda name, fn: None,
        settings_provider=lambda: SysconExportSettings(config_text=""),
        target_directory_provider=lambda: "target",
        output_dir=tmp_path,
        lease=lease,
    )
    with qtbot.waitSignal(other.block_failed, timeout=1000) as failed:
        assert not other.deliver_exported(result, 0.005)
    assert failed.args[1] == "SysCon2 is busy (project A)."
    host.cancel()
    taken[0].release.assert_called_once()


@pytest.fixture
def gui(qtbot):
    from neuroseq.project_workspace import ProjectWorkspace

    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget.close()


def test_run_hands_off_and_an_import_is_attached(
    gui, qmessagebox_calls, tmp_path, mocker
) -> None:
    from qtpy import QtWidgets

    from neuroseq.data import Experiment
    from neuroseq.data import TraceData

    project = _pulse_project(tmp_path)
    gui.update_project(project)
    network = biological_network(project)
    assert network is not None
    gui.run_controller.run_on_network(800 * SYSCON_DT, network.id)
    assert qmessagebox_calls[-1]["title"] == "Block handed off"
    (pending,) = network.pending_runs()
    trace = TraceData("dF/F", np.zeros((2, 30)), np.array([0, 1]), "dF/F", 1 / 30)
    project.add_experiment(Experiment("recording", 1.0, [], [trace]))
    labels: list = []

    def choose(_parent, _title, _text, items, *_args):
        labels.extend(items)
        return items[0], True

    mocker.patch.object(QtWidgets.QInputDialog, "getItem", side_effect=choose)
    gui._offer_pending_run_attachment("recording")
    assert labels[-1] == "Do not attach" and "Biological network: pulses" in labels[0]
    assert network.pending_runs() == []
    assert project.experiments["recording"].network_id == network.id
    assert pending["run_id"] == project.experiments["recording"].runs[-1]["run_id"]


def test_settings_of_a_missing_device_survive_saving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from neuroseq.substrates.biological_network.state import state_from_metadata
    from neuroseq.substrates.biological_network.state import state_to_metadata

    saved = {
        "syscon2_export_template_text": "PROTOCOL template",
        "preparation": {"div": 17},
    }
    from neuroseq.substrates.biological_network import roles

    available = roles.all_plugins()
    # The stimulator's plugin is missing on this computer.
    monkeypatch.setattr(
        roles,
        "all_plugins",
        lambda: tuple(d for d in available if d.kind != "syscon2"),
    )
    state = state_from_metadata(saved, keep_unclaimed=True)
    assert "syscon2" not in state.plugin_settings
    assert not state.is_empty()
    assert state_to_metadata(state) == saved
    monkeypatch.undo()
    # Back on a computer with the plugin, the device reads them again.
    restored = state_from_metadata(state_to_metadata(state), keep_unclaimed=True)
    assert "syscon2" in restored.plugin_settings
    assert restored.unclaimed_metadata == {}


def test_files_saved_as_slice_networks_still_open(tmp_path) -> None:
    """Before the rename, biological networks were saved as kind "slice"
    and their preparation id as "slice_id"."""
    project = Project()
    biological_network_ops.add_calcium_video(project, [Path("movie.tif")], 15.0)
    network = biological_network(project)
    assert network is not None
    network.biological_network_state.preparation.update({"preparation_id": "S3"})
    project.save(tmp_path / "new.nseq", ALL)
    old = tmp_path / "old.nseq"
    with (
        zipfile.ZipFile(tmp_path / "new.nseq") as src,
        zipfile.ZipFile(old, "w") as dst,
    ):
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename.endswith(".json"):
                text = data.decode()
                text = text.replace('"biological_network"', '"slice"')
                text = text.replace('"preparation_id"', '"slice_id"')
                data = text.encode()
            dst.writestr(item, data)

    loaded = Project(old)
    again = biological_network(loaded)
    assert again is not None and again.id == network.id
    assert again.substrate == "biological_network"
    assert again.biological_network_state.preparation == {"preparation_id": "S3"}
    loaded.save(tmp_path / "resaved.nseq", ALL)
    with zipfile.ZipFile(tmp_path / "resaved.nseq") as zf:
        metadata = json.loads(zf.read("project_metadata.json"))
    assert [e["kind"] for e in metadata["networks"]] == ["biological_network"]


@pytest.fixture
def default_plugins():
    from neuroseq.substrates.biological_network import roles

    yield roles.set_default_plugins
    roles.set_default_plugins({})


def test_a_new_network_fills_its_four_roles(tmp_path, default_plugins) -> None:
    project = Project()
    network = project.new_network("biological_network")
    assert isinstance(network, BiologicalNetwork)
    keys = {role: network.plugin_key(role) for role in ROLES}
    assert keys == {
        "stimulator": "syscon2",
        "imager": "scanimage",
        "segmenter": "cellpose",
        "trace_extractor": "suite2p",
    }
    assert network.segmenter().kind == "cellpose"
    assert network.trace_extractor().kind == "suite2p"

    # Settings choose the defaults; "" leaves a role empty.
    default_plugins({"stimulator": ""})
    observer = project.new_network("biological_network", name="Observer")
    assert observer.stimulator() is None  # type: ignore[attr-defined]
    assert observer.why_unavailable("stimulator") == "No stimulator is chosen."  # type: ignore[attr-defined]
    assert observer.imager().kind == "scanimage"  # type: ignore[attr-defined]

    project.save(tmp_path / "roles.nseq", ALL)
    default_plugins({})
    loaded = Project(tmp_path / "roles.nseq")
    again = loaded.networks[observer.id]
    # Chosen roles are saved: changing the defaults later changes nothing.
    assert again.plugin_key("stimulator") == ""  # type: ignore[attr-defined]
    assert loaded.networks[network.id].plugin_key("segmenter") == "cellpose"  # type: ignore[attr-defined]


def test_scripts_choose_the_plugins_when_creating_a_network() -> None:
    from neuroseq.core.substrates import substrate

    adapter = substrate("biological_network")
    assert adapter is not None
    network = adapter.create(
        {"roles": {"stimulator": "", "segmenter": "cellpose"}}, name="Scripted"
    )
    assert isinstance(network, BiologicalNetwork)
    assert network.plugin_key("stimulator") == ""
    assert network.plugin_key("segmenter") == "cellpose"
    network.set_plugin("trace_extractor", "")
    assert network.trace_extractor() is None
    with pytest.raises(ValueError):
        network.set_plugin("microscope", "x")


def test_networks_saved_before_the_roles_take_the_defaults() -> None:
    from neuroseq.substrates.biological_network.state import state_from_metadata

    old = state_from_metadata({"stimulator": "syscon2", "imager": ""}, saved=True)
    network = BiologicalNetwork(old)
    assert network.plugin_key("stimulator") == "syscon2"
    # "" used to mean "the first imager": the default now, not none.
    assert network.plugin_key("imager") == "scanimage"
    assert network.plugin_key("segmenter") == "cellpose"


def test_what_a_network_can_do_follows_from_its_roles() -> None:
    from neuroseq.core.capabilities import ExecutionMode
    from neuroseq.stimulation.dynamic_input.active_network import rheobase_requires

    network = BiologicalNetwork(name="Full")
    full = network.capabilities()
    assert full.execution_modes == {ExecutionMode.DIRECT, ExecutionMode.HANDOFF}
    assert full.inputs[0].native_unit == "mW" and full.inputs[0].min_pulse_s == 0.0166
    assert {o.kind for o in full.observables} == {
        ObservableKind.DFF,
        ObservableKind.DECONVOLVED_SPIKES,
    }
    assert any("Stimulator: SysCon2" in note for note in full.notes)

    # No trace extractor: ΔF/F still, but no deconvolved spikes.
    network.set_plugin("trace_extractor", "")
    assert {o.kind for o in network.capabilities().observables} == {ObservableKind.DFF}
    # No imager: hand-off only, and no ΔF/F until videos are imported.
    network.set_plugin("imager", "")
    caps = network.capabilities()
    assert caps.execution_modes == {ExecutionMode.HANDOFF}
    assert caps.observables == ()
    network.biological_network_state.calcium_videos.append(
        {"id": "v", "name": "rec", "paths": ["/a.tif"], "fps": 30}
    )
    assert [o.kind for o in network.capabilities().observables] == [ObservableKind.DFF]
    # No stimulator: the network only observes; routines refuse it.
    network.set_plugin("stimulator", "")
    observer = network.capabilities()
    assert not observer.controllable and observer.inputs == ()
    assert observer.execution_modes == {ExecutionMode.NONE}
    assert "No stimulator is chosen." in observer.notes
    assert rheobase_requires(network) is not None


def test_a_direct_run_without_an_imager_is_refused(tmp_path) -> None:
    project = _pulse_project(tmp_path)
    network = biological_network(project)
    assert network is not None
    network.set_plugin("imager", "")
    network.set_execution_mode(DIRECT)
    block = project.compile_run(network.id, 800 * SYSCON_DT)
    # Preparing the direct run finds no imager; compile says why.
    assert any(issue.code == "not_prepared" for issue in block.report.issues)
    assert "No imager is chosen." in block.report.summary()


def test_networks_attached_from_old_files_save_their_roles(default_plugins) -> None:
    archive = Path(__file__).parent / "data" / "archives" / "v2_bio_only.nseq"
    project = Project(archive)
    network = biological_network(project)
    assert network is not None
    state = network.biological_network_state
    assert [getattr(state, role) for role in ROLES] == [
        "syscon2",
        "scanimage",
        "cellpose",
        "suite2p",
    ]
    # Later defaults do not change it, and its roles are saved.
    default_plugins({"segmenter": ""})
    assert network.plugin_key("segmenter") == "cellpose"
    from neuroseq.substrates.biological_network.state import state_to_metadata

    assert state_to_metadata(state)["roles"]["segmenter"] == "cellpose"


def test_networks_saved_before_the_roles_keep_the_first_plugins(
    default_plugins,
) -> None:
    from neuroseq.substrates.biological_network.state import state_from_metadata

    # The user's defaults are for new networks; an old network used the
    # first device of each role.
    default_plugins({"stimulator": "", "segmenter": ""})
    network = BiologicalNetwork(state_from_metadata({"imager": ""}, saved=True))
    assert network.plugin_key("stimulator") == "syscon2"
    assert network.plugin_key("segmenter") == "cellpose"


def test_direct_runs_extract_only_with_the_networks_own_extractor() -> None:
    network = BiologicalNetwork(name="N")
    network.biological_network_state.direct_options["extraction"] = "suite2p"
    assert network.direct_options()["extraction"] == "suite2p"
    network.set_plugin("trace_extractor", "")
    assert network.direct_options()["extraction"] == "roi_average"


class _MinimalStimulator(BaseDeviceAdapter):
    """Fills the stimulator role with the required members only."""

    kind = "minimal"
    display_name = "Minimal stimulator"
    roles = frozenset({"stimulator"})

    def check_block(self, state, request, stim):
        from neuroseq.core.compile import CompileReport

        return {"label": request.label, "stim": stim, "window_s": request.window_s}, (
            CompileReport(())
        )

    def write_block(self, state, block, network_name, name):
        return name


def test_a_stimulator_with_only_the_required_members_hands_off(tmp_path) -> None:
    from types import SimpleNamespace

    from neuroseq.core.devices import REGISTRY as DEVICES

    DEVICES._discover()
    DEVICES.register(_MinimalStimulator())
    try:
        project = _pulse_project(tmp_path)
        network = biological_network(project)
        assert network is not None
        network.set_plugin("stimulator", "minimal")
        payload = SimpleNamespace(
            label="b", stim=SimpleNamespace(name="pulses"), window_s=(0.0, 0.1)
        )
        handle = network._hand_off(payload, "written", "hash")
        message = handle.progress_message or ""
        assert message.startswith("Block written by Minimal stimulator")
        assert network.biological_network_state.pending_runs[0]["seq_path"] == ""
    finally:
        DEVICES._registry.pop("minimal", None)


def test_a_reopened_project_without_biological_networks_keeps_the_defaults(
    tmp_path, default_plugins
) -> None:
    Project().save(tmp_path / "empty.nseq", ALL)
    default_plugins({"segmenter": ""})
    project = Project(tmp_path / "empty.nseq")
    biological_network_ops.add_calcium_video(project, [Path("movie.tif")], 15.0)
    network = biological_network(project)
    assert network is not None
    assert network.plugin_key("segmenter") == ""  # the user's default


def test_an_unloadable_biological_network_is_not_duplicated(
    tmp_path, monkeypatch
) -> None:
    from neuroseq.core.substrates import substrate
    from neuroseq.core.unavailable import UnavailableNetwork

    project = Project()
    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", _cellpose({0: 2, 1: 1})
    )
    project.save(tmp_path / "seg.nseq", ALL)
    adapter = substrate("biological_network")

    def broken(*args, **kwargs):
        raise RuntimeError("a plugin's saved keys are corrupt")

    monkeypatch.setattr(adapter, "from_archive", broken)
    loaded = Project(tmp_path / "seg.nseq")
    assert len(loaded.networks) == 1
    assert isinstance(next(iter(loaded.networks.values())), UnavailableNetwork)


def test_the_clock_is_saved_as_clock_head_s_and_read_from_older_files() -> None:
    from neuroseq.substrates.biological_network.state import state_from_metadata
    from neuroseq.substrates.biological_network.state import state_to_metadata

    state = BiologicalNetworkState(clock_head_s=2.5)
    saved = state_to_metadata(state)
    assert saved["clock_head_s"] == 2.5 and "clock_s" not in saved
    assert state_from_metadata(saved).clock_head_s == 2.5
    # Saved as "clock_s" before the rename; not taken for a device's key.
    old = state_from_metadata({"clock_s": 1.5}, keep_unclaimed=True, saved=True)
    assert old.clock_head_s == 1.5
    assert "clock_s" not in state_to_metadata(old)
