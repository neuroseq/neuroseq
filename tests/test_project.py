from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from neuroseq.data import Experiment
from neuroseq.data import SpikeData
from neuroseq.data import TraceData
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.segmentation import Segmentation
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.python_model.adapter import add_python_model_network
from neuroseq.substrates.python_model.adapter import python_model_network


def _make_experiment(
    name="test_experiment", n_neurons=12, n_timestamps=37, dt=0.1
) -> Experiment:
    trace_data = TraceData(
        name="test_trace",
        traces=np.random.rand(n_neurons, n_timestamps).astype(np.float32),
        indices=np.arange(0, n_neurons, dtype=np.uint32),
        units="mV",
        dt=dt,
    )
    spike_data = SpikeData(
        name="test_spike",
        spike_indices=np.array([1, 4, 5]),
        spike_times=np.array([0.1, 0.6, 0.99]),
    )
    return Experiment(name, n_timestamps * dt, [], [trace_data, spike_data])


def test_add_experimental_data_overwrite_raises_error() -> None:
    project = Project()
    project.add_experiment(_make_experiment())

    assert len(project.experiments) == 1
    assert "test_experiment" in project.experiments
    assert isinstance(project.experiments["test_experiment"].data[0], TraceData)
    assert project.experiments["test_experiment"].data[0].traces.shape == (12, 37)
    assert isinstance(project.experiments["test_experiment"].data[1], SpikeData)
    assert project.experiments["test_experiment"].data[1].spike_indices.shape == (3,)
    assert project.experiments["test_experiment"].data[1].spike_times.shape == (3,)
    assert project.max_time_secs == pytest.approx(3.7, abs=0.01)
    assert project.max_neurons == 12

    with pytest.raises(ValueError):
        project.add_experiment(_make_experiment())

    assert len(project.experiments) == 1
    assert "test_experiment" in project.experiments
    assert isinstance(project.experiments["test_experiment"].data[0], TraceData)
    assert project.experiments["test_experiment"].data[0].traces.shape == (12, 37)
    assert isinstance(project.experiments["test_experiment"].data[1], SpikeData)
    assert project.experiments["test_experiment"].data[1].spike_indices.shape == (3,)
    assert project.experiments["test_experiment"].data[1].spike_times.shape == (3,)
    assert project.max_time_secs == pytest.approx(3.7, abs=0.01)


def test_append_experimental_data() -> None:
    project = Project()
    project.add_experiment(_make_experiment())

    assert len(project.experiments) == 1
    assert "test_experiment" in project.experiments
    assert isinstance(project.experiments["test_experiment"].data[0], TraceData)
    assert project.experiments["test_experiment"].data[0].traces.shape == (12, 37)
    assert isinstance(project.experiments["test_experiment"].data[1], SpikeData)
    assert project.experiments["test_experiment"].data[1].spike_indices.shape == (3,)
    assert project.experiments["test_experiment"].data[1].spike_times.shape == (3,)
    assert project.max_time_secs == pytest.approx(3.7, abs=0.01)

    # append to end
    project.append_experimental_data(
        "test_experiment", 3.7, _make_experiment().data, 3.7
    )
    assert len(project.experiments) == 1
    assert "test_experiment" in project.experiments
    assert isinstance(project.experiments["test_experiment"].data[0], TraceData)
    assert project.experiments["test_experiment"].data[0].traces.shape == (12, 74)
    assert isinstance(project.experiments["test_experiment"].data[1], SpikeData)
    assert project.experiments["test_experiment"].data[1].spike_indices.shape == (6,)
    assert project.experiments["test_experiment"].data[1].spike_times.shape == (6,)
    assert project.max_time_secs == pytest.approx(7.4, abs=0.01)

    # append to end
    project.append_experimental_data(
        "test_experiment", 3.7, _make_experiment().data, 7.4
    )
    assert len(project.experiments) == 1
    assert "test_experiment" in project.experiments
    assert isinstance(project.experiments["test_experiment"].data[0], TraceData)
    assert project.experiments["test_experiment"].data[0].traces.shape == (12, 111)
    assert isinstance(project.experiments["test_experiment"].data[1], SpikeData)
    assert project.experiments["test_experiment"].data[1].spike_indices.shape == (9,)
    assert project.experiments["test_experiment"].data[1].spike_times.shape == (9,)
    assert project.max_time_secs == pytest.approx(11.1, abs=0.01)

    # append at t=0: overwrites existing data with the same data -> no change in shapes of data arrays
    project.append_experimental_data(
        "test_experiment", 3.7, _make_experiment().data, 0.0
    )
    assert len(project.experiments) == 1
    assert "test_experiment" in project.experiments
    assert isinstance(project.experiments["test_experiment"].data[0], TraceData)
    assert project.experiments["test_experiment"].data[0].traces.shape == (12, 111)
    assert isinstance(project.experiments["test_experiment"].data[1], SpikeData)
    assert project.experiments["test_experiment"].data[1].spike_indices.shape == (9,)
    assert project.experiments["test_experiment"].data[1].spike_times.shape == (9,)
    assert project.max_time_secs == pytest.approx(11.1, abs=0.01)

    # overwrite from first timepoint at 3.7 with zeros for the trace data
    new_data = _make_experiment(
        "test_experiment", n_neurons=12, n_timestamps=37, dt=0.1
    )
    assert isinstance(new_data.data[0], TraceData)
    new_data.data[0].traces[:] = 0.0
    project.append_experimental_data(
        "test_experiment", new_data.duration, new_data.data, time_offset_seconds=3.7
    )
    # the overall duration and shape of data should be unchanged
    assert len(project.experiments) == 1
    assert "test_experiment" in project.experiments
    assert project.experiments["test_experiment"].duration == pytest.approx(
        11.1, abs=0.01
    )
    assert isinstance(project.experiments["test_experiment"].data[0], TraceData)
    assert project.experiments["test_experiment"].data[0].traces.shape == (12, 111)
    assert isinstance(project.experiments["test_experiment"].data[1], SpikeData)
    assert project.experiments["test_experiment"].data[1].spike_indices.shape == (9,)
    assert project.experiments["test_experiment"].data[1].spike_times.shape == (9,)
    assert project.max_time_secs == pytest.approx(11.1, abs=0.01)
    assert np.allclose(
        project.experiments["test_experiment"].timepoints, [0.0, 3.7, 7.4, 11.1]
    )

    # but there should now be zeros in the trace data from 3.7s to 7.4s
    start_idx = int(3.7 / 0.1)
    end_idx = int(7.4 / 0.1)
    assert np.allclose(
        project.experiments["test_experiment"].data[0].traces[:, start_idx:end_idx],
        0.0,
    )


def test_append_experimental_data_disjoint_spikes_are_additive() -> None:
    project = Project()
    existing_ids = np.array([0, 1], dtype=np.uint32)
    totally_disjoint_ids = np.array([4, 77], dtype=np.uint32)

    existing = _make_experiment(n_neurons=2, n_timestamps=10, dt=0.1)
    assert isinstance(existing.data[0], TraceData)
    assert isinstance(existing.data[1], SpikeData)
    existing.data[0].indices = existing_ids
    existing.data[1].spike_indices = existing_ids
    existing.data[1].spike_times = np.array([0.1, 0.6], dtype=np.float32)
    project.add_experiment(existing)

    disjoint = _make_experiment(n_neurons=2, n_timestamps=10, dt=0.1)
    assert isinstance(disjoint.data[0], TraceData)
    assert isinstance(disjoint.data[1], SpikeData)
    disjoint.data[0].indices = totally_disjoint_ids
    disjoint.data[1].spike_indices = totally_disjoint_ids
    disjoint.data[1].spike_times = np.array([0.2, 0.4], dtype=np.float32)

    project.append_experimental_data(
        "test_experiment", disjoint.duration, disjoint.data, 0.0
    )

    trace = project.experiments["test_experiment"].data[0]
    spikes = project.experiments["test_experiment"].data[1]
    assert isinstance(trace, TraceData)
    assert isinstance(spikes, SpikeData)
    assert trace.traces.shape[0] == 4
    assert set(map(int, trace.indices)) == {0, 1, 4, 77}
    assert len(spikes.spike_indices) == 4
    assert set(map(int, spikes.spike_indices)) == {0, 1, 4, 77}


def test_add_experimental_data_append_invalid() -> None:
    project = Project()
    project.add_experiment(_make_experiment(n_neurons=6, dt=0.2))
    issue = project.issues_with_appending_experimental_data(
        "test_experiment",
        _make_experiment(n_neurons=7, dt=0.2).data,
    )
    assert issue == ""
    issue = project.issues_with_appending_experimental_data(
        "test_experiment",
        _make_experiment(n_neurons=6, dt=0.15).data,
    )
    assert "dt" in issue


# split trace and spike assertions for partial overlap behavior.
def test_append_experimental_data_partial_overlap_traces_replaces_and_adds() -> None:
    project = Project()
    existing_ids = np.array([0, 1], dtype=np.uint32)
    partially_overlapping_ids = np.array([0, 10], dtype=np.uint32)

    existing = _make_experiment(n_neurons=2, n_timestamps=10, dt=0.1)
    assert isinstance(existing.data[0], TraceData)
    assert isinstance(existing.data[1], SpikeData)
    existing.data[0].indices = existing_ids
    existing.data[0].traces = np.array([[1.0] * 10, [2.0] * 10], dtype=np.float32)
    existing.data[1].spike_indices = np.array([0, 1, 1], dtype=np.uint32)
    existing.data[1].spike_times = np.array([0.1, 0.4, 0.8], dtype=np.float32)
    project.add_experiment(existing)

    incoming = _make_experiment(n_neurons=2, n_timestamps=10, dt=0.1)
    assert isinstance(incoming.data[0], TraceData)
    assert isinstance(incoming.data[1], SpikeData)
    incoming.data[0].indices = partially_overlapping_ids
    incoming.data[0].traces = np.array([[9.0] * 10, [8.0] * 10], dtype=np.float32)
    incoming.data[1].spike_indices = partially_overlapping_ids
    incoming.data[1].spike_times = np.array([0.2, 0.3], dtype=np.float32)

    project.append_experimental_data(
        "test_experiment", incoming.duration, incoming.data, 0.0
    )

    trace = project.experiments["test_experiment"].data[0]
    assert isinstance(trace, TraceData)
    row_of = {int(neuron): i for i, neuron in enumerate(trace.indices)}
    assert set(map(int, trace.indices)) == {0, 1, 10}
    assert trace.traces.shape[0] == 3
    assert np.all(trace.traces[row_of[0], :] == 9.0)
    assert np.all(trace.traces[row_of[1], :] == 2.0)
    assert np.all(trace.traces[row_of[10], :] == 8.0)


# split trace and spike assertions for partial overlap behavior.
def test_append_experimental_data_partial_overlap_spikes_replaces_and_adds() -> None:
    project = Project()
    existing_ids = np.array([0, 1], dtype=np.uint32)
    partially_overlapping_ids = np.array([0, 10], dtype=np.uint32)

    existing = _make_experiment(n_neurons=2, n_timestamps=10, dt=0.1)
    assert isinstance(existing.data[0], TraceData)
    assert isinstance(existing.data[1], SpikeData)
    existing.data[0].indices = existing_ids
    existing.data[1].spike_indices = existing_ids
    existing.data[1].spike_times = np.array([0.1, 0.8], dtype=np.float32)
    project.add_experiment(existing)

    incoming = _make_experiment(n_neurons=2, n_timestamps=10, dt=0.1)
    assert isinstance(incoming.data[0], TraceData)
    assert isinstance(incoming.data[1], SpikeData)
    incoming.data[0].indices = partially_overlapping_ids
    incoming.data[1].spike_indices = partially_overlapping_ids
    incoming.data[1].spike_times = np.array([0.2, 0.3], dtype=np.float32)

    project.append_experimental_data(
        "test_experiment", incoming.duration, incoming.data, 0.0
    )

    spikes = project.experiments["test_experiment"].data[1]
    assert isinstance(spikes, SpikeData)
    assert set(map(int, spikes.spike_indices)) == {0, 1, 10}
    assert len(spikes.spike_indices) == 3
    assert np.sum(spikes.spike_indices == 1) == 1


def test_append_experimental_data_disjoint_neurons_with_offset_raises() -> None:
    project = Project()
    project.add_experiment(_make_experiment(n_neurons=6, dt=0.2))
    disjoint_data = _make_experiment(n_neurons=6, dt=0.2).data
    assert isinstance(disjoint_data[0], TraceData)
    assert isinstance(disjoint_data[1], SpikeData)
    disjoint_data[0].indices = disjoint_data[0].indices + 100
    disjoint_data[1].spike_indices = disjoint_data[1].spike_indices + 100
    with pytest.raises(ValueError) as excinfo:
        project.append_experimental_data("test_experiment", 7.4, disjoint_data, 0.2)
    assert "non-overlapping neuron IDs" in str(excinfo.value)
    trace_data = project.experiments["test_experiment"].data[0]
    assert isinstance(
        trace_data, TraceData
    )  # sanity check, and before we have pre-commit typing errors.
    assert trace_data.traces.shape == (6, 37)
    assert np.array_equal(
        trace_data.indices,
        np.arange(6, dtype=np.uint32),
    )


def test_trim_would_delete_negative_or_cancelling_values() -> None:
    project = Project()
    values = np.zeros((10, 2))
    values[8, 0] = -1.0
    values[9, :] = [1.0, -1.0]
    project.stim_arrays["stim"] = StimArray(
        "stim", StimType.Excitation, values, "mS", dt=0.001
    )
    assert project.trim_stim_array_would_delete_data(0.009) is True
    project.stim_arrays["stim"].values[9, :] = 0
    assert project.trim_stim_array_would_delete_data(0.008) is True


def test_protocol_duration_seconds_uses_longest_stim() -> None:
    project = Project()
    assert project.protocol_duration_seconds() == pytest.approx(0.0)
    project.add_stim_array(
        StimArray("a", StimType.Excitation, np.zeros((1000, 2)), "mV", dt=0.001)
    )
    project.add_stim_array(
        StimArray("b", StimType.Excitation, np.zeros((3000, 2)), "mV", dt=0.001)
    )
    assert project.protocol_duration_seconds() == pytest.approx(3.0)
    assert project.protocol_duration_seconds(["a"]) == pytest.approx(1.0)


def test_stim_array_properties() -> None:
    arr = np.random.rand(1000, 30)
    project = Project()
    project.add_stim_array(StimArray("stim", StimType.Excitation, arr, "mS", dt=0.001))
    assert project.stim_arrays["stim"].values.shape == (1000, 30)
    project.update_stim_array_properties(
        "stim", units="nS", dt=0.001, n_neurons=25, stim_type=StimType.Inhibition
    )
    updated_stim_array = project.stim_arrays["stim"]
    assert updated_stim_array.units == "nS"
    assert updated_stim_array.dt == pytest.approx(0.001)
    assert updated_stim_array.values.shape == (1000, 25)
    assert updated_stim_array.stim_type == StimType.Inhibition
    project.update_stim_array_properties(
        "stim", units="nS", dt=0.001, n_neurons=44, stim_type=StimType.External
    )
    updated_stim_array = project.stim_arrays["stim"]
    assert updated_stim_array.units == "nS"
    assert updated_stim_array.dt == pytest.approx(0.001)
    assert updated_stim_array.values.shape == (1000, 44)
    assert updated_stim_array.stim_type == StimType.External


def test_update_stim_array_properties_remaps_existing_stim_array() -> None:
    project = Project()
    values = np.array([[1.0], [0.0], [0.0], [0.0], [0.0]], dtype=np.float32)
    project.add_stim_array(
        StimArray("stim", StimType.Excitation, values, "nS", dt=0.001)
    )

    project.update_stim_array_properties(
        "stim", n_neurons=1, stim_type=StimType.Excitation, units="nS", dt=0.002
    )

    updated_stim_array = project.stim_arrays["stim"]
    assert updated_stim_array.dt == pytest.approx(0.002)
    assert updated_stim_array.values.shape == (3, 1)
    assert np.array_equal(updated_stim_array.values[:, 0], np.array([1.0, 0.0, 0.0]))
    assert project.max_time_secs == pytest.approx(0.006)


def test_add_stim_array_coerces_1d_values_to_2d() -> None:
    project = Project()
    values = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    project.add_stim_array(
        StimArray("stim", StimType.Inhibition, values, "nS", dt=0.001)
    )

    updated_stim_array = project.stim_arrays["stim"]
    assert updated_stim_array.dt == pytest.approx(0.001)
    assert updated_stim_array.values.shape == (5, 1)
    assert np.array_equal(updated_stim_array.values[:, 0], values)
    assert project.max_time_secs == pytest.approx(0.005)
    assert project.max_neurons == 1


def test_save_load_project_preserves_mixed_stim_dt(tmp_path: Path) -> None:
    project = Project()
    project.add_stim_array(
        StimArray(
            "stim_a",
            StimType.Excitation,
            np.zeros((10, 2), dtype=np.float32),
            "nS",
            0.001,
        )
    )
    project.add_stim_array(
        StimArray(
            "stim_b",
            StimType.Inhibition,
            np.zeros((12, 3), dtype=np.float32),
            "nS",
            0.0005208125,
        )
    )
    tmp_file = tmp_path / "project_with_mixed_stim_dt.nseq"

    project.save(tmp_file, SaveLoadOptions(True, True, False, False))

    reconstructed_project = Project(tmp_file)
    assert reconstructed_project.stim_arrays["stim_a"].dt == pytest.approx(0.001)
    assert reconstructed_project.stim_arrays["stim_b"].dt == pytest.approx(0.0005208125)
    assert reconstructed_project.max_time_secs == pytest.approx(0.01)


def test_update_limits_with_mixed_stim_dt() -> None:
    project = Project()
    project.stim_arrays = {
        "stim_a": StimArray(
            "stim_a",
            StimType.Excitation,
            np.zeros((10, 2), dtype=np.float32),
            "nS",
            0.001,
        ),
        "stim_b": StimArray(
            "stim_b",
            StimType.Excitation,
            np.zeros((10, 2), dtype=np.float32),
            "nS",
            0.002,
        ),
    }

    project.update_limits()

    assert project.max_time_secs == pytest.approx(0.02)
    assert project.max_neurons == 2


def _cellpose_data_with_mapping(
    mapping: dict[int, int] | None,
) -> Segmentation:
    return Segmentation(
        image_path=Path("dummy.png"),
        label_image=np.zeros((2, 2), dtype=np.int32),
        overlay_image=np.zeros((2, 2, 3), dtype=np.uint8),
        trace_data=None,
        spike_data=None,
        stimulus_to_roi=mapping,
    )


def test_stim_array_rename() -> None:
    arr = np.random.rand(1000, 30)
    project = Project()
    project.stim_arrays["stim"] = StimArray(
        "stim", StimType.Excitation, arr, "mS", dt=0.001
    )
    project.rename_stim_array("stim", "stim2")
    assert len(project.stim_arrays) == 1
    assert "stim" not in project.stim_arrays
    updated_stim_array = project.stim_arrays["stim2"]
    assert updated_stim_array.units == "mS"
    assert updated_stim_array.dt == pytest.approx(0.001)
    assert updated_stim_array.values.shape == (1000, 30)
    assert updated_stim_array.stim_type == StimType.Excitation
    project.delete_stim_array("stim2")
    assert "stim2" not in project.stim_arrays
    assert len(project.stim_arrays) == 0


@pytest.mark.parametrize("legacy_metadata", [False, True])
def test_save_load_preserves_independent_dataset_timing(
    tmp_path: Path, legacy_metadata: bool
) -> None:
    project = Project()
    for name, dt in (("fast", 0.0005), ("slow", 0.002)):
        project.add_stim_array(
            StimArray(
                name,
                StimType.External,
                np.arange(8, dtype=np.float32).reshape(8, 1),
                "pA",
                dt,
            )
        )
    trace = TraceData("calcium", np.array([[1, 2, 3]]), np.array([0]), "units", 1 / 30)
    project.add_experiment(Experiment("exp", 0.1, [], [trace]))
    filepath = tmp_path / "mixed.nseq"
    project.save(filepath, SaveLoadOptions(True, True, True, True))
    with zipfile.ZipFile(filepath) as archive:
        metadata = json.loads(archive.read("project_metadata.json"))
        assert "dt" not in metadata
        if legacy_metadata:
            metadata["dt"] = 0.01
            legacy_path = tmp_path / "legacy.nseq"
            with zipfile.ZipFile(legacy_path, "w") as legacy:
                for item in archive.infolist():
                    payload = (
                        json.dumps(metadata).encode()
                        if item.filename == "project_metadata.json"
                        else archive.read(item.filename)
                    )
                    legacy.writestr(item, payload)
    loaded = Project(legacy_path if legacy_metadata else filepath)
    assert not hasattr(loaded, "dt")
    for name, original in project.stim_arrays.items():
        assert loaded.stim_arrays[name].dt == original.dt
        np.testing.assert_array_equal(loaded.stim_arrays[name].values, original.values)
    loaded_trace = loaded.experiments["exp"].data[0]
    assert isinstance(loaded_trace, TraceData)
    assert loaded_trace.dt == trace.dt
    np.testing.assert_array_equal(loaded_trace.traces, trace.traces)


def test_load_without_metadata_preserves_stim_dt(tmp_path: Path) -> None:
    """Loading an archive without project metadata preserves per-array timing."""
    import zipfile as _zf

    project = Project()
    project.add_stim_array(
        StimArray(
            "s", StimType.External, np.zeros((4, 1), dtype=np.float32), "pA", 0.0005
        )
    )
    filepath = tmp_path / "old.nseq"
    project.save(filepath, SaveLoadOptions(True, True, True, True))

    # strip the project_metadata.json from the archive to simulate an old file

    stripped = tmp_path / "old_stripped.nseq"
    with _zf.ZipFile(filepath, "r") as src, _zf.ZipFile(stripped, "w") as dst:
        for item in src.infolist():
            if item.filename != "project_metadata.json":
                dst.writestr(item, src.read(item.filename))

    loaded = Project(stripped)
    assert loaded.stim_arrays["s"].dt == pytest.approx(0.0005)
    assert not hasattr(loaded, "dt")


def _cellpose_result_with_mapping(
    mapping: dict[int, int] | None,
) -> Segmentation:
    return Segmentation(
        image_path=Path("cellpose.png"),
        label_image=np.zeros((4, 4), dtype=np.int32),
        overlay_image=np.zeros((4, 4, 3), dtype=np.uint8),
        trace_data=None,
        spike_data=None,
        stimulus_to_roi=mapping,
    )


def test_block_data_of_a_run_is_collected_in_one_group():
    """Each block of a routine run lands in one group at its own time."""
    project = Project()
    for offset, spike_time in ((0.0, 0.05), (0.3, 0.1)):
        spikes = SpikeData("chip spikes", np.array([1]), np.array([spike_time]))
        trace = TraceData(
            "v", np.full((1, 10), offset + 1.0), np.array([1]), "a.u.", 0.01
        )
        project.place_block_data("Run", [spikes, trace], offset, 0.2)
    experiment = project.experiments["Run"]
    assert experiment.duration == pytest.approx(0.5)
    spikes = next(d for d in experiment.data if isinstance(d, SpikeData))
    np.testing.assert_allclose(spikes.spike_times, [0.05, 0.4])
    trace = next(d for d in experiment.data if isinstance(d, TraceData))
    # 10 samples, a gap held at the last value, then the second block at 0.3 s.
    assert trace.traces.shape == (1, 40)
    np.testing.assert_allclose(trace.traces[0, 10:30], 1.0)
    np.testing.assert_allclose(trace.traces[0, 30:], 1.3)
    project.history.undo()
    spikes = next(
        d for d in project.experiments["Run"].data if isinstance(d, SpikeData)
    )
    np.testing.assert_allclose(spikes.spike_times, [0.05])
    project.history.undo()
    assert "Run" not in project.experiments


def test_block_trace_is_resampled_to_the_groups_interval():
    project = Project()
    first = TraceData("v", np.zeros((1, 10)), np.array([0]), "a.u.", 0.01)
    project.place_block_data("Run", [first], 0.0, 0.1)
    second = TraceData(
        "v", np.linspace(0, 1, 21)[None, :], np.array([0]), "a.u.", 0.005
    )
    project.place_block_data("Run", [second], 0.1, 0.1)
    trace = project.experiments["Run"].data[0]
    assert trace.dt == 0.01
    np.testing.assert_allclose(trace.traces[0, 10:], np.linspace(0, 1, 11), atol=1e-6)
    other = TraceData("v", np.zeros((1, 5)), np.array([3]), "a.u.", 0.01)
    with pytest.raises(ValueError, match="other neurons"):
        project.place_block_data("Run", [other], 0.2, 0.05)


def test_placed_spikes_keep_their_cellpose_ids():
    project = Project()
    project.place_block_data(
        "Run",
        [SpikeData("s", np.array([0, 1]), np.array([0.3, 0.1]), np.array([5, 6]))],
        0.0,
        1.0,
    )
    project.place_block_data(
        "Run",
        [SpikeData("s", np.array([2]), np.array([0.05]), np.array([7]))],
        0.1,
        1.0,
    )
    spikes = project.experiments["Run"].data[0]
    np.testing.assert_allclose(spikes.spike_times, [0.1, 0.15, 0.3])
    np.testing.assert_array_equal(spikes.spike_indices, [1, 2, 0])
    np.testing.assert_array_equal(spikes.raw_roi_ids, [6, 7, 5])
    project.place_block_data(
        "Run", [SpikeData("s", np.array([3]), np.array([0.0]))], 2.0, 1.0
    )
    assert project.experiments["Run"].data[0].raw_roi_ids is None


def test_placed_block_can_replace_spikes_in_its_span():
    """A recording's tail running into the next block is replaced by that block."""
    project = Project()
    project.place_block_data(
        "Run",
        [SpikeData("s", np.array([0, 1]), np.array([0.2, 1.5]), np.array([5, 6]))],
        0.0,
        2.0,
    )
    project.place_block_data(
        "Run",
        [SpikeData("s", np.array([2]), np.array([0.1]), np.array([7]))],
        1.0,
        2.0,
        replace_spikes=True,
    )
    spikes = project.experiments["Run"].data[0]
    np.testing.assert_allclose(spikes.spike_times, [0.2, 1.1])
    np.testing.assert_array_equal(spikes.spike_indices, [0, 2])
    np.testing.assert_array_equal(spikes.raw_roi_ids, [5, 7])


def test_empty_block_trace_is_skipped():
    project = Project()
    empty = TraceData("v", np.zeros((1, 0)), np.array([0]), "a.u.", 0.01)
    spikes = SpikeData("s", np.array([0]), np.array([0.1]))
    project.place_block_data("Run", [spikes, empty], 0.0, 0.2)
    assert [type(d) for d in project.experiments["Run"].data] == [SpikeData]


def test_failed_save_keeps_existing_project_file(tmp_path: Path) -> None:
    path = tmp_path / "p.nseq"
    project = Project()
    project.add_stim_array(
        StimArray("s", StimType.Excitation, np.ones((10, 2)), "nA", 0.01)
    )
    options = SaveLoadOptions(True, True, True, True)
    project.save(path, options)
    good_bytes = path.read_bytes()

    # A parameter that cannot be serialised makes the save fail.
    add_python_model_network(project, "module:tests.python_model_stub").params = {
        "n": {"value": object()}
    }
    with pytest.raises(TypeError):
        project.save(path, options)

    assert path.read_bytes() == good_bytes
    assert list(tmp_path.iterdir()) == [path]
    assert "s" in Project(path).stim_arrays


def test_save_accepts_numpy_values_in_metadata(tmp_path: Path) -> None:
    path = tmp_path / "p.nseq"
    project = Project()
    add_python_model_network(project, "module:tests.python_model_stub").params = {
        "n": {"value": np.int64(3)},
        "w": {"value": np.array([1.5, 2.5])},
    }
    project.save(path, SaveLoadOptions(True, True, True, True))

    loaded = Project(path)
    network = python_model_network(loaded)
    assert network is not None
    assert network.params == {
        "n": {"value": 3},
        "w": {"value": [1.5, 2.5]},
    }


def test_unique_experiment_name_never_returns_an_invalid_group_name() -> None:
    project = Project()
    project.add_experiment(_make_experiment("rec"))

    assert project.unique_experiment_name("Simulation") == "Simulation (2)"
    assert project.unique_experiment_name("rec") == "rec (2)"
    assert project.unique_experiment_name("rec", also_taken=["rec (2)"]) == "rec (3)"
    assert project.unique_experiment_name("a::b") == "a_b"
    assert project.unique_experiment_name("") == "Data"


def test_rename_experiment_uses_the_shared_group_name_rules() -> None:
    project = Project()
    project.add_experiment(_make_experiment("rec"))

    for bad, message in [
        ("Simulation", "already exists"),
        ("a :: b", "cannot contain '::'"),
        ("  ", "cannot be empty"),
    ]:
        with pytest.raises(ValueError, match=message):
            project.rename_experiment("rec", bad)
