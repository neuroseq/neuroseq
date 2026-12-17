from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from neuroseq.data import Experiment
from neuroseq.data import SpikeData
from neuroseq.data import SynapseData
from neuroseq.data import TraceData
from neuroseq.devices.syscon2 import biological_network_settings as syscon2_settings
from neuroseq.devices.syscon2.biological_network_settings import settings_of
from neuroseq.devices.syscon2.export_service import SysconExportSettings
from neuroseq.devices.syscon2.power_lut import PowerLut
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.segmentation import Segmentation
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.biological_network import project_ops as biological_network_ops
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


def test_update_stim_array_properties_decrease_trims_whole_project_consistently() -> (
    None
):
    """Regression: decreasing a stim array's neuron count via "Edit stim
    array" used to only truncate that one array's own columns, leaving
    every other stim array and experiment's trace/spike data referencing
    neurons that no longer existed anywhere else. It must trim the whole
    project consistently - the same behavior as Trim to Mapped Neurons."""
    project = Project()
    biological_network_ops.set_biological_network_field(
        project,
        "cell_segmentation",
        _cellpose_result_with_mapping({0: 10, 1: 11, 2: 12, 3: 13}),
    )
    project.add_stim_array(
        StimArray(
            "edited",
            StimType.Excitation,
            np.array([[0, 1, 2, 3]], dtype=np.float32),
            "mV",
            dt=0.001,
        )
    )
    project.add_stim_array(
        StimArray(
            "other",
            StimType.Excitation,
            np.array([[10, 11, 12, 13]], dtype=np.float32),
            "mV",
            dt=0.001,
        )
    )
    trace = TraceData(
        name="trace",
        traces=np.array([[0], [1], [2], [3]], dtype=np.float32),
        indices=np.array([0, 1, 2, 3], dtype=np.uint32),
        units="mV",
        dt=0.001,
    )
    spikes = SpikeData(
        name="spikes",
        spike_indices=np.array([0, 1, 2, 3], dtype=np.uint32),
        spike_times=np.array([0, 1, 2, 3], dtype=np.float32) * 0.001,
    )
    project.add_experiment(
        Experiment(name="exp", duration=0.004, timepoints=[], data=[trace, spikes])
    )

    project.update_stim_array_properties(
        "edited", n_neurons=2, stim_type=StimType.Excitation, units="mV", dt=0.001
    )

    # the edited array itself is trimmed (as before)
    assert project.stim_arrays["edited"].values.shape == (1, 2)
    assert np.allclose(project.stim_arrays["edited"].values, [[0, 1]])
    # the OTHER stim array is now also trimmed to match, not left stale
    assert project.stim_arrays["other"].values.shape == (1, 2)
    assert np.allclose(project.stim_arrays["other"].values, [[10, 11]])
    # experiment data is trimmed too
    reloaded_trace = project.experiments["exp"].data[0]
    assert isinstance(reloaded_trace, TraceData)
    assert np.array_equal(reloaded_trace.indices, [0, 1])
    assert np.allclose(reloaded_trace.traces, [[0], [1]])
    reloaded_spikes = project.experiments["exp"].data[1]
    assert isinstance(reloaded_spikes, SpikeData)
    assert np.array_equal(reloaded_spikes.spike_indices, [0, 1])
    # the cellpose mapping drops entries for the now-removed neurons (2, 3)
    assert (
        biological_network_ops.biological_network_state(project).cell_segmentation
        is not None
    )
    assert biological_network_ops.biological_network_state(
        project
    ).cell_segmentation.stimulus_to_roi == {
        0: 10,
        1: 11,
    }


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


def test_update_limits_include_cellpose_neuron_count() -> None:
    project = Project()
    project.add_stim_array(
        StimArray(
            "stim",
            StimType.Excitation,
            np.zeros((10, 40), dtype=np.float32),
            "nS",
            0.001,
        )
    )
    biological_network_ops.set_biological_network_field(
        project,
        "cell_segmentation",
        Segmentation(
            image_path=Path("dummy.png"),
            label_image=np.zeros((2, 2), dtype=np.int32),
            overlay_image=np.zeros((2, 2, 3), dtype=np.uint8),
            trace_data=None,
            spike_data=None,
            roi_ids=np.arange(100, dtype=np.int32),
            stimulus_to_roi=None,
        ),
    )

    project.update_limits()

    assert project.max_neurons == 100


def test_update_limits_uses_mapping_size_once_cellpose_ids_are_mapped() -> None:
    # A mapping picks a subset of segmented ROIs to actually be neurons - the
    # rest of the segmentation is only ever addressed by Cellpose id, never
    # by neuron index, so it must not inflate max_neurons (issue: trace/stim
    # plots showed a big empty region above the real neurons, hover-labeled
    # as the last real neuron, because the camera was sized to the full
    # segmentation instead of the mapping).
    project = Project()
    project.add_stim_array(
        StimArray(
            "stim",
            StimType.Excitation,
            np.zeros((10, 3), dtype=np.float32),
            "nS",
            0.001,
        )
    )
    biological_network_ops.set_biological_network_field(
        project,
        "cell_segmentation",
        Segmentation(
            image_path=Path("dummy.png"),
            label_image=np.zeros((2, 2), dtype=np.int32),
            overlay_image=np.zeros((2, 2, 3), dtype=np.uint8),
            trace_data=None,
            spike_data=None,
            roi_ids=np.arange(100, dtype=np.int32),
            stimulus_to_roi={0: 5, 1: 7, 2: 9},
        ),
    )

    project.update_limits()

    assert project.max_neurons == 3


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


def test_remap_cellpose_indices_updates_trace_and_spike_data() -> None:
    project = Project()
    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", _cellpose_data_with_mapping({4: 0, 7: 1})
    )
    experiment = Experiment(
        "exp",
        1.0,
        [0.0, 1.0],
        [
            TraceData(
                "traces",
                np.zeros((2, 10), dtype=np.float32),
                np.array([4, 7], dtype=np.uint32),
                "mV",
                0.1,
                np.array([0, 1], dtype=np.uint32),
            ),
            SpikeData(
                "spikes",
                np.array([4, 7, 4], dtype=np.uint32),
                np.array([0.1, 0.2, 0.3], dtype=np.float32),
                np.array([0, 1, 0], dtype=np.uint32),
            ),
        ],
    )
    project.add_experiment(experiment)

    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", _cellpose_data_with_mapping({9: 0, 2: 1})
    )
    failed = biological_network_ops.remap_segmentation_indices(project)

    assert failed == []
    remapped_trace, remapped_spike = project.experiments["exp"].data
    assert isinstance(remapped_trace, TraceData)
    assert isinstance(remapped_spike, SpikeData)
    np.testing.assert_array_equal(
        remapped_trace.indices, np.array([9, 2], dtype=np.uint32)
    )
    np.testing.assert_array_equal(
        remapped_spike.spike_indices, np.array([9, 2, 9], dtype=np.uint32)
    )


def test_remap_cellpose_indices_leaves_data_without_raw_ids_untouched() -> None:
    project = Project()
    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", _cellpose_data_with_mapping({4: 0})
    )
    patch_clamp_trace = TraceData(
        "patch_clamp",
        np.zeros((1, 10), dtype=np.float32),
        np.array([12], dtype=np.uint32),
        "mV",
        0.1,
    )
    project.add_experiment(Experiment("exp", 1.0, [0.0, 1.0], [patch_clamp_trace]))

    failed = biological_network_ops.remap_segmentation_indices(project)

    assert failed == []
    assert patch_clamp_trace.indices.tolist() == [12]


def test_remap_cellpose_indices_reports_experiments_with_invalid_mapping() -> None:
    project = Project()
    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", _cellpose_data_with_mapping({4: 0, 7: 1})
    )
    trace_data = TraceData(
        "traces",
        np.zeros((2, 10), dtype=np.float32),
        np.array([4, 7], dtype=np.uint32),
        "mV",
        0.1,
        np.array([0, 1], dtype=np.uint32),
    )
    project.add_experiment(Experiment("exp", 1.0, [0.0, 1.0], [trace_data]))

    # Two stimulus IDs target Cellpose id 0 - a duplicate that
    # _resolve_suite2p_indices rejects.
    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", _cellpose_data_with_mapping({0: 0, 1: 0})
    )
    failed = biological_network_ops.remap_segmentation_indices(project)

    assert failed == ["exp"]
    # left unchanged rather than corrupted
    np.testing.assert_array_equal(trace_data.indices, np.array([4, 7], dtype=np.uint32))


def test_remap_cellpose_indices_applies_linear_offset() -> None:
    """Regression test for #554's Linear-strategy blind spot: the "Linear"
    mapping strategy stores only linear_offset, not a materialized
    stimulus_to_cellpose_mapping, so remap_cellpose_indices() used to read a
    bare None there and silently treat it as no mapping (pure identity),
    dropping the offset entirely."""
    project = Project()
    biological_network_ops.set_biological_network_field(
        project,
        "cell_segmentation",
        Segmentation(
            image_path=Path("dummy.png"),
            label_image=np.zeros((2, 2), dtype=np.int32),
            overlay_image=np.zeros((2, 2, 3), dtype=np.uint8),
            trace_data=None,
            spike_data=None,
            roi_ids=np.array([0, 1, 2, 3], dtype=np.int32),
            stimulus_to_roi=None,
            mapping_strategy="Linear",
            linear_offset=2,
        ),
    )
    trace_data = TraceData(
        "traces",
        np.zeros((4, 10), dtype=np.float32),
        np.array([0, 1, 2, 3], dtype=np.uint32),
        "mV",
        0.1,
        np.array([0, 1, 2, 3], dtype=np.uint32),
    )
    project.add_experiment(Experiment("exp", 1.0, [0.0, 1.0], [trace_data]))

    failed = biological_network_ops.remap_segmentation_indices(project)

    assert failed == []
    # Linear offset 2 over ids [0,1,2,3] -> [2,3,0,1] (see
    # generate_linear_stimulus_mapping), applied to raw ids [0,1,2,3].
    np.testing.assert_array_equal(
        trace_data.indices, np.array([2, 3, 0, 1], dtype=np.uint32)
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


def test_project_power_luts_persist_through_save_load(tmp_path: Path) -> None:
    project = Project()
    settings_of(project).power_luts = {
        1100: PowerLut(
            description="synthetic",
            tuples=((0.0, 0.0), (100.0, 50.0)),
        )
    }
    filepath = tmp_path / "power_lut_project.nseq"

    project.save(filepath, SaveLoadOptions(True, True, True, True))

    loaded = Project(filepath)
    assert 1100 in settings_of(loaded).power_luts
    assert settings_of(loaded).power_luts[1100].description == "synthetic"
    assert settings_of(loaded).power_luts[1100].tuples == ((0.0, 0.0), (100.0, 50.0))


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


def test_trim_to_mapped_neurons_raises_without_a_mapping() -> None:
    project = Project()
    with pytest.raises(ValueError):
        biological_network_ops.trim_to_mapped_neurons(project)

    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", _cellpose_result_with_mapping(None)
    )
    with pytest.raises(ValueError):
        biological_network_ops.trim_to_mapped_neurons(project)

    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", _cellpose_result_with_mapping({})
    )
    with pytest.raises(ValueError):
        biological_network_ops.trim_to_mapped_neurons(project)


def test_trim_to_mapped_neurons_trims_everything_consistently() -> None:
    # stim ids 0, 1, 3 are mapped (-> cellpose ids 10, 11, 13); 2, 4, 5 are not
    project = Project()
    biological_network_ops.set_biological_network_field(
        project,
        "cell_segmentation",
        _cellpose_result_with_mapping({0: 10, 1: 11, 3: 13}),
    )
    project.add_stim_array(
        StimArray(
            "stim",
            StimType.Excitation,
            np.array([[0, 1, 2, 3, 4, 5], [10, 11, 12, 13, 14, 15]], dtype=np.float32),
            "mV",
            dt=0.001,
        )
    )
    trace = TraceData(
        name="trace",
        traces=np.array([[0], [1], [2], [3]], dtype=np.float32),
        indices=np.array([0, 2, 3, 5], dtype=np.uint32),
        units="mV",
        dt=0.001,
        raw_roi_ids=np.array([100, 102, 103, 105], dtype=np.uint32),
    )
    spikes = SpikeData(
        name="spikes",
        spike_indices=np.array([0, 2, 3, 4, 1, 5], dtype=np.uint32),
        spike_times=np.array([0, 1, 2, 3, 4, 5], dtype=np.float32) * 0.001,
    )
    original_synapse_values = np.arange(6 * 6 * 2, dtype=np.float32).reshape(6, 6, 2)
    synapses = SynapseData(
        name="synapses",
        values=original_synapse_values.copy(),
        timestamps=np.array([0.0, 0.001], dtype=np.float32),
    )
    non_square_synapses = SynapseData(
        name="non_square_synapses",
        values=np.zeros((6, 4, 2), dtype=np.float32),
        timestamps=np.array([0.0, 0.001], dtype=np.float32),
    )
    project.add_experiment(
        Experiment(
            name="exp",
            duration=0.006,
            timepoints=[],
            data=[trace, spikes, synapses, non_square_synapses],
        )
    )

    biological_network_ops.trim_to_mapped_neurons(project)

    # stim array: only columns 0, 1, 3 survive
    trimmed_stim = project.stim_arrays["stim"]
    assert trimmed_stim.values.shape == (2, 3)
    assert np.allclose(trimmed_stim.values, [[0, 1, 3], [10, 11, 13]])

    # trace: rows for indices 0 and 3 survive (renumbered 0 -> 0, 3 -> 2)
    reloaded_trace = project.experiments["exp"].data[0]
    assert isinstance(reloaded_trace, TraceData)
    assert np.allclose(reloaded_trace.traces, [[0], [2]])
    assert np.array_equal(reloaded_trace.indices, [0, 2])
    assert reloaded_trace.raw_roi_ids is not None
    assert np.array_equal(reloaded_trace.raw_roi_ids, [100, 103])

    # spikes: events for indices 0, 3, 1 survive (renumbered 0 -> 0, 3 -> 2, 1 -> 1)
    reloaded_spikes = project.experiments["exp"].data[1]
    assert isinstance(reloaded_spikes, SpikeData)
    assert np.array_equal(reloaded_spikes.spike_indices, [0, 2, 1])
    assert np.allclose(reloaded_spikes.spike_times, np.array([0, 2, 4]) * 0.001)

    # synapses: both axes trimmed to [0, 1, 3], reordered/renumbered to match
    reloaded_synapses = project.experiments["exp"].data[2]
    assert isinstance(reloaded_synapses, SynapseData)
    assert reloaded_synapses.values.shape == (3, 3, 2)
    expected = original_synapse_values[np.ix_([0, 1, 3], [0, 1, 3], [0, 1])]
    assert np.allclose(reloaded_synapses.values, expected)

    # non-square synapse data is left untouched (skipped, not crashed)
    reloaded_non_square = project.experiments["exp"].data[3]
    assert isinstance(reloaded_non_square, SynapseData)
    assert reloaded_non_square.values.shape == (6, 4, 2)

    # the cellpose mapping itself is renumbered to the new contiguous ids
    assert (
        biological_network_ops.biological_network_state(project).cell_segmentation
        is not None
    )
    assert biological_network_ops.biological_network_state(
        project
    ).cell_segmentation.stimulus_to_roi == {
        0: 10,
        1: 11,
        2: 13,
    }


def test_trim_to_mapped_neurons_is_a_noop_when_already_fully_mapped() -> None:
    project = Project()
    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", _cellpose_result_with_mapping({0: 10, 1: 11})
    )
    original_values = np.array([[1, 2], [3, 4]], dtype=np.float32)
    project.add_stim_array(
        StimArray("stim", StimType.Excitation, original_values.copy(), "mV", dt=0.001)
    )

    biological_network_ops.trim_to_mapped_neurons(project)

    assert np.allclose(project.stim_arrays["stim"].values, original_values)


def test_syscon2_export_template_is_saved_with_the_project(tmp_path):
    project = Project()
    syscon2_settings.set_template_text(project, "template text")
    path = tmp_path / "template.nseq"
    project.save(path, SaveLoadOptions(True, True, False, False))
    assert settings_of(Project(path)).template_text == "template text"
    syscon2_settings.set_template_text(project, None)
    project.save(path, SaveLoadOptions(True, True, False, False))
    assert settings_of(Project(path)).template_text is None


def test_import_experimental_data_brings_its_cellpose_data(tmp_path: Path) -> None:
    source = Project()
    biological_network_ops.set_biological_network_field(
        source, "cell_segmentation", _cellpose_data_with_mapping({4: 0, 7: 1})
    )
    source.add_experiment(
        Experiment(
            "exp",
            1.0,
            [],
            [TraceData("t", np.zeros((2, 10)), np.array([0, 1]), "", 0.1)],
        )
    )
    path = tmp_path / "source.nseq"
    source.save(path, SaveLoadOptions(True, True, False, True))

    project = Project()
    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", _cellpose_data_with_mapping({1: 0})
    )
    project.import_project(path, SaveLoadOptions(False, False, False, True))
    assert set(project.experiments) == {"exp"}
    assert (
        biological_network_ops.biological_network_state(project).cell_segmentation
        is not None
    )
    assert biological_network_ops.biological_network_state(
        project
    ).cell_segmentation.stimulus_to_roi == {
        4: 0,
        7: 1,
    }

    # Importing without experimental data keeps the project's Cellpose data.
    biological_network_ops.set_biological_network_field(
        project, "cell_segmentation", _cellpose_data_with_mapping({1: 0})
    )
    project.import_project(path, SaveLoadOptions(True, False, False, False))
    assert biological_network_ops.biological_network_state(
        project
    ).cell_segmentation.stimulus_to_roi == {1: 0}

    # So does importing data saved without Cellpose data.
    biological_network_ops.set_biological_network_field(
        source, "cell_segmentation", None
    )
    source.save(path, SaveLoadOptions(True, True, False, True))
    project.import_project(path, SaveLoadOptions(False, False, False, True))
    assert biological_network_ops.biological_network_state(
        project
    ).cell_segmentation.stimulus_to_roi == {1: 0}


def test_device_settings_are_saved_with_the_project(tmp_path):
    project = Project()
    settings_of(project).export_settings = SysconExportSettings(
        config_text="cfg", target_power_mw=23.0, laser_wavelength_nm=1100
    )
    biological_network_ops.set_biological_network_field(
        project,
        "device_folders",
        {"scanimage_recording": "D:/data", "syscon_export": "E:/"},
    )
    path = tmp_path / "devices.nseq"
    project.save(path, SaveLoadOptions(True, True, False, False))
    loaded = Project(path)
    assert settings_of(loaded).export_settings == settings_of(project).export_settings
    assert (
        biological_network_ops.biological_network_state(loaded).device_folders
        == biological_network_ops.biological_network_state(project).device_folders
    )


def test_device_settings_setters_mark_the_project_dirty_only_on_change():
    project = Project()
    project.dirty = False
    settings = SysconExportSettings(config_text="cfg")
    syscon2_settings.set_export_settings(project, settings)
    biological_network_ops.set_device_folder(project, "syscon_export", "E:/exports")
    assert project.dirty
    assert settings_of(project).export_settings is settings
    assert biological_network_ops.biological_network_state(project).device_folders == {
        "syscon_export": "E:/exports"
    }
    project.dirty = False
    syscon2_settings.set_export_settings(
        project, SysconExportSettings(config_text="cfg")
    )
    biological_network_ops.set_device_folder(project, "syscon_export", "E:/exports")
    assert not project.dirty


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


def test_relocate_calcium_video_finds_the_other_files_by_name(tmp_path):
    project = Project()
    old = [Path("/old/part_0.tif"), Path("/old/part_1.tif")]
    video = biological_network_ops.add_calcium_video(project, old, 30.0)
    video["index"] = {"paths": [str(p) for p in old], "frames": {}}
    new_folder = tmp_path / "new"
    new_folder.mkdir()
    (new_folder / "part_1.tif").write_bytes(b"")
    project.dirty = False
    still_missing = biological_network_ops.relocate_calcium_video(
        project, None, new_folder / "part_1.tif"
    )
    assert biological_network_ops.calcium_video_paths(project) == [
        new_folder / "part_0.tif",
        new_folder / "part_1.tif",
    ]
    assert still_missing == [new_folder / "part_0.tif"]
    assert video["index"]["paths"] == [
        str(p) for p in biological_network_ops.calcium_video_paths(project)
    ]
    assert project.dirty


def test_relocate_calcium_video_accepts_a_renamed_single_file(tmp_path):
    project = Project()
    biological_network_ops.add_calcium_video(project, [Path("/old/movie.tif")], 30.0)
    renamed = tmp_path / "renamed.tif"
    renamed.write_bytes(b"")
    assert biological_network_ops.relocate_calcium_video(project, None, renamed) == []
    assert biological_network_ops.calcium_video_paths(project) == [renamed]

    biological_network_ops.add_calcium_video(
        project, [Path("/old/a.tif"), Path("/old/b.tif")], 30.0
    )
    with pytest.raises(ValueError, match="not one of"):
        biological_network_ops.relocate_calcium_video(project, None, renamed)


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
    add_python_model_network(project, "neuroseq:sinus_offset").params = {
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
    add_python_model_network(project, "neuroseq:sinus_offset").params = {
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


def test_set_cellpose_data_updates_limits_and_marks_dirty() -> None:
    project = Project()
    project.dirty = False
    cellpose = Segmentation(
        image_path=Path("dummy.png"),
        label_image=np.zeros((2, 2), dtype=np.int32),
        overlay_image=np.zeros((2, 2, 3), dtype=np.uint8),
        trace_data=None,
        spike_data=None,
        roi_ids=np.arange(30, dtype=np.int32),
        stimulus_to_roi={i: i for i in range(12)},
    )

    biological_network_ops.set_segmentation(project, cellpose)
    assert project.dirty
    assert biological_network_ops.segmentation_cell_count(project) == 12
    assert project.max_neurons >= 12

    project.dirty = False
    biological_network_ops.set_segmentation(project, None)
    assert project.dirty
    assert biological_network_ops.segmentation_cell_count(project) == 0
    assert project.max_neurons < 12


def test_imaging_acquisition_records_go_through_project_methods() -> None:
    project = Project()
    project.dirty = False
    biological_network_ops.add_imaging_acquisition(
        project, {"run_id": "r1", "status": "armed"}
    )
    assert project.dirty
    project.dirty = False

    assert (
        biological_network_ops.update_imaging_acquisition(
            project, "r1", {"status": "armed"}
        )
        is True
    )
    assert not project.dirty  # nothing changed
    assert biological_network_ops.update_imaging_acquisition(
        project, "r1", {"status": "failed", "error": "no trigger"}
    )
    assert project.dirty
    project.dirty = False
    assert biological_network_ops.update_imaging_acquisition(
        project, "r1", {"status": "completed"}, remove=("error",)
    )
    assert biological_network_ops.imaging_acquisition(project, "r1") == {
        "run_id": "r1",
        "status": "completed",
    }
    # A copy: editing it leaves the project's record alone.
    copy = biological_network_ops.imaging_acquisition(project, "r1")
    assert copy is not None
    copy["status"] = "edited"
    assert (
        biological_network_ops.biological_network_state(project).imaging_acquisitions[
            0
        ]["status"]
        == "completed"
    )
    assert (
        biological_network_ops.update_imaging_acquisition(
            project, "missing", {"status": "x"}
        )
        is False
    )
    assert biological_network_ops.imaging_acquisition(project, "missing") is None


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


def test_add_experiments_with_videos_is_one_undo_step(tmp_path: Path) -> None:
    from neuroseq.substrates.biological_network.project_ops import CalciumVideoSpec

    project = Project()
    biological_network_ops.add_calcium_video(project, [tmp_path / "old.tif"], 30.0)
    old_id = biological_network_ops.biological_network_state(
        project
    ).selected_calcium_video_id

    biological_network_ops.add_experiments_with_videos(
        project,
        [_make_experiment("a"), _make_experiment("b")],
        [
            CalciumVideoSpec([tmp_path / "a.tif"], 30.0, name="a"),
            CalciumVideoSpec([tmp_path / "b.tif"], 30.0, name="b", channels=2),
        ],
        label="Import files",
    )
    assert project.history.undo_label == "Import files"
    assert [
        v["name"]
        for v in biological_network_ops.biological_network_state(project).calcium_videos
    ] == [
        "old",
        "a",
        "b",
    ]
    added_ids = [
        v["id"]
        for v in biological_network_ops.biological_network_state(
            project
        ).calcium_videos[1:]
    ]
    # A movie added outside the history in between is left alone by undo.
    biological_network_ops.add_calcium_video(project, [tmp_path / "later.tif"], 30.0)
    later_id = biological_network_ops.biological_network_state(
        project
    ).selected_calcium_video_id

    project.history.undo()
    assert set(project.experiments) == set()
    assert [
        v["name"]
        for v in biological_network_ops.biological_network_state(project).calcium_videos
    ] == [
        "old",
        "later",
    ]
    assert (
        biological_network_ops.biological_network_state(
            project
        ).selected_calcium_video_id
        == later_id
    )

    project.history.redo()
    assert set(project.experiments) == {"a", "b"}
    assert [
        v["id"]
        for v in biological_network_ops.biological_network_state(project).calcium_videos
    ][2:] == added_ids
    assert (
        biological_network_ops.biological_network_state(
            project
        ).selected_calcium_video_id
        == added_ids[-1]
    )
    assert (
        biological_network_ops.biological_network_state(project).calcium_videos[-1][
            "channels"
        ]
        == 2
    )

    # Undo restores the earlier selection when the selected movie goes away.
    biological_network_ops.set_biological_network_field(
        project,
        "calcium_videos",
        [
            v
            for v in biological_network_ops.biological_network_state(
                project
            ).calcium_videos
            if v["id"] != later_id
        ],
    )
    project.history.undo()
    assert (
        biological_network_ops.biological_network_state(
            project
        ).selected_calcium_video_id
        == old_id
    )


def test_add_experiments_rejects_duplicate_names_and_adds_nothing(
    tmp_path: Path,
) -> None:
    from neuroseq.substrates.biological_network.project_ops import CalciumVideoSpec

    project = Project()
    project.add_experiment(_make_experiment("a"))
    video = CalciumVideoSpec([tmp_path / "x.tif"], 30.0)
    for experiments in (
        [_make_experiment("b"), _make_experiment("a")],
        [_make_experiment("b"), _make_experiment("b")],
    ):
        with pytest.raises(ValueError, match="already exists"):
            biological_network_ops.add_experiments_with_videos(
                project, experiments, [video]
            )
    assert set(project.experiments) == {"a"}
    assert biological_network_ops.biological_network_state(project).calcium_videos == []


def test_failed_append_rolls_back_its_movie(tmp_path: Path, monkeypatch) -> None:
    from neuroseq.substrates.biological_network.project_ops import CalciumVideoSpec

    project = Project()
    project.add_experiment(_make_experiment("a"))
    undo_steps = len(project.history)

    def _fail(*_args, **_kwargs):
        raise RuntimeError("append failed")

    monkeypatch.setattr("neuroseq.project.append_data", _fail)
    with pytest.raises(RuntimeError):
        biological_network_ops.append_experimental_data_with_videos(
            project,
            "a",
            1.0,
            [_make_experiment("a").data[0]],
            0.0,
            [CalciumVideoSpec([tmp_path / "x.tif"], 30.0)],
        )
    assert biological_network_ops.biological_network_state(project).calcium_videos == []
    assert (
        biological_network_ops.biological_network_state(
            project
        ).selected_calcium_video_id
        is None
    )
    assert len(project.history) == undo_steps


def test_append_with_a_movie_is_one_undo_step(tmp_path: Path) -> None:
    from neuroseq.substrates.biological_network.project_ops import CalciumVideoSpec

    project = Project()
    project.add_experiment(_make_experiment("a"))
    biological_network_ops.append_experimental_data_with_videos(
        project,
        "a",
        1.0,
        [_make_experiment("a").data[0]],
        None,  # type: ignore[arg-type]
        [CalciumVideoSpec([tmp_path / "x.tif"], 30.0, name="x")],
    )
    assert [
        v["name"]
        for v in biological_network_ops.biological_network_state(project).calcium_videos
    ] == ["x"]
    project.history.undo()
    assert biological_network_ops.biological_network_state(project).calcium_videos == []
    assert project.experiments["a"].duration == pytest.approx(3.7)
