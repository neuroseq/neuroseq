"""Protocols are designed, runs record what they delivered (handoff
delivered_input): blocks are cut from the protocol at delivery, and the input
a network received is stored with its data, in its own units."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from neuroseq.core.calibration import ARBITRARY_UNIT
from neuroseq.core.calibration import ChannelCalibration
from neuroseq.core.capabilities import InputModality
from neuroseq.data import InputData
from neuroseq.example_projects.networks.default_project import default_project
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.brian2.adapter import require_brian2_network

DT = 0.001
ALL = SaveLoadOptions(True, True, True, True)


def _template_project(width: int = 3) -> tuple[Project, str]:
    project = Project()
    network = project.new_network("template", {"n_neurons": 3})
    values = np.arange(200 * width, dtype=np.float32).reshape(200, width)
    project.add_stim_array(StimArray("drive", StimType.Excitation, values, "mV", DT))
    return project, network.id


def _inputs(project: Project, network_id: str) -> InputData:
    group = project.experiments[project.session_group_name(network_id)]
    (data,) = [d for d in group.data if isinstance(d, InputData)]
    return data


# delivery_request: the block cut from the protocol -------------------------
def test_the_whole_protocol_is_delivered_from_the_clock() -> None:
    project, network_id = _template_project()
    assert project.protocol_duration_seconds() == pytest.approx(0.2)
    request = project.delivery_request(network_id)
    assert request.window_s == pytest.approx((0.0, 0.2))
    assert request.protocol_span_s == pytest.approx((0.0, 0.2))
    (block,) = request.stim_arrays
    np.testing.assert_array_equal(block.values, project.stim_arrays["drive"].values)

    project.run_network(0.05, network_id)
    request = project.delivery_request(network_id)
    # The next block starts at the clock, with the protocol's start.
    assert request.window_s == pytest.approx((0.05, 0.25))
    np.testing.assert_array_equal(
        request.stim_arrays[0].values, project.stim_arrays["drive"].values
    )


def test_a_span_is_cut_and_the_rest_filled_with_zeros_or_repeats() -> None:
    project, network_id = _template_project()
    design = project.stim_arrays["drive"].values
    request = project.delivery_request(network_id, span_s=(0.05, 0.1))
    np.testing.assert_array_equal(request.stim_arrays[0].values, design[50:100])
    assert request.protocol_span_s == pytest.approx((0.05, 0.1))

    request = project.delivery_request(network_id, 0.12, span_s=(0.05, 0.1))
    values = request.stim_arrays[0].values
    assert values.shape[0] == 120
    np.testing.assert_array_equal(values[:50], design[50:100])
    np.testing.assert_array_equal(values[50:], 0)

    request = project.delivery_request(
        network_id, 0.12, span_s=(0.05, 0.1), repeat=True
    )
    values = request.stim_arrays[0].values
    np.testing.assert_array_equal(values[50:100], design[50:100])
    np.testing.assert_array_equal(values[100:], design[50:70])

    # Shorter than the span: truncated. The design is never changed.
    request = project.delivery_request(network_id, 0.01)
    assert request.stim_arrays[0].values.shape[0] == 10
    assert project.stim_arrays["drive"].values.shape == (200, 3)


def test_a_narrow_protocol_is_widened_to_the_networks_channels() -> None:
    project, network_id = _template_project(width=1)
    (block,) = project.delivery_request(network_id).stim_arrays
    assert block.values.shape == (200, 3)
    np.testing.assert_array_equal(block.values[:, 1:], 0)
    assert project.stim_arrays["drive"].values.shape == (200, 1)


def test_the_template_stores_what_it_delivered() -> None:
    project, network_id = _template_project()
    block = project.compile_run(network_id, 0.05)
    (delivered,) = block.delivered
    assert delivered.port == "drive" and delivered.units == "mV"
    assert delivered.channel_neurons == (0, 1, 2)
    project.submit_block(block)
    data = _inputs(project, network_id)
    assert data.units == "mV" and data.dt == pytest.approx(DT)
    (segment,) = data.segments
    assert segment.t0_s == 0.0 and segment.protocol == "drive"
    np.testing.assert_array_equal(
        segment.values, project.stim_arrays["drive"].values[:50]
    )
    group = project.experiments[project.session_group_name(network_id)]
    assert group.runs[-1]["inputs"] == ["drive"]
    assert group.runs[-1]["protocol_span_s"] == pytest.approx([0.0, 0.2])


# Brian2: runs append their input, in native units --------------------------
def test_each_run_delivers_the_protocol_and_appends_its_input() -> None:
    project = default_project()
    network = require_brian2_network(project)
    stim = project.stim_arrays["stimulus"]
    stim.units = ARBITRARY_UNIT
    network.set_port_calibration(
        "stimulus", ChannelCalibration(InputModality.EXCITATORY, "1", 2.0)
    )
    project.run_network(0.05)
    project.run_network(0.03)
    data = _inputs(project, network.id)
    assert data.units == "1"
    assert [s.t0_s for s in data.segments] == pytest.approx([0.0, 0.05])
    first, second = data.segments
    # Both runs start with the protocol's start, in native units (x gain).
    np.testing.assert_allclose(first.values, stim.values[:50] * 2.0)
    np.testing.assert_allclose(second.values, stim.values[:30] * 2.0)
    assert first.gain == pytest.approx(2.0)
    assert data.end_s == pytest.approx(0.08)
    dense = data.by_neuron()
    assert dense.shape == (80, 10)
    np.testing.assert_allclose(dense[50:], stim.values[:30] * 2.0)


def test_a_cancelled_run_stores_input_only_as_far_as_it_ran() -> None:
    project = default_project()
    network = require_brian2_network(project)
    model = network.model
    original = model.run_simulation

    def cancel_halfway(seconds, stim_arrays, report=None):
        original(seconds / 2, stim_arrays, report)
        model.cancel_requested = True

    model.run_simulation = cancel_halfway  # type: ignore[method-assign,assignment]
    project.run_network(0.04)
    (segment,) = _inputs(project, network.id).segments
    assert segment.rows == round(network.clock_head_s() / DT) == 20


def test_undoing_a_run_drops_its_input() -> None:
    project = default_project()
    network = require_brian2_network(project)
    project.run_network(0.02)
    project.run_network(0.02)
    assert len(_inputs(project, network.id).segments) == 2
    project.history.undo()
    assert len(_inputs(project, network.id).segments) == 1
    project.history.redo()
    assert len(_inputs(project, network.id).segments) == 2


def test_inputs_survive_saving_and_equal_blocks_are_stored_once(
    tmp_path: Path,
) -> None:
    project = default_project()
    network = require_brian2_network(project)
    # The same protocol span twice: two segments, one stored array.
    project.run_network(0.02)
    project.run_network(0.02)
    path = tmp_path / "p.nseq"
    project.save(path, ALL)
    with zipfile.ZipFile(path) as archive:
        blobs = [n for n in archive.namelist() if n.startswith("inputs/")]
    assert len(blobs) == 1
    loaded = Project(path)
    data = _inputs(loaded, network.id)
    assert [s.t0_s for s in data.segments] == pytest.approx([0.0, 0.02])
    first, second = data.segments
    np.testing.assert_array_equal(first.values, second.values)
    assert first.values is second.values  # loaded once, shared
    assert data.channel_neurons == tuple(range(10))
    assert data.stim_type == int(StimType.Excitation)
