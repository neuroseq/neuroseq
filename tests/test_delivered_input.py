"""Protocols are designed, runs record what they delivered (handoff
delivered_input): blocks are cut from the protocol at delivery, and the input
a network received is stored with its data, in its own units."""

from __future__ import annotations

import numpy as np
import pytest

from neuroseq.data import InputData
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType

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


# simulator: runs append their input, in native units --------------------------
