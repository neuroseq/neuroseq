from __future__ import annotations

import pathlib

import brian2 as b2
import brian2.numpy_ as np
import pytest

import neuroseq.example_projects as example_projects
from neuroseq.example_projects import default_project
from neuroseq.example_projects import getting_started_project
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.substrates.biological_network import project_ops as biological_network_ops
from neuroseq.substrates.brian2.adapter import brian2_network
from neuroseq.substrates.brian2.adapter import require_brian2_network
from neuroseq.substrates.python_model.adapter import python_model_network
from tests.public_plugins import is_public_module

project_generators = [
    pytest.param(project_generator, id=f"{section}/{name}")
    for section, section_projects in example_projects.example_projects.items()
    for name, project_generator in section_projects.items()
    # Examples of private substrate packages are tested there.
    if is_public_module(project_generator.__module__)
] + [
    # Public factories deliberately kept out of the example menu (since
    # 85d9cc5, "test all example models, not just the ones ... exposed in the
    # gui"); the registry-driven list above silently stopped covering them.
    pytest.param(project_generator, id=f"unlisted/{project_generator.__name__}")
    for project_generator in (
        example_projects.hh_neurons_ei_model,
        example_projects.single_lif_neuron,
        example_projects.single_lif_neuron_without_stim,
    )
]


def test_example_project_menu_preserves_sections_and_order() -> None:
    assert [
        (
            section,
            [
                name
                for name, generator in projects.items()
                if is_public_module(generator.__module__)
            ],
        )
        for section, projects in example_projects.example_projects.items()
    ] == [
        ("Basics", ["Getting Started Project", "non_linear"]),
        (
            "Single Neuron",
            [
                "Hodgkin-Huxley Neuron",
                "Adaptive Exponential Integrate-and-Fire Neuron",
                "Leaky-Integrate-and-Fire Neuron",
            ],
        ),
        (
            "Network",
            [
                "Network of Hodgkin-Huxley Neurons",
                "Network of Hodgkin-Huxley Neurons with Predefined Synapses",
                "Network of Hodgkin-Huxley Neurons with STDP",
                "Two Hodgkin-Huxley Neurons with STDP",
                "Locally Connected Network",
                "Sinus Offset External Simulator",
                "PyNN AdEx Neuromorphic Network",
                "Brian2 run as a Python model",
            ],
        ),
        ("Optogenetics", ["ChR2 in HEK293"]),
    ]


@pytest.mark.parametrize("project_generator", project_generators)
def test_example_projects(project_generator, tmp_path: pathlib.Path) -> None:
    project = project_generator()
    network = brian2_network(project)
    if network is not None:
        # do a short simulation
        project.run_network(0.001)
    else:
        # External-model examples run a Python-model network instead.
        assert python_model_network(project) is not None
    # check we can save and re-load the model
    save_options = SaveLoadOptions(True, True, True, True)
    project.save(tmp_path / "model.nseq", save_options)
    model2 = Project(tmp_path / "model.nseq")
    # check saved model matches original
    assert list(model2.stim_arrays.keys()) == list(project.stim_arrays.keys())
    sources = [
        n.source
        for n in (python_model_network(project), python_model_network(model2))
        if n
    ]
    assert len(set(sources)) <= 1
    if network is None:
        assert brian2_network(model2) is None
        return
    loaded = brian2_network(model2)
    assert loaded is not None
    for attribute in (
        "parameters",
        "neurongroups",
        "synapses",
        "monitors",
        "initials",
        "functions",
    ):
        assert list(getattr(loaded.model, attribute).keys()) == list(
            getattr(network.model, attribute).keys()
        )


def test_default_project_uses_10_neurons_and_sequential_stimulus() -> None:
    project = default_project()

    stimulus = project.stim_arrays["stimulus"]
    assert list(project.stim_arrays.keys()) == ["stimulus"]
    assert stimulus.values.shape == (1180, 10)
    assert stimulus.units == "1"
    assert require_brian2_network(project).model.neurongroups["P"]["neuronnumber"] == 10
    assert require_brian2_network(project).model.parameters[
        "g_exc"
    ] / b2.nS == pytest.approx(1)
    assert require_brian2_network(project).model.initials["Cee"]["wee"] == "1*nS"
    assert (
        "g_exc * stimulus(t, i)"
        in require_brian2_network(project).model.neurongroups["P"]["model"]
    )
    assert (
        "stimulus_inh"
        not in require_brian2_network(project).model.neurongroups["P"]["model"]
    )

    pulse_n = int(round(0.100 / stimulus.dt))
    gap_n = int(round(0.018 / stimulus.dt))
    for i in range(stimulus.values.shape[1]):
        t0 = i * (pulse_n + gap_n)
        assert np.all(stimulus.values[t0 : t0 + pulse_n, i] == 20.0)
        if t0 > 0:
            assert np.all(stimulus.values[t0 - gap_n : t0, i] == 0.0)
        for j in range(stimulus.values.shape[1]):
            if j != i:
                assert np.all(stimulus.values[t0 : t0 + pulse_n, j] == 0.0)


def test_default_project_stimulus_pulses_evoke_spikes() -> None:
    """Regression: g_exc was 0.25 nS (a leftover placeholder, ~1600x weaker
    than every other example project's identically-purposed optogenetic
    drive parameter), too weak to depolarize a neuron past threshold within
    its own 100ms stimulus pulse - the stims did not visibly "bump up"
    activity at all. Every neuron must spike during its own pulse window."""
    project = default_project()
    project.run_network(1.18)

    spike_monitor = require_brian2_network(project).model.network["spike"]
    spike_indices = np.asarray(spike_monitor.i[:])
    spike_times = np.asarray(spike_monitor.t[:] / b2.second)

    stimulus = project.stim_arrays["stimulus"]
    pulse_n = int(round(0.100 / stimulus.dt))
    gap_n = int(round(0.018 / stimulus.dt))
    for i in range(stimulus.values.shape[1]):
        t0 = i * (pulse_n + gap_n)
        window_start = t0 * stimulus.dt
        window_end = window_start + pulse_n * stimulus.dt
        during_own_pulse = (
            (spike_indices == i)
            & (spike_times >= window_start)
            & (spike_times < window_end)
        )
        assert during_own_pulse.any(), f"neuron {i} never spiked during its own pulse"


def test_default_project_rests_without_input() -> None:
    """Every spike of the default network is evoked by its input (El is below
    the HH neuron's firing threshold), so routines such as the rheobase
    search measure the input, not spontaneous firing."""
    project = default_project()
    project.stim_arrays["stimulus"].values[:] = 0.0
    project.run_network(0.5)
    spike_monitor = require_brian2_network(project).model.network["spike"]
    assert len(spike_monitor.i[:]) == 0


def test_getting_started_project_bundles_a_cell_segmentation() -> None:
    """The Getting Started example ships with a real 2-photon FOV +
    Cellpose segmentation so its Cell segmentation tab isn't empty, mapped
    to the model's own neuron count rather than every detected cell - but
    plain default_project() (also used as the app's blank "New Project"
    template) must not carry it, or every new project would open with
    someone else's imaging data already attached."""
    assert (
        biological_network_ops.biological_network_state(
            default_project()
        ).cell_segmentation
        is None
    )

    project = getting_started_project()

    cell_segmentation = biological_network_ops.biological_network_state(
        project
    ).cell_segmentation
    assert cell_segmentation is not None
    assert cell_segmentation.label_image is not None
    assert cell_segmentation.overlay_image is not None
    assert cell_segmentation.image_path.exists()

    n_neurons = require_brian2_network(project).model.neurongroups["P"]["neuronnumber"]
    mapping = cell_segmentation.stimulus_to_roi
    assert mapping is not None
    assert set(mapping.keys()) == set(range(n_neurons))
    # more cells are detected than the model has neurons - only the first
    # n_neurons should be mapped, not every one of them
    unique_ids = np.unique(cell_segmentation.label_image)
    n_detected_cells = int(np.sum(unique_ids >= 0))
    assert n_detected_cells > n_neurons
    # max_neurons must follow the mapping, not the full segmentation, or the
    # trace/stim/spike panels grow empty rows above the real neurons
    assert project.max_neurons == n_neurons


def test_adex_example_has_adapting_spike_train() -> None:
    project = example_projects.single_adex_neuron()

    assert (
        "Adaptive Exponential Integrate-and-Fire Neuron"
        in example_projects.example_projects["Single Neuron"]
    )
    assert list(project.stim_arrays) == ["I_external"]
    assert project.stim_arrays["I_external"].units == "pA"
    assert (
        "w += b_adex"
        in require_brian2_network(project).model.neurongroups["neuron"]["reset"]
    )

    project.run_network(1.0)
    spike_times = np.asarray(
        require_brian2_network(project).model.network["spikes"].t / b2.second
    )
    intervals = np.diff(spike_times)

    assert len(spike_times) >= 4
    assert intervals[-1] > intervals[0]


def test_hh_stdp_example_is_two_neuron_and_potentiates() -> None:
    project = example_projects.hh_neuron_with_plasticity()
    model = require_brian2_network(project).model

    # 2-neuron layout: neuron 0 excitatory/pre (Pe), neuron 1 inhibitory/post (Pi)
    assert model.neurongroups["P"]["neuronnumber"] == 2
    for name, sa in project.stim_arrays.items():
        assert sa.values.shape[1] == 2, name

    model.assemble_network()
    assert model.network["Pe"].N == 1
    assert model.network["Pi"].N == 1
    # the plastic Ce synapse wires the single 0 -> 1 pair
    assert len(model.network["Ce"]) == 1

    # the pre-before-post pairing protocol potentiates the plastic weight
    project.run_network(project.suggested_simulation_time_seconds())
    we = np.asarray(model.network["synapse"].we).ravel() / float(b2.nS)
    assert we[-1] > we[0]


def _abs_synapse_pairs(model, name):
    """Return (list of (abs_source, target) pairs, autapse_count) for a synapse."""
    synapse = model.network[name]
    start = getattr(synapse.source, "start", 0)
    src = start + np.asarray(synapse.i)
    tgt = np.asarray(synapse.j)
    return list(zip(src.tolist(), tgt.tolist(), strict=True)), int((src == tgt).sum())


def test_hh_stdp_example_has_no_autapses_and_reciprocal_wiring() -> None:
    # The excitatory plastic synapse Ce runs 0 -> 1; the inhibitory Ci provides
    # feedback 1 -> 0. Neither should contain a self-connection (autapse).
    project = example_projects.hh_neuron_with_plasticity()
    model = require_brian2_network(project).model
    model.assemble_network()

    ce_pairs, ce_autapses = _abs_synapse_pairs(model, "Ce")
    ci_pairs, ci_autapses = _abs_synapse_pairs(model, "Ci")

    assert ce_autapses == 0
    assert ci_autapses == 0
    assert (0, 1) in ce_pairs
    assert (1, 0) in ci_pairs


def test_hh_stdp_example_no_autapses_after_resize() -> None:
    # The gid-based condition must stay autapse-free when the network is resized
    # (subgroups start at non-zero offsets, which broke the old "i != j").
    project = example_projects.hh_neuron_with_plasticity()
    model = require_brian2_network(project).model
    model.functions["neurongroups"]["P"]["neuronnumber"]["modify"](40)
    model.assemble_network()

    for name in ("Ce", "Ci"):
        _, autapses = _abs_synapse_pairs(model, name)
        assert autapses == 0, f"{name} has {autapses} autapses after resize"
