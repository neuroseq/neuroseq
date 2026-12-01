"""Python models (external simulate functions) as networks (refactor phase 05)."""

from __future__ import annotations

import json
import textwrap
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from neuroseq.background_jobs import SimulationCancelledError
from neuroseq.core.capabilities import StateContinuity
from neuroseq.core.network import NetworkState
from neuroseq.core.runs import RunStatus
from neuroseq.data import Experiment
from neuroseq.data import TraceData
from neuroseq.example_models.elise import _matching_potential_to_opsins
from neuroseq.example_models.elise import _migrate_legacy_elise_stim
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.python_model import loading
from neuroseq.substrates.python_model.adapter import PythonModelNetwork
from neuroseq.substrates.python_model.adapter import add_python_model_network
from neuroseq.substrates.python_model.adapter import python_model_network

LOADER = "neuroseq.substrates.python_model.loading.importlib.import_module"
ALL = SaveLoadOptions(True, True, True, True)


def _require(project: Project) -> PythonModelNetwork:
    network = python_model_network(project)
    assert network is not None
    return network


def _u_inp() -> StimArray:
    return StimArray(
        "u_inp",
        StimType.External,
        np.array([[-70.0, -50.0], [-60.0, -65.0]], dtype=np.float32),
        "mV",
        0.001,
    )


# Resolving sources ------------------------------------------------------------
def test_a_new_project_has_no_python_model() -> None:
    assert python_model_network(Project()) is None


def test_builtin_source_resolves_to_its_simulator() -> None:
    simulator, simulate = loading.resolve("neuroseq:elise")
    assert simulator.__class__.__module__ == "neuroseq.example_models.elise"
    assert callable(simulate)


def test_file_source_resolves_to_its_simulate(tmp_path) -> None:
    path = tmp_path / "fake_simulate.py"
    path.write_text(
        textwrap.dedent(
            """
            def simulate(stims_dict, simulation_time, params=None):
                return ("called", simulation_time, params)
            """
        )
    )
    simulator, simulate = loading.resolve(str(path))
    assert simulator is None
    assert simulate({}, 1.0, params={"x": 5}) == ("called", 1.0, {"x": 5})


def test_elise_simulate_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class _Sim:
        def simulate(self, *args, **kwargs):
            return ("ok", args, kwargs)

    simulator = _Sim()

    def fake_import(name: str):
        calls.append(name)
        return SimpleNamespace(get_simulator=lambda: simulator)

    monkeypatch.setattr(LOADER, fake_import)
    resolved, simulate = loading.resolve("neuroseq:elise_simulate")
    assert calls == ["neuroseq.example_models.elise"]
    assert resolved is simulator
    assert simulate({}, 1.0, params={"x": 5}) == ("ok", ({}, 1.0), {"params": {"x": 5}})


def test_module_with_nn_class(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Backend:
        def simulate(self, *args, **kwargs):
            return "class-backend"

    monkeypatch.setattr(LOADER, lambda name: SimpleNamespace(NN=_Backend))
    simulator, simulate = loading.resolve("neuroseq:dummy")
    assert isinstance(simulator, _Backend)
    assert simulate() == "class-backend"


def test_module_simulate_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def _simulate(*args, **kwargs):
        return "module-sim"

    monkeypatch.setattr(LOADER, lambda name: SimpleNamespace(simulate=_simulate))
    simulator, simulate = loading.resolve("neuroseq:dummy")
    assert simulator is None and simulate is _simulate


def test_module_without_entry_point_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(LOADER, lambda name: SimpleNamespace())
    with pytest.raises(AttributeError, match="has no simulator entry point"):
        loading.resolve("neuroseq:dummy")


def test_params_flat_strips_metadata() -> None:
    params = {
        "alpha": {"value": 1.5, "default": 1.0, "type": "float", "group": "G"},
        "beta": {"value": 7, "default": 0, "type": "int", "group": "G"},
    }
    assert loading.params_flat(params) == {"alpha": 1.5, "beta": 7}
    network = PythonModelNetwork("neuroseq:sinus_offset", params)
    assert network.params_flat() == {"alpha": 1.5, "beta": 7}


def test_unloadable_source_faults_but_is_kept(tmp_path) -> None:
    project = Project()
    network = add_python_model_network(project, "neuroseq:not_a_real_module")
    assert network.state() == NetworkState.FAULTED
    assert "not_a_real_module" in (network.fault_message or "")
    out = tmp_path / "bad.nseq"
    project.save(out, ALL)
    reloaded = _require(Project(out))
    assert reloaded.source == "neuroseq:not_a_real_module"
    assert reloaded.simulate_function is None


# Persistence ----------------------------------------------------------------------
def test_source_and_params_round_trip(tmp_path) -> None:
    project = Project()
    params = {"num_lat": {"value": 12, "default": 50, "type": "int", "group": "N"}}
    add_python_model_network(project, "neuroseq:elise", params)
    out = tmp_path / "roundtrip.nseq"
    project.save(out, ALL)
    with zipfile.ZipFile(out) as zf:
        metadata = json.loads(zf.read("project_metadata.json"))
    # For one release, older versions still find the simulate function.
    assert metadata["external_simulate_path"] == "neuroseq:elise"
    reloaded = _require(Project(out))
    assert reloaded.source == "neuroseq:elise"
    assert reloaded.params == params
    assert callable(reloaded.simulate_function)


def test_version_2_external_function_becomes_the_active_network(tmp_path) -> None:
    out = tmp_path / "v2.nseq"
    params = {"amp": {"value": 2.0, "default": 1.0, "type": "float", "group": "G"}}
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr(
            "project_metadata.json",
            json.dumps(
                {
                    "schema_version": 2,
                    "external_simulate_path": "neuroseq:sinus_offset",
                    "external_simulate_params": params,
                }
            ),
        )
    loaded = Project(out)
    network = _require(loaded)
    assert loaded.active_network() is network
    assert network.params == params


@pytest.mark.parametrize("hook", [None, "migrate_network", "migrate_project"])
def test_loading_lets_the_simulator_migrate_the_project(
    tmp_path, monkeypatch: pytest.MonkeyPatch, hook: str | None
) -> None:
    project = Project()
    project.add_stim_array(
        StimArray("input", StimType.External, np.ones((2, 1)), "1", 0.001)
    )
    add_python_model_network(project, "neuroseq:sinus_offset")
    archive = tmp_path / "custom.nseq"
    project.save(archive, ALL)
    migrated: list[Project] = []

    def migrate(*args) -> None:
        loaded = args[-1]
        assert loaded._loaded_schema_version == 3
        np.testing.assert_array_equal(
            loaded.stim_arrays["input"].values, np.ones((2, 1))
        )
        loaded.stim_arrays["input"].units = "mV"
        migrated.append(loaded)

    backend = SimpleNamespace(simulate=lambda *args, **kwargs: None)
    if hook is not None:
        setattr(backend, hook, migrate)
    monkeypatch.setattr(
        LOADER, lambda name: SimpleNamespace(get_simulator=lambda: backend)
    )
    loaded = Project(archive)
    assert migrated == ([loaded] if hook else [])
    assert loaded.stim_arrays["input"].units == ("mV" if hook else "1")
    assert not loaded.dirty


def test_a_failing_migration_keeps_the_simulator_loaded(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    project = Project()
    add_python_model_network(project, "neuroseq:sinus_offset")
    archive = tmp_path / "custom.nseq"
    project.save(archive, ALL)

    def boom(network, project) -> None:
        raise RuntimeError("boom")

    backend = SimpleNamespace(simulate=lambda *a, **k: None, migrate_network=boom)
    monkeypatch.setattr(
        LOADER, lambda name: SimpleNamespace(get_simulator=lambda: backend)
    )
    with caplog.at_level("ERROR"):
        loaded = Project(archive)
    network = _require(loaded)
    assert network.simulator is backend and callable(network.simulate_function)
    assert "Migration of network" in caplog.text and "boom" in caplog.text


# ELiSe's legacy migrations -----------------------------------------------------------
def test_legacy_u_inp_stim_migrates_to_an_opsin_pair() -> None:
    project = Project()
    project.add_stim_array(_u_inp())
    _migrate_legacy_elise_stim(project, {})
    assert "u_inp" not in project.stim_arrays
    stim_exc = project.stim_arrays["opsin_exc"]
    stim_inh = project.stim_arrays["opsin_inh"]
    expected = _matching_potential_to_opsins(
        _u_inp().values.astype(np.float64), 0.0, -75.0
    )
    assert expected is not None
    np.testing.assert_allclose(stim_exc.values, expected[0])
    np.testing.assert_allclose(stim_inh.values, expected[1])
    assert stim_exc.dt == pytest.approx(0.001)


def test_legacy_u_inp_archive_migrates_on_reload(tmp_path) -> None:
    project = Project()
    add_python_model_network(project, "neuroseq:elise")
    project.add_stim_array(_u_inp())
    out = tmp_path / "legacy_elise.nseq"
    project.save(out, ALL)
    reloaded = Project(out)
    assert "u_inp" not in reloaded.stim_arrays
    assert {"opsin_exc", "opsin_inh"} <= set(reloaded.stim_arrays)


def test_migration_is_idempotent() -> None:
    project = Project()
    project.add_stim_array(_u_inp())
    _migrate_legacy_elise_stim(project, {})
    first = np.array(project.stim_arrays["opsin_exc"].values, copy=True)
    _migrate_legacy_elise_stim(project, {})
    np.testing.assert_array_equal(project.stim_arrays["opsin_exc"].values, first)


def test_elise_migration_only_runs_for_elise() -> None:
    from neuroseq.example_models.elise import Elise

    project = Project()
    project.add_stim_array(_u_inp())
    other = PythonModelNetwork("neuroseq:sinus_offset")
    Elise.migrate_network(other, project)
    assert "u_inp" in project.stim_arrays


# Running ----------------------------------------------------------------------------
def _simulating_project(simulate) -> tuple[Project, PythonModelNetwork]:
    project = Project()
    project.add_stim_array(
        StimArray("offset", StimType.External, np.ones((100, 2)), "1", 0.001)
    )
    network = add_python_model_network(project, "neuroseq:sinus_offset")
    network.simulator, network.simulate_function = None, simulate
    return project, network


def _experiment(seconds: float) -> Experiment:
    n = round(seconds / 0.001)
    trace = TraceData("v", np.ones((2, n), np.float32), np.arange(2), "mV", 0.001)
    return Experiment("model's own group", seconds, [0.0, seconds], [trace])


def test_runs_are_stored_one_after_the_other() -> None:
    calls: list[tuple] = []

    def simulate(stims_dict, simulation_time, params=None):
        calls.append((sorted(stims_dict), simulation_time, params))
        return _experiment(simulation_time)

    project, network = _simulating_project(simulate)
    project.run_network(0.05, network.id)
    project.run_network(0.03, network.id)
    assert network.clock_s() == pytest.approx(0.08)
    assert network.capabilities().state_continuity == StateContinuity.EPISODIC
    group = project.experiments[project.session_group_name(network.id)]
    trace = next(d for d in group.data if isinstance(d, TraceData))
    assert trace.traces.shape == (2, 80)
    assert group.kinds["v"] == "membrane_voltage"
    assert [run["window_s"] for run in group.runs] == [
        pytest.approx([0.0, 0.05]),
        pytest.approx([0.05, 0.08]),
    ]
    assert calls[0][0] == ["offset"] and calls[0][1] == pytest.approx(0.05)
    assert calls[0][2] == network.params_flat()


def test_inputs_are_tiled_to_the_end_of_the_run() -> None:
    project, network = _simulating_project(lambda s, t, params=None: _experiment(t))
    project.run_network(0.25, network.id)
    assert project.stim_arrays["offset"].values.shape[0] == 250
    np.testing.assert_array_equal(project.stim_arrays["offset"].values, 1)


def test_progress_is_passed_only_to_simulators_that_take_it() -> None:
    seen: list[float] = []

    def new_style(stims, seconds, params=None, progress=None):
        progress(0.5)
        seen.append(0.5)
        return _experiment(seconds)

    project, network = _simulating_project(new_style)
    assert project.run_network(0.01, network.id).status == RunStatus.DONE
    assert seen == [0.5]

    project, network = _simulating_project(
        lambda stims, seconds, params=None: _experiment(seconds)
    )
    assert project.run_network(0.01, network.id).status == RunStatus.DONE


def test_cancel_stores_nothing() -> None:
    def cancelled(stims, seconds, params=None, progress=None):
        raise SimulationCancelledError("user cancelled")

    project, network = _simulating_project(cancelled)
    handle = project.run_network(0.01, network.id)
    assert handle.status == RunStatus.CANCELLED
    assert project.session_group_name(network.id) not in project.experiments
    assert network.clock_s() == 0.0


def test_a_simulate_returning_no_experiment_fails() -> None:
    project, network = _simulating_project(lambda *a, **k: "nonsense")
    handle = project.run_network(0.01, network.id)
    assert handle.status == RunStatus.FAILED
    assert "not an Experiment" in (handle.error or "")


def test_real_example_model_runs_through_the_network() -> None:
    from neuroseq.example_projects import sinus_offset_project

    project = sinus_offset_project()
    network = _require(project)
    project.run_network(0.2)
    group = project.experiments[project.session_group_name(network.id)]
    names = {d.name for d in group.data}
    assert names == {"sinusoid_membrane_potential", "stimulus_offset"}
