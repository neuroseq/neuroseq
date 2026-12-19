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
from neuroseq.data import InputData
from neuroseq.data import TraceData
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.python_model import loading
from neuroseq.substrates.python_model.adapter import add_python_model_network
from neuroseq.substrates.python_model.adapter import python_model_network
from neuroseq.substrates.python_model.network import PythonModelNetwork

#: The Python-model loader's import. Patched as the loader's own ``importlib``
#: name only: patching ``importlib.import_module`` itself also fakes every
#: other import in the process, e.g. the plugin registries' first discovery.
LOADER = "neuroseq.substrates.python_model.loading.importlib"
ALL = SaveLoadOptions(True, True, True, True)


def _require(project: Project) -> PythonModelNetwork:
    network = python_model_network(project)
    assert network is not None
    return network


# Resolving sources ------------------------------------------------------------
def test_a_new_project_has_no_python_model() -> None:
    assert python_model_network(Project()) is None


def test_builtin_source_resolves_to_its_simulator(monkeypatch) -> None:
    requested = []
    backend = SimpleNamespace(simulate=lambda *args: "result")

    def load(name):
        requested.append(name)
        return SimpleNamespace(get_simulator=lambda: backend)

    monkeypatch.setattr(LOADER, SimpleNamespace(import_module=load))
    simulator, simulate = loading.resolve("neuroseq:example")
    assert simulator is backend
    assert simulate() == "result"
    assert requested == ["neuroseq.python_models.example"]


def test_external_module_source_resolves_without_a_file_path(monkeypatch) -> None:
    requested = []

    def simulate(*args, **kwargs):
        return "external result"

    def load(name):
        requested.append(name)
        return SimpleNamespace(simulate=simulate)

    monkeypatch.setattr(LOADER, SimpleNamespace(import_module=load))
    simulator, resolved = loading.resolve("module:external_package.engine")
    assert simulator is None and resolved is simulate
    assert requested == ["external_package.engine"]


def test_package_can_register_a_legacy_source_alias(monkeypatch) -> None:
    monkeypatch.setattr(loading, "_source_aliases", {})
    requested = []

    def load(name):
        requested.append(name)
        return SimpleNamespace(simulate=lambda *args: "legacy result")

    monkeypatch.setattr(LOADER, SimpleNamespace(import_module=load))
    loading.register_source_alias(
        "neuroseq:previous_example", "module:external_package.engine"
    )
    _, simulate = loading.resolve("neuroseq:previous_example")
    assert simulate() == "legacy result"
    assert requested == ["external_package.engine"]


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


def test_a_missing_bundled_model_says_it_may_be_private() -> None:
    with pytest.raises(ModuleNotFoundError, match="may need a private package"):
        loading.resolve("neuroseq:no_such_model")


def test_module_with_plain_simulator_object(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Backend:
        def simulate(self, *args, **kwargs):
            return "class-backend"

    backend = _Backend()
    monkeypatch.setattr(
        LOADER,
        SimpleNamespace(
            import_module=lambda name: SimpleNamespace(get_simulator=lambda: backend)
        ),
    )
    simulator, simulate = loading.resolve("neuroseq:dummy")
    assert simulator is backend
    assert simulate() == "class-backend"


def test_module_simulate_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def _simulate(*args, **kwargs):
        return "module-sim"

    monkeypatch.setattr(
        LOADER,
        SimpleNamespace(import_module=lambda name: SimpleNamespace(simulate=_simulate)),
    )
    simulator, simulate = loading.resolve("neuroseq:dummy")
    assert simulator is None and simulate is _simulate


def test_module_without_entry_point_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        LOADER, SimpleNamespace(import_module=lambda name: SimpleNamespace())
    )
    with pytest.raises(AttributeError, match="has no simulator entry point"):
        loading.resolve("neuroseq:dummy")


def test_params_flat_strips_metadata() -> None:
    params = {
        "alpha": {"value": 1.5, "default": 1.0, "type": "float", "group": "G"},
        "beta": {"value": 7, "default": 0, "type": "int", "group": "G"},
    }
    assert loading.params_flat(params) == {"alpha": 1.5, "beta": 7}
    network = PythonModelNetwork("module:tests.python_model_stub", params)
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
    add_python_model_network(project, "module:tests.python_model_stub", params)
    out = tmp_path / "roundtrip.nseq"
    project.save(out, ALL)
    with zipfile.ZipFile(out) as zf:
        metadata = json.loads(zf.read("project_metadata.json"))
    # No copies for older NeuroSeq versions: the network folder only.
    assert "external_simulate_path" not in metadata
    reloaded = _require(Project(out))
    assert reloaded.source == "module:tests.python_model_stub"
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
                    "external_simulate_path": "module:tests.python_model_stub",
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
    add_python_model_network(project, "module:tests.python_model_stub")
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
        LOADER,
        SimpleNamespace(
            import_module=lambda name: SimpleNamespace(get_simulator=lambda: backend)
        ),
    )
    loaded = Project(archive)
    assert migrated == ([loaded] if hook else [])
    assert loaded.stim_arrays["input"].units == ("mV" if hook else "1")
    assert not loaded.dirty


def test_a_failing_migration_keeps_the_simulator_loaded(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    project = Project()
    add_python_model_network(project, "module:tests.python_model_stub")
    archive = tmp_path / "custom.nseq"
    project.save(archive, ALL)

    def boom(network, project) -> None:
        raise RuntimeError("boom")

    backend = SimpleNamespace(simulate=lambda *a, **k: None, migrate_network=boom)
    monkeypatch.setattr(
        LOADER,
        SimpleNamespace(
            import_module=lambda name: SimpleNamespace(get_simulator=lambda: backend)
        ),
    )
    with caplog.at_level("ERROR"):
        loaded = Project(archive)
    network = _require(loaded)
    assert network.simulator is backend and callable(network.simulate_function)
    assert "Migration of network" in caplog.text and "boom" in caplog.text


# Running ----------------------------------------------------------------------------
def _simulating_project(simulate) -> tuple[Project, PythonModelNetwork]:
    project = Project()
    project.add_stim_array(
        StimArray("offset", StimType.External, np.ones((100, 2)), "1", 0.001)
    )
    network = add_python_model_network(project, "module:tests.python_model_stub")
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
    assert network.clock_head_s() == pytest.approx(0.08)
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


def test_a_run_longer_than_the_protocol_repeats_it() -> None:
    received: list[np.ndarray] = []

    def simulate(stims, seconds, params=None):
        received.append(np.asarray(stims["offset"]["array"]))
        return _experiment(seconds)

    project, network = _simulating_project(simulate)
    project.run_network(0.25, network.id)
    # The protocol (100 rows) repeats to the run's end; the design stays.
    assert received[0].shape[0] == 250
    np.testing.assert_array_equal(received[0], 1)
    assert project.stim_arrays["offset"].values.shape[0] == 100
    # The next run starts at the clock: zeros before it in network time.
    project.run_network(0.05, network.id)
    assert received[1].shape[0] == 300
    np.testing.assert_array_equal(received[1][:250], 0)
    np.testing.assert_array_equal(received[1][250:], 1)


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
    assert network.clock_head_s() == 0.0


def test_a_simulate_returning_no_experiment_fails() -> None:
    project, network = _simulating_project(lambda *a, **k: "nonsense")
    handle = project.run_network(0.01, network.id)
    assert handle.status == RunStatus.FAILED
    assert "not an Experiment" in (handle.error or "")


def test_model_runs_through_the_network() -> None:
    from tests.python_model_stub import create_project

    project = create_project()
    network = _require(project)
    project.run_network(0.2)
    group = project.experiments[project.session_group_name(network.id)]
    names = {d.name for d in group.data if not isinstance(d, InputData)}
    assert names == {"v"}
    assert {d.name for d in group.data if isinstance(d, InputData)} == set(
        project.stim_arrays
    )


def test_a_new_python_model_network_knows_its_inputs_before_running() -> None:
    from neuroseq.project import Project
    from neuroseq.stimulation.stim import StimArray
    from neuroseq.stimulation.stim import StimType

    project = Project()
    project.add_stim_array(
        StimArray(
            "drive", StimType.Excitation, np.ones((10, 2), np.float32), "a.u.", 0.01
        )
    )
    network = PythonModelNetwork("")
    project.add_network(network)
    assert [i.port for i in network.capabilities().inputs] == ["drive"]
    project.stim_arrays = {}
    assert network.capabilities().inputs == ()
