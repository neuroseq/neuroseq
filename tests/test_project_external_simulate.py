"""Unit tests for `Project` external-simulation state and persistence."""

from __future__ import annotations

import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType


def _full_options() -> SaveLoadOptions:
    return SaveLoadOptions(True, True, True, True)


def test_default_state_is_empty():
    project = Project()
    assert project.external_simulate_path is None
    assert project.external_simulate_params == {}
    assert project.external_simulate_function is None


def test_load_neuroseq_sentinel_resolves_to_callable():
    project = Project()
    project.external_simulate_path = "neuroseq:sinus_offset"
    project.load_NN()
    assert project.external_simulator is not None
    assert callable(project.external_simulate_function)
    assert (
        project.external_simulator.__class__.__module__
        == "neuroseq.example_models.sinus_offset"
    )


def test_load_filesystem_path(tmp_path):
    sim_path = tmp_path / "fake_simulate.py"
    sim_path.write_text(
        textwrap.dedent(
            """
            def simulate(stims_dict, simulation_time, params=None):
                return ("called", simulation_time, params)
            """
        )
    )
    project = Project()
    project.external_simulate_path = str(sim_path)
    project.load_NN()
    assert project.external_simulate_function is not None
    result = project.external_simulate_function({}, 1.0, params={"x": 5})
    assert result == ("called", 1.0, {"x": 5})


def test_load_clears_function_when_path_is_none():
    project = Project()
    project.external_simulate_path = "neuroseq:sinus_offset"
    project.load_NN()
    assert project.external_simulate_function is not None

    project.external_simulate_path = None
    project.load_NN()
    assert project.external_simulate_function is None


def test_params_flat_strips_metadata():
    project = Project()
    project.external_simulate_params = {
        "alpha": {
            "value": 1.5,
            "default": 1.0,
            "type": "float",
            "group": "G",
            "description": "...",
        },
        "beta": {
            "value": 7,
            "default": 0,
            "type": "int",
            "group": "G",
            "description": "...",
        },
    }
    flat = project.external_simulate_params_flat()
    assert flat == {"alpha": 1.5, "beta": 7}


def test_metadata_roundtrip_preserves_external_simulate_state(tmp_path):
    project = Project()
    project.external_simulate_path = "neuroseq:sinus_offset"
    project.external_simulate_params = {
        "num_lat": {
            "value": 12,
            "default": 50,
            "type": "int",
            "group": "Network",
            "description": "Latent neurons.",
        },
    }

    out = tmp_path / "roundtrip.nseq"
    project.save(out, _full_options())

    reloaded = Project(out)
    assert reloaded.external_simulate_path == "neuroseq:sinus_offset"
    assert reloaded.external_simulate_params == project.external_simulate_params
    # function is reconstructed transparently from the path
    assert callable(reloaded.external_simulate_function)


def test_metadata_roundtrip_omits_external_when_unset(tmp_path):
    project = Project()
    out = tmp_path / "roundtrip_empty.nseq"
    project.save(out, _full_options())

    reloaded = Project(out)
    assert reloaded.external_simulate_path is None
    assert reloaded.external_simulate_params == {}
    assert reloaded.external_simulate_function is None


@pytest.mark.parametrize("has_migration", [False, True])
def test_archive_load_supports_optional_backend_migration(
    tmp_path, monkeypatch: pytest.MonkeyPatch, has_migration: bool
) -> None:
    project = Project()
    project.external_simulate_path = "neuroseq:custom_backend"
    project.add_stim_array(
        StimArray("input", StimType.External, np.ones((2, 1)), "1", 0.001)
    )
    archive = tmp_path / "custom_backend.nseq"
    project.save(archive, _full_options())
    migrated: list[Project] = []

    def migrate_project(loaded: Project) -> None:
        # The backend sees the restored stimulus data and archive version.
        assert loaded._loaded_schema_version == 2
        np.testing.assert_array_equal(
            loaded.stim_arrays["input"].values, np.ones((2, 1))
        )
        loaded.stim_arrays["input"].units = "mV"
        migrated.append(loaded)

    backend = SimpleNamespace(simulate=lambda *args, **kwargs: None)
    if has_migration:
        backend.migrate_project = migrate_project
    monkeypatch.setattr(
        "neuroseq.project.importlib.import_module",
        lambda name: SimpleNamespace(get_simulator=lambda: backend),
    )

    loaded = Project(archive)

    assert callable(loaded.external_simulate_function)
    assert migrated == ([loaded] if has_migration else [])
    assert loaded.stim_arrays["input"].units == ("mV" if has_migration else "1")
    assert not loaded.dirty


def test_backend_migration_failure_keeps_simulator_loaded(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    project = Project()
    project.external_simulate_path = "neuroseq:custom_backend"
    archive = tmp_path / "custom_backend.nseq"
    project.save(archive, _full_options())

    def migrate_project(loaded: Project) -> None:
        raise RuntimeError("boom")

    backend = SimpleNamespace(
        simulate=lambda *args, **kwargs: None, migrate_project=migrate_project
    )
    monkeypatch.setattr(
        "neuroseq.project.importlib.import_module",
        lambda name: SimpleNamespace(get_simulator=lambda: backend),
    )

    with caplog.at_level("ERROR"):
        loaded = Project(archive)

    assert loaded.external_simulator is backend
    assert callable(loaded.external_simulate_function)
    assert "backend migration failed" in caplog.text
    assert "boom" in caplog.text
    assert "Failed to resolve external_simulate_path" not in caplog.text


def test_metadata_load_failure_does_not_break_load(tmp_path, monkeypatch):
    project = Project()
    project.external_simulate_path = "neuroseq:not_a_real_module"
    out = tmp_path / "roundtrip_bad.nseq"
    project.save(out, _full_options())

    # Reloading should warn but not raise; function ends up None.
    reloaded = Project(out)
    assert reloaded.external_simulate_path == "neuroseq:not_a_real_module"
    assert reloaded.external_simulate_function is None


def test_private_packages_provide_their_simulate_sources(
    monkeypatch: pytest.MonkeyPatch,
):
    """``neuroseq:<name>`` sources of installed private packages resolve to
    their module; without the package the source says it may be private."""
    from neuroseq import private_extensions

    calls: list[str] = []

    class _Sim:
        def simulate(self, *args, **kwargs):
            return ("ok", args, kwargs)

    simulator = _Sim()
    private = SimpleNamespace(SIMULATE_MODULES={"model_x": "private_pkg.model"})
    monkeypatch.setattr(private_extensions, "extensions", lambda: [private])

    def _fake_import(name: str):
        calls.append(name)
        return SimpleNamespace(get_simulator=lambda: simulator)

    monkeypatch.setattr("neuroseq.project.importlib.import_module", _fake_import)
    project = Project()
    project.external_simulate_path = "neuroseq:model_x"
    project.load_NN()
    assert calls == ["private_pkg.model"]
    assert project.external_simulator is simulator
    assert project.external_simulate_function is not None
    result = project.external_simulate_function({}, 1.0, params={"x": 5})
    assert result == ("ok", ({}, 1.0), {"params": {"x": 5}})


def test_a_missing_bundled_model_says_it_may_be_private():
    project = Project()
    project.external_simulate_path = "neuroseq:no_such_model"
    with pytest.raises(ModuleNotFoundError, match="may need a private"):
        project.load_NN()


def test_load_neuroseq_module_with_NN_class(monkeypatch: pytest.MonkeyPatch):
    class _Backend:
        def simulate(self, *args, **kwargs):
            return ("class-backend", args, kwargs)

    monkeypatch.setattr(
        "neuroseq.project.importlib.import_module",
        lambda name: SimpleNamespace(NN=_Backend),
    )

    project = Project()
    project.external_simulate_path = "neuroseq:dummy"
    project.load_NN()

    assert isinstance(project.external_simulator, _Backend)
    assert project.external_simulate_function is not None
    result = project.external_simulate_function({}, 1.0, params={"x": 5})
    assert result == ("class-backend", ({}, 1.0), {"params": {"x": 5}})


def test_load_neuroseq_module_with_simulate_fallback(monkeypatch: pytest.MonkeyPatch):
    def _simulate(*args, **kwargs):
        return ("module-sim", args, kwargs)

    monkeypatch.setattr(
        "neuroseq.project.importlib.import_module",
        lambda name: SimpleNamespace(simulate=_simulate),
    )

    project = Project()
    project.external_simulate_path = "neuroseq:dummy"
    project.load_NN()

    assert project.external_simulator is None
    assert project.external_simulate_function is _simulate


def test_load_neuroseq_module_without_entrypoint_raises(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        "neuroseq.project.importlib.import_module",
        lambda name: SimpleNamespace(),
    )

    project = Project()
    project.external_simulate_path = "neuroseq:dummy"
    with pytest.raises(AttributeError, match="has no simulator entry point"):
        project.load_NN()
