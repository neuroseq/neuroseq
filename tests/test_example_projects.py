"""Public examples and optional providers of initial projects."""

from neuroseq.example_projects import _registry
from neuroseq.example_projects import default_project
from neuroseq.example_projects import getting_started_project
from neuroseq.project import Project


def test_optional_substrate_can_supply_the_initial_workspace(monkeypatch) -> None:
    monkeypatch.setattr(_registry, "_default_project", None)
    project = Project()
    _registry.register_default_project(lambda: project)
    assert default_project() is project


def test_optional_substrate_can_supply_the_preferred_example(monkeypatch) -> None:
    monkeypatch.setattr(_registry, "_default_example", None)
    monkeypatch.setattr(_registry, "example_projects", {})
    monkeypatch.setattr(_registry, "example_kinds", {})
    project = Project()

    @_registry.register_example_project("Optional example", "Optional", default=True)
    def example():
        return project

    assert _registry.preferred_example_project() is project
    assert example is _registry.example_projects["Optional"]["Optional example"]


def test_default_project_is_blank_without_a_provider(monkeypatch) -> None:
    monkeypatch.setattr(_registry, "_default_project", None)
    project = default_project()
    assert project.active_network() is None
    assert list(project.stim_arrays) == ["stimulus"]
    assert not project.dirty


def test_getting_started_project_is_blank_without_optional_plugins(monkeypatch) -> None:
    monkeypatch.setattr(_registry, "_default_example", None)
    project = getting_started_project()
    assert project.project_name == "Getting Started Project"
    assert project.active_network() is None
    assert list(project.stim_arrays) == ["stimulus"]
    assert not project.dirty
