from collections.abc import Callable
from functools import wraps

from neuroseq.project import Project

ExampleProjectGenerator = Callable[[], Project]

example_projects: dict[str, dict[str, ExampleProjectGenerator]] = {}


#: The kind of network each example uses (example name -> menu label of
#: "By network kind"); examples not listed use simulator models.
example_kinds: dict[str, str] = {}
_default_example: ExampleProjectGenerator | None = None
_default_project: ExampleProjectGenerator | None = None


def register_example_project(
    name: str, section: str, kind: str | None = None, *, default: bool = False
):
    """
    Decorator used to register example project generator functions so that they will be displayed in the GUI

    Substrate packages may register examples too (when their adapter module
    is imported by the substrate registry).

    Args:
        name: The name shown in the GUI (e.g., "Non-linear").
        section: Submenu section in "Open example project".
        kind: Group of "By network kind" (default: simulator models).
        default: Use this factory for the application's default example.
    """
    if kind is not None:
        example_kinds[name] = kind

    def decorator(func: ExampleProjectGenerator) -> ExampleProjectGenerator:
        global _default_example

        @wraps(func)
        def wrapped() -> Project:
            project = func()
            project.project_name = name
            project.project_section = section
            # Built up via Project's own mutating API (add_stim_array, etc.),
            # which marks dirty as a side effect - but nobody has actually
            # edited anything yet, so this shouldn't trigger a save prompt
            # the moment it's opened (issue #535).
            project.dirty = False
            return project

        example_projects.setdefault(section, {})[name] = wrapped
        if default:
            _default_example = wrapped
        return wrapped

    return decorator


def preferred_example_project() -> Project | None:
    """The default example offered by an available substrate, when provided."""
    from neuroseq.core.substrates import substrates

    substrates()
    return _default_example() if _default_example is not None else None


def register_default_project(factory: ExampleProjectGenerator) -> None:
    """An optional substrate's initial workspace, without tutorial additions."""
    global _default_project
    _default_project = factory


def preferred_project() -> Project | None:
    from neuroseq.core.substrates import substrates

    substrates()
    return _default_project() if _default_project is not None else None
