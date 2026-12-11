from collections.abc import Callable
from functools import wraps

from neuroseq.project import Project

ExampleProjectGenerator = Callable[[], Project]

example_projects: dict[str, dict[str, ExampleProjectGenerator]] = {}


#: The kind of network each example uses (example name -> menu label of
#: "By network kind"); examples not listed use Brian2 models.
example_kinds: dict[str, str] = {}


def register_example_project(name: str, section: str, kind: str | None = None):
    """
    Decorator used to register example project generator functions so that they will be displayed in the GUI

    Substrate packages may register examples too (when their adapter module
    is imported by the substrate registry).

    Args:
        name: The name shown in the GUI (e.g., "Non-linear").
        section: Submenu section in "Open example project".
        kind: Group of "By network kind" (default: Brian2 models).
    """
    if kind is not None:
        example_kinds[name] = kind

    def decorator(func: ExampleProjectGenerator) -> ExampleProjectGenerator:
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
        return wrapped

    return decorator
