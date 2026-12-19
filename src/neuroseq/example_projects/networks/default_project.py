"""The initial workspace supplied by a plugin, or a blank project."""

from neuroseq.example_projects._registry import preferred_project
from neuroseq.project import Project


def default_project() -> Project:
    from neuroseq.startup_dialog import new_blank_project

    preferred = preferred_project()
    return preferred if preferred is not None else new_blank_project()
