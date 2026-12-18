"""The application's default example, independent of optional substrates."""

from neuroseq.example_projects._registry import preferred_project
from neuroseq.example_projects.networks.sinus_offset_project import sinus_offset_project
from neuroseq.project import Project


def default_project() -> Project:
    preferred = preferred_project()
    return preferred if preferred is not None else sinus_offset_project()
