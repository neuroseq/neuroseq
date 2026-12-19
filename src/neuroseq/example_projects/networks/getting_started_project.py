"""The preferred plugin example, or a blank workspace when none is available."""

from neuroseq.example_projects._registry import preferred_example_project
from neuroseq.example_projects._registry import register_example_project
from neuroseq.project import Project


@register_example_project("Getting Started Project", section="Basics")
def getting_started_project() -> Project:
    """Use the available tutorial provider, with editable input as a fallback."""
    from neuroseq.startup_dialog import new_blank_project

    preferred = preferred_example_project()
    if preferred is not None:
        return preferred
    return new_blank_project()
