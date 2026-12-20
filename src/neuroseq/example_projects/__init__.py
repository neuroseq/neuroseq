"""Public examples; optional substrate packages register their own."""

from neuroseq.example_projects._registry import ExampleProjectGenerator
from neuroseq.example_projects._registry import example_projects
from neuroseq.example_projects._registry import register_example_project
from neuroseq.example_projects.networks.default_project import default_project
from neuroseq.example_projects.networks.getting_started_project import (
    getting_started_project,
)

__all__ = [
    "ExampleProjectGenerator",
    "example_projects",
    "register_example_project",
    "default_project",
    "getting_started_project",
]
