"""Entry points supplied by repositories in the optional plugin directory."""

from __future__ import annotations

import importlib
import logging
import os
import sys
import tomllib
from importlib import metadata
from pathlib import Path

logger = logging.getLogger(__name__)


def private_plugin_directory() -> Path:
    package = importlib.import_module("neuroseq.substrates")
    assert package.__file__ is not None
    return Path(package.__file__).parent / "private"


def private_entry_points(
    group: str,
    *,
    directory: Path | None = None,
    unavailable: dict[str, str] | None = None,
) -> tuple[metadata.EntryPoint, ...]:
    """Discover one plugin family using the installed entry-point contract.

    Add all checkout source roots before importing any adapter, including
    repositories that supply only a dependency. The existing environment
    switch disables local contributions of every family for public tests.
    """
    if os.environ.get("NEUROSEQ_PRIVATE_SUBSTRATES", "1") == "0":
        return ()
    root = directory if directory is not None else private_plugin_directory()
    if not root.is_dir():
        return ()
    entries = []
    for project_file in sorted(root.glob("*/pyproject.toml")):
        try:
            with project_file.open("rb") as stream:
                config = tomllib.load(stream)
            declared = config.get("project", {}).get("entry-points", {}).get(group, {})
            project_entries = [
                metadata.EntryPoint(name=name, value=value, group=group)
                for name, value in declared.items()
            ]
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            problem = f"{type(exc).__name__}: {exc}"
            if unavailable is not None:
                unavailable[project_file.parent.name] = problem
            logger.warning("Could not read private plugin %s: %s", project_file, exc)
            continue
        for source in (project_file.parent, project_file.parent / "src"):
            if source.is_dir() and str(source) not in sys.path:
                sys.path.insert(0, str(source))
        entries.extend(project_entries)
    importlib.invalidate_caches()
    return tuple(entries)
