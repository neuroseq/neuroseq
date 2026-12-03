"""Optional private packages that extend NeuroSeq (given on request).

BrainScaleS-2 delivery and the ELiSe model are not part of public NeuroSeq.
Their code lives in the private packages named here; NeuroSeq uses them
only when they are installed, and otherwise leaves their features out.

What an extension module may offer (all optional):

- ``create_connection(parent)``: an application-wide device connection;
- ``install_workspace(workspace)``: add its controls to a workspace;
- ``SIMULATE_MODULES``: ``{name: module}`` for ``neuroseq:<name>`` sources;
- ``ANALYSIS_PLUGIN_DIR``: a folder of analysis plugins;
- ``register_examples()``: register its example projects.
"""

from __future__ import annotations

import importlib
import logging
from types import ModuleType

logger = logging.getLogger(__name__)

#: Extension key -> private package.
PACKAGES: dict[str, str] = {"bss2": "neuroseq_bss2", "elise": "neuroseq_elise"}

_loaded: dict[str, ModuleType | None] = {}


def extension(key: str) -> ModuleType | None:
    """The installed private package for ``key``, or None."""
    if key not in _loaded:
        package = PACKAGES[key]
        try:
            _loaded[key] = importlib.import_module(package)
        except ModuleNotFoundError as exc:
            if exc.name != package:
                logger.warning("Private package %s failed to load: %s", package, exc)
            _loaded[key] = None
    return _loaded[key]


def extensions() -> list[ModuleType]:
    """The installed private packages."""
    return [module for key in PACKAGES if (module := extension(key)) is not None]


def simulate_module(name: str) -> str | None:
    """The module behind the ``neuroseq:<name>`` simulate source an installed
    private package provides, or None."""
    for module in extensions():
        target = getattr(module, "SIMULATE_MODULES", {}).get(name)
        if target:
            return str(target)
    return None


def _reset_for_tests() -> None:
    _loaded.clear()
