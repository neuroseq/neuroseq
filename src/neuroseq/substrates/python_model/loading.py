"""Resolving a Python model's source to its simulator and simulate function.

``source`` is either a path to a ``.py`` file defining ``simulate`` (loaded
with runpy) or ``neuroseq:<module>``, resolving to
``neuroseq.python_models.<module>``: its ``get_simulator()`` (or ``NN()``)
object's ``simulate`` when it has one, else the module's ``simulate``.
"""

from __future__ import annotations

import importlib
import inspect
import runpy
from collections.abc import Callable
from collections.abc import Mapping
from typing import Any

BUILTIN_PREFIX = "neuroseq:"
MODULE_PREFIX = "module:"
_source_aliases: dict[str, str] = {}


def register_source_alias(old: str, source: str) -> None:
    """Let an optional package resolve sources saved before it moved out."""
    _source_aliases[old] = source


def resolve(source: str) -> tuple[Any, Callable[..., Any]]:
    """(simulator object or None, simulate function) for ``source``."""
    source = _source_aliases.get(source, source)
    if source.startswith((BUILTIN_PREFIX, MODULE_PREFIX)):
        qualified = (
            f"neuroseq.python_models.{source[len(BUILTIN_PREFIX) :]}"
            if source.startswith(BUILTIN_PREFIX)
            else source[len(MODULE_PREFIX) :]
        )
        try:
            module = importlib.import_module(qualified)
        except ModuleNotFoundError as exc:
            if exc.name != qualified:
                raise
            # e.g. a model that became a substrate of its own, given on request
            raise ModuleNotFoundError(
                f"{source} is not part of this NeuroSeq; the substrate that "
                "runs it may need a private package.",
                name=qualified,
            ) from None
        simulator = None
        if hasattr(module, "get_simulator"):
            simulator = module.get_simulator()
        elif hasattr(module, "NN"):
            simulator = module.NN()
        if simulator is not None and hasattr(simulator, "simulate"):
            return simulator, simulator.simulate
        if hasattr(module, "simulate"):
            return simulator, module.simulate
        raise AttributeError(f"Module {qualified} has no simulator entry point")
    return None, runpy.run_path(source)["simulate"]


def params_flat(params: Mapping[str, Mapping[str, Any]]) -> dict[str, object]:
    """``{name: value}`` from the parameter-tree schema
    ``{name: {value, default, type, group, description}}``."""
    return {name: entry["value"] for name, entry in params.items()}


def accepts_progress(simulate: Callable[..., Any]) -> bool:
    """Whether ``simulate`` takes a ``progress`` keyword (old-style
    third-party simulators do not)."""
    try:
        return "progress" in inspect.signature(simulate).parameters
    except (TypeError, ValueError):
        return False
