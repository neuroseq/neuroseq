"""Substrate adapters and the process-wide registry that finds them.

Built-in adapters are imported lazily by module path (so core never imports
a substrate statically); third-party adapters register through the
``neuroseq.substrates`` entry-point group. An adapter that fails to import
is recorded in :func:`unavailable_substrates` instead of raising.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from importlib import metadata
from typing import Any
from typing import Protocol

from neuroseq.core.network import NeuralNetwork

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "neuroseq.substrates"

#: Modules that register a built-in adapter when imported. Later phases add
#: to this tuple.
BUILTIN_SUBSTRATE_MODULES: tuple[str, ...] = (
    "neuroseq.substrates.brian2.adapter",
    "neuroseq.substrates.python_model.adapter",
    "neuroseq.substrates.bss2.adapter",
    "neuroseq.substrates.slice.adapter",
    "neuroseq.substrates.recorded.adapter",
)


@dataclass
class ArchivePayload:
    """A network as stored in a project archive.

    ``manifest`` is JSON and holds at least "kind", "adapter_version" and
    "schema"; ``blobs`` maps relative paths to bytes.
    """

    manifest: dict[str, Any]
    blobs: dict[str, bytes] = field(default_factory=dict)


class SubstrateAdapter(Protocol):
    kind: str
    display_name: str
    version: str
    max_per_project: int | None

    def default_config(self) -> dict[str, Any]: ...

    def create(
        self,
        config: Mapping[str, Any],
        *,
        name: str,
        network_id: str | None = None,
    ) -> NeuralNetwork: ...

    def to_archive(
        self, network: NeuralNetwork, *, include_state: bool = True
    ) -> ArchivePayload:
        """``include_state``: also save run state (e.g. Brian2 checkpoints)."""
        ...

    def from_archive(
        self,
        payload: ArchivePayload,
        *,
        network_id: str,
        name: str,
        report: Callable[[int], None] | None = None,
    ) -> NeuralNetwork: ...


_registry: dict[str, SubstrateAdapter] = {}
_unavailable: dict[str, str] = {}
_discovered = False


def register_substrate(adapter: SubstrateAdapter) -> None:
    if adapter.kind in _registry and _registry[adapter.kind] is not adapter:
        raise ValueError(f"A substrate of kind {adapter.kind!r} is already registered.")
    _registry[adapter.kind] = adapter


def _discover() -> None:
    global _discovered
    if _discovered:
        return
    _discovered = True
    for module in BUILTIN_SUBSTRATE_MODULES:
        try:
            # Modules register on first import; ADAPTER re-registers after a
            # registry reset (the import is cached then).
            adapter = getattr(importlib.import_module(module), "ADAPTER", None)
            if adapter is not None:
                register_substrate(adapter)
        except Exception as exc:
            _unavailable[module] = f"{type(exc).__name__}: {exc}"
            logger.warning("Substrate module %s unavailable: %s", module, exc)
    try:
        entry_points = metadata.entry_points(group=ENTRY_POINT_GROUP)
    except Exception as exc:  # pragma: no cover - broken metadata
        logger.warning("Could not read substrate entry points: %s", exc)
        return
    for entry_point in entry_points:
        try:
            loaded = entry_point.load()
            adapter = loaded() if isinstance(loaded, type) else loaded
            register_substrate(adapter)
        except Exception as exc:
            _unavailable[entry_point.name] = f"{type(exc).__name__}: {exc}"
            logger.warning("Substrate plugin %s unavailable: %s", entry_point.name, exc)


def substrate(kind: str) -> SubstrateAdapter | None:
    _discover()
    return _registry.get(kind)


def substrates() -> tuple[SubstrateAdapter, ...]:
    _discover()
    return tuple(_registry.values())


def unavailable_substrates() -> dict[str, str]:
    _discover()
    return dict(_unavailable)


def _reset_registry_for_tests() -> None:
    global _discovered
    _registry.clear()
    _unavailable.clear()
    _discovered = False
