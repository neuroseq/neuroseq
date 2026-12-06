"""Data processing tools as plugins (Qt-free interface; see
neuroseq.processing): cell segmentation, trace extraction, ... A tool's
GUI (import dialogs, menu entries) is contributed from its ``gui`` package
(``PROCESSING_GUI``). What each role must provide: core.roles
(Segmenter, TraceExtractor)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any
from typing import Protocol

from neuroseq.core.plugins import PluginRegistry


class ProcessingRole(StrEnum):
    #: Finds cells in a field-of-view image (-> neuroseq.segmentation).
    SEGMENTER = "segmenter"
    #: Extracts per-cell traces (and spikes) from an imaging movie.
    TRACE_EXTRACTOR = "trace_extractor"


class ProcessingPlugin(Protocol):
    key: str
    display_name: str
    roles: frozenset[ProcessingRole]


REGISTRY: PluginRegistry[Any] = PluginRegistry(
    "neuroseq.processing", "neuroseq.processing"
)


def tools() -> tuple[Any, ...]:
    return REGISTRY.all()


def tool(key: str | None) -> Any:
    return REGISTRY.get(key) if key else None


def tools_with_role(role: ProcessingRole) -> tuple[Any, ...]:
    return REGISTRY.with_role(role)


def default_tool(role: ProcessingRole) -> Any:
    found = tools_with_role(role)
    return found[0] if found else None
