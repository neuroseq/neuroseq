"""Data processing tools as plugins (Qt-free interface; see
neuroseq.processing): cell segmentation, trace extraction, ... A tool's
GUI (import dialogs, menu entries) is contributed from its ``gui`` package
(``PROCESSING_GUI``). What each role must provide: core.roles
(Segmenter, TraceExtractor)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from neuroseq.core.plugins import PluginRegistry


class ProcessingRole(StrEnum):
    #: Finds cells in a field-of-view image (-> neuroseq.segmentation).
    SEGMENTER = "segmenter"
    #: Extracts per-cell traces (and spikes) from an imaging movie.
    TRACE_EXTRACTOR = "trace_extractor"


class BaseProcessingPlugin:
    """What a processing plugin is: every processing tool subclasses this.

    ``key``, ``display_name`` and ``roles`` are required, plus what its
    roles require (core.roles.REQUIRED, e.g. a segmenter's
    read_segmentation). Every optional member has a default here. Spike
    deconvolution is opted into by providing ``deconvolve``
    (core.roles.Deconvolves).
    """

    key: str
    display_name: str
    #: ProcessingRole values (a plugin of both families also has DeviceRole ones).
    roles: frozenset[str] = frozenset()
    version: str = "1"
    #: Module holding its PROCESSING_GUI (None: the ``gui`` package next to
    #: the adapter's module).
    gui_module: str | None = None

    @property
    def short_name(self) -> str:
        """Its name in compact places (default: display_name)."""
        return self.display_name

    # Its settings in a network's state ------------------------------------------
    def state_from_metadata(self, metadata: dict) -> Any:
        """Its settings for one network, read from saved network state
        (None: it has none there)."""
        return None

    def state_to_metadata(self, settings: Any) -> dict:
        """``settings`` as saved network-state keys."""
        return {}

    def state_metadata_keys(self) -> tuple[str, ...]:
        """The saved keys it owns (kept while the plugin is missing)."""
        return ()

    # Segmenter ------------------------------------------------------------------
    def segmentation_background(self, path: Any) -> Any:
        """The image a saved segmentation was made on (None: unknown)."""
        return None


REGISTRY: PluginRegistry[BaseProcessingPlugin] = PluginRegistry(
    "neuroseq.processing", "neuroseq.processing", BaseProcessingPlugin
)


def tools() -> tuple[BaseProcessingPlugin, ...]:
    return REGISTRY.all()


def tool(key: str | None) -> BaseProcessingPlugin | None:
    return REGISTRY.get(key) if key else None


def tools_with_role(role: ProcessingRole) -> tuple[BaseProcessingPlugin, ...]:
    return REGISTRY.with_role(role)


def default_tool(role: ProcessingRole) -> BaseProcessingPlugin | None:
    found = tools_with_role(role)
    return found[0] if found else None
