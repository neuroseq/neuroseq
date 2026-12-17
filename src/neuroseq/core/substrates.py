"""Substrate adapters and the process-wide registry that finds them.

Built-in adapters are the ``adapter`` modules of the subpackages that
``neuroseq.substrates.BUILTIN`` lists, imported lazily (core never names a
substrate); third-party adapters register through the
``neuroseq.substrates`` entry-point group (installed packages or local
repositories in ``substrates/private``). An adapter that fails to import
is recorded in :func:`unavailable_substrates` instead of raising.
"""

from __future__ import annotations

import functools
import importlib
import logging
import os
import sys
import tomllib
from abc import ABC
from abc import abstractmethod
from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from importlib import metadata
from pathlib import Path
from typing import Any

from neuroseq.core.extensions import KeepsProjectState
from neuroseq.core.network import NeuralNetwork

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "neuroseq.substrates"

#: Package of the bundled substrates; its ``BUILTIN`` names their
#: subpackages, in menu order.
BUILTIN_PACKAGE = "neuroseq.substrates"


def _builtin_names() -> tuple[str, ...]:
    return tuple(getattr(importlib.import_module(BUILTIN_PACKAGE), "BUILTIN", ()))


def builtin_substrate_modules() -> tuple[str, ...]:
    """The adapter modules of the bundled substrates."""
    return tuple(f"{BUILTIN_PACKAGE}.{name}.adapter" for name in _builtin_names())


def private_substrate_directory() -> Path:
    """Ignored local repositories next to the bundled substrates."""
    package = importlib.import_module(BUILTIN_PACKAGE)
    assert package.__file__ is not None
    return Path(package.__file__).parent / "private"


def _private_entry_points() -> tuple[metadata.EntryPoint, ...]:
    """Read the same entry-point contract from local source checkouts.

    Add all checkout source roots before importing adapters: a substrate
    may depend on another library checked out in this directory. Keep them
    importable for lazy GUI and simulation imports throughout the process.
    """
    if os.environ.get("NEUROSEQ_PRIVATE_SUBSTRATES", "1") == "0":
        return ()
    root = private_substrate_directory()
    if not root.is_dir():
        return ()
    entries = []
    for project_file in sorted(root.glob("*/pyproject.toml")):
        try:
            with project_file.open("rb") as stream:
                config = tomllib.load(stream)
            declared = (
                config.get("project", {})
                .get("entry-points", {})
                .get(ENTRY_POINT_GROUP, {})
            )
            project_entries = [
                metadata.EntryPoint(name=name, value=value, group=ENTRY_POINT_GROUP)
                for name, value in declared.items()
            ]
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            _unavailable[project_file.parent.name] = f"{type(exc).__name__}: {exc}"
            logger.warning("Could not read private substrate %s: %s", project_file, exc)
            continue
        # Some repositories keep their integration package at the root and
        # the underlying model library under src/.
        for source in (project_file.parent, project_file.parent / "src"):
            if source.is_dir() and str(source) not in sys.path:
                sys.path.insert(0, str(source))
        entries.extend(project_entries)
    importlib.invalidate_caches()
    return tuple(entries)


@dataclass
class ArchivePayload:
    """A network as stored in a project archive.

    ``manifest`` is JSON and holds at least "kind" and "schema"; ``blobs`` maps relative paths to bytes.
    """

    manifest: dict[str, Any]
    blobs: dict[str, bytes] = field(default_factory=dict)


@dataclass
class LegacyNetwork:
    """A network an adapter read from a version-2 archive
    (``read_v2_archive``)."""

    network: NeuralNetwork
    #: Make it the active network (else the first runnable one becomes so).
    activate: bool = False
    #: Store its run history once, as a data group (the network
    #: KeepsHistory).
    store_history: bool = False


class BaseAdapter(ABC):
    """What a substrate's adapter is: every adapter subclasses this.

    The four abstract methods and the identity attributes are required.
    Everything else here is optional: it has a default that means "this
    substrate has nothing to add", and the app uses it unconditionally.
    What only some substrates do is a feature protocol in core.extensions
    (KeepsProjectState, ReadsOlderFiles, AdoptsOtherKinds).
    ``core.extensions.CONTRACT`` lists every member with its meaning.
    """

    # Identity (required) -------------------------------------------------
    kind: str
    display_name: str

    # Identity and registry (optional) --------------------------------------
    #: Networks of this kind one project may hold (None: no limit).
    max_per_project: int | None = None
    #: Kinds this substrate was saved as before a rename.
    legacy_kinds: tuple[str, ...] = ()
    #: Created in every new project (File > New with defaults).
    in_new_projects: bool = False
    #: Module holding its SUBSTRATE_GUI (None: the ``gui`` package next to
    #: the adapter's module).
    gui_module: str | None = None
    #: Its networks stand for imported recordings.
    holds_imported_data: bool = False
    #: Saved even when the user leaves network definitions out.
    always_saved: bool = False
    #: Folders of analysis plugins it brings.
    analysis_plugin_dirs: tuple[Any, ...] = ()
    #: Offered in menus only in developer mode (e.g. the template substrate);
    #: scripts and saved projects can always use it.
    developer_only: bool = False

    @property
    def default_network_name(self) -> str:
        """The name of a new network of this kind (made unique)."""
        return self.display_name

    # Networks (required) ---------------------------------------------------
    @abstractmethod
    def default_config(self) -> dict[str, Any]: ...

    @abstractmethod
    def create(
        self,
        config: Mapping[str, Any],
        *,
        name: str,
        network_id: str | None = None,
    ) -> NeuralNetwork: ...

    @abstractmethod
    def to_archive(
        self, network: NeuralNetwork, *, include_state: bool = True
    ) -> ArchivePayload:
        """``include_state``: also save run state (e.g. simulator checkpoints)."""

    @abstractmethod
    def from_archive(
        self,
        payload: ArchivePayload,
        *,
        network_id: str,
        name: str,
        report: Callable[[int], None] | None = None,
    ) -> NeuralNetwork: ...

    # App lifecycle and settings (optional) ------------------------------------
    def on_app_start(self) -> None:
        """Called once when the application starts."""
        return None

    def load_settings(
        self, stored: Mapping[str, Any] | None, config: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Its app-level settings, cleaned (``config``: the whole config
        file, for keys an older version kept elsewhere)."""
        return dict(stored) if isinstance(stored, Mapping) else {}

    def apply_settings(self, values: Mapping[str, Any]) -> None:
        """Use changed app-level settings."""
        return None


class PrivateBackendMissing(ImportError):
    """A substrate whose implementation is a private package that is not
    installed (its public adapter only names it)."""


def private_adapter(kind: str, module: str, display_name: str) -> BaseAdapter:
    """The adapter a private package ``module`` implements for ``kind``.

    Public NeuroSeq ships only a thin adapter module for substrates whose
    code is given on request: it calls this, so without the package the
    substrate is listed as unavailable (with the reason) and saved networks
    of that kind are kept unchanged (UnavailableNetwork)."""
    try:
        loaded = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        top = module.split(".", 1)[0]
        if exc.name not in (module, top):
            raise  # the package is there, but something it needs is not
        raise PrivateBackendMissing(
            f"{display_name} needs the private package '{top}', available on request."
        ) from None
    adapter = getattr(loaded, "ADAPTER", None)
    if not isinstance(adapter, BaseAdapter) or adapter.kind != kind:
        raise ImportError(f"{module} has no ADAPTER of kind {kind!r}.")
    return adapter


_developer_mode = False


def set_developer_mode(on: bool) -> None:
    """Offer developer-only substrates in menus (the app's developer setting)."""
    global _developer_mode
    _developer_mode = bool(on)


def offered(adapter: BaseAdapter) -> bool:
    """Whether menus offer ``adapter`` ("Add network", "New project with")."""
    return _developer_mode or not adapter.developer_only


_registry: dict[str, BaseAdapter] = {}
#: A renamed substrate's former kind -> its kind (adapter.legacy_kinds).
_legacy_kinds: dict[str, str] = {}
_unavailable: dict[str, str] = {}
_discovered = False


def register_substrate(adapter: BaseAdapter) -> None:
    """Register ``adapter``; its ``legacy_kinds`` (kinds it was saved as
    before a rename) find it too."""
    if not isinstance(adapter, BaseAdapter):
        raise TypeError(
            f"{type(adapter).__name__} is not a substrate adapter: subclass "
            "neuroseq.core.substrates.BaseAdapter."
        )
    if adapter.kind in _registry and _registry[adapter.kind] is not adapter:
        raise ValueError(f"A substrate of kind {adapter.kind!r} is already registered.")
    _registry[adapter.kind] = adapter
    for legacy in adapter.legacy_kinds:
        _legacy_kinds[legacy] = adapter.kind


def current_kind(kind: str) -> str:
    """``kind``, or the kind a renamed substrate has now."""
    _discover()
    return _legacy_kinds.get(kind, kind)


def _discover() -> None:
    global _discovered
    if _discovered:
        return
    _discovered = True
    local_entries = _private_entry_points()
    for module in builtin_substrate_modules():
        prefix = BUILTIN_PACKAGE + "."
        # Failures are listed by kind (the subpackage name).
        name = (
            module[len(prefix) :].split(".")[0] if module.startswith(prefix) else module
        )
        try:
            # Modules register on first import; ADAPTER re-registers after a
            # registry reset (the import is cached then).
            adapter = getattr(importlib.import_module(module), "ADAPTER", None)
            if adapter is not None:
                register_substrate(adapter)
        except PrivateBackendMissing as exc:
            _unavailable[name] = str(exc)
            logger.info("Substrate %s unavailable: %s", name, exc)
        except Exception as exc:
            _unavailable[name] = f"{type(exc).__name__}: {exc}"
            logger.warning("Substrate module %s unavailable: %s", module, exc)
    try:
        entry_points = tuple(metadata.entry_points(group=ENTRY_POINT_GROUP))
    except Exception as exc:  # pragma: no cover - broken metadata
        logger.warning("Could not read substrate entry points: %s", exc)
        entry_points = ()
    local_names = {entry.name for entry in local_entries}
    entries = (*local_entries, *(e for e in entry_points if e.name not in local_names))
    for entry_point in entries:
        try:
            loaded = entry_point.load()
            adapter = loaded() if isinstance(loaded, type) else loaded
            register_substrate(adapter)
        except Exception as exc:
            _unavailable[entry_point.name] = f"{type(exc).__name__}: {exc}"
            logger.warning("Substrate plugin %s unavailable: %s", entry_point.name, exc)


def substrate(kind: str) -> BaseAdapter | None:
    """The adapter of ``kind`` (also found by a kind it had before a rename)."""
    _discover()
    return _registry.get(_legacy_kinds.get(kind, kind))


def substrates() -> tuple[BaseAdapter, ...]:
    """The registered adapters: the bundled ones in ``BUILTIN`` order (the
    menu order), then plugins in registration order."""
    _discover()
    order = {kind: k for k, kind in enumerate(_builtin_names())}
    return tuple(
        sorted(_registry.values(), key=lambda a: order.get(a.kind, len(order)))
    )


@functools.cache
def _distribution_version(package: str) -> str:
    for name in metadata.packages_distributions().get(package, [package]):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    try:
        return str(getattr(importlib.import_module(package), "__version__", ""))
    except ModuleNotFoundError:
        return ""


def code_version(network: NeuralNetwork) -> str:
    """The version of the package ``network``'s code comes from (NeuroSeq
    for its own substrates, else the plugin's distribution); "" when it
    cannot be told. Recorded in run provenance."""
    return _distribution_version(type(network).__module__.split(".", 1)[0])


def imaging_substrate() -> BaseAdapter | None:
    """The substrate whose networks keep a project's imaging state
    (segmentation, calcium videos, delivery settings: the adapter that
    KeepsProjectState), if one is available."""
    return next((a for a in substrates() if isinstance(a, KeepsProjectState)), None)


def imaging_ops() -> Any:
    """What projects do with the imaging substrate's networks (the biological
    adapter's ``ops``: calcium videos, segmentation, acquisitions, ...);
    None when no substrate keeps imaging state."""
    adapter = imaging_substrate()
    return adapter.ops if isinstance(adapter, KeepsProjectState) else None


def imported_data_substrate() -> BaseAdapter | None:
    """The substrate whose networks stand for imported recordings (an
    adapter with ``holds_imported_data``), if one is available."""
    return next((a for a in substrates() if a.holds_imported_data), None)


def unavailable_substrates() -> dict[str, str]:
    _discover()
    return dict(_unavailable)


def _reset_registry_for_tests() -> None:
    global _discovered
    _registry.clear()
    _legacy_kinds.clear()
    _unavailable.clear()
    _discovered = False
