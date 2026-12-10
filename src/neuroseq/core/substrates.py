"""Substrate adapters and the process-wide registry that finds them.

Built-in adapters are the ``adapter`` modules of the subpackages that
``neuroseq.substrates.BUILTIN`` lists, imported lazily (core never names a
substrate); third-party adapters register through the
``neuroseq.substrates`` entry-point group. An adapter that fails to import
is recorded in :func:`unavailable_substrates` instead of raising.
"""

from __future__ import annotations

import importlib
import logging
from abc import ABC
from abc import abstractmethod
from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from importlib import metadata
from typing import Any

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


@dataclass
class ArchivePayload:
    """A network as stored in a project archive.

    ``manifest`` is JSON and holds at least "kind", "adapter_version" and
    "schema"; ``blobs`` maps relative paths to bytes.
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
    #: Store its run history once, as a data group (``history_readout()``).
    store_history: bool = False


class BaseAdapter(ABC):
    """What a substrate's adapter is: every adapter subclasses this.

    The four abstract methods and the identity attributes are required.
    Everything else is optional: it has a default here that means "this
    substrate has nothing to add", and the app calls it unconditionally.
    ``core.extensions.CONTRACT`` lists every member with its meaning.
    """

    # Identity (required) -------------------------------------------------
    kind: str
    display_name: str
    version: str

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
    #: Its networks keep the project's imaging state (segmentation, videos);
    #: ``ops`` is then what projects do with them.
    holds_imaging_state: bool = False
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

    @property
    def ops(self) -> Any:
        """Project operations of an imaging substrate (holds_imaging_state)."""
        return None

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
        """``include_state``: also save run state (e.g. Brian2 checkpoints)."""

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

    # Projects (optional) --------------------------------------------------------
    def adopt(self, network: NeuralNetwork) -> NeuralNetwork | None:
        """A network of this kind replacing ``network`` of another kind
        (e.g. one saved before this substrate existed); None keeps it."""
        return None

    def read_v2_archive(
        self,
        zf: Any,
        metadata: Mapping[str, Any],
        entries: list[dict],
        report: Any = None,
        *,
        include_state: bool = True,
        require_model: bool = True,
    ) -> list[LegacyNetwork]:
        """Its networks in a version-2 archive."""
        return []

    def begin_project_load(self, project: Any, zf: Any, metadata: dict) -> None:
        """Before a project's networks load: read what it keeps outside them."""
        return None

    def finish_project_load(self, project: Any) -> None:
        """After a project's networks and links loaded."""
        return None

    def save_project_state(
        self, project: Any, zf: Any, metadata: dict, options: Any
    ) -> None:
        """Before a project is written: store what it keeps outside networks."""
        return None

    def read_import_state(self, zf: Any) -> Any:
        """What it keeps with imported data (None: nothing)."""
        return None

    def apply_import_state(self, project: Any, extras: Any) -> None:
        """Use what read_import_state() returned."""
        return None

    def neurons_trimmed(self, project: Any, kept_ids: list[int]) -> None:
        """The project dropped neurons; ``kept_ids`` remain."""
        return None

    def neuron_count_hint(self, project: Any) -> int:
        """Neurons the project implies through this substrate (0: none)."""
        return 0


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


def imaging_substrate() -> BaseAdapter | None:
    """The substrate whose networks keep a project's imaging state
    (segmentation, calcium videos, delivery settings: an adapter with
    ``holds_imaging_state``), if one is available."""
    return next((a for a in substrates() if a.holds_imaging_state), None)


def imaging_ops() -> Any:
    """What projects do with the imaging substrate's networks (the biological
    adapter's ``ops``: calcium videos, segmentation, acquisitions, ...);
    None when no substrate keeps imaging state."""
    adapter = imaging_substrate()
    return adapter.ops if adapter is not None else None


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
