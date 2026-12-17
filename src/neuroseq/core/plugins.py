"""A registry of plugins of one family (devices, processing tools).

Bundled plugins are the ``adapter`` modules of the subpackages a package
lists in ``BUILTIN`` (each module exposes ``ADAPTER``); third-party plugins
register through an entry-point group. A plugin that fails to import is
recorded in ``unavailable()`` instead of raising. Core names no plugin.
"""

from __future__ import annotations

import importlib
import logging
from importlib import metadata
from typing import Any

from neuroseq.core.plugin_discovery import private_entry_points

logger = logging.getLogger(__name__)


class PluginRegistry[T]:
    def __init__(self, package: str, entry_point_group: str, base: type[T]) -> None:
        #: Package whose ``BUILTIN`` names the bundled plugins (in order).
        self.package = package
        self.entry_point_group = entry_point_group
        #: The class every plugin of this family subclasses.
        self.base = base
        self._registry: dict[str, T] = {}
        self._unavailable: dict[str, str] = {}
        self._discovered = False
        #: (plugin key, role) pairs already warned about (with_role).
        self._warned: set[tuple[str, str]] = set()

    # ------------------------------------------------------------ discovery
    def builtin_names(self) -> tuple[str, ...]:
        return tuple(getattr(importlib.import_module(self.package), "BUILTIN", ()))

    def builtin_modules(self) -> tuple[str, ...]:
        return tuple(f"{self.package}.{name}.adapter" for name in self.builtin_names())

    def register(self, plugin: T) -> None:
        if not isinstance(plugin, self.base):
            raise TypeError(
                f"{type(plugin).__name__} is not a {self.entry_point_group} "
                f"plugin: subclass {self.base.__module__}.{self.base.__name__}."
            )
        key = plugin.kind  # type: ignore[attr-defined]
        if key in self._registry and self._registry[key] is not plugin:
            raise ValueError(f"A plugin of kind {key!r} is already registered.")
        self._registry[key] = plugin

    def _discover(self) -> None:
        if self._discovered:
            return
        self._discovered = True
        local_entries = private_entry_points(
            self.entry_point_group, unavailable=self._unavailable
        )
        for module in self.builtin_modules():
            try:
                plugin = getattr(importlib.import_module(module), "ADAPTER", None)
                if plugin is not None:
                    self.register(plugin)
            except Exception as exc:
                self._unavailable[module] = f"{type(exc).__name__}: {exc}"
                logger.warning("Plugin module %s unavailable: %s", module, exc)
        try:
            entry_points = tuple(metadata.entry_points(group=self.entry_point_group))
        except Exception as exc:  # pragma: no cover - broken metadata
            logger.warning("Could not read plugin entry points: %s", exc)
            entry_points = ()
        local_names = {entry.name for entry in local_entries}
        for entry_point in (
            *local_entries,
            *(e for e in entry_points if e.name not in local_names),
        ):
            try:
                loaded = entry_point.load()
                self.register(loaded() if isinstance(loaded, type) else loaded)
            except Exception as exc:
                self._unavailable[entry_point.name] = f"{type(exc).__name__}: {exc}"
                logger.warning("Plugin %s unavailable: %s", entry_point.name, exc)

    # --------------------------------------------------------------- lookup
    def get(self, key: str) -> T | None:
        self._discover()
        return self._registry.get(key)

    def all(self) -> tuple[T, ...]:
        """Bundled plugins in ``BUILTIN`` order, then the others."""
        self._discover()
        order = {name: k for k, name in enumerate(self.builtin_names())}
        return tuple(
            sorted(
                self._registry.values(),
                key=lambda p: order.get(p.kind, len(order)),  # type: ignore[attr-defined]
            )
        )

    def with_role(self, role: Any) -> tuple[T, ...]:
        """The plugins filling ``role``: they list it in ``roles`` and
        provide what the role requires (core.roles); one that does not is
        left out, with a warning once."""
        from neuroseq.core.roles import conformance

        found = []
        for plugin in self.all():
            if role not in plugin.roles:  # type: ignore[attr-defined]
                continue
            missing = conformance(plugin, role)
            if missing:
                key = (plugin.kind, str(role))  # type: ignore[attr-defined]
                if key not in self._warned:
                    self._warned.add(key)
                    logger.warning(
                        "Plugin %s cannot be a %s: it lacks %s",
                        key[0],
                        role,
                        ", ".join(missing),
                    )
                continue
            found.append(plugin)
        return tuple(found)

    def unavailable(self) -> dict[str, str]:
        self._discover()
        return dict(self._unavailable)

    def reset_for_tests(self) -> None:
        self._registry.clear()
        self._unavailable.clear()
        self._warned.clear()
        self._discovered = False
