"""Which plugin fills each role of a biological network (Qt-free).

A network names one plugin per role (core.roles: stimulator, imager,
segmenter, trace extractor) by registry key in its state. ``""`` leaves the
role empty (e.g. no stimulator: the network only observes). ``None`` means
not chosen yet: a new network takes the default (Settings ▸ Biological
network, else the first plugin that fills the role). Plugins are looked up
when used, so a network opens even where one of its plugins is missing; that
role is then unavailable, with the reason. Names no plugin.
"""

from __future__ import annotations

from typing import Any

from neuroseq.core import roles as core_roles
from neuroseq.core.devices import devices
from neuroseq.core.devices import devices_with_role
from neuroseq.core.processing import tools
from neuroseq.core.processing import tools_with_role

ROLES = core_roles.ROLES

#: Shown names of the roles.
ROLE_LABELS = {
    core_roles.STIMULATOR: "Stimulator",
    core_roles.IMAGER: "Imager",
    core_roles.SEGMENTER: "Segmenter",
    core_roles.TRACE_EXTRACTOR: "Trace extractor",
}

_DEVICE_ROLES = (core_roles.STIMULATOR, core_roles.IMAGER)

#: Per-user default plugin of each role (Settings; "" = none). Set by the
#: adapter's apply_settings; roles missing here use the first plugin.
_defaults: dict[str, str] = {}


def set_default_plugins(values: dict[str, str]) -> None:
    _defaults.clear()
    _defaults.update({r: str(k) for r, k in values.items() if r in ROLES})


def plugins_for(role: str) -> tuple[Any, ...]:
    """The available plugins that can fill ``role``."""
    if role in _DEVICE_ROLES:
        return devices_with_role(role)  # type: ignore[arg-type]
    return tools_with_role(role)  # type: ignore[arg-type]


def all_plugins() -> tuple[Any, ...]:
    """Every device and processing plugin (each may keep network settings)."""
    return (*devices(), *tools())


def first_plugin_key(role: str) -> str:
    """The first plugin that fills ``role`` ("" when none does)."""
    found = plugins_for(role)
    return found[0].kind if found else ""


def default_plugin_key(role: str) -> str:
    """The key a new network uses for ``role`` ("" when none can)."""
    if role in _defaults:
        return _defaults[role]
    return first_plugin_key(role)


def chosen_key(state: Any, role: str) -> str:
    """The key ``state`` names for ``role`` (its default when not chosen)."""
    key = getattr(state, role)
    return default_plugin_key(role) if key is None else key


def plugin_of(state: Any, role: str) -> Any:
    """The plugin filling ``role`` (None: the role is empty or unavailable)."""
    key = chosen_key(state, role)
    if not key:
        return None
    return next((p for p in plugins_for(role) if p.kind == key), None)


def why_unavailable(state: Any, role: str) -> str | None:
    """Why ``role`` has no plugin (None: it has one)."""
    key = chosen_key(state, role)
    label = ROLE_LABELS[role].lower()
    if not key:
        return f"No {label} is chosen."
    if plugin_of(state, role) is not None:
        return None
    registered = next((p for p in all_plugins() if p.kind == key), None)
    if registered is None:
        return _not_loaded(key, role, label)
    missing = core_roles.conformance(registered, role)
    if role not in {str(r) for r in registered.roles}:
        return f"{registered.display_name} cannot be a {label}."
    if not missing:
        # Registered for its other roles only (one entry-point group).
        family = "neuroseq.devices" if role in _DEVICE_ROLES else "neuroseq.processing"
        return (
            f"{registered.display_name} is not registered as a {label} (it needs "
            f"an entry point in the '{family}' group)."
        )
    return f"{registered.display_name} cannot be a {label}: it lacks " + ", ".join(
        missing
    )


def _not_loaded(key: str, role: str, label: str) -> str:
    """Why the plugin ``key`` is not registered: refused (e.g. under the
    other family's entry-point group), failed to load, or not installed."""
    from neuroseq.core.devices import REGISTRY as DEVICES
    from neuroseq.core.processing import REGISTRY as TOOLS

    family = "neuroseq.devices" if role in _DEVICE_ROLES else "neuroseq.processing"
    for registry in (DEVICES, TOOLS):
        reason = registry.unavailable().get(key)
        if reason is None:
            continue
        if registry.entry_point_group != family and reason.startswith("TypeError"):
            return (
                f"The {label} '{key}' is registered under the "
                f"'{registry.entry_point_group}' entry-point group; a {label} "
                f"needs an entry point in the '{family}' group."
            )
        return f"The {label} '{key}' could not be loaded: {reason}"
    return f"The {label} '{key}' is not installed on this computer."


def fill_defaults(state: Any) -> None:
    """Choose the default plugin for every role not chosen yet."""
    for role in ROLES:
        if getattr(state, role) is None:
            setattr(state, role, default_plugin_key(role))
