"""Lab devices as plugins (Qt-free interface; see neuroseq.devices).

A device adapter says what the device does (``roles``) and does it for the
substrates that point at it: a biological network names its stimulator and its
imager by device key and never imports them. What each role must provide:
core.roles (Stimulator, Imager). Device GUIs (connection
controls, settings pages) are contributed separately, from the plugin's
``gui`` package (``DEVICE_GUI``), like substrate GUIs.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any
from typing import Protocol

from neuroseq.core.plugins import PluginRegistry


class DeviceRole(StrEnum):
    #: Delivers stimulation blocks (e.g. holographic optogenetics).
    STIMULATOR = "stimulator"
    #: Records the field of view (e.g. two-photon calcium imaging).
    IMAGER = "imager"


class DeviceAdapter(Protocol):
    key: str
    display_name: str
    roles: frozenset[DeviceRole]


REGISTRY: PluginRegistry[Any] = PluginRegistry("neuroseq.devices", "neuroseq.devices")


def devices() -> tuple[Any, ...]:
    return REGISTRY.all()


def device(key: str | None) -> Any:
    """The device adapter ``key`` (None: unknown or unavailable)."""
    return REGISTRY.get(key) if key else None


def devices_with_role(role: DeviceRole) -> tuple[Any, ...]:
    return REGISTRY.with_role(role)


def default_device(role: DeviceRole) -> Any:
    """The first available device of ``role`` (None: there is none)."""
    found = devices_with_role(role)
    return found[0] if found else None
