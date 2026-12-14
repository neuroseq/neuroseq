"""The app's external connections, shared by all project tabs.

Every connection comes from a plugin (``ExternalConnection``: a device
plugin's DEVICE_GUI, or one a substrate brings, e.g. the BrainScaleS-2
helper); it lives here as ``connections[kind]`` and each tab talks to it
through the plugin's own session objects. Leases keep two tabs from
interleaving blocks on one connection."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from typing import Any

from qtpy import QtCore

from neuroseq.network_gui_registry import external_connections


@dataclass(eq=False)
class DeviceLease:
    """Exclusive use of one device by one holder (e.g. a project tab) while it
    delivers a block. Release it when done; releasing twice is harmless."""

    kind: str
    holder: str
    #: What the user is told holds the device, e.g. "project B".
    label: str
    _release: Callable[[DeviceLease], None] = field(repr=False)
    released: bool = False

    def release(self) -> None:
        if not self.released:
            self.released = True
            self._release(self)


class WorkspaceConnections(QtCore.QObject):
    """Own physical connections for the lifetime of the application.

    Sessions already serialise commands; leases keep two project tabs from
    interleaving blocks on one rig (``lease_changed(kind)`` on every change).
    """

    lease_changed = QtCore.Signal(str)

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._leases: dict[str, list[DeviceLease]] = {}
        #: The devices the plugins bring (ExternalConnection), by key, in status-bar
        #: order, and their app-level connections.
        self.contributed: dict[str, Any] = {}
        self.connections: dict[str, Any] = {}
        #: Devices whose connection could not be created, with the reason
        #: (the window opens without them).
        self.unavailable: dict[str, str] = {}
        self._unavailable_names: dict[str, str] = {}
        for device in external_connections():
            try:
                connection = device.create(self)
            except Exception as exc:
                logging.getLogger(__name__).exception(
                    f"Device {device.kind!r} unavailable"
                )
                self.unavailable[device.kind] = f"{type(exc).__name__}: {exc}"
                self._unavailable_names[device.kind] = device.short_name
                continue
            self.contributed[device.kind] = device
            self.connections[device.kind] = connection

    def lease(self, kind: str, holder: str, label: str = "") -> DeviceLease | str:
        """Lease ``kind`` for ``holder`` (a unique id, e.g. of a project tab);
        the same holder may lease it again (nested blocks of one routine).
        Another holder gets the reason it is busy instead, e.g. "<device> is
        busy (project B)." (``label`` names the holder for that message)."""
        held = self._leases.setdefault(kind, [])
        if held and held[0].holder != holder:
            return f"{self.device_name(kind)} is busy ({held[0].label})."
        lease = DeviceLease(kind, holder, label or holder, self._release)
        held.append(lease)
        if len(held) == 1:
            self.lease_changed.emit(kind)
        return lease

    def device_name(self, kind: str) -> str:
        """The device's short name (status bar, "… is busy" messages)."""
        device = self.contributed.get(kind)
        if device is not None:
            return device.short_name
        return self._unavailable_names.get(kind, kind)

    def connection(self, key: str) -> Any:
        """The app-level connection of the device ``key``."""
        return self.connections[key]

    def lease_holder(self, kind: str) -> str | None:
        held = self._leases.get(kind)
        return held[0].holder if held else None

    def lease_label(self, kind: str) -> str | None:
        """The label of the lease holder (e.g. "project B"), if any."""
        held = self._leases.get(kind)
        return held[0].label if held else None

    def _release(self, lease: DeviceLease) -> None:
        held = self._leases.get(lease.kind, [])
        if lease in held:
            held.remove(lease)
            if not held:
                self.lease_changed.emit(lease.kind)

    def shutdown(self) -> None:
        for connection in self.connections.values():
            shutdown = getattr(connection, "shutdown", None)
            if callable(shutdown):
                shutdown()
