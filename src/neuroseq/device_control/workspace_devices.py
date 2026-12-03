"""Application connections with separately routed command replies per workspace.

SysCon2 and ScanImage are built in; substrates contribute further devices
(``LabDevice`` in their SubstrateGui, e.g. the BrainScaleS-2 helper), whose
connections live here as ``connections[key]``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from uuid import uuid4

from qtpy import QtCore

from neuroseq.device_control.scanimage_connection import ScanImageConnection
from neuroseq.device_control.syscon2_client import SysCon2Client
from neuroseq.device_control.syscon2_connection_manager import SysCon2ConnectionManager
from neuroseq.network_gui_registry import lab_devices

#: Lease kinds of the built-in devices: one rig-wide holder each.
SYSCON2 = "syscon2"
SCANIMAGE = "scanimage"
#: Names of the built-in devices (contributed ones bring their own).
BUILTIN_DEVICE_NAMES = {SYSCON2: "SysCon2", SCANIMAGE: "ScanImage"}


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


class SysCon2Session(QtCore.QObject):
    """Share the transport, delivering command replies only to their requester."""

    connected = QtCore.Signal()
    disconnected = QtCore.Signal(str)
    state_changed = QtCore.Signal(dict)
    state_poll_failed = QtCore.Signal(str)
    command_finished = QtCore.Signal(str, object)
    command_failed = QtCore.Signal(str, str)

    def __init__(self, devices: WorkspaceDevices, parent: QtCore.QObject) -> None:
        super().__init__(parent)
        self._devices = devices
        self._prefix = f"{uuid4().hex}:"
        self._closed = False
        self._connections = [
            (devices.syscon.connected, self.connected.emit),
            (devices.syscon.disconnected, self.disconnected.emit),
            (devices.syscon.state_changed, self.state_changed.emit),
            (devices.syscon.state_poll_failed, self.state_poll_failed.emit),
            (devices.syscon.command_finished, self._finished),
            (devices.syscon.command_failed, self._failed),
        ]
        for signal, slot in self._connections:
            signal.connect(slot)
        # The panel connects its slots after construction.
        QtCore.QTimer.singleShot(0, self._replay_connection_state)

    def _replay_connection_state(self) -> None:
        if not self._closed and self._devices.syscon_connected:
            self.connected.emit()
            if self._devices.syscon_state is not None:
                self.state_changed.emit(self._devices.syscon_state)

    def connect_to_syscon2(self) -> None:
        self._devices.syscon.connect_to_syscon2()

    def disconnect_from_syscon2(self) -> None:
        self._devices.syscon.disconnect_from_syscon2()

    def submit(self, name: str, fn: Callable[[SysCon2Client], object]) -> None:
        if not self._closed:
            self._devices.syscon.submit(self._prefix + name, fn)

    def lease(self, kind: str, holder: str, label: str = "") -> DeviceLease | str:
        """A lease on the rig's ``kind`` device, or why it is not available."""
        return self._devices.lease(kind, holder, label)

    def _finished(self, name: str, result: object) -> None:
        if not self._closed and name.startswith(self._prefix):
            self.command_finished.emit(name.removeprefix(self._prefix), result)

    def _failed(self, name: str, message: str) -> None:
        if not self._closed and name.startswith(self._prefix):
            self.command_failed.emit(name.removeprefix(self._prefix), message)

    def shutdown(self) -> None:
        """Detach this workspace without disconnecting the physical device."""
        if self._closed:
            return
        self._closed = True
        for signal, slot in self._connections:
            signal.disconnect(slot)
        self._connections.clear()


class WorkspaceDevices(QtCore.QObject):
    """Own physical connections for the lifetime of the application.

    Sessions already serialise commands; leases keep two project tabs from
    interleaving blocks on one rig (``lease_changed(kind)`` on every change).
    """

    lease_changed = QtCore.Signal(str)

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._leases: dict[str, list[DeviceLease]] = {}
        self.scanimage = ScanImageConnection(self)
        self.syscon = SysCon2ConnectionManager()
        #: The substrates' contributed devices (LabDevice), by key, and their
        #: app-level connections.
        self.contributed: dict[str, Any] = {d.key: d for d in lab_devices()}
        self.connections: dict[str, Any] = {
            key: device.create(self) for key, device in self.contributed.items()
        }
        self.syscon_connected = False
        self.syscon_state: dict | None = None
        self.syscon.connected.connect(self._connected)
        self.syscon.disconnected.connect(self._disconnected)
        self.syscon.state_changed.connect(self._state_changed)

    def _connected(self) -> None:
        self.syscon_connected = True

    def _disconnected(self, _message: str) -> None:
        self.syscon_connected = False
        self.syscon_state = None

    def _state_changed(self, state: dict) -> None:
        self.syscon_state = state

    def lease(self, kind: str, holder: str, label: str = "") -> DeviceLease | str:
        """Lease ``kind`` for ``holder`` (a unique id, e.g. of a project tab);
        the same holder may lease it again (nested blocks of one routine).
        Another holder gets the reason it is busy instead, e.g. "SysCon2 is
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
        if kind in self.contributed:
            return self.contributed[kind].name
        return BUILTIN_DEVICE_NAMES.get(kind, kind)

    def connection(self, key: str) -> Any:
        """The app-level connection of the contributed device ``key``."""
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

    def syscon_session(self, parent: QtCore.QObject) -> SysCon2Session:
        return SysCon2Session(self, parent)

    def shutdown(self) -> None:
        self.scanimage.shutdown()
        self.syscon.shutdown()
        for connection in self.connections.values():
            shutdown = getattr(connection, "shutdown", None)
            if callable(shutdown):
                shutdown()
