"""The app-level SysCon2 connection and each project tab's view of it."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from uuid import uuid4

from qtpy import QtCore

from neuroseq.devices.syscon2.client import SysCon2Client
from neuroseq.devices.syscon2.connection_manager import SysCon2ConnectionManager

KIND = "syscon2"


class SysCon2Link(QtCore.QObject):
    """The SysCon2 connection shared by every project tab (lives in
    WorkspaceConnections.connections["syscon2"]): the connection manager and the
    last known connection state, replayed to tabs opened later."""

    def __init__(self, parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self.manager = SysCon2ConnectionManager()
        self.is_connected = False
        self.state: dict | None = None
        self.manager.connected.connect(self._connected)
        self.manager.disconnected.connect(self._disconnected)
        self.manager.state_changed.connect(self._state_changed)

    def _connected(self) -> None:
        self.is_connected = True

    def _disconnected(self, _message: str) -> None:
        self.is_connected = False
        self.state = None

    def _state_changed(self, state: dict) -> None:
        self.state = state

    def shutdown(self) -> None:
        self.manager.shutdown()


class SysCon2Session(QtCore.QObject):
    """Share the transport, delivering command replies only to their requester."""

    connected = QtCore.Signal()
    disconnected = QtCore.Signal(str)
    state_changed = QtCore.Signal(dict)
    state_poll_failed = QtCore.Signal(str)
    command_finished = QtCore.Signal(str, object)
    command_failed = QtCore.Signal(str, str)

    def __init__(self, devices: Any, parent: QtCore.QObject) -> None:
        super().__init__(parent)
        self._devices = devices
        self._link: SysCon2Link = devices.connection(KIND)
        manager = self._link.manager
        self._prefix = f"{uuid4().hex}:"
        self._closed = False
        self._connections = [
            (manager.connected, self.connected.emit),
            (manager.disconnected, self.disconnected.emit),
            (manager.state_changed, self.state_changed.emit),
            (manager.state_poll_failed, self.state_poll_failed.emit),
            (manager.command_finished, self._finished),
            (manager.command_failed, self._failed),
        ]
        for signal, slot in self._connections:
            signal.connect(slot)
        # The panel connects its slots after construction.
        QtCore.QTimer.singleShot(0, self._replay_connection_state)

    def _replay_connection_state(self) -> None:
        if not self._closed and self._link.is_connected:
            self.connected.emit()
            if self._link.state is not None:
                self.state_changed.emit(self._link.state)

    def connect_to_syscon2(self) -> None:
        self._link.manager.connect_to_syscon2()

    def disconnect_from_syscon2(self) -> None:
        self._link.manager.disconnect_from_syscon2()

    def submit(self, name: str, fn: Callable[[SysCon2Client], object]) -> None:
        if not self._closed:
            self._link.manager.submit(self._prefix + name, fn)

    def lease(self, kind: str, holder: str, label: str = "") -> Any:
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
