"""External connections in the status bar: one indicator per app-level
connection (ExternalConnection).

    ● SysCon2 · this tab   ○ ScanImage   ● BSS-2 · project B

An indicator shows whether its device is connected and which project tab
holds its lease; clicking it opens a popover with that device's controls
(connection, rig-level actions). Connections stay app-level
(:class:`WorkspaceConnections`); nothing here is per project or per network.
"""

from __future__ import annotations

from dataclasses import dataclass

from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq.device_control.workspace_connections import WorkspaceConnections


def device_names(devices: WorkspaceConnections) -> dict[str, tuple[str, str]]:
    """Device kind -> (name, short name), in status-bar order."""
    return {
        key: (device.name, device.short_name)
        for key, device in devices.contributed.items()
    }


@dataclass(frozen=True)
class DeviceStatus:
    kind: str
    connected: bool
    #: Who holds the device's lease: "this tab", another tab's label, or None.
    holder: str | None
    name: str = ""
    short_name: str = ""

    @property
    def text(self) -> str:
        mark = "●" if self.connected else "○"
        short = self.short_name or self.kind
        text = f"{mark} {short}"
        return f"{text} · {self.holder}" if self.holder else text

    @property
    def tooltip(self) -> str:
        state = "connected" if self.connected else "not connected"
        name = self.name or self.kind
        lines = [f"{name}: {state}."]
        if self.holder == "this tab":
            lines.append("This project tab is delivering a block on it.")
        elif self.holder:
            lines.append(f"In use by {self.holder}.")
        lines.append("Click for its controls.")
        return "\n".join(lines)


def device_connected(devices: WorkspaceConnections, kind: str) -> bool:
    device = devices.contributed.get(kind)
    if device is None:
        raise KeyError(kind)
    return bool(device.is_connected(devices.connection(kind)))


def device_status(
    devices: WorkspaceConnections, kind: str, holder_id: str
) -> DeviceStatus:
    holder = devices.lease_holder(kind)
    label = None
    if holder is not None:
        label = "this tab" if holder == holder_id else devices.lease_label(kind)
    name, short_name = device_names(devices).get(kind, (kind, kind))
    return DeviceStatus(kind, device_connected(devices, kind), label, name, short_name)


class DevicePopover(QtWidgets.QDialog):
    """A device's controls in a small window of their own (non-modal)."""

    def __init__(
        self,
        kind: str,
        content: QtWidgets.QWidget,
        parent: QtWidgets.QWidget,
        title: str = "",
    ) -> None:
        super().__init__(parent)
        self.kind = kind
        self.setWindowTitle(title or kind)
        self.setWindowFlag(QtCore.Qt.WindowType.Tool, True)
        self.setModal(False)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(content)
        # A tool may be its own controls (the SysCon2 panel), and the
        # workspace hides its tools: show them here.
        content.show()
        self.content = content
        self.resize(560, 640)


class DeviceStatusBar(QtCore.QObject):
    """The device indicators of one workspace's status bar and their popovers."""

    def __init__(
        self,
        devices: WorkspaceConnections,
        status_bar: QtWidgets.QStatusBar,
        holder_id: str,
        contents: dict[str, QtWidgets.QWidget],
        parent: QtWidgets.QWidget,
    ) -> None:
        super().__init__(parent)
        self.devices = devices
        self.holder_id = holder_id
        self.indicators: dict[str, QtWidgets.QToolButton] = {}
        self.popovers: dict[str, DevicePopover] = {}
        for kind, (name, _short) in device_names(devices).items():
            if kind not in contents:
                continue
            self.popovers[kind] = DevicePopover(kind, contents[kind], parent, name)
            button = QtWidgets.QToolButton(status_bar)
            button.setAutoRaise(True)
            button.setObjectName(f"device_{kind}")
            button.clicked.connect(lambda _c=False, k=kind: self.show_device(k))
            status_bar.addPermanentWidget(button)
            self.indicators[kind] = button
        # Bound slots, not lambdas: the devices outlive this tab, and Qt drops
        # a bound slot's connection when its QObject is destroyed.
        signals = [devices.lease_changed]
        for key, device in devices.contributed.items():
            signals.extend(device.changed(devices.connection(key)))
        for signal in signals:
            signal.connect(self._on_device_changed)
        self.refresh()

    @QtCore.Slot()
    @QtCore.Slot(str)
    @QtCore.Slot(bool)
    def _on_device_changed(self, *_args: object) -> None:
        self.refresh()

    def status(self, kind: str) -> DeviceStatus:
        return device_status(self.devices, kind, self.holder_id)

    def refresh(self) -> None:
        for kind, button in self.indicators.items():
            status = self.status(kind)
            button.setText(status.text)
            button.setToolTip(status.tooltip)

    def show_device(self, kind: str) -> DevicePopover | None:
        """Open the controls of device ``kind``; a device that could not be
        connected says why instead (None)."""
        popover = self.popovers.get(kind)
        if popover is None:
            if not kind:
                text = "No device for this is installed."
            else:
                reason = self.devices.unavailable.get(kind)
                text = (
                    f"{self.devices.device_name(kind)} is not available"
                    + (f": {reason}" if reason else ".")
                    + "\nSee the log for details."
                )
            parent = self.parent()
            QtWidgets.QMessageBox.information(
                parent if isinstance(parent, QtWidgets.QWidget) else None,
                "Device unavailable",
                text,
            )
            return None
        popover.show()
        popover.raise_()
        popover.activateWindow()
        return popover
