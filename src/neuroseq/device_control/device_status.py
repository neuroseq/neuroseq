"""Lab devices in the status bar: one indicator per app-level connection.

    ● SysCon2 · this tab   ○ ScanImage   ● BrainScaleS-2 · project B

An indicator shows whether its device is connected and which project tab
holds its lease; clicking it opens a popover with that device's controls
(connection, rig-level actions). Connections stay app-level
(:class:`WorkspaceDevices`); nothing here is per project or per network.
"""

from __future__ import annotations

from dataclasses import dataclass

from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq.device_control.workspace_devices import BSS2
from neuroseq.device_control.workspace_devices import SCANIMAGE
from neuroseq.device_control.workspace_devices import SYSCON2
from neuroseq.device_control.workspace_devices import WorkspaceDevices

#: Device kinds in status-bar order, with their names.
DEVICE_NAMES = {
    SYSCON2: "SysCon2 (HOLO4D)",
    SCANIMAGE: "ScanImage (imaging)",
    BSS2: "BrainScaleS-2",
}
SHORT_NAMES = {SYSCON2: "SysCon2", SCANIMAGE: "ScanImage", BSS2: "BSS-2"}


@dataclass(frozen=True)
class DeviceStatus:
    kind: str
    connected: bool
    #: Who holds the device's lease: "this tab", another tab's label, or None.
    holder: str | None

    @property
    def text(self) -> str:
        mark = "●" if self.connected else "○"
        text = f"{mark} {SHORT_NAMES[self.kind]}"
        return f"{text} · {self.holder}" if self.holder else text

    @property
    def tooltip(self) -> str:
        state = "connected" if self.connected else "not connected"
        lines = [f"{DEVICE_NAMES[self.kind]}: {state}."]
        if self.holder == "this tab":
            lines.append("This project tab is delivering a block on it.")
        elif self.holder:
            lines.append(f"In use by {self.holder}.")
        lines.append("Click for its controls.")
        return "\n".join(lines)


def device_connected(devices: WorkspaceDevices, kind: str) -> bool:
    if kind == SYSCON2:
        return bool(devices.syscon_connected)
    if kind == SCANIMAGE:
        return bool(getattr(devices.scanimage, "connected", False))
    if kind == BSS2:
        is_connected = getattr(devices.bss2, "is_connected", None)
        return bool(is_connected() if callable(is_connected) else is_connected)
    raise KeyError(kind)


def device_status(devices: WorkspaceDevices, kind: str, holder_id: str) -> DeviceStatus:
    holder = devices.lease_holder(kind)
    label = None
    if holder is not None:
        label = "this tab" if holder == holder_id else devices.lease_label(kind)
    return DeviceStatus(kind, device_connected(devices, kind), label)


class DevicePopover(QtWidgets.QDialog):
    """A device's controls in a small window of their own (non-modal)."""

    def __init__(
        self, kind: str, content: QtWidgets.QWidget, parent: QtWidgets.QWidget
    ) -> None:
        super().__init__(parent)
        self.kind = kind
        self.setWindowTitle(DEVICE_NAMES[kind])
        self.setWindowFlag(QtCore.Qt.WindowType.Tool, True)
        self.setModal(False)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(content)
        self.content = content
        self.resize(560, 640)


class DeviceStatusBar(QtCore.QObject):
    """The device indicators of one workspace's status bar and their popovers."""

    def __init__(
        self,
        devices: WorkspaceDevices,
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
        for kind in DEVICE_NAMES:
            if kind not in contents:
                continue
            self.popovers[kind] = DevicePopover(kind, contents[kind], parent)
            button = QtWidgets.QToolButton(status_bar)
            button.setAutoRaise(True)
            button.setObjectName(f"device_{kind}")
            button.clicked.connect(lambda _c=False, k=kind: self.show_device(k))
            status_bar.addPermanentWidget(button)
            self.indicators[kind] = button
        # Bound slots, not lambdas: the devices outlive this tab, and Qt drops
        # a bound slot's connection when its QObject is destroyed.
        for signal in (
            devices.lease_changed,
            devices.syscon.connected,
            devices.syscon.disconnected,
            devices.scanimage.connected_changed,
            devices.bss2.connected,
            devices.bss2.disconnected,
        ):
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

    def show_device(self, kind: str) -> DevicePopover:
        popover = self.popovers[kind]
        popover.show()
        popover.raise_()
        popover.activateWindow()
        return popover
