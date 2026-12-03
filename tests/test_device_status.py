"""Lab devices in the status bar (UI phase 03)."""

from __future__ import annotations

from pytestqt.qtbot import QtBot

from neuroseq.device_control.device_status import DeviceStatus
from neuroseq.device_control.device_status import device_status
from neuroseq.device_control.workspace_devices import WorkspaceDevices
from neuroseq.project_workspace import ProjectWorkspace

BSS2 = "bss2"

SYSCON2 = "syscon2"
SCANIMAGE = "scanimage"


def test_status_texts() -> None:
    assert (
        DeviceStatus(SYSCON2, True, "this tab", "SysCon2 (HOLO4D)", "SysCon2").text
        == "● SysCon2 · this tab"
    )
    assert DeviceStatus(SCANIMAGE, False, None, short_name="ScanImage").text == (
        "○ ScanImage"
    )
    tooltip = DeviceStatus(BSS2, False, "project B", "BrainScaleS-2", "BSS-2").tooltip
    assert "BrainScaleS-2: not connected." in tooltip and "project B" in tooltip


def test_substrates_contribute_their_devices(qtbot: QtBot) -> None:
    devices = WorkspaceDevices()
    assert BSS2 in devices.connections
    status = device_status(devices, BSS2, "me")
    assert status.text == "○ BSS-2" and "BrainScaleS-2" in status.tooltip
    assert devices.device_name(BSS2) == "BSS-2"
    # Device plugins bring theirs: the stimulator and the imager of slices.
    assert [k for k in devices.connections] == [SYSCON2, SCANIMAGE, BSS2]
    devices.shutdown()


def test_lease_holder_is_this_tab_or_the_other_one(qtbot: QtBot) -> None:
    devices = WorkspaceDevices()
    assert device_status(devices, SYSCON2, "me").holder is None
    lease = devices.lease(SYSCON2, "other", "project B")
    assert not isinstance(lease, str)
    assert device_status(devices, SYSCON2, "me").holder == "project B"
    assert device_status(devices, SYSCON2, "other").holder == "this tab"
    lease.release()
    assert device_status(devices, SYSCON2, "me").holder is None
    devices.shutdown()


def test_a_lease_shows_in_the_status_bar_of_both_tabs(qtbot: QtBot) -> None:
    devices = WorkspaceDevices()
    first = ProjectWorkspace(devices=devices)
    second = ProjectWorkspace(devices=devices)
    for gui in (first, second):
        qtbot.addWidget(gui)
    indicator = {g: g.device_status.indicators[SYSCON2] for g in (first, second)}
    assert indicator[first].text() == "○ SysCon2"
    lease = devices.lease(
        SYSCON2, first.device_tools["syscon2"]._lease_holder, "project A"
    )
    assert not isinstance(lease, str)
    assert indicator[first].text() == "○ SysCon2 · this tab"
    assert indicator[second].text() == "○ SysCon2 · project A"
    lease.release()
    assert indicator[second].text() == "○ SysCon2"
    for gui in (first, second):
        gui._close_confirmed = True
        gui.dispose()
    # Shared devices belong to the application, which shuts them down;
    # left running, their threads abort Qt when garbage collected.
    devices.shutdown()


def test_indicators_open_the_device_controls(qtbot: QtBot) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    assert set(gui.device_status.indicators) == {SYSCON2, SCANIMAGE, BSS2}
    gui.device_status.indicators[SYSCON2].click()
    popover = gui.device_status.popovers[SYSCON2]
    assert not popover.isHidden() and popover.isAncestorOf(gui.device_tools["syscon2"])
    assert popover.windowTitle() == "SysCon2 (HOLO4D)"
    popover.close()
    gui._close_confirmed = True


def test_a_closed_tab_stops_listening_to_the_shared_devices(qtbot: QtBot) -> None:
    devices = WorkspaceDevices()
    gui = ProjectWorkspace(devices=devices)
    gui._close_confirmed = True
    gui.dispose()
    gui.deleteLater()
    qtbot.waitUntil(lambda: not _alive(gui), timeout=5000)
    # A device event after the tab is gone must not reach its status bar.
    devices.lease_changed.emit("syscon2")
    devices.connection("syscon2").manager.disconnected.emit("gone")
    devices.connection("scanimage").connected_changed.emit(False)
    devices.shutdown()


def _alive(widget) -> bool:
    try:
        widget.objectName()
    except RuntimeError:
        return False
    return True
