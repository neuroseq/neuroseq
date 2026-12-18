"""Lab devices in the status bar (UI phase 03)."""

from __future__ import annotations

import pytest
from pytestqt.qtbot import QtBot

from neuroseq.device_control.device_status import DeviceStatus
from neuroseq.device_control.device_status import device_status
from neuroseq.device_control.workspace_connections import WorkspaceConnections
from neuroseq.project_workspace import ProjectWorkspace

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
    tooltip = DeviceStatus(SCANIMAGE, False, "project B", "ScanImage", "SI").tooltip
    assert "ScanImage: not connected." in tooltip and "project B" in tooltip


def test_plugins_contribute_their_devices(qtbot: QtBot) -> None:
    devices = WorkspaceConnections()
    status = device_status(devices, SCANIMAGE, "me")
    assert status.text == "○ ScanImage" and "ScanImage" in status.tooltip
    assert devices.device_name(SCANIMAGE) == "ScanImage"
    # Device plugins bring theirs: the stimulator and the imager of slices
    # (substrates may add more, e.g. a chip's helper).
    assert [k for k in devices.connections][:2] == [SYSCON2, SCANIMAGE]
    devices.shutdown()


def test_lease_holder_is_this_tab_or_the_other_one(qtbot: QtBot) -> None:
    devices = WorkspaceConnections()
    assert device_status(devices, SYSCON2, "me").holder is None
    lease = devices.lease(SYSCON2, "other", "project B")
    assert not isinstance(lease, str)
    assert device_status(devices, SYSCON2, "me").holder == "project B"
    assert device_status(devices, SYSCON2, "other").holder == "this tab"
    lease.release()
    assert device_status(devices, SYSCON2, "me").holder is None
    devices.shutdown()


def test_a_lease_shows_in_the_status_bar_of_both_tabs(qtbot: QtBot) -> None:
    devices = WorkspaceConnections()
    first = ProjectWorkspace(devices=devices)
    second = ProjectWorkspace(devices=devices)
    for gui in (first, second):
        qtbot.addWidget(gui)
    indicator = {g: g.device_status.indicators[SYSCON2] for g in (first, second)}
    assert indicator[first].text() == "○ SysCon2"
    lease = devices.lease(
        SYSCON2, first.device_tools["syscon2"].tool._lease_holder, "project A"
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
    assert {SYSCON2, SCANIMAGE} <= set(gui.device_status.indicators)
    gui.device_status.indicators[SYSCON2].click()
    popover = gui.device_status.popovers[SYSCON2]
    assert not popover.isHidden() and popover.isAncestorOf(
        gui.device_tools["syscon2"].tool
    )
    assert popover.windowTitle() == "SysCon2 (HOLO4D)"
    # The panel is its own controls: shown there although the workspace
    # hides its tools, with its Connect button.
    panel = gui.device_tools["syscon2"].tool
    assert not popover.content.isHidden()
    assert panel.btn_connect.isVisibleTo(popover)
    for kind in (SYSCON2, SCANIMAGE):
        shown = gui.device_status.show_device(kind)
        assert shown is not None and not shown.content.isHidden()
        gui.device_status.popovers[kind].close()
    popover.close()
    gui._close_confirmed = True


def test_a_closed_tab_stops_listening_to_the_shared_devices(qtbot: QtBot) -> None:
    devices = WorkspaceConnections()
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


@pytest.mark.parametrize(
    ("failing", "other", "name"),
    [(SCANIMAGE, SYSCON2, "ScanImage"), (SYSCON2, SCANIMAGE, "SysCon2")],
)
def test_a_device_failing_to_connect_does_not_stop_the_window(
    qtbot: QtBot,
    monkeypatch: pytest.MonkeyPatch,
    qmessagebox_calls,
    failing: str,
    other: str,
    name: str,
) -> None:
    import dataclasses

    from neuroseq.device_control import workspace_connections

    def broken(parent):
        raise RuntimeError("no driver")

    real = workspace_connections.external_connections()
    monkeypatch.setattr(
        workspace_connections,
        "external_connections",
        lambda: [
            dataclasses.replace(d, create=broken) if d.kind == failing else d
            for d in real
        ],
    )
    devices = WorkspaceConnections()
    assert failing not in devices.connections
    assert failing not in devices.contributed
    assert "no driver" in devices.unavailable[failing]
    assert other in devices.connections
    assert devices.device_name(failing) == name
    devices.shutdown()

    # A whole tab opens; asking for the device's controls says why not.
    ws = ProjectWorkspace()
    qtbot.addWidget(ws)
    try:
        assert failing not in ws.device_status.popovers
        assert ws.device_status.show_device(failing) is None
        assert qmessagebox_calls[-1]["title"] == "Device unavailable"
        assert "no driver" in qmessagebox_calls[-1]["text"]
        # No device of the role at all: the message still reads.
        assert ws.device_status.show_device("") is None
        assert qmessagebox_calls[-1]["text"] == "No device for this is installed."
    finally:
        ws._close_confirmed = True
        ws.close()
