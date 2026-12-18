from __future__ import annotations

import threading

from qtpy import QtCore

from neuroseq.device_control.workspace_connections import WorkspaceConnections
from neuroseq.devices.syscon2.session import SysCon2Session
from tests.wait_timeout import WAIT_TIMEOUT_MS


def _start_job(workspace, *, cancellable=True, honour_cancel=True):
    release = threading.Event()
    results = []
    assert workspace._dispatch_io_task(
        lambda report: release.wait(WAIT_TIMEOUT_MS / 1000) and "done",
        "Long operation...",
        results.append,
        cancel_callback=(
            (release.set if honour_cancel else lambda: None) if cancellable else None
        ),
    )
    return release, results


class _Manager(QtCore.QObject):
    connected = QtCore.Signal()
    disconnected = QtCore.Signal(str)
    state_changed = QtCore.Signal(dict)
    state_poll_failed = QtCore.Signal(str)
    command_finished = QtCore.Signal(str, object)
    command_failed = QtCore.Signal(str, str)

    def __init__(self):
        super().__init__()
        self.requests = []

    def submit(self, name, fn):
        self.requests.append(name)

    def shutdown(self):
        pass


def test_shared_syscon_connection_routes_replies_to_requesting_workspace(
    qapp, monkeypatch
):
    monkeypatch.setattr(
        "neuroseq.devices.syscon2.session.SysCon2ConnectionManager", _Manager
    )
    devices = WorkspaceConnections()
    first, second = SysCon2Session(devices, devices), SysCon2Session(devices, devices)
    replies, failures = [], []
    first.command_finished.connect(
        lambda name, result: replies.append(("first", name, result))
    )
    second.command_finished.connect(
        lambda name, result: replies.append(("second", name, result))
    )
    second.command_failed.connect(lambda name, error: failures.append((name, error)))
    first.submit("sequence_manager.import.1", lambda client: None)
    second.submit("sequence_manager.import.1", lambda client: None)
    devices.connection("syscon2").manager.command_finished.emit(
        devices.connection("syscon2").manager.requests[0], "A"
    )
    devices.connection("syscon2").manager.command_finished.emit(
        devices.connection("syscon2").manager.requests[1], "B"
    )
    devices.connection("syscon2").manager.command_failed.emit(
        devices.connection("syscon2").manager.requests[1], "error"
    )
    assert replies == [
        ("first", "sequence_manager.import.1", "A"),
        ("second", "sequence_manager.import.1", "B"),
    ]
    assert failures == [("sequence_manager.import.1", "error")]
    # A callback already queued before disconnect may still reach the session.
    QtCore.QTimer.singleShot(
        0,
        lambda: first._finished(
            devices.connection("syscon2").manager.requests[0], "queued reply"
        ),
    )
    first.shutdown()
    devices.connection("syscon2").manager.command_finished.emit(
        devices.connection("syscon2").manager.requests[0], "late"
    )
    qapp.processEvents()
    assert len(replies) == 2
    second.shutdown()
    devices.shutdown()
