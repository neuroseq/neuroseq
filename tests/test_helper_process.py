"""The helper-process backend and its helper loop (substrate_support)."""

from __future__ import annotations

import ast
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from neuroseq.core.runs import Readout
from neuroseq.core.runs import RunStatus
from neuroseq.substrate_support import helper_loop
from neuroseq.substrate_support.helper_process import STATE_CONNECTED
from neuroseq.substrate_support.helper_process import STATE_DISCONNECTED
from neuroseq.substrate_support.helper_process import HelperLaunch
from neuroseq.substrate_support.helper_process import HelperProcessBackend
from neuroseq.substrate_support.helper_process import LaunchCommand
from neuroseq.substrate_support.helper_process import describe_launch
from neuroseq.substrate_support.helper_process import scrub_secrets
from neuroseq.substrate_support.helper_process import summarize_message
from tests.wait_timeout import WAIT_TIMEOUT_MS

HELPER = Path(__file__).parent / "data" / "helpers" / "fake_helper.py"
LOOP_DIR = Path(helper_loop.__file__).parent
TOKEN = "s3cr3t-token-value"


def _launch(mode: str = "ok", setup: bool = True) -> HelperLaunch:
    return HelperLaunch(
        LaunchCommand(
            sys.executable,
            [str(HELPER), str(LOOP_DIR)],
            {"FAKE_HELPER_MODE": mode, "FAKE_TOKEN": TOKEN},
        ),
        secrets=(TOKEN,),
        setup_command="setup" if setup else None,
        setup_arguments={"host": "lab"},
    )


def _readout(result) -> Readout:
    return Readout(notes=[json.dumps(result)])


@pytest.fixture
def backend(qtbot):
    backend = HelperProcessBackend(run_timeout_ms=WAIT_TIMEOUT_MS)
    yield backend
    backend.shutdown()


def _connect(qtbot, backend, launch) -> None:
    with qtbot.waitSignal(backend.connected, timeout=WAIT_TIMEOUT_MS):
        handle = backend.start(launch)
    assert handle.status == RunStatus.DONE and backend.state == STATE_CONNECTED


def test_the_helper_loop_needs_no_neuroseq() -> None:
    tree = ast.parse(Path(helper_loop.__file__).read_text(encoding="utf-8"))
    modules = [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    ] + [
        node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    ]
    assert modules and not any(m.startswith("neuroseq") for m in modules)


def test_the_loop_answers_requests_in_order() -> None:
    lines = [
        json.dumps({"id": 1, "command": "ping"}),
        json.dumps({"id": 2, "command": "run", "arguments": {"x": 2}}),
        "not json",
        json.dumps({"id": 3, "command": "nope"}),
        json.dumps({"id": 4, "command": "shutdown"}),
        json.dumps({"id": 5, "command": "run"}),
    ]
    out = io.StringIO()

    def run(arguments, progress):
        progress("half")
        return {"y": arguments["x"] * 2}

    helper_loop.serve({"run": run}, lines, out, versions={"engine": "1.0"})
    messages = [json.loads(line) for line in out.getvalue().splitlines()]
    assert (
        messages[0]["event"] == "ready" and messages[0]["versions"]["engine"] == "1.0"
    )
    assert messages[1] == {"id": 1, "result": {"pong": True, "protocol": 1}}
    assert messages[2] == {"id": 2, "event": "progress", "message": "half"}
    assert messages[3] == {"id": 2, "result": {"y": 4}}
    assert messages[4]["id"] is None and "error" in messages[4]
    assert messages[5]["id"] == 3 and "Unknown command" in messages[5]["error"]
    assert messages[6] == {"id": 4, "result": {"bye": True}}
    assert len(messages) == 7  # nothing after shutdown


def test_arrays_round_trip() -> None:
    array = np.arange(6, dtype=np.float32).reshape(2, 3)
    encoded = helper_loop.encode_array(array, "<f4")
    np.testing.assert_array_equal(helper_loop.decode_array(encoded), array)
    with pytest.raises(ValueError):
        helper_loop.decode_array({**encoded, "shape": [7]})
    assert summarize_message({"a": encoded}) == '{"a": "<array <f4 [2, 3]>"}'


def test_secrets_are_scrubbed_and_hidden() -> None:
    text = f"token {TOKEN} and eyJabc.def.ghi and ACCESS_TOKEN=abc123"
    assert scrub_secrets(text, [TOKEN], ["ACCESS_TOKEN"]) == (
        "token *** and *** and ACCESS_TOKEN=***"
    )
    lines = describe_launch(
        LaunchCommand("run", ["-x"], {"ACCESS_TOKEN": "abcd", "COPY_X": "1"}),
        secret_names=["ACCESS_TOKEN"],
        hidden_prefixes=("COPY_",),
    )
    assert lines == [
        "Launch: run -x",
        "  env ACCESS_TOKEN (value hidden): 4 characters",
    ]


def test_a_block_runs_in_the_helper(qtbot, backend) -> None:
    logs: list[str] = []
    backend.log_message.connect(logs.append)
    _connect(qtbot, backend, _launch())
    assert backend.setup_result == {"identifier": "dev-1", "echo": {"host": "lab"}}
    handle = backend.run({"values": [1, 2]}, _readout)
    assert handle.status == RunStatus.RUNNING
    progress: list[str] = []
    handle.on_progress(progress.append)
    qtbot.waitUntil(lambda: handle.finished, timeout=WAIT_TIMEOUT_MS)
    assert handle.status == RunStatus.DONE
    assert handle.readout is not None and handle.readout.notes == [
        '{"doubled": [2, 4]}'
    ]
    assert progress == ["working ***"]
    qtbot.waitUntil(
        lambda: any("token was" in line for line in logs), timeout=WAIT_TIMEOUT_MS
    )
    assert all(TOKEN not in line for line in logs)


def test_one_run_at_a_time_and_failures_reach_the_handle(qtbot, backend) -> None:
    _connect(qtbot, backend, _launch())
    first = backend.run({"fail": True}, _readout)
    second = backend.run({}, _readout)
    assert second.status == RunStatus.FAILED and "in progress" in (second.error or "")
    qtbot.waitUntil(lambda: first.finished, timeout=WAIT_TIMEOUT_MS)
    assert first.status == RunStatus.FAILED and "bad block" in (first.error or "")


def test_a_helper_without_setup_is_connected_when_ready(qtbot, backend) -> None:
    _connect(qtbot, backend, _launch(setup=False))
    assert backend.setup_result == {}


def test_a_failed_setup_disconnects(qtbot, backend) -> None:
    with qtbot.waitSignal(backend.disconnected, timeout=WAIT_TIMEOUT_MS) as blocker:
        handle = backend.start(_launch("setup_fails"))
    assert "no device" in blocker.args[0]
    assert handle.status == RunStatus.FAILED and backend.state == STATE_DISCONNECTED


def test_a_crashing_helper_fails_the_run_with_its_last_words(qtbot, backend) -> None:
    _connect(qtbot, backend, _launch("crash"))
    handle = backend.run({}, _readout)
    qtbot.waitUntil(lambda: handle.finished, timeout=WAIT_TIMEOUT_MS)
    assert handle.status == RunStatus.FAILED
    assert "exit code 3" in (handle.error or "") and "lost the device" in handle.error


def test_cancelling_stops_the_helper_and_it_can_start_again(qtbot, backend) -> None:
    _connect(qtbot, backend, _launch("slow"))
    handle = backend.run({}, _readout)
    with qtbot.waitSignal(backend.disconnected, timeout=WAIT_TIMEOUT_MS):
        handle.cancel()
    assert handle.status == RunStatus.CANCELLED
    assert backend.state == STATE_DISCONNECTED and not backend.busy
    assert backend.expected_disconnect
    # Not wedged: the helper starts again and runs the next block.
    _connect(qtbot, backend, _launch())
    second = backend.run({"values": [3]}, _readout)
    qtbot.waitUntil(lambda: second.finished, timeout=WAIT_TIMEOUT_MS)
    assert second.status == RunStatus.DONE


def test_a_crash_is_not_an_expected_disconnect(qtbot, backend) -> None:
    _connect(qtbot, backend, _launch("crash"))
    handle = backend.run({}, _readout)
    qtbot.waitUntil(lambda: handle.finished, timeout=WAIT_TIMEOUT_MS)
    assert not backend.expected_disconnect


def test_replies_split_across_reads_are_joined(qtbot, backend) -> None:
    """A reply that arrives in pieces is read once complete (the reader only
    searches the bytes that just arrived)."""
    big = list(range(20000))  # a long single-line reply
    _connect(qtbot, backend, _launch())
    handle = backend.run(
        {"values": big}, lambda result: Readout(notes=[str(len(result["doubled"]))])
    )
    qtbot.waitUntil(lambda: handle.finished, timeout=WAIT_TIMEOUT_MS)
    assert handle.status == RunStatus.DONE and handle.readout.notes == ["20000"]


def test_a_silent_helper_times_out(qtbot) -> None:
    backend = HelperProcessBackend(start_timeout_ms=300)
    try:
        launch = HelperLaunch(
            LaunchCommand(sys.executable, ["-c", "import time; time.sleep(30)"])
        )
        with qtbot.waitSignal(backend.disconnected, timeout=WAIT_TIMEOUT_MS) as blocker:
            handle = backend.start(launch)
        assert "No answer from the helper start-up" in blocker.args[0]
        assert handle.status == RunStatus.FAILED
    finally:
        backend.shutdown()
