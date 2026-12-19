"""A substrate backend that runs blocks in a separate helper process (Qt).

The helper is a program speaking the JSON-lines protocol of helper_loop.py
on stdin/stdout, started with ``QProcess`` from a ``LaunchCommand`` (plain
python, a container, ssh, ...). ``HelperProcessBackend`` starts it, waits
for its ``ready`` event, optionally sends a setup request (e.g. connect to
a device), then sends one ``run`` request per block and turns the answer
into the run's readout. It reports through Qt signals and RunHandles.

Secrets (an access token) reach the helper only through its environment;
everything the helper writes is scrubbed before it is shown or logged.
Subclasses adapt the texts (``_text_*``) and what a successful setup means
(``_setup_succeeded``) to their device.
"""

from __future__ import annotations

import contextlib
import json
import re
import shlex
from collections.abc import Iterable
from dataclasses import dataclass
from dataclasses import field
from typing import Any

from qtpy import QtCore

from neuroseq.core.backends import Backend
from neuroseq.core.backends import ToReadout
from neuroseq.core.runs import RunHandle

STATE_DISCONNECTED = "disconnected"
STATE_STARTING = "starting"
STATE_CONNECTING = "connecting"
STATE_CONNECTED = "connected"

DEFAULT_START_TIMEOUT_MS = 300_000
DEFAULT_SETUP_TIMEOUT_MS = 120_000
DEFAULT_RUN_TIMEOUT_MS = 1_800_000
MAX_LINE_BYTES = 256 * 1024 * 1024

_TOKEN_LIKE = re.compile(r"eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+")
_ENCODED_ARRAY_KEYS = {"dtype", "shape", "data"}


@dataclass(frozen=True)
class LaunchCommand:
    program: str
    arguments: list[str]
    #: Variables added to the process environment (may hold secrets).
    environment: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class HelperLaunch:
    """What ``start``/``open`` needs: the command, the secrets to scrub
    from everything the helper writes, and the optional setup request sent
    once the helper is ready."""

    command: LaunchCommand
    secrets: tuple[str, ...] = ()
    setup_command: str | None = None
    setup_arguments: dict[str, Any] = field(default_factory=dict)


def scrub_secrets(
    text: str, secrets: Iterable[str] = (), secret_names: Iterable[str] = ()
) -> str:
    """Mask ``secrets``, anything that looks like a JWT, and the values of
    ``NAME=value`` / ``NAME: value`` for the variable names given."""
    for secret in secrets:
        if secret and len(secret) >= 4:
            text = text.replace(secret, "***")
    text = _TOKEN_LIKE.sub("***", text)
    for name in secret_names:
        text = re.sub(rf"({re.escape(name)}\s*[=:]\s*)\S+", r"\1***", text)
    return text


def summarize_message(message: Any, limit: int = 4000) -> str:
    """Compact JSON of a protocol message for the debug log; encoded arrays
    show as ``<array dtype shape>`` instead of base64."""

    def compact(value: Any) -> Any:
        if isinstance(value, dict):
            if value.keys() >= _ENCODED_ARRAY_KEYS:
                return f"<array {value.get('dtype')} {value.get('shape')}>"
            return {key: compact(item) for key, item in value.items()}
        if isinstance(value, list):
            return [compact(item) for item in value]
        return value

    text = json.dumps(compact(message), default=str)
    return text if len(text) <= limit else text[:limit] + f"… ({len(text)} chars)"


def describe_launch(
    command: LaunchCommand,
    *,
    secret_names: Iterable[str] = (),
    hidden_prefixes: tuple[str, ...] = (),
) -> list[str]:
    """Debug lines for a launch; secret variables show only their length,
    variables starting with ``hidden_prefixes`` (copies) are left out."""
    secret = set(secret_names)
    lines = ["Launch: " + shlex.join([command.program, *command.arguments])]
    for key, value in command.environment.items():
        if key.startswith(hidden_prefixes) if hidden_prefixes else False:
            continue
        if key in secret:
            lines.append(f"  env {key} (value hidden): {len(value)} characters")
        else:
            lines.append(f"  env {key}={value}")
    return lines


class HelperProcessBackend(QtCore.QObject, Backend):
    status_changed = QtCore.Signal(str)
    #: Emitted with ``_setup_succeeded(result)`` once the helper is ready
    #: (and its setup request, if any, answered).
    connected = QtCore.Signal(object)
    disconnected = QtCore.Signal(str)
    #: (request id, message) while a run is executing.
    run_progress = QtCore.Signal(str, str)
    run_finished = QtCore.Signal(str, object)
    run_failed = QtCore.Signal(str, str)
    #: Scrubbed helper diagnostics (stderr, stray stdout).
    log_message = QtCore.Signal(str)
    #: Scrubbed protocol trace for the debug log; never contains secrets.
    debug_message = QtCore.Signal(str)

    #: Variable names whose values are masked in logs (e.g. "ACCESS_TOKEN").
    secret_names: tuple[str, ...] = ()
    #: Environment prefixes of copies left out of the launch description.
    hidden_env_prefixes: tuple[str, ...] = ()
    #: What a timeout says it waited for, per stage.
    start_label = "the helper start-up"
    setup_label = "the helper's set-up"
    run_label = "the run"

    def __init__(
        self,
        parent: QtCore.QObject | None = None,
        *,
        start_timeout_ms: int = DEFAULT_START_TIMEOUT_MS,
        setup_timeout_ms: int = DEFAULT_SETUP_TIMEOUT_MS,
        run_timeout_ms: int = DEFAULT_RUN_TIMEOUT_MS,
        max_line_bytes: int = MAX_LINE_BYTES,
    ) -> None:
        QtCore.QObject.__init__(self, parent)
        Backend.__init__(self)
        self.start_timeout_ms = start_timeout_ms
        self.setup_timeout_ms = setup_timeout_ms
        self.run_timeout_ms = run_timeout_ms
        self.max_line_bytes = max_line_bytes
        self.state = STATE_DISCONNECTED
        self.status = "Disconnected"
        #: What the setup request answered (None until connected).
        self.setup_result: dict[str, Any] | None = None
        #: The request id of the run in flight.
        self.run_id: str | None = None
        #: Whether the last session ended on purpose (disconnect, shutdown,
        #: abort, a cancelled run) rather than by a crash or timeout.
        self.expected_disconnect = False
        self._process: QtCore.QProcess | None = None
        self._buffer = bytearray()
        self._stderr = ""
        self._secrets: list[str] = []
        self._serial = 0
        self._pending: dict[int, tuple[str, str | None]] = {}
        self._launch: HelperLaunch | None = None
        self._closing = False
        self._deadline = QtCore.QTimer(self)
        self._deadline.setSingleShot(True)
        self._deadline.timeout.connect(self._timed_out)
        self._waiting_for = ""
        #: run id -> (handle, to_readout) of runs started through run().
        self._handles: dict[str, tuple[RunHandle, ToReadout]] = {}
        self.run_progress.connect(self._handle_progress)
        self.run_finished.connect(self._handle_finished)
        self.run_failed.connect(self._handle_failed)
        self.log_message.connect(self._log)

    # ---- texts and setup (subclasses adapt them) ----------------------------

    def _text_starting(self) -> str:
        return "Starting the helper…"

    def _text_setting_up(self) -> str:
        return "Helper ready; setting up…"

    def _text_connected(self, value: Any) -> str:
        return "Connected"

    def _text_setup_failed(self, error: str) -> str:
        return f"Setting up the helper failed: {error}"

    def _text_run_submitted(self) -> str:
        return "Run submitted…"

    def _text_run_finished(self) -> str:
        return "Run finished"

    def _text_exited(self, code: int) -> str:
        return f"The helper exited unexpectedly (exit code {code})"

    def _describe_launch(self, command: LaunchCommand) -> list[str]:
        """Debug lines for a launch (never a secret's value)."""
        return describe_launch(
            command,
            secret_names=self.secret_names,
            hidden_prefixes=self.hidden_env_prefixes,
        )

    def _setup_succeeded(self, result: dict[str, Any]) -> Any:
        """What ``connected`` reports for the setup answer ``result``."""
        return result

    # ---- Backend --------------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return self.state == STATE_CONNECTED

    @property
    def busy(self) -> bool:
        return self.run_id is not None

    def start(self, config: Any = None) -> RunHandle:
        """Start the helper (``config``: a HelperLaunch); the handle finishes
        once it is connected and fails if it disconnects first."""
        handle = RunHandle()
        if not isinstance(config, HelperLaunch):
            handle._fail("start() needs a HelperLaunch.")
            return handle
        if self.is_connected:
            handle._finish(None)
            return handle

        def connected(_value: Any) -> None:
            _disconnect_all()
            if not handle.finished:
                handle._finish(None)

        def disconnected(reason: str) -> None:
            _disconnect_all()
            if not handle.finished:
                handle._fail(reason)

        def _disconnect_all() -> None:
            for signal, slot in (
                (self.connected, connected),
                (self.disconnected, disconnected),
            ):
                with contextlib.suppress(RuntimeError, TypeError):
                    signal.disconnect(slot)

        self.connected.connect(connected)
        self.disconnected.connect(disconnected)
        if not self.open(config):
            _disconnect_all()
            if not handle.finished:
                handle._fail(self.status)
        return handle

    def run(self, payload: Any, to_readout: ToReadout) -> RunHandle:
        """Send ``payload`` (the run request's arguments); the helper's
        result goes through ``to_readout``. A run in the helper cannot be
        recalled, so cancelling stops the helper (``disconnected`` follows,
        with ``expected_disconnect`` set); start it again for the next run."""
        handle = RunHandle()
        handle._canceller = lambda: self._forget(handle.run_id)
        if not self.request_run(handle.run_id, dict(payload)):
            reason = (
                "Another run is in progress."
                if self.busy
                else "The helper is not connected."
            )
            handle._fail(reason)
            return handle
        self._handles[handle.run_id] = (handle, to_readout)
        handle._running()
        return handle

    def stop(self) -> None:
        self.disconnect_helper()

    # ---- process control -------------------------------------------------------

    def open(self, launch: HelperLaunch) -> bool:
        """Start the helper process; False when one is already running."""
        if self.state != STATE_DISCONNECTED:
            return False
        self._launch = launch
        self._secrets = [s for s in launch.secrets if s]
        command = launch.command
        for line in self._describe_launch(command):
            self._debug(line)
        self._buffer.clear()
        self._stderr = ""
        self._pending.clear()
        self._closing = False
        self.setup_result = None
        environment = QtCore.QProcessEnvironment.systemEnvironment()
        for key, value in command.environment.items():
            environment.insert(key, value)
        process = QtCore.QProcess(self)
        process.setProcessEnvironment(environment)
        process.setProgram(command.program)
        process.setArguments(command.arguments)
        process.readyReadStandardOutput.connect(self._read_stdout)
        process.readyReadStandardError.connect(self._read_stderr)
        process.finished.connect(self._process_finished)
        process.errorOccurred.connect(self._process_error)
        process.started.connect(
            lambda: self._debug(f"Helper process started (pid {process.processId()})")
        )
        self._process = process
        self.state = STATE_STARTING
        self._set_status(self._text_starting())
        self._arm(self.start_label, self.start_timeout_ms)
        process.start()
        return True

    def request_run(self, request_id: str, arguments: dict[str, Any]) -> bool:
        """Send a ``run`` request; results arrive as run_finished/run_failed."""
        if not self.is_connected or self.busy:
            return False
        self.run_id = request_id
        self._send("run", arguments, request_id)
        self._arm(self.run_label, self.run_timeout_ms)
        self._set_status(self._text_run_submitted())
        return True

    def abort(
        self, reason: str = "Stopped by the user; the helper was terminated."
    ) -> None:
        """Kill the helper on purpose (a run in flight fails). Start it again
        afterwards."""
        if self._process is not None:
            self._abort(reason, expected=True)

    def disconnect_helper(self) -> None:
        """Ask the helper to exit; kill it if it does not within 5 s."""
        process = self._process
        if process is None:
            return
        self._closing = True
        if self.state in (STATE_CONNECTED, STATE_CONNECTING):
            self._send("shutdown", {}, None)
        else:
            process.terminate()
        self._set_status("Disconnecting…")
        QtCore.QTimer.singleShot(5000, lambda p=process: self._kill_if_running(p))

    def shutdown(self) -> None:
        """Stop the helper now (application exit)."""
        process = self._process
        if process is None:
            return
        self._closing = True
        process.kill()
        process.waitForFinished(1000)
        if self._process is process:
            self._process_finished()

    # ---- runs started through run() -------------------------------------------

    def _forget(self, run_id: str) -> None:
        """Cancel ``run_id``: its handle ends CANCELLED and, when the helper
        is still running it, the helper is stopped (it cannot be recalled)."""
        entry = self._handles.pop(run_id, None)
        if entry is not None and not entry[0].finished:
            entry[0]._cancelled()
        if self.run_id == run_id:
            self.abort("Cancelled; the helper was stopped.")

    def _handle_progress(self, run_id: str, message: str) -> None:
        entry = self._handles.get(run_id)
        if entry is not None:
            entry[0]._report_progress(message)

    def _handle_finished(self, run_id: str, result: object) -> None:
        entry = self._handles.pop(run_id, None)
        if entry is None:
            return
        handle, to_readout = entry
        try:
            readout = to_readout(result)
        except Exception as exc:
            handle._fail(f"Reading the helper's result failed: {exc}")
            return
        handle._finish(readout)

    def _handle_failed(self, run_id: str, message: str) -> None:
        entry = self._handles.pop(run_id, None)
        if entry is not None:
            entry[0]._fail(message)

    # ---- process I/O ------------------------------------------------------------

    def _send(
        self, command: str, arguments: dict[str, Any], run_id: str | None
    ) -> None:
        assert self._process is not None
        self._serial += 1
        self._pending[self._serial] = (command, run_id)
        message = {"id": self._serial, "command": command, "arguments": arguments}
        self._debug("→ " + summarize_message(message))
        self._process.write((json.dumps(message) + "\n").encode())

    def _read_stdout(self) -> None:
        process = self._process
        if process is None:
            return
        # Search only the bytes that just arrived: one large reply comes in
        # many chunks, and rescanning it each time would be quadratic.
        search_from = len(self._buffer)
        self._buffer.extend(process.readAllStandardOutput().data())
        if len(self._buffer) > self.max_line_bytes:
            self._abort("The helper reply exceeds the size limit.")
            return
        while (end := self._buffer.find(b"\n", search_from)) >= 0:
            line = bytes(self._buffer[:end])
            del self._buffer[: end + 1]
            search_from = 0
            text = line.decode(errors="replace").strip()
            if not text:
                continue
            try:
                message = json.loads(text)
                if not isinstance(message, dict):
                    raise ValueError
            except ValueError:
                # Something in the helper printed to stdout; keep it as a log.
                self.log_message.emit(self._scrub(text))
                continue
            self._handle(message)
            if self._process is not process:
                return  # handling the message ended the session

    def _read_stderr(self) -> None:
        if self._process is None:
            return
        text = self._scrub(
            self._process.readAllStandardError().data().decode(errors="replace")
        )
        self._stderr = (self._stderr + text)[-4000:]
        for line in text.splitlines():
            if line.strip():
                self.log_message.emit(line)

    def _handle(self, message: dict[str, Any]) -> None:
        self._debug("← " + summarize_message(message))
        if message.get("event") == "ready":
            self._on_ready()
            return
        serial = message.get("id")
        if not isinstance(serial, int) or serial not in self._pending:
            return
        command, run_id = self._pending[serial]
        if message.get("event") == "progress":
            text = self._scrub(str(message.get("message", "")))
            self._set_status(text)
            if run_id is not None:
                self.run_progress.emit(run_id, text)
            return
        del self._pending[serial]
        error = message.get("error")
        if error is not None:
            error = self._scrub(str(error))
        launch = self._launch
        if launch is not None and command == launch.setup_command:
            self._deadline.stop()
            if error is not None:
                self._abort(self._text_setup_failed(error))
                return
            self._connected(message.get("result") or {})
        elif command == "run":
            self._deadline.stop()
            self.run_id = None
            assert run_id is not None
            if error is not None:
                self._set_status(f"Run failed: {error}")
                self.run_failed.emit(run_id, error)
            else:
                self._set_status(self._text_run_finished())
                self.run_finished.emit(run_id, message.get("result") or {})

    def _on_ready(self) -> None:
        launch = self._launch
        if launch is None or launch.setup_command is None:
            self._deadline.stop()
            self._connected({})
            return
        self.state = STATE_CONNECTING
        self._set_status(self._text_setting_up())
        self._send(launch.setup_command, dict(launch.setup_arguments), None)
        self._arm(self.setup_label, self.setup_timeout_ms)

    def _connected(self, result: dict[str, Any]) -> None:
        self.setup_result = dict(result)
        self.state = STATE_CONNECTED
        value = self._setup_succeeded(self.setup_result)
        self._set_status(self._text_connected(value))
        self.connected.emit(value)

    # ---- failures ------------------------------------------------------------------

    def _arm(self, waiting_for: str, timeout_ms: int) -> None:
        self._waiting_for = waiting_for
        self._deadline.start(timeout_ms)

    def _timed_out(self) -> None:
        seconds = self._deadline.interval() / 1000
        self._debug(f"Timed out after {seconds:g} s waiting for {self._waiting_for}")
        self._abort(f"No answer from {self._waiting_for} within {seconds:g} s.")

    def _process_error(self, error: QtCore.QProcess.ProcessError) -> None:
        if self._process is not None:
            self._debug(
                f"Process error {getattr(error, 'name', error)}: "
                f"{self._process.errorString()}"
            )
        if error == QtCore.QProcess.ProcessError.FailedToStart and self._process:
            self._abort(
                f"Could not start {self._process.program()}: "
                f"{self._process.errorString()}"
            )

    def _abort(self, reason: str, *, expected: bool = False) -> None:
        process = self._process
        if process is None:
            return
        self._closing = False
        self._end_session(reason, expected=expected)
        process.kill()
        process.waitForFinished(1000)

    def _kill_if_running(self, process: QtCore.QProcess) -> None:
        if process is self._process and (
            process.state() != QtCore.QProcess.ProcessState.NotRunning
        ):
            process.kill()

    def _process_finished(self, *_args: object) -> None:
        if self._process is None:
            return
        process = self._process
        code = process.exitCode()
        self._debug(
            f"Helper exited: code {code}, "
            f"{getattr(process.exitStatus(), 'name', process.exitStatus())}"
        )
        if self._closing:
            self._end_session("Disconnected.", expected=True)
            return
        tail = self._stderr.strip().splitlines()[-5:]
        reason = self._text_exited(code)
        # The last stderr line is usually the actual cause.
        reason += f": {tail[-1].strip()}" if tail else "."
        if tail:
            reason += "\n" + "\n".join(tail)
        self._end_session(reason)

    def _end_session(self, reason: str, *, expected: bool = False) -> None:
        """Forget the process and report the outcome exactly once."""
        self.expected_disconnect = expected
        process, self._process = self._process, None
        self._deadline.stop()
        self._pending.clear()
        self._secrets = []
        run_id, self.run_id = self.run_id, None
        self.state = STATE_DISCONNECTED
        self.setup_result = None
        if process is not None:
            process.deleteLater()
        if run_id is not None:
            self.run_failed.emit(run_id, reason)
        self._set_status(reason.splitlines()[0] if reason else "Disconnected")
        self.disconnected.emit(reason)

    def _scrub(self, text: str) -> str:
        return scrub_secrets(text, self._secrets, self.secret_names)

    def _debug(self, text: str) -> None:
        self.debug_message.emit(self._scrub(text))

    def _set_status(self, text: str) -> None:
        self.status = text
        self.status_changed.emit(text)
