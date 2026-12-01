"""Deliver stim-array blocks to cells in a dish through SysCon2 (SCI), optionally recording
each block with ScanImage.

This is the hardware counterpart of the Brian2 simulation host that the closed-loop routines
(rheobase, STDP...) drive: a routine appends a block to the stim array, then asks the host to
"run" it. Two modes:

- **Manual**: export the block as a ``.seq`` and import it into SysCon2; the experimenter
  runs it, acquires and imports the calcium data, and the routine resumes via
  :meth:`SysCon2StimulationHost.acquisition_imported`.
  Phases: ``idle -> sending -> awaiting_acquisition -> idle``.
- **Automatic** (issue #651): import, select and upload the block, arm a ScanImage recording
  that waits for the external trigger sent by the sequence, run the sequence, and resume the
  routine once the recording's ΔF/F traces are in the project. Blocks needing no data
  (e.g. STDP pairings) are run without recording.
  Phases: ``idle -> preparing -> arming -> running -> idle``.
"""

from __future__ import annotations

import datetime
import logging
import pathlib
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from itertools import count
from typing import Protocol

from qtpy import QtCore

from neuroseq.device_control.syscon2_client import SysCon2Client
from neuroseq.device_control.syscon2_protocol import SysCon2Error
from neuroseq.device_control.syscon2_protocol import holo4d_ready_to_run
from neuroseq.device_control.syscon2_protocol import normalized_holo4d_state
from neuroseq.export.syscon2_export_service import SysconExportError
from neuroseq.export.syscon2_export_service import SysconExportResult
from neuroseq.export.syscon2_export_service import SysconExportSettings
from neuroseq.export.syscon2_export_service import export_stim_array
from neuroseq.stimulation.stim import StimArray

logger = logging.getLogger(__name__)

IMPORT_COMMAND_PREFIX = "stim_host.import"
COMMAND_PREFIX = "stim_host"
#: How long SysCon2 may take to report an uploaded sequence ready to run.
UPLOAD_TIMEOUT_S = 60.0
#: An "Idle" reply this soon after UploadSequence, before any "Uploading" was seen,
#: may predate the upload, so it is not taken as ready.
UPLOAD_SETTLE_S = 1.0
#: Settle time of the second upload, after RunSequence found none: longer, since the
#: first one evidently had not started (or taken effect) within UPLOAD_SETTLE_S.
REUPLOAD_SETTLE_S = 3.0
#: Extra time allowed for an unrecorded block to finish after its nominal duration.
RUN_MARGIN_S = 30.0
_POLL_S = 0.1


@dataclass(frozen=True)
class BlockRecording:
    """What to record for one automatically delivered block."""

    label: str
    #: The block delivered during the recording, starting at its first frame.
    stim_block: StimArray
    #: Recording time after the end of the block (calcium decay), in seconds.
    tail_s: float
    #: OASIS event size (ΔF/F) counted as a deconvolved spike.
    spike_threshold: float = 0.1
    #: Interpolate the imaging frames lit by the stimulation laser.
    remove_artefact: bool = True
    #: How the block's fluorescence is extracted ("suite2p" or "roi_average").
    extraction: str = "suite2p"
    #: Suite2p extraction taking longer than this is noted in the routine's log
    #: (the routine still waits for it).
    extraction_slow_s: float = 120.0
    #: The delivered ``.seq`` file and its SysCon2 sequence-manager entry (set by the
    #: host before arming), so the recording names the exact script it captured.
    seq_path: str = ""
    syscon_sequence: str = ""
    #: The export options the block was delivered with (set by the host).
    export_settings: SysconExportSettings | None = None
    #: Data group collecting a routine run's blocks, each placed at ``offset_s`` in
    #: the stim array (None: the recording's traces get a data group of their own).
    group: str | None = None
    offset_s: float = 0.0
    #: False: the traces are only handed back in the ``block_recorded`` payload
    #: (a network run, whose readout the project stores); no data group is made.
    store_data: bool = True

    @property
    def duration_s(self) -> float:
        return float(self.stim_block.values.shape[0]) * float(self.stim_block.dt)


class BlockAcquisition(Protocol):
    """Records blocks for the host (implemented by the workspace's ScanImage controller).

    Signals: ``block_armed(str run_id)`` once the recording waits for its trigger
    (emitted after :meth:`arm_block` has returned that run id, never from inside it),
    ``block_recorded(str run_id, object payload)`` once its traces are in the project
    (``payload["trace"]`` is the ΔF/F dataset name, ``payload["spikes"]`` that of its
    deconvolved spikes), ``block_recording_failed(str run_id, str message)``, and
    ``block_recording_note(str run_id, str message)`` for something the routine's log
    should mention while the block is still being processed.
    """

    block_armed: QtCore.SignalInstance
    block_recorded: QtCore.SignalInstance
    block_recording_failed: QtCore.SignalInstance
    block_recording_note: QtCore.SignalInstance

    def block_recording_unavailable(self) -> str | None:
        """Why a block cannot be recorded now, or ``None`` when it can."""

    def arm_block(self, recording: BlockRecording) -> str:
        """Start a triggered recording; returns its run id. Raises ``ValueError``."""

    def abort_block(self, run_id: str) -> None: ...


class _Cancelled(Exception):
    pass


@dataclass
class _Block:
    index: int
    owner: object
    result: SysconExportResult
    duration_s: float
    automatic: bool
    recording: BlockRecording | None
    cancel: threading.Event
    settings: SysconExportSettings | None = None
    remote_path: str = ""
    run_id: str | None = None
    run_submitted: bool = False
    #: Holo4D states seen while uploading (changes only), for error messages.
    upload_states: list[str] = field(default_factory=list)
    #: Device leases held while the block uses the rig (see WorkspaceDevices).
    leases: list = field(default_factory=list)

    def release_leases(self) -> None:
        for lease in self.leases:
            lease.release()
        self.leases.clear()

    def command(self, step: str) -> str:
        return f"{COMMAND_PREFIX}.{self.index}.{step}"


def remote_sequence_path(sequences: list[str], name: str, target: str) -> str:
    """The sequence-manager entry of an imported ``name``, preferring ``target``."""
    key = name.lower()
    matches = [
        entry
        for entry in sequences
        if pathlib.PureWindowsPath(entry.replace("/", "\\")).name.lower() == key
    ]
    prefix = target.lower().replace("/", "\\")
    in_target = [
        entry
        for entry in matches
        if entry.lower().replace("/", "\\").startswith(prefix)
    ]
    if not matches:
        raise RuntimeError(f"SysCon2 does not list the imported sequence {name}.")
    return (in_target or matches)[-1]


def routine_run_name(label: str, now: datetime.datetime | None = None) -> str:
    """Folder and file-name prefix of one routine run, e.g. ``rheobase_2026-10-22_143012``.

    Unique per run, so block files of different runs never share a name in SysCon2's
    target directory.
    """
    return f"{label}_{(now or datetime.datetime.now()):%Y-%m-%d_%H%M%S}"


def next_block_name(folder: pathlib.Path, run_name: str) -> str:
    """``<run_name>_<NNN>`` for the next block written to ``folder``."""
    existing = len(list(folder.glob(f"{run_name}_*.seq"))) if folder.is_dir() else 0
    return f"{run_name}_{existing + 1:03d}"


def _raise_if_disconnected(state: str) -> None:
    if normalized_holo4d_state(state) == "disconnected":
        raise RuntimeError("SysCon2 reports the Holo4D hardware as disconnected.")


def _select_and_upload(
    client: SysCon2Client,
    remote: str,
    cancel: threading.Event,
    settle_s: float,
    states: list[str],
) -> None:
    """Select ``remote``, upload it for one run and wait until Holo4D is Idle again,
    appending each new state seen to ``states`` (for error messages)."""
    client.sequence_manager.select_sequence(remote)
    client.holo4d.upload_sequence(1)
    uploaded_at = time.monotonic()
    deadline = uploaded_at + UPLOAD_TIMEOUT_S
    seen_upload = False
    while True:
        state = client.holo4d.get_state()
        _raise_if_disconnected(state)
        normalized = normalized_holo4d_state(state)
        if not states or states[-1] != normalized:
            states.append(normalized)
        seen_upload |= normalized.startswith("upload")
        # Strict: nobody watches an automatic block, so an unknown state
        # fails at the timeout (naming it) instead of starting a run.
        if holo4d_ready_to_run(state, strict=True) and (
            seen_upload or time.monotonic() - uploaded_at >= settle_s
        ):
            return
        if cancel.is_set():
            raise _Cancelled
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"The uploaded sequence was not ready after {UPLOAD_TIMEOUT_S:.0f} s "
                f"(state: {state or 'unknown'})."
            )
        time.sleep(_POLL_S)


class SysCon2StimulationHost(QtCore.QObject):
    """Exports blocks of a stim array and pushes them to SysCon2.

    ``submit`` is ``SysCon2ConnectionManager.submit``; ``command_finished`` /
    ``command_failed`` are the manager's signals (kept as plain callables so the host is
    testable without a thread or a pipe).

    Every signal carries the ``owner`` passed to :meth:`send_block`, so a routine only
    reacts to its own blocks (GUI thread):

    - ``block_sent(owner, SysconExportResult)`` -- SysCon2 imported the block.
    - ``block_failed(owner, str)`` -- the block could not be delivered or recorded.
    - ``block_completed(owner, object)`` -- the block ran; ``None`` after
      :meth:`acquisition_imported`, else the recording's payload (see
      :class:`BlockAcquisition`), or ``{}`` for an automatic block without recording.
    - ``progress(str)`` -- a status line for the user.
    - ``export_settings_changed()`` -- emitted by the owner when the export options change.
    """

    block_sent = QtCore.Signal(object, object)
    block_failed = QtCore.Signal(object, str)
    block_completed = QtCore.Signal(object, object)
    #: (owner, message): a note for the log of the routine whose block it concerns.
    block_note = QtCore.Signal(object, str)
    progress = QtCore.Signal(str)
    #: The export options returned by :meth:`export_settings` changed.
    export_settings_changed = QtCore.Signal()

    def __init__(
        self,
        submit: Callable[[str, Callable[[SysCon2Client], object]], None],
        *,
        settings_provider: Callable[[], SysconExportSettings | None],
        settings_setter: Callable[[SysconExportSettings], None] | None = None,
        target_directory_provider: Callable[[], str],
        confirm_warnings: Callable[[list[str]], bool] | None = None,
        is_connected: Callable[[], bool] = lambda: True,
        run_directory_provider: Callable[[], pathlib.Path] | None = None,
        output_dir: pathlib.Path | None = None,
        lease: Callable[[str], object] | None = None,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._submit = submit
        #: kind -> DeviceLease, or the reason the device is busy (str).
        self._lease = lease
        self._settings_provider = settings_provider
        self._settings_setter = settings_setter
        self._target_directory_provider = target_directory_provider
        self._confirm_warnings = confirm_warnings
        self._is_connected = is_connected
        #: Where routine runs keep their block files (one subfolder per run).
        self._run_directory_provider = run_directory_provider
        #: Export warnings the user already accepted, so a routine asks once, not per
        #: block; only for that routine run (see send_block's ``run_name``).
        self._accepted_warnings: set[str] = set()
        self._warnings_run_name: str | None = None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        if output_dir is None:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="neuroseq_syscon_blocks_")
            output_dir = pathlib.Path(self._tmpdir.name)
        self._output_dir = output_dir
        self._counter = count(1)
        self._block: _Block | None = None
        self._acquisition: BlockAcquisition | None = None
        self.phase = "idle"

    @property
    def output_dir(self) -> pathlib.Path:
        """Temporary folder of blocks sent without a routine run name."""
        return self._output_dir

    def run_directory(self, run_name: str) -> pathlib.Path:
        """The folder keeping the block files of routine run ``run_name``."""
        if self._run_directory_provider is None:
            return self._output_dir / run_name
        return self._run_directory_provider() / run_name

    @property
    def uses_hardware(self) -> bool:
        """Whether a block is being imported, uploaded, recorded or run. A manual
        block waiting for the user's import (``awaiting_acquisition``) is not."""
        return self.phase in {"sending", "preparing", "arming", "running"}

    @property
    def owner(self) -> object | None:
        """The routine whose block is in flight."""
        return self._block.owner if self._block is not None else None

    def set_acquisition(self, acquisition: BlockAcquisition | None) -> None:
        """Attach the recorder used by automatic blocks."""
        if self._acquisition is not None:
            self._acquisition.block_armed.disconnect(self._on_block_armed)
            self._acquisition.block_recorded.disconnect(self._on_block_recorded)
            self._acquisition.block_recording_failed.disconnect(
                self._on_block_recording_failed
            )
            self._acquisition.block_recording_note.disconnect(
                self._on_block_recording_note
            )
        self._acquisition = acquisition
        if acquisition is not None:
            acquisition.block_armed.connect(self._on_block_armed)
            acquisition.block_recorded.connect(self._on_block_recorded)
            acquisition.block_recording_failed.connect(self._on_block_recording_failed)
            acquisition.block_recording_note.connect(self._on_block_recording_note)

    def export_settings(self) -> SysconExportSettings | None:
        """The export options blocks are delivered with."""
        return self._settings_provider()

    def set_export_settings(self, settings: SysconExportSettings) -> None:
        """Change the export options, e.g. from a routine's hardware settings (#651)."""
        if self._settings_setter is not None:
            self._settings_setter(settings)

    def recording_unavailable(self) -> str | None:
        """Why automatic blocks cannot be recorded now, or ``None``."""
        if self._acquisition is None:
            return "No image acquisition is available."
        return self._acquisition.block_recording_unavailable()

    def reset_accepted_warnings(self) -> None:
        self._accepted_warnings.clear()

    # ---- routine-facing API ----

    def send_block(
        self,
        project: object,
        stim_array: StimArray,
        start_sample: int,
        stop_sample: int,
        label: str = "block",
        *,
        preserve_amplitude: bool = False,
        owner: object = None,
        automatic: bool = False,
        recording: BlockRecording | None = None,
        run_name: str | None = None,
    ) -> bool:
        """Export ``stim_array[start:stop]`` and import it into SysCon2.

        With ``run_name`` (see :func:`routine_run_name`) the block's ``.seq``, overview
        and stimulus sidecar are kept in :meth:`run_directory` as
        ``<run_name>_<NNN>.seq``; without it they go to a temporary folder.

        ``preserve_amplitude`` exports the array's values as a fraction of the target power
        instead of forcing every active sample to full power (needed for amplitude sweeps).
        ``automatic`` also uploads and runs the block, recording it when ``recording`` is
        given; otherwise the user runs it and calls :meth:`acquisition_imported`.

        Returns ``False`` (after emitting ``block_failed``) if it could not be started.
        """
        if self.phase != "idle":
            self.block_failed.emit(owner, "A previous block is still in flight.")
            return False
        if recording is not None and not automatic:
            raise ValueError("Only automatic blocks can be recorded.")
        if not self._is_connected():
            self.block_failed.emit(owner, "Connect to SysCon2 first.")
            return False
        if recording is not None:
            reason = self.recording_unavailable()
            if reason is not None:
                self.block_failed.emit(owner, reason)
                return False
        settings = self._settings_provider()
        if settings is None:
            self.block_failed.emit(
                owner,
                "No export settings yet - run 'Export with settings…' once first.",
            )
            return False
        if preserve_amplitude and settings.force_binary_intensity:
            settings = replace(settings, force_binary_intensity=False)
        if run_name != self._warnings_run_name:
            # A new routine run asks again, e.g. about a missing power LUT.
            self._accepted_warnings.clear()
            self._warnings_run_name = run_name
        index = next(self._counter)
        if run_name:
            folder = self.run_directory(run_name)
            name = next_block_name(folder, run_name)
        else:
            folder, name = self._output_dir, f"{label}_{index:03d}"
        try:
            result = export_stim_array(
                project,  # type: ignore[arg-type]
                stim_array,
                settings,
                folder,
                name,
                start_sample=start_sample,
                stop_sample=stop_sample,
                confirm_warnings=self._confirm_new_warnings,
                require_power=preserve_amplitude,
                require_mapped_targets=True,
            )
        except (SysconExportError, ValueError, OSError) as exc:
            self.block_failed.emit(owner, str(exc))
            return False

        return self._start(
            index,
            result,
            (stop_sample - start_sample) * float(stim_array.dt),
            owner=owner,
            automatic=automatic,
            recording=recording,
            settings=settings,
        )

    def deliver_exported(
        self,
        result: SysconExportResult,
        duration_s: float,
        *,
        owner: object = None,
        recording: BlockRecording | None = None,
        settings: SysconExportSettings | None = None,
    ) -> bool:
        """Import, upload and run an already exported block (automatic mode),
        recording it when ``recording`` is given. Same signals as
        :meth:`send_block`; returns ``False`` after ``block_failed``."""
        if self.phase != "idle":
            self.block_failed.emit(owner, "A previous block is still in flight.")
            return False
        if not self._is_connected():
            self.block_failed.emit(owner, "Connect to SysCon2 first.")
            return False
        if recording is not None:
            reason = self.recording_unavailable()
            if reason is not None:
                self.block_failed.emit(owner, reason)
                return False
        return self._start(
            next(self._counter),
            result,
            float(duration_s),
            owner=owner,
            automatic=True,
            recording=recording,
            settings=settings or self._settings_provider(),
        )

    def _take_leases(self, recording: bool) -> list | str:
        """Leases on SysCon2 (and ScanImage when recording), or why not."""
        if self._lease is None:
            return []
        leases: list = []
        for kind in ("syscon2", "scanimage") if recording else ("syscon2",):
            lease = self._lease(kind)
            if isinstance(lease, str):
                for taken in leases:
                    taken.release()
                return lease
            leases.append(lease)
        return leases

    def _start(
        self,
        index: int,
        result: SysconExportResult,
        duration_s: float,
        *,
        owner: object,
        automatic: bool,
        recording: BlockRecording | None,
        settings: SysconExportSettings | None,
    ) -> bool:
        leases = self._take_leases(recording is not None)
        if isinstance(leases, str):
            self.block_failed.emit(owner, leases)
            return False
        block = _Block(
            index=index,
            owner=owner,
            result=result,
            duration_s=duration_s,
            automatic=automatic,
            recording=recording,
            cancel=threading.Event(),
            settings=settings,
            leases=leases,
        )
        self._block = block
        seq_path = str(result.seq_path)
        target = self._target_directory_provider()
        if not automatic:

            def import_task(client: SysCon2Client) -> object:
                client.sequence_manager.import_sequence(seq_path, target)
                return None

            self.phase = "sending"
            self._submit(f"{IMPORT_COMMAND_PREFIX}.{index}", import_task)
            return True

        cancel = block.cancel
        name = result.seq_path.name

        def prepare_task(client: SysCon2Client) -> object:
            client.sequence_manager.import_sequence(seq_path, target)
            remote = remote_sequence_path(
                client.sequence_manager.get_sequences(), name, target
            )
            _select_and_upload(
                client, remote, cancel, UPLOAD_SETTLE_S, block.upload_states
            )
            return remote

        self.phase = "preparing"
        self._step(block, f"Importing and uploading {name} in SysCon2…")
        self._submit(block.command("prepare"), prepare_task)
        return True

    def acquisition_imported(self) -> None:
        """The user has run the block, acquired and imported the calcium data."""
        if self.phase != "awaiting_acquisition" or self._block is None:
            return
        owner = self._block.owner
        self._clear(remember=True)
        self.block_completed.emit(owner, None)

    def reawait(self, owner: object = None) -> None:
        """Keep waiting for :meth:`acquisition_imported` on the block that just completed,
        e.g. because the user selected a stale dataset. Manual blocks only."""
        if self.phase != "idle" or self._last_manual is None:
            return
        if owner is not None and self._last_manual.owner is not owner:
            return
        self._block = self._last_manual
        self.phase = "awaiting_acquisition"

    def cancel(self, owner: object = None) -> None:
        """Abandon the block in flight; with ``owner``, only if it is that routine's.

        A SysCon2 command already submitted still completes on the hardware, but its
        result is ignored; a running sequence is stopped and a recording aborted.
        """
        block = self._block
        if block is None or (owner is not None and block.owner is not owner):
            return
        block.cancel.set()
        if block.run_submitted:
            self._submit(
                block.command("stop"), lambda client: client.holo4d.stop_sequence()
            )
        if block.run_id is not None and self._acquisition is not None:
            self._acquisition.abort_block(block.run_id)
        self._clear()
        # Lets the SysCon2 tab offer Upload/Run again.
        self.progress.emit("Block cancelled.")

    def abort(self, message: str) -> None:
        """End the block in flight as failed (e.g. Stop in the SysCon2 tab): the
        routine is told, a running sequence is stopped, a recording aborted, and a
        SysCon2 task waiting on the hardware returns at its next poll. A manual
        block waiting for the user's import is not using the hardware and is left
        alone: stopping the sequence the user ran is not the routine's failure."""
        if self._block is not None and self.uses_hardware:
            self._block.cancel.set()
            self._fail(message)

    def cleanup(self) -> None:
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    # ---- internals ----

    _last_manual: _Block | None = None

    def _clear(self, *, remember: bool = False) -> None:
        """Forget the block in flight; ``remember`` keeps a completed manual block for
        :meth:`reawait` (never a cancelled or failed one)."""
        block, self._block = self._block, None
        if block is not None:
            block.release_leases()
        self._last_manual = (
            block if remember and block is not None and not block.automatic else None
        )
        self.phase = "idle"

    def _confirm_new_warnings(self, warnings: list[str]) -> bool:
        new = [
            warning for warning in warnings if warning not in self._accepted_warnings
        ]
        if not new:
            return True
        if self._confirm_warnings is None or not self._confirm_warnings(new):
            return False
        self._accepted_warnings.update(new)
        return True

    def _fail(self, message: str) -> None:
        block = self._block
        if block is None:
            return
        # A task still queued or running on the SysCon2 worker (e.g. a
        # re-upload before RunSequence) must not start the sequence now.
        block.cancel.set()
        if block.run_id is not None and self._acquisition is not None:
            self._acquisition.abort_block(block.run_id)
        if block.run_submitted:
            self._submit(
                block.command("stop"), lambda client: client.holo4d.stop_sequence()
            )
        self._clear()
        self.progress.emit(f"Block failed: {message}")
        self.block_failed.emit(block.owner, message)

    def _complete(self, payload: object) -> None:
        block = self._block
        if block is None:
            return
        self._clear()
        self._step(block, f"Block {block.result.seq_path.name} done.")
        self.block_completed.emit(block.owner, payload)

    def _run(self, block: _Block) -> None:
        """Start the uploaded sequence; without a recording, wait until it has ended."""
        cancel = block.cancel
        wait_s = None if block.recording is not None else block.duration_s

        def run_task(client: SysCon2Client) -> object:
            if cancel.is_set():
                return None
            try:
                client.holo4d.run_sequence("auto", "rising")
            except SysCon2Error as exc:
                if "not uploaded" not in str(exc).lower():
                    raise
                # The upload had not started, or not taken effect, when Holo4D
                # reported Idle: upload once more and give it longer to show.
                logger.warning(
                    "RunSequence found no uploaded sequence (states after upload: "
                    "%s); uploading again",
                    block.upload_states,
                )
                first_states = list(block.upload_states)
                block.upload_states.clear()
                _select_and_upload(
                    client,
                    block.remote_path,
                    cancel,
                    REUPLOAD_SETTLE_S,
                    block.upload_states,
                )
                if cancel.is_set():
                    return None
                try:
                    client.holo4d.run_sequence("auto", "rising")
                except SysCon2Error as again:
                    raise SysCon2Error(
                        f"{again} (Holo4D states after UploadSequence: "
                        f"{' -> '.join(first_states) or 'none'}; after a second "
                        f"upload: {' -> '.join(block.upload_states) or 'none'})"
                    ) from again
            if wait_s is None:
                return None
            started = time.monotonic()
            deadline = started + wait_s + RUN_MARGIN_S
            seen_busy = False
            while not cancel.is_set():
                state = normalized_holo4d_state(client.holo4d.get_state())
                _raise_if_disconnected(state)
                if state == "busy":
                    seen_busy = True
                elif state == "idle" and (
                    seen_busy or time.monotonic() - started > wait_s + 1.0
                ):
                    return None
                if time.monotonic() > deadline:
                    raise RuntimeError(
                        f"The sequence did not finish within {wait_s + RUN_MARGIN_S:.0f} s."
                    )
                time.sleep(_POLL_S)
            return None

        block.run_submitted = True
        self.phase = "running"
        self._step(
            block,
            f"Running {block.result.seq_path.name}"
            + (" while ScanImage records…" if block.recording is not None else "…"),
        )
        self._submit(block.command("run"), run_task)

    # ---- acquisition signal handlers ----

    def _on_block_armed(self, run_id: str) -> None:
        block = self._block
        if block is None or self.phase != "arming":
            return
        if block.run_id == run_id:
            self._run(block)

    def _on_block_recorded(self, run_id: str, payload: object) -> None:
        block = self._block
        if block is None or block.run_id != run_id:
            return
        self._complete(payload)

    def _on_block_recording_failed(self, run_id: str, message: str) -> None:
        block = self._block
        if block is None or block.run_id != run_id:
            return
        block.run_id = None  # already ended; nothing to abort
        self._fail(f"Recording failed: {message}")

    def _step(self, block: _Block, message: str) -> None:
        """Report a step of ``block``: in the host's status and its routine's log."""
        self.progress.emit(message)
        self.block_note.emit(block.owner, message)

    def _on_block_recording_note(self, run_id: str, message: str) -> None:
        block = self._block
        if block is not None and block.run_id == run_id:
            self.block_note.emit(block.owner, message)

    # ---- manager signal handlers (wired by the owner) ----

    def _current(self, name: str) -> _Block | None:
        block = self._block
        if block is None:
            return None
        if name == f"{IMPORT_COMMAND_PREFIX}.{block.index}" and not block.automatic:
            return block
        if name.startswith(f"{COMMAND_PREFIX}.{block.index}."):
            return block
        return None

    def on_command_finished(self, name: str, result: object) -> None:
        block = self._current(name)
        if block is None:
            return
        if not block.automatic:
            # The user runs it; the rig is free for other projects meanwhile.
            block.release_leases()
            self.phase = "awaiting_acquisition"
            self.block_sent.emit(block.owner, block.result)
            return
        step = name.rsplit(".", 1)[-1]
        if step == "prepare" and self.phase == "preparing":
            block.remote_path = str(result)
            self.block_sent.emit(block.owner, block.result)
            if block.recording is None:
                self._run(block)
                return
            assert self._acquisition is not None
            block.recording = replace(
                block.recording,
                seq_path=str(block.result.seq_path),
                syscon_sequence=block.remote_path,
                export_settings=block.settings,
            )
            self.phase = "arming"
            try:
                block.run_id = self._acquisition.arm_block(block.recording)
            except ValueError as exc:
                self._fail(f"Could not start the recording: {exc}")
                return
            self._step(
                block,
                f"{block.remote_path} uploaded; waiting for ScanImage to arm the "
                "triggered recording…",
            )
        elif step == "run" and self.phase == "running" and block.recording is None:
            self._complete({})

    def on_command_failed(self, name: str, message: str) -> None:
        block = self._current(name)
        if block is None:
            # Includes every stop command: they are sent after the block is gone.
            return
        if name == block.command("run"):
            # RunSequence was refused, so there is no sequence to stop.
            block.run_submitted = False
        self._fail(message)
