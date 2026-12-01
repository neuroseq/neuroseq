"""Deliver dynamic input blocks to BrainScaleS-2 neuromorphic hardware.

Since the substrate refactor this is a thin layer over the project's
:class:`~neuroseq.substrates.bss2.adapter.Bss2Network`, keeping the signals the
routine dialogs use until they run on networks directly (phase 09).

The BrainScaleS-2 counterpart of the Brian2 simulation host and of
:class:`~neuroseq.device_control.syscon2_stimulation_host.SysCon2StimulationHost`: a
closed-loop routine (rheobase) appends a block to the stim array and asks the host to run
it. Here that means one constant-current run of the block on the chip through the
workspace's :class:`~neuroseq.device_control.workspace_devices.Bss2Session`; its spikes (and the membrane
voltage of the probed neuron) are added to the project as a data group, and the routine
measures from them.

Stim neuron ``i`` drives hardware neuron ``i``. Block values are fractions (0-1) of the
BrainScaleS-2 tab's *i_offset max*, the same convention as SysCon2 blocks (fractions of
the target power), so one block's amplitude does not depend on the others.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import replace
from typing import TYPE_CHECKING

from qtpy import QtCore

from neuroseq.core.compile import BlockRequest
from neuroseq.core.runs import Readout
from neuroseq.core.runs import RunHandle
from neuroseq.data import SpikeData
from neuroseq.data import TraceData
from neuroseq.data_names import unique_group_name
from neuroseq.device_control import bss2_protocol as bp
from neuroseq.device_control.bss2_connection import STATE_CONNECTED
from neuroseq.device_control.bss2_connection import STATE_DISCONNECTED
from neuroseq.stimulation.stim import StimArray
from neuroseq.substrates.bss2.adapter import ensure_bss2_network

if TYPE_CHECKING:
    from neuroseq.device_control.workspace_devices import Bss2Session
    from neuroseq.project import Project

logger = logging.getLogger(__name__)

#: Block value driving the chip's ``i_offset max`` (values are fractions of it).
FULL_SCALE_VALUE = 1.0


@dataclass
class _Run:
    request_id: str
    owner: object
    handle: RunHandle
    warnings: list[str]
    group: str
    project: Project


class Bss2StimulationHost(QtCore.QObject):
    """Runs routine blocks on BrainScaleS-2 and adds each readback to the project.

    Signals (GUI thread), each carrying the ``owner`` passed to :meth:`send_block`:

    - ``block_completed(owner, payload)`` -- the run's data is in the project:
      ``payload["spikes"]`` names the spike dataset, ``payload["trace"]`` the probed
      neuron's membrane voltage (if read back), ``payload["experiment"]`` the data group;
      ``payload["block_spikes"]`` is this block's own :class:`SpikeData`, timed from the
      block's start (the named datasets may hold a whole routine run).
      ``payload["warnings"]`` lists notes about the mapping onto the chip (e.g.
      channels beyond the tab's neuron limit that were not delivered).
    - ``block_failed(owner, str)`` -- the block could not be run or read back.
    - ``progress(str)`` -- a status line for the user.
    - ``experiment_added(str)`` -- a readback data group was added to the project.
    - ``connection_changed(str)`` -- the connection state changed; carries
      :meth:`connection_status`.
    """

    block_completed = QtCore.Signal(object, object)
    block_failed = QtCore.Signal(object, str)
    progress = QtCore.Signal(str)
    experiment_added = QtCore.Signal(str)
    connection_changed = QtCore.Signal(str)

    def __init__(
        self,
        session: Bss2Session,
        settings_provider: Callable[[], bp.Bss2Settings],
        parent: QtCore.QObject | None = None,
        *,
        connect_hardware: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._session = session
        self._settings_provider = settings_provider
        self._connect_hardware = connect_hardware
        self._run: _Run | None = None
        session.run_progress.connect(self._on_run_progress)
        for signal in (session.status_changed, session.connected, session.disconnected):
            signal.connect(self._on_connection_changed)

    @property
    def busy(self) -> bool:
        """Whether a block of this host is running."""
        return self._run is not None

    @property
    def can_connect(self) -> bool:
        """Whether :meth:`connect_hardware` can start a connection now."""
        return (
            self._connect_hardware is not None
            and self._session.state == STATE_DISCONNECTED
        )

    def connect_hardware(self) -> None:
        """Connect with the BrainScaleS-2 tab's settings (container, setup, token),
        so a routine can connect without opening the tab."""
        if self.can_connect and self._connect_hardware is not None:
            self._connect_hardware()

    def connection_status(self) -> str:
        """A one-line connection state for routine dialogs."""
        state = self._session.state
        if state == STATE_CONNECTED:
            return f"Connected to {self._session.identifier or 'BrainScaleS-2'}"
        if state == STATE_DISCONNECTED:
            return "Not connected"
        return self._session.connection.status

    def _on_connection_changed(self, *_args: object) -> None:
        self.connection_changed.emit(self.connection_status())

    def unavailable(self) -> str | None:
        """Why a block cannot be run now, or ``None``."""
        if self._session.state != STATE_CONNECTED:
            return "Connect to BrainScaleS-2 first (Stimulation setup > BrainScaleS-2)."
        if self._run is not None or self._session.busy:
            return "BrainScaleS-2 is still running another delivery."
        return None

    def current_settings(self) -> bp.Bss2Settings:
        """The BrainScaleS-2 tab's settings now; a routine keeps one snapshot for all
        its blocks, so the current scale cannot change in the middle of a search."""
        return self._settings_provider()

    def send_block(
        self,
        project: Project,
        stim_array: StimArray,
        start_sample: int,
        stop_sample: int,
        label: str = "block",
        *,
        owner: object = None,
        record_neuron: int = 0,
        settings: bp.Bss2Settings | None = None,
        group: str | None = None,
    ) -> bool:
        """Run ``stim_array[start:stop]`` as constant current on the chip.

        ``record_neuron`` is the neuron whose membrane voltage the MADC records;
        ``settings`` (default: the tab's current ones) give the scale and speed-up.
        With ``group``, the readback is placed in that data group at the block's time
        in the stim array (one group for a whole routine run); otherwise it gets a
        data group of its own, like a Deliver from the BrainScaleS-2 tab.
        Returns ``False`` (after emitting ``block_failed``) if it could not start.
        """
        reason = self.unavailable()
        if reason is not None:
            self.block_failed.emit(owner, reason)
            return False
        settings = replace(
            settings if settings is not None else self._settings_provider(),
            input_mode=bp.INPUT_CONSTANT_CURRENT,
            # One stim neuron per hardware neuron, and block values as fractions of
            # i_offset max rather than of each block's own maximum.
            n_neurons=0,
            value_at_max=FULL_SCALE_VALUE,
            madc_neuron=int(record_neuron),
        )
        if not 0 <= start_sample < stop_sample <= stim_array.values.shape[0]:
            self.block_failed.emit(
                owner, f"Invalid sample range [{start_sample}, {stop_sample})."
            )
            return False
        network = ensure_bss2_network(project)
        network.settings = settings
        network.attach_session(self._session)
        dt = float(stim_array.dt)
        if group is None:
            # A block of its own: timed from its start, like a Deliver.
            stim = StimArray(
                stim_array.name,
                stim_array.stim_type,
                stim_array.values[start_sample:stop_sample],
                stim_array.units,
                dt,
            )
            window = (0.0, (stop_sample - start_sample) * dt)
            group = unique_group_name(
                bp.readback_group_name(label), project.experiments
            )
            network.bin_trace = False
        else:
            # A routine's block: placed at its time in the routine's array.
            stim = stim_array
            window = (start_sample * dt, stop_sample * dt)
            network.bin_trace = True
        block = network.compile(
            BlockRequest((stim,), window, network.default_binding(), label)
        )
        if not block.report.ok:
            self.block_failed.emit(
                owner, "; ".join(issue.message for issue in block.report.errors)
            )
            return False
        warnings = [i.message for i in block.report.issues if i.code == "bss2_mapping"]
        handle = project.submit_block(
            block,
            accepted_issue_codes=[i.code for i in block.report.warnings],
            group=group,
        )
        if handle.finished:
            self.block_failed.emit(owner, handle.error or "The block did not start.")
            return False
        run = _Run(
            network.request_id_of(handle) or "", owner, handle, warnings, group, project
        )
        self._run = run
        handle.on_done(lambda readout: self._on_block_done(run, readout))
        handle.on_failed(lambda message: self._on_block_failed(run, message))
        plan = block.payload.plan  # type: ignore[attr-defined]
        self.progress.emit(
            f"Running a {plan.duration_s:g} s block on BrainScaleS-2 "
            f"({plan.n_segments} segment(s))…"
        )
        return True

    def cancel(self, owner: object = None) -> None:
        """Forget the block in flight; with ``owner``, only if it is that routine's.

        The short hardware run is not interrupted (that would kill the shared helper);
        its result is ignored.
        """
        if self._run is not None and (owner is None or self._run.owner is owner):
            run, self._run = self._run, None
            run.handle.cancel()

    # ---- run outcomes ----

    def _on_run_progress(self, message: str) -> None:
        if self._run is not None:
            self.progress.emit(message)

    def _on_block_done(self, run: _Run, readout: Readout | None) -> None:
        if self._run is run:
            self._run = None
        spikes = next(
            (
                d
                for d in (readout.datasets if readout else [])
                if isinstance(d, SpikeData)
            ),
            None,
        )
        if spikes is None or run.group not in run.project.experiments:
            # Whatever went wrong, the routine must hear about it, or it waits.
            self.block_failed.emit(
                run.owner, "The run finished, but its data could not be added."
            )
            return
        name = run.group
        payload: dict[str, object] = {
            "experiment": name,
            "spikes": f"{name} :: {spikes.name}",
            # This block's own spikes, timed from the block's start (the named
            # datasets may hold a whole routine run).
            "block_spikes": spikes,
            "warnings": run.warnings,
        }
        trace = next(
            (
                d
                for d in (readout.datasets if readout else [])
                if isinstance(d, TraceData)
            ),
            None,
        )
        if trace is not None:
            payload["trace"] = f"{name} :: {trace.name}"
        self.experiment_added.emit(name)
        self.progress.emit(
            f"Added the readback to '{name}' ({spikes.spike_indices.size} spike(s))."
        )
        self.block_completed.emit(run.owner, payload)

    def _on_block_failed(self, run: _Run, message: str) -> None:
        if self._run is run:
            self._run = None
        self.block_failed.emit(run.owner, message)
