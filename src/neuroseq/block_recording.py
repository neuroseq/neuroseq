"""A stimulator's request to record a block, and the imager side that does
it (Qt protocol, tool-agnostic)."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import Protocol

from qtpy import QtCore

from neuroseq.calcium_traces import ROI_AVERAGE
from neuroseq.calcium_traces import extraction_methods

if TYPE_CHECKING:
    from neuroseq.stimulation.stim import StimArray


def default_extraction() -> str:
    """The first extraction method (a trace-extractor plugin's, else the ROI
    average)."""
    return next(iter(extraction_methods()), ROI_AVERAGE)


@dataclass(frozen=True)
class BlockRecording:
    """What to record for one automatically delivered block (a stimulator's
    request to the imager; tool-agnostic)."""

    label: str
    #: The block delivered during the recording, starting at its first frame.
    stim_block: StimArray
    #: Recording time after the end of the block (calcium decay), in seconds.
    tail_s: float
    #: OASIS event size (ΔF/F) counted as a deconvolved spike.
    spike_threshold: float = 0.1
    #: Interpolate the imaging frames lit by the stimulation laser.
    remove_artefact: bool = True
    #: How the block's fluorescence is extracted (calcium_traces: the ROI
    #: average or a trace-extractor plugin's key).
    extraction: str = field(default_factory=lambda: default_extraction())
    #: A plugin extraction taking longer than this is noted in the routine's
    #: log (the routine still waits for it).
    extraction_slow_s: float = 120.0
    #: What the stimulator wants the recording to store about the delivery
    #: (merged into its manifest; a "block" entry joins the block's record).
    stimulator_record: dict = field(default_factory=dict)
    #: How long the trigger may take beyond the block (the stimulator's own
    #: preparation, e.g. uploading the sequence again).
    start_allowance_s: float = 0.0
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
    """Records blocks for a stimulator's host (implemented by the imager's
    workspace tool).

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
