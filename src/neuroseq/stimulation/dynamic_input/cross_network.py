"""Cross-network control: one network's activity drives another (Qt-free).

A :class:`CrossNetworkLoop` alternates between two networks of the project,
block by block (decision D4, no streaming): it runs a block on one network,
turns its readout into the next block for the other with a transducer
(mapped through their link's neuron map), runs that, and so on. Every block
is written into its network's input array through the project and compiled
and checked on its network like any other block. With a biological network and
its Brian2 twin this is "model in the loop" — experimental.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from neuroseq.core.links import NeuronMap
from neuroseq.core.runs import Readout
from neuroseq.stimulation.dynamic_input.routine_session import RoutineSession
from neuroseq.transduce import Transducer

if TYPE_CHECKING:
    from neuroseq.project import Project


@dataclass(frozen=True)
class LoopSide:
    network_id: str
    stim_name: str
    #: Maps this side's neurons onto the other side's input channels.
    neuron_map: NeuronMap | None = None


class CrossNetworkLoop:
    def __init__(
        self,
        project: Project,
        first: LoopSide,
        second: LoopSide,
        transducer: Transducer,
        *,
        block_s: float,
        steps: int,
        group: str,
    ) -> None:
        self.project = project
        self.sides = (first, second)
        self.transducer = transducer
        self.block_s = float(block_s)
        self.steps = int(steps)
        self.sessions = tuple(
            RoutineSession(project, side.network_id, group=f"{group} ({index + 1})")
            for index, side in enumerate(self.sides)
        )
        self.readouts: list[Readout | None] = []
        self.on_finished: Callable[[str], None] | None = None
        self._cursor = [0, 0]
        self._step = 0
        self._stopped = False

    def start(self, first_block: np.ndarray) -> None:
        """Run ``first_block`` (drive) on the first network, then alternate."""
        self._submit(0, first_block)

    def stop(self) -> None:
        self._stopped = True
        for session in self.sessions:
            session.cancel()

    def _submit(self, side: int, block: np.ndarray) -> None:
        name = self.sides[side].stim_name
        stim = self.project.stim_arrays[name]
        # A network that keeps its state runs from its clock, not before.
        start = self.sessions[side].start_sample(name, self._cursor[side])
        values = np.asarray(stim.values, dtype=np.float32)
        needed = start + block.shape[0]
        if values.shape[0] < needed:
            values = np.pad(values, ((0, needed - values.shape[0]), (0, 0)))
        values = values.copy()
        width = min(values.shape[1], block.shape[1])
        values[start:needed, :] = 0
        values[start:needed, :width] = block[:, :width]
        self.project.replace_stim_values(name, values, label="Cross-network block")
        self._cursor[side] = needed
        handle = self.sessions[side].submit(name, start, needed, label="loop")
        handle.on_done(lambda readout: self._done(side, readout))
        handle.on_failed(lambda message: self._finish(f"Failed: {message}"))

    def _done(self, side: int, readout: Readout | None) -> None:
        if self._stopped:
            return
        self.readouts.append(readout)
        self._step += 1
        if self._step >= self.steps:
            self._finish("Loop finished.")
            return
        other = 1 - side
        stim = self.project.stim_arrays[self.sides[other].stim_name]
        dt = float(stim.dt)
        block = self.transducer.to_block(
            readout,
            self.sides[side].neuron_map,
            dt,
            max(1, int(round(self.block_s / dt))),
            int(stim.values.shape[1]),
        )
        self._submit(other, block)

    def _finish(self, message: str) -> None:
        self._stopped = True
        if self.on_finished is not None:
            self.on_finished(message)
