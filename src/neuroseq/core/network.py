"""The uniform network interface and the shared state machine."""

from __future__ import annotations

import logging
import uuid
from abc import ABC
from abc import abstractmethod
from enum import StrEnum
from typing import Any
from typing import Protocol
from typing import final
from typing import runtime_checkable

from neuroseq.core.calibration import Calibration
from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.compile import BlockRequest
from neuroseq.core.compile import CompiledBlock
from neuroseq.core.compile import CompileIssue
from neuroseq.core.compile import CompileReport
from neuroseq.core.compile import Severity
from neuroseq.core.compile import StimArrayLike
from neuroseq.core.compile import block_content_hash
from neuroseq.core.compile import block_rows
from neuroseq.core.compile import generic_checks
from neuroseq.core.id_assignment import IdAssignment
from neuroseq.core.inputs import DeliveredInput
from neuroseq.core.inputs import generic_delivered_input
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.core.runs import RunHandle
from neuroseq.core.runs import RunStatus
from neuroseq.core.runs import TaskExecutor
from neuroseq.core.structure import NetworkStructure

logger = logging.getLogger(__name__)


class NetworkState(StrEnum):
    DEFINED = "defined"
    PREPARING = "preparing"
    READY = "ready"
    RUNNING = "running"
    FAULTED = "faulted"
    UNAVAILABLE = "unavailable"


@runtime_checkable
class NeuralNetwork(Protocol):
    id: str
    name: str
    substrate: str

    def neurons(self) -> NeuronRegistry: ...
    def capabilities(self) -> Capabilities: ...
    def calibration(self) -> Calibration: ...
    def default_id_assignment(self) -> IdAssignment: ...
    def state(self) -> NetworkState: ...
    def clock_head_s(self) -> float: ...
    def prepare(self) -> RunHandle: ...
    def compile(self, request: BlockRequest) -> CompiledBlock: ...
    def submit(self, block: CompiledBlock) -> RunHandle: ...
    def describe(self) -> dict[str, Any]: ...

    # Optional members: BaseNetwork has a default for each ----------------
    @property
    def fault_message(self) -> str | None:
        """Why the network is FAULTED or UNAVAILABLE (None otherwise)."""

    def structure(self) -> NetworkStructure: ...
    def set_executor(self, executor: TaskExecutor) -> None: ...


def new_network_id() -> str:
    return uuid.uuid4().hex[:12]


class BaseNetwork(ABC):
    """State machine and compile/submit plumbing shared by all adapters.

    Every member falls in one of three groups, the same for every network:

    - shared lifecycle (``state``, ``prepare``/``compile``/``submit``):
      ``@final``, never overridden, so every substrate runs blocks through
      the same checks and state changes;
    - required description (``neurons``, ``capabilities``, ``calibration``):
      abstract, every network implements them;
    - optional, with a default (clock, structure, executor, ``describe``,
      the ``_native`` hooks): overridden where they apply (a runnable
      execution mode needs ``_compile_native`` and ``_submit_native``).

    What only some networks do is a feature protocol in core.extensions
    (checkpoints, hand-off runs, ...), or core.calibration.PortCalibrations
    for networks whose inputs are named ports.

    A network that cannot run (state UNAVAILABLE, or no execution mode
    besides NONE) gets a compile error and failed handles from the shared
    lifecycle; it needs no overrides for that.
    """

    substrate = "base"

    def __init__(
        self,
        *,
        network_id: str | None = None,
        name: str = "Network",
        state: NetworkState = NetworkState.DEFINED,
    ) -> None:
        self.id = network_id or new_network_id()
        self.name = name
        self._state = state
        self._fault_message: str | None = None

    # required description ------------------------------------------------
    @abstractmethod
    def neurons(self) -> NeuronRegistry: ...

    @abstractmethod
    def capabilities(self) -> Capabilities: ...

    @abstractmethod
    def calibration(self) -> Calibration: ...

    # optional, with a default --------------------------------------------
    def default_id_assignment(self) -> IdAssignment:
        return IdAssignment.from_registry(self.neurons())

    def clock_head_s(self) -> float:
        return 0.0

    def structure(self) -> NetworkStructure:
        """What the network is made of (default: its neurons only);
        substrates that know positions, populations or connectivity
        override this (see neuroseq.core.structure)."""
        return NetworkStructure(self.neurons())

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "substrate": self.substrate,
            "state": str(self._state),
            "neurons": len(self.neurons()),
            "capabilities": self.capabilities().to_dict(),
            "clock_head_s": self.clock_head_s(),
        }

    def set_executor(self, executor: TaskExecutor) -> None:
        """Networks that run work in the background take the app's executor."""
        return None  # optional: networks that run work in-process ignore it

    def delivered_input(self, request: BlockRequest) -> tuple[DeliveredInput, ...]:
        """What a block of ``request`` delivers, in this network's units (the
        run stores it with its data). Default: every input array the network
        uses, a.u. converted through its calibration, channels mapped by the
        request's assignment. Networks delivering something else (e.g. power
        per spot, spike trains) override it."""
        return generic_delivered_input(
            request.stim_arrays,
            {stim.name: block_rows(stim, request) for stim in request.stim_arrays},
            self.capabilities(),
            self.calibration(),
            request.id_assignment,
        )

    # shared lifecycle (final) -------------------------------------------
    @final
    def state(self) -> NetworkState:
        return self._state

    @property
    def fault_message(self) -> str | None:
        return self._fault_message

    @final
    def _set_state(self, state: NetworkState) -> None:
        if state == self._state:
            return
        self._state = state
        if state != NetworkState.FAULTED:
            self._fault_message = None

    @final
    def _fault(self, message: str) -> None:
        self._fault_message = message
        self._set_state(NetworkState.FAULTED)

    @final
    def prepare(self) -> RunHandle:
        if self._state in (NetworkState.READY, NetworkState.RUNNING):
            return RunHandle.done()
        if self._state == NetworkState.UNAVAILABLE:
            return RunHandle.failed(self._fault_message or "Network unavailable.")
        self._set_state(NetworkState.PREPARING)
        handle = self._prepare_native()

        def on_status(status: RunStatus) -> None:
            if status == RunStatus.DONE:
                self._set_state(NetworkState.READY)
            elif status in (RunStatus.FAILED, RunStatus.CANCELLED):
                self._fault(handle.error or "Preparation failed.")

        handle.on_status(on_status)
        if handle.status == RunStatus.DONE:
            self._set_state(NetworkState.READY)
        elif handle.finished:
            self._fault(handle.error or "Preparation failed.")
        return handle

    @final
    def compile(self, request: BlockRequest) -> CompiledBlock:
        refusal = self._refusal()
        if refusal is not None:
            code, message = refusal
            return CompiledBlock(
                request,
                self.id,
                CompileReport((CompileIssue(Severity.ERROR, code, message),)),
                block_content_hash(request),
            )
        report = generic_checks(
            request, self.capabilities(), self.calibration(), _port_of
        )
        payload: object = None
        delivered: tuple[DeliveredInput, ...] = ()
        if report.ok:
            payload, native_report = self._compile_native(request)
            report = report.merged(native_report)
        if report.ok:
            delivered = self.delivered_input(request)
        return CompiledBlock(
            request,
            self.id,
            report,
            block_content_hash(request),
            payload,
            self._execution_mode(request),
            delivered,
        )

    @final
    def submit(self, block: CompiledBlock) -> RunHandle:
        if self._state == NetworkState.UNAVAILABLE:
            return RunHandle.failed(self._fault_message or "Network unavailable.")
        if block.network_id != self.id:
            raise ValueError(f"Block was compiled for network {block.network_id}.")
        if not block.report.ok:
            raise ValueError("Block has compile errors:\n" + block.report.summary())
        if self._state != NetworkState.READY:
            raise RuntimeError(f"Network '{self.name}' is {self._state}, not ready.")
        self._set_state(NetworkState.RUNNING)
        handle = self._submit_native(block)

        def on_status(status: RunStatus) -> None:
            if self._state != NetworkState.RUNNING:
                return
            if status == RunStatus.AWAITING_IMPORT or handle.finished:
                self._set_state(NetworkState.READY)

        handle.on_status(on_status)
        if handle.finished or handle.status == RunStatus.AWAITING_IMPORT:
            on_status(handle.status)
        return handle

    @final
    def _refusal(self) -> tuple[str, str] | None:
        """Why this network compiles no block at all, as (code, message)."""
        if self._state == NetworkState.UNAVAILABLE:
            reason = self._fault_message or "Network unavailable."
            return "substrate_unavailable", f"'{self.name}' cannot run here: {reason}"
        if self._state == NetworkState.FAULTED:
            reason = self._fault_message or "Preparation failed."
            return "not_prepared", f"'{self.name}' is not ready: {reason}"
        if not self.capabilities().runnable:
            return "not_runnable", f"'{self.name}' cannot run blocks."
        return None

    # optional native hooks (runnable networks override) ------------------
    def _execution_mode(self, request: BlockRequest) -> ExecutionMode:
        """How a block compiled now will run."""
        return ExecutionMode.DIRECT

    def _prepare_native(self) -> RunHandle:
        return RunHandle.done()

    def _compile_native(self, request: BlockRequest) -> tuple[object, CompileReport]:
        return None, CompileReport()

    def _submit_native(self, block: CompiledBlock) -> RunHandle:
        """Run the block; every network with a runnable execution mode
        implements this (the shared lifecycle never calls it otherwise)."""
        raise NotImplementedError(f"{self.substrate} networks cannot run blocks.")


def _port_of(stim: StimArrayLike) -> str | None:
    """The port an array drives: its name. Networks without named ports
    declare inputs and calibrations with port None, which match any name."""
    return stim.name
