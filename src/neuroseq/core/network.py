"""The uniform network interface and the shared state machine."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from enum import StrEnum
from typing import Any
from typing import Protocol
from typing import runtime_checkable

from neuroseq.core.calibration import Calibration
from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.compile import BlockRequest
from neuroseq.core.compile import CompiledBlock
from neuroseq.core.compile import CompileReport
from neuroseq.core.compile import StimArrayLike
from neuroseq.core.compile import block_content_hash
from neuroseq.core.compile import generic_checks
from neuroseq.core.id_assignment import IdAssignment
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
    adapter_version: str

    def neurons(self) -> NeuronRegistry: ...
    def capabilities(self) -> Capabilities: ...
    def calibration(self) -> Calibration: ...
    def default_id_assignment(self) -> IdAssignment: ...
    def state(self) -> NetworkState: ...
    def clock_s(self) -> float: ...
    def prepare(self) -> RunHandle: ...
    def compile(self, request: BlockRequest) -> CompiledBlock: ...
    def submit(self, block: CompiledBlock) -> RunHandle: ...
    def checkpoints(self) -> tuple[str, ...]: ...
    def checkpoint(self, name: str) -> None: ...
    def restore(self, name: str) -> None: ...
    def describe(self) -> dict[str, Any]: ...
    def on_state_changed(self, callback: Callable[[NetworkState], None]) -> None: ...


def new_network_id() -> str:
    return uuid.uuid4().hex[:12]


class BaseNetwork:
    """State machine and compile/submit plumbing shared by all adapters.

    Subclasses implement the ``_native`` hooks and the descriptive methods.
    """

    substrate = "base"
    adapter_version = "1"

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
        self._state_listeners: list[Callable[[NetworkState], None]] = []
        self._fault_message: str | None = None

    # descriptive API (override) ------------------------------------------
    def neurons(self) -> NeuronRegistry:
        return NeuronRegistry()

    def capabilities(self) -> Capabilities:
        return Capabilities()

    def calibration(self) -> Calibration:
        return Calibration()

    def default_id_assignment(self) -> IdAssignment:
        return IdAssignment.from_registry(self.neurons())

    def clock_s(self) -> float:
        return 0.0

    def checkpoints(self) -> tuple[str, ...]:
        return ()

    def checkpoint(self, name: str) -> None:
        raise NotImplementedError(f"{self.substrate} networks have no checkpoints.")

    def restore(self, name: str) -> None:
        raise NotImplementedError(f"{self.substrate} networks have no checkpoints.")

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
            "clock_s": self.clock_s(),
        }

    def set_executor(self, executor: TaskExecutor) -> None:
        """Networks that run work in the background take the app's executor."""

    # state ---------------------------------------------------------------
    def state(self) -> NetworkState:
        return self._state

    @property
    def fault_message(self) -> str | None:
        return self._fault_message

    def on_state_changed(self, callback: Callable[[NetworkState], None]) -> None:
        self._state_listeners.append(callback)

    def _set_state(self, state: NetworkState) -> None:
        if state == self._state:
            return
        self._state = state
        if state != NetworkState.FAULTED:
            self._fault_message = None
        for callback in list(self._state_listeners):
            try:
                callback(state)
            except Exception:
                logger.exception("Network state listener raised")

    def _fault(self, message: str) -> None:
        self._fault_message = message
        self._set_state(NetworkState.FAULTED)

    # lifecycle -----------------------------------------------------------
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

    def compile(self, request: BlockRequest) -> CompiledBlock:
        report = generic_checks(
            request,
            self.capabilities(),
            self._calibration_for_checks(request),
            self._port_of,
        )
        payload: object = None
        if report.ok:
            payload, native_report = self._compile_native(request)
            report = report.merged(native_report)
        return CompiledBlock(
            request,
            self.id,
            report,
            block_content_hash(request),
            payload,
            self._execution_mode(request),
        )

    def submit(self, block: CompiledBlock) -> RunHandle:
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

    # hooks (override) ----------------------------------------------------
    def _port_of(self, stim: StimArrayLike) -> str | None:
        return None

    def _calibration_for_checks(self, request: BlockRequest) -> Calibration:
        """Calibration the generic checks compare array units against."""
        return self.calibration()

    def _execution_mode(self, request: BlockRequest) -> ExecutionMode:
        """How a block compiled now will run."""
        return ExecutionMode.DIRECT

    def _prepare_native(self) -> RunHandle:
        return RunHandle.done()

    def _compile_native(self, request: BlockRequest) -> tuple[object, CompileReport]:
        return None, CompileReport()

    def _submit_native(self, block: CompiledBlock) -> RunHandle:
        raise NotImplementedError
