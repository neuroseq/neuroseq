"""The uniform network interface and the shared state machine."""

from __future__ import annotations

import logging
import uuid
from abc import ABC
from abc import abstractmethod
from collections.abc import Callable
from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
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
from neuroseq.core.compile import generic_checks
from neuroseq.core.id_assignment import IdAssignment
from neuroseq.core.neurons import NeuronRegistry
from neuroseq.core.runs import Readout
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

    # Optional members: BaseNetwork has a default for each ----------------
    @property
    def fault_message(self) -> str | None:
        """Why the network is FAULTED or UNAVAILABLE (None otherwise)."""

    @property
    def job_texts(self) -> Mapping[str, str]:
        """Texts of the background job running its blocks
        ("preparing", "running"; missing keys use generic texts)."""

    @property
    def title_hint(self) -> str:
        """A window and tab title it suggests ("" for none)."""

    @property
    def clock_resolution_s(self) -> float | None:
        """The step its clock moves in (None: not fixed)."""

    def structure(self) -> NetworkStructure: ...
    def set_executor(self, executor: TaskExecutor) -> None: ...
    def attach_host(self, host: Any) -> None: ...
    def set_stim_arrays(self, arrays: Mapping[str, StimArrayLike]) -> None: ...
    def input_extension(self) -> str | None: ...
    def pending_runs(self) -> list[dict[str, Any]]: ...
    def history_readout(self) -> Readout | None: ...
    def groups_driven_by(self, stim_name: str) -> tuple[str, ...]: ...
    def include_data(self, n_neurons: int, kinds: tuple[str, ...]) -> None: ...
    def migrate(self, project: Any) -> None: ...
    def console_namespace(self) -> dict[str, Any]: ...


def new_network_id() -> str:
    return uuid.uuid4().hex[:12]


class BaseNetwork(ABC):
    """State machine and compile/submit plumbing shared by all adapters.

    Every member falls in one of three groups, the same for every network:

    - shared lifecycle (``state``, listeners, ``prepare``/``compile``/
      ``submit``): ``@final``, never overridden, so every substrate runs
      blocks through the same checks and state changes;
    - required description (``neurons``, ``capabilities``, ``calibration``):
      abstract, every network implements them;
    - optional, with a default (clock, checkpoints, structure, executor,
      ``describe``, the ``_native`` hooks): overridden only where the
      network's capabilities say so (``checkpointable``, a runnable
      execution mode, ...).

    A network that cannot run (state UNAVAILABLE, or no execution mode
    besides NONE) gets a compile error and failed handles from the shared
    lifecycle; it needs no overrides for that.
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
        return None  # optional: networks that run work in-process ignore it

    #: Texts of the background job running its blocks ("preparing",
    #: "running"); missing keys use generic texts.
    job_texts: Mapping[str, str] = MappingProxyType({})

    @property
    def title_hint(self) -> str:
        """A window and tab title it suggests (e.g. a model's name)."""
        return ""

    @property
    def clock_resolution_s(self) -> float | None:
        """The step its clock moves in: a run may end up to one step late."""
        return None

    def attach_host(self, host: Any) -> None:
        """The workspace's delivery host, for networks that deliver through a
        device (direct runs of a biological network)."""
        return None

    def set_stim_arrays(self, arrays: Mapping[str, StimArrayLike]) -> None:
        """The project's stim arrays, for networks that read port
        information (names, units) from them before a run."""
        return None

    def input_extension(self) -> str | None:
        """How the project extends input arrays for a run past their end
        ("pad", "tile"); None: pad continuous networks, else nothing."""
        return None

    def pending_runs(self) -> list[dict[str, Any]]:
        """Handed-off runs waiting for their recording to be imported."""
        return []

    def history_readout(self) -> Readout | None:
        """Everything it recorded so far, to refill a session group
        (None: it keeps no history)."""
        return None

    def groups_driven_by(self, stim_name: str) -> tuple[str, ...]:
        """Its neuron groups the input ``stim_name`` drives."""
        return ()

    def include_data(self, n_neurons: int, kinds: tuple[str, ...]) -> None:
        """Imported data of ``n_neurons`` and ``kinds`` was attached to it."""
        return None

    def migrate(self, project: Any) -> None:
        """Adjust a just-loaded project (e.g. units of an older file)."""
        return None

    def console_namespace(self) -> dict[str, Any]:
        """Names it adds to the Python console."""
        return {}

    # shared lifecycle (final) -------------------------------------------
    @final
    def state(self) -> NetworkState:
        return self._state

    @property
    def fault_message(self) -> str | None:
        return self._fault_message

    @final
    def on_state_changed(self, callback: Callable[[NetworkState], None]) -> None:
        self._state_listeners.append(callback)

    @final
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
