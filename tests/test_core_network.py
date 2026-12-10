from __future__ import annotations

import numpy as np
import pytest

from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import InputCapability
from neuroseq.core.capabilities import InputModality
from neuroseq.core.capabilities import ObservableCapability
from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.compile import BlockRequest
from neuroseq.core.compile import CompileReport
from neuroseq.core.id_assignment import IdAssignment
from neuroseq.core.network import NetworkState
from neuroseq.core.network import NeuralNetwork
from neuroseq.core.runs import RunHandle
from neuroseq.core.runs import RunStatus
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from tests.fake_network import FakeNetwork

CAPS = Capabilities(
    inputs=(InputCapability(InputModality.EXCITATORY, "mW"),),
    observables=(ObservableCapability(ObservableKind.SPIKES, "spike"),),
)


def _request(stop: float = 0.5) -> BlockRequest:
    stim = StimArray("s", StimType.Excitation, np.zeros((100, 4)), "a.u.", 0.01)
    return BlockRequest((stim,), (0.0, stop), IdAssignment.identity(4))


def test_fake_network_satisfies_the_protocol() -> None:
    assert isinstance(FakeNetwork(), NeuralNetwork)


def test_submit_runs_and_returns_to_ready() -> None:
    net = FakeNetwork(capabilities=CAPS)
    states: list[NetworkState] = []
    net.on_state_changed(states.append)
    block = net.compile(_request())
    assert block.report.ok and block.network_id == net.id
    handle = net.submit(block)
    assert net.state() == NetworkState.RUNNING and handle.status == RunStatus.RUNNING
    net.complete()
    assert net.state() == NetworkState.READY and handle.status == RunStatus.DONE
    assert states == [NetworkState.RUNNING, NetworkState.READY]
    assert net.clock_s() == 0.5


def test_submit_refuses_when_not_ready_or_with_errors() -> None:
    net = FakeNetwork(capabilities=CAPS)
    net.submit(net.compile(_request()))
    with pytest.raises(RuntimeError):
        net.submit(net.compile(_request()))
    net.complete()
    bad = net.compile(_request(stop=5.0))
    assert not bad.report.ok
    with pytest.raises(ValueError):
        net.submit(bad)
    other = FakeNetwork(capabilities=CAPS).compile(_request())
    with pytest.raises(ValueError):
        net.submit(other)


class _CountingNetwork(FakeNetwork):
    def __init__(self) -> None:
        super().__init__(capabilities=CAPS)
        self.native_calls = 0

    def _compile_native(self, request: BlockRequest) -> tuple[object, CompileReport]:
        self.native_calls += 1
        return "payload", CompileReport()


def test_compile_skips_native_step_on_errors() -> None:
    net = _CountingNetwork()
    assert net.compile(_request(stop=5.0)).payload is None
    assert net.native_calls == 0
    assert net.compile(_request()).payload == "payload"
    assert net.native_calls == 1


def test_failure_and_fault() -> None:
    net = FakeNetwork(capabilities=CAPS)
    handle = net.submit(net.compile(_request()))
    net.fail("boom")
    assert handle.status == RunStatus.FAILED and net.state() == NetworkState.READY

    net.submit(net.compile(_request()))
    net._fault("laser interlock")
    net.fail("aborted")
    assert (
        net.state() == NetworkState.FAULTED and net.fault_message == "laser interlock"
    )


def test_awaiting_import_frees_the_network() -> None:
    net = FakeNetwork(capabilities=CAPS)
    handle = net.submit(net.compile(_request()))
    handle._await_import()
    assert net.state() == NetworkState.READY and not handle.finished


def test_prepare() -> None:
    net = FakeNetwork(capabilities=CAPS, state=NetworkState.DEFINED)
    handle = net.prepare()
    assert handle.status == RunStatus.DONE and net.state() == NetworkState.READY
    assert net.prepare().status == RunStatus.DONE

    failing = FakeNetwork(state=NetworkState.DEFINED)
    failing._prepare_native = lambda: RunHandle.failed("no chip")  # type: ignore[method-assign]
    failing.prepare()
    assert (
        failing.state() == NetworkState.FAULTED and failing.fault_message == "no chip"
    )
    failing._prepare_native = lambda: RunHandle.done()  # type: ignore[method-assign]
    failing.prepare()
    assert failing.state() == NetworkState.READY


def test_async_prepare_completes_later() -> None:
    net = FakeNetwork(state=NetworkState.DEFINED)
    pending = RunHandle()
    net._prepare_native = lambda: pending  # type: ignore[method-assign]
    net.prepare()
    assert net.state() == NetworkState.PREPARING
    pending._finish(None)
    assert net.state() == NetworkState.READY


def test_cancel_returns_to_ready() -> None:
    net = FakeNetwork(capabilities=CAPS)
    handle = net.submit(net.compile(_request()))
    handle.cancel()
    assert handle.status == RunStatus.CANCELLED and net.state() == NetworkState.READY


def test_checkpoints_default_to_unsupported() -> None:
    net = FakeNetwork()
    assert net.checkpoints() == ()
    with pytest.raises(NotImplementedError):
        net.checkpoint("x")
    with pytest.raises(NotImplementedError):
        net.restore("x")


def test_describe_and_default_id_assignment() -> None:
    net = FakeNetwork(n_neurons=3, capabilities=CAPS, name="N")
    description = net.describe()
    assert description["name"] == "N" and description["neurons"] == 3
    assert net.default_id_assignment() == IdAssignment.identity(3)


def test_base_network_requires_the_description() -> None:
    from neuroseq.core.network import BaseNetwork

    class Bare(BaseNetwork):
        pass

    with pytest.raises(TypeError, match="abstract"):
        Bare()  # type: ignore[abstract]


def test_no_network_overrides_the_shared_lifecycle() -> None:
    """Every concrete network (public substrates, private ones when
    installed, test fakes) runs blocks through BaseNetwork's lifecycle."""
    from neuroseq.core import substrates
    from neuroseq.core.network import BaseNetwork

    substrates.substrates()  # import every adapter module that can load
    final = (
        "state",
        "on_state_changed",
        "_set_state",
        "_fault",
        "prepare",
        "compile",
        "submit",
        "_refusal",
    )
    seen: list[type] = []
    todo = list(BaseNetwork.__subclasses__())
    while todo:
        cls = todo.pop()
        seen.append(cls)
        todo.extend(cls.__subclasses__())
        for name in final:
            assert getattr(cls, name) is getattr(BaseNetwork, name), (cls, name)
    assert len(seen) >= 6


def test_a_network_without_execution_modes_refuses_blocks() -> None:
    from neuroseq.core.capabilities import ExecutionMode

    net = FakeNetwork(
        capabilities=Capabilities(
            observables=CAPS.observables,
            execution_modes=frozenset({ExecutionMode.NONE}),
        )
    )
    block = net.compile(_request())
    assert [i.code for i in block.report.errors] == ["not_runnable"]
    with pytest.raises(ValueError, match="compile errors"):
        net.submit(block)
    assert net.state() == NetworkState.READY
    assert net.submitted == []


def test_recorded_network_refuses_blocks() -> None:
    from neuroseq.substrates.recorded.network import RecordedNetwork

    net = RecordedNetwork(n_neurons=4, kinds=("spikes",))
    net.prepare()
    block = net.compile(_request())
    assert [i.code for i in block.report.errors] == ["not_runnable"]
    with pytest.raises(ValueError):
        net.submit(block)
    assert net.state() == NetworkState.READY
