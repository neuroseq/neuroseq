"""The substrate author kit (neuroseq.substrate_testing): every installed
substrate passes it, and it names what is wrong with a broken one."""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.capabilities import StateContinuity
from neuroseq.core.network import BaseNetwork
from neuroseq.core.substrates import ArchivePayload
from neuroseq.core.substrates import substrates
from neuroseq.substrate_testing import assert_substrate_conforms
from neuroseq.substrate_testing import substrate_gui_problems
from neuroseq.substrate_testing import substrate_problems
from tests.fake_network import FakeAdapter
from tests.fake_network import FakeNetwork


@pytest.mark.parametrize("adapter", substrates(), ids=lambda a: a.kind)
def test_every_installed_substrate_conforms(adapter) -> None:
    assert_substrate_conforms(adapter)


@pytest.mark.parametrize("adapter", substrates(), ids=lambda a: a.kind)
def test_every_installed_substrate_gui_loads(adapter, qapp) -> None:
    assert substrate_gui_problems(adapter) == []


def test_a_substrate_must_provide_a_gui_module(monkeypatch) -> None:
    module_name = "missing_substrate_gui_for_test"
    monkeypatch.setattr(
        "neuroseq.network_gui_registry.gui_module_name",
        lambda _adapter: module_name,
    )
    monkeypatch.delitem(sys.modules, module_name, raising=False)

    assert substrate_gui_problems(FakeAdapter()) == [
        f"{module_name} is missing (every substrate must provide SUBSTRATE_GUI)"
    ]


def test_a_substrate_gui_module_must_export_a_matching_descriptor(monkeypatch) -> None:
    module_name = "wrong_substrate_gui_for_test"
    module = types.ModuleType(module_name)
    monkeypatch.setitem(sys.modules, module_name, module)
    monkeypatch.setattr(
        "neuroseq.network_gui_registry.gui_module_name",
        lambda _adapter: module_name,
    )
    assert substrate_gui_problems(FakeAdapter()) == [
        f"{module_name} has no SUBSTRATE_GUI"
    ]


def _problems(adapter: Any) -> list[str]:
    """The kit's problems, except that test adapters are not a module's
    ADAPTER (checked on its own below)."""
    return [p for p in substrate_problems(adapter) if "as ADAPTER" not in p]


def test_the_fake_substrate_conforms() -> None:
    assert _problems(FakeAdapter()) == []


def test_an_adapter_must_be_its_modules_adapter() -> None:
    assert "tests.fake_network must expose this adapter as ADAPTER" in (
        substrate_problems(FakeAdapter())
    )


def test_an_object_that_is_no_adapter_is_named() -> None:
    assert substrate_problems(object()) == [
        "must subclass neuroseq.core.substrates.BaseAdapter"
    ]
    with pytest.raises(AssertionError, match="BaseAdapter"):
        assert_substrate_conforms(object())


class _ForgetfulAdapter(FakeAdapter):
    """Ignores the name and id it is given, and loses neurons on a round
    trip through the archive."""

    def create(self, config, *, name, network_id=None):
        return FakeNetwork(n_neurons=int(config.get("n_neurons", 4)), config=config)

    def from_archive(self, payload, *, network_id, name, report=None):
        return FakeNetwork(n_neurons=1, network_id=network_id, name=name)


def test_lost_identity_and_neurons_are_named() -> None:
    problems = _problems(_ForgetfulAdapter())
    assert "create() ignores name" in problems
    assert "create() ignores network_id" in problems
    assert "from_archive() does not keep the neurons" in problems


class _BadArchiveAdapter(FakeAdapter):
    def to_archive(self, network, *, include_state=True):
        return ArchivePayload(
            {"kind": "other", "adapter_version": "1", "config": {1j: 0}},
            {"/abs/blob.bin": b"", "up/../../x": b""},
        )


def test_archive_problems_are_named() -> None:
    problems = _problems(_BadArchiveAdapter())
    assert "the archive manifest lacks 'schema'" in problems
    assert "the archive manifest's kind is not the adapter's kind" in problems
    assert "the archive manifest is not JSON-safe" in problems
    assert any("'/abs/blob.bin' must be relative" in p for p in problems)
    assert any("'up/../../x' must be relative" in p for p in problems)


class _ClaimsCheckpointsNetwork(FakeNetwork):
    def checkpoints(self) -> tuple[str, ...]:
        return (1,)  # type: ignore[return-value]

    def checkpoint(self, name: str) -> None:
        return None

    def restore(self, name: str) -> None:
        return None

    def describe(self) -> dict[str, Any]:
        return {"not json": object()}


class _OverclaimingAdapter(FakeAdapter):
    def load_settings(self, stored):  # type: ignore[override]
        return {}

    def create(self, config, *, name, network_id=None):
        return _ClaimsCheckpointsNetwork(
            name=name,
            network_id=network_id,
            capabilities=Capabilities(
                execution_modes=frozenset({ExecutionMode.HANDOFF}),
            ),
        )


def test_feature_and_signature_problems_are_named() -> None:
    problems = _problems(_OverclaimingAdapter())
    assert "checkpoints() must list names (str)" in problems
    assert (
        "HANDOFF needs pending_runs()/pending_run()/complete_pending() (AwaitsImports)"
        in problems
    )
    assert "describe() is not JSON-safe" in problems
    assert (
        "_OverclaimingAdapter.load_settings does not take the parameters of "
        "BaseAdapter.load_settings"
    ) in problems


class _CrashingNetwork(FakeNetwork):
    def _compile_native(self, request):
        raise RuntimeError("boom")


class _CrashingAdapter(FakeAdapter):
    def create(self, config, *, name, network_id=None):
        return _CrashingNetwork(name=name, network_id=network_id)


def test_a_check_that_raises_is_reported_not_raised() -> None:
    assert "compile check raised RuntimeError: boom" in _problems(_CrashingAdapter())


class _NotANetworkAdapter(FakeAdapter):
    def create(self, config, *, name, network_id=None):  # type: ignore[override]
        return object()


def test_create_must_return_a_base_network() -> None:
    assert "create() must return a BaseNetwork subclass" in _problems(
        _NotANetworkAdapter()
    )
    assert issubclass(FakeNetwork, BaseNetwork)


class _ClocklessNetwork(FakeNetwork):
    #: Keeps BaseNetwork's clock (always 0) although it runs continuously.
    clock_head_s = BaseNetwork.clock_head_s


class _ClocklessAdapter(FakeAdapter):
    def create(self, config, *, name, network_id=None):
        return _ClocklessNetwork(
            name=name,
            network_id=network_id,
            capabilities=Capabilities(state_continuity=StateContinuity.CONTINUOUS),
        )


def test_a_continuous_network_without_a_clock_is_named() -> None:
    problems = _problems(_ClocklessAdapter())
    assert any("must override clock_head_s()" in p for p in problems)
