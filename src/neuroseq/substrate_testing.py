"""Checks a substrate package runs in its own tests (substrate author kit).

A substrate is an adapter (core.substrates.BaseAdapter) that creates and
saves networks (core.network.BaseNetwork). In the substrate's tests::

    from neuroseq.substrate_testing import assert_substrate_conforms
    from my_substrate.adapter import ADAPTER

    def test_my_substrate_conforms():
        assert_substrate_conforms(ADAPTER)

``substrate_problems`` lists everything that is wrong instead of raising.
The checks need no GUI and no device: they create a network from the
adapter's default config (or ``config``), describe it, save and load it,
prepare it and compile an empty block. Running a block needs the
substrate's backend and is checked by the substrate's own tests.
``substrate_gui_problems`` checks the window side (needs Qt).
"""

from __future__ import annotations

import inspect
import json
import posixpath
from collections.abc import Callable
from collections.abc import Mapping
from typing import Any

from neuroseq.core.calibration import PortCalibrations
from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.compile import BlockRequest
from neuroseq.core.compile import block_content_hash
from neuroseq.core.extensions import CONTRACT
from neuroseq.core.extensions import AwaitsImports
from neuroseq.core.extensions import SwitchesExecutionMode
from neuroseq.core.network import BaseNetwork
from neuroseq.core.network import NetworkState
from neuroseq.core.substrates import ArchivePayload
from neuroseq.core.substrates import BaseAdapter

#: Name and id the checks give the networks they create.
NAME = "Conformance check"
NETWORK_ID = "conformance01"


def substrate_problems(
    adapter: Any, *, config: Mapping[str, Any] | None = None
) -> list[str]:
    """Everything that keeps ``adapter`` from being a working substrate.
    ``config``: what to create the network from (default: the adapter's
    default_config())."""
    problems = _registry_problems(adapter)
    if not isinstance(adapter, BaseAdapter):
        return problems
    problems += _signature_problems(type(adapter), BaseAdapter, "adapter")
    try:
        chosen = dict(adapter.default_config() if config is None else config)
    except Exception as exc:
        return [*problems, f"default_config() raised {_name(exc)}"]
    if not _json_safe(chosen):
        problems.append("default_config() is not JSON-safe")
    try:
        network = adapter.create(chosen, name=NAME, network_id=NETWORK_ID)
    except Exception as exc:
        return [*problems, f"create(config) raised {_name(exc)}"]
    if not isinstance(network, BaseNetwork):
        return [*problems, "create() must return a BaseNetwork subclass"]
    for check in (
        _identity_problems,
        _signature_network_problems,
        _description_problems,
        _neuron_problems,
        _feature_problems,
        _state_problems,
        _compile_problems,
    ):
        problems += _guarded(check, adapter, network)
    problems += _guarded(_archive_problems, adapter, network)
    return sorted(set(problems))


def assert_substrate_conforms(
    adapter: Any, *, config: Mapping[str, Any] | None = None
) -> None:
    """Raise AssertionError naming every problem of ``adapter``."""
    problems = substrate_problems(adapter, config=config)
    if problems:
        kind = getattr(adapter, "kind", repr(adapter))
        raise AssertionError(f"Substrate {kind}:\n  " + "\n  ".join(problems))


def substrate_gui_problems(adapter: BaseAdapter) -> list[str]:
    """What is wrong with the window side of ``adapter`` (imports Qt)."""
    import importlib

    from neuroseq.network_gui_registry import SubstrateGui
    from neuroseq.network_gui_registry import gui_module_name

    name = gui_module_name(adapter)
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name == name:
            return []  # no window side: allowed
        return [f"{name} cannot be imported: {_name(exc)}"]
    except Exception as exc:
        return [f"{name} cannot be imported: {_name(exc)}"]
    gui = getattr(module, "SUBSTRATE_GUI", None)
    if gui is None:
        return [f"{name} has no SUBSTRATE_GUI"]
    problems = []
    if not isinstance(gui, SubstrateGui):
        problems.append(f"{name}.SUBSTRATE_GUI is not a SubstrateGui")
    elif gui.kind != adapter.kind:
        problems.append(f"SUBSTRATE_GUI.kind is {gui.kind!r}, not {adapter.kind!r}")
    return problems


# --- checks ----------------------------------------------------------------


def _registry_problems(adapter: Any) -> list[str]:
    if not isinstance(adapter, BaseAdapter):
        return ["must subclass neuroseq.core.substrates.BaseAdapter"]
    problems = []
    for name in ("kind", "display_name", "version"):
        value = getattr(adapter, name, None)
        if not isinstance(value, str) or not value:
            problems.append(f"{name} must be a non-empty string")
    module = inspect.getmodule(type(adapter))
    if module is not None and getattr(module, "ADAPTER", None) is not adapter:
        problems.append(f"{module.__name__} must expose this adapter as ADAPTER")
    limit = adapter.max_per_project
    if limit is not None and (not isinstance(limit, int) or limit < 1):
        problems.append("max_per_project must be None or a positive int")
    return problems


def _identity_problems(adapter: BaseAdapter, network: BaseNetwork) -> list[str]:
    problems = []
    if network.substrate != adapter.kind:
        problems.append(f"network.substrate is {network.substrate!r}, not the kind")
    if network.adapter_version != adapter.version:
        problems.append("network.adapter_version differs from the adapter's version")
    if network.name != NAME:
        problems.append("create() ignores name")
    if network.id != NETWORK_ID:
        problems.append("create() ignores network_id")
    return problems


def _signature_network_problems(
    adapter: BaseAdapter, network: BaseNetwork
) -> list[str]:
    return _signature_problems(type(network), BaseNetwork, "network")


def _description_problems(adapter: BaseAdapter, network: BaseNetwork) -> list[str]:
    problems = []
    capabilities = network.capabilities()
    if not isinstance(capabilities, Capabilities):
        return ["capabilities() must return a Capabilities"]
    if Capabilities.from_dict(capabilities.to_dict()) != capabilities:
        problems.append("capabilities() does not survive to_dict()/from_dict()")
    if not _json_safe(network.describe()):
        problems.append("describe() is not JSON-safe")
    if not isinstance(network.clock_s(), float | int):
        problems.append("clock_s() must return a number")
    return problems


def _neuron_problems(adapter: BaseAdapter, network: BaseNetwork) -> list[str]:
    ids = set(network.neurons().ids())
    targets = network.default_id_assignment().targets
    stray = {t for t in targets if t is not None and t not in ids}
    return (
        [f"default_id_assignment() names neurons not in neurons(): {sorted(stray)}"]
        if stray
        else []
    )


def _feature_problems(adapter: BaseAdapter, network: BaseNetwork) -> list[str]:
    """Declared features match what the class provides."""
    problems = []
    capabilities = network.capabilities()
    own = type(network)
    if capabilities.checkpointable and own.checkpoint is BaseNetwork.checkpoint:
        problems.append(
            "capabilities say checkpointable, but checkpoint() is the default"
        )
    if (
        not capabilities.checkpointable
        and own.checkpoint is not BaseNetwork.checkpoint
        and network.checkpoints()
    ):
        problems.append("it has checkpoints but capabilities say not checkpointable")
    if capabilities.runnable and own._submit_native is BaseNetwork._submit_native:
        problems.append(
            "capabilities say it runs blocks, but _submit_native is the default"
        )
    if ExecutionMode.HANDOFF in capabilities.execution_modes and not isinstance(
        network, AwaitsImports
    ):
        problems.append(
            "HANDOFF needs pending_run()/complete_pending() (AwaitsImports)"
        )
    if isinstance(network, SwitchesExecutionMode) and not isinstance(
        network.execution_mode, str
    ):
        problems.append("execution_mode must be a string")
    if (
        isinstance(network, PortCalibrations)
        and inspect.getattr_static(own, "consumes", None)
        is vars(PortCalibrations)["consumes"]
    ):
        problems.append("PortCalibrations networks must implement consumes()")
    return problems


def _state_problems(adapter: BaseAdapter, network: BaseNetwork) -> list[str]:
    problems = []
    state = network.state()
    if not isinstance(state, NetworkState):
        return ["state() must return a NetworkState"]
    if state in (NetworkState.FAULTED, NetworkState.UNAVAILABLE):
        if not network.fault_message:
            problems.append(f"a {state} network must say why (fault_message)")
        return problems
    handle = network.prepare()
    after = network.state()
    if handle.finished and after not in (
        NetworkState.READY,
        NetworkState.FAULTED,
        NetworkState.RUNNING,
    ):
        problems.append(f"prepare() finished but left the network {after}")
    if after == NetworkState.FAULTED and not network.fault_message:
        problems.append("prepare() faulted the network without a fault_message")
    return problems


def _compile_problems(adapter: BaseAdapter, network: BaseNetwork) -> list[str]:
    problems = []
    request = BlockRequest((), (0.0, 0.0), network.default_id_assignment())
    first = network.compile(request)
    second = network.compile(request)
    if first.content_hash != second.content_hash or first.content_hash != (
        block_content_hash(request)
    ):
        problems.append("compiling the same request twice gives different blocks")
    if first.network_id != network.id:
        problems.append("a compiled block must carry the network's id")
    return problems


def _archive_problems(adapter: BaseAdapter, network: BaseNetwork) -> list[str]:
    problems = []
    for include_state in (False, True):
        payload = adapter.to_archive(network, include_state=include_state)
        if not isinstance(payload, ArchivePayload):
            return ["to_archive() must return an ArchivePayload"]
        manifest = payload.manifest
        for key in ("kind", "adapter_version", "schema"):
            if key not in manifest:
                problems.append(f"the archive manifest lacks {key!r}")
        if manifest.get("kind") != adapter.kind:
            problems.append("the archive manifest's kind is not the adapter's kind")
        if not _json_safe(manifest):
            problems.append("the archive manifest is not JSON-safe")
        for path, blob in payload.blobs.items():
            normal = posixpath.normpath(path)
            if path.startswith("/") or normal.startswith("..") or "\\" in path:
                problems.append(f"blob path {path!r} must be relative, with '/'")
            if not isinstance(blob, bytes):
                problems.append(f"blob {path!r} must be bytes")
        try:
            loaded = adapter.from_archive(
                ArchivePayload(dict(manifest), dict(payload.blobs)),
                network_id=network.id,
                name=network.name,
            )
        except Exception as exc:
            problems.append(f"from_archive(to_archive()) raised {_name(exc)}")
            continue
        if (loaded.id, loaded.name) != (network.id, network.name):
            problems.append("from_archive() does not keep the network's id and name")
        if loaded.neurons().ids() != network.neurons().ids():
            problems.append("from_archive() does not keep the neurons")
        if loaded.capabilities().to_dict() != network.capabilities().to_dict():
            problems.append("from_archive() does not keep the capabilities")
    return problems


# --- helpers --------------------------------------------------------------------


def _signature_problems(cls: type, base: type, level: str) -> list[str]:
    """Overrides of contract members must accept what the app passes."""
    problems = []
    for entry in CONTRACT:
        if entry.level != level or entry.name not in vars(base):
            continue
        override = inspect.getattr_static(cls, entry.name, None)
        original = vars(base)[entry.name]
        if override is original or not callable(original):
            continue
        if not callable(override) or isinstance(override, property):
            continue
        if not _accepts(original, override):
            problems.append(
                f"{cls.__name__}.{entry.name} does not take the parameters of "
                f"{base.__name__}.{entry.name}"
            )
    return problems


def _accepts(original: Callable, override: Callable) -> bool:
    try:
        wanted = inspect.signature(_function(original))
        given = inspect.signature(_function(override))
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return True
    params = list(given.parameters.values())
    if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in params):
        return True
    names = {p.name for p in params}
    for p in wanted.parameters.values():
        if p.name == "self" or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if p.kind == p.KEYWORD_ONLY and p.name not in names:
            return False
    positional = [
        p
        for p in wanted.parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.name != "self"
    ]
    given_positional = [
        p
        for p in params
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.name != "self"
    ]
    required = [p for p in given_positional if p.default is p.empty]
    return len(given_positional) >= len(positional) >= len(required)


def _function(member: Any) -> Callable:
    if isinstance(member, staticmethod | classmethod):
        return member.__func__
    return member


def _guarded(
    check: Callable[[BaseAdapter, BaseNetwork], list[str]],
    adapter: BaseAdapter,
    network: BaseNetwork,
) -> list[str]:
    try:
        return check(adapter, network)
    except Exception as exc:
        label = check.__name__.strip("_").removesuffix("_problems")
        return [f"{label} check raised {_name(exc)}"]


def _json_safe(value: Any) -> bool:
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return False
    return True


def _name(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"
