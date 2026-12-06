from __future__ import annotations

import sys
import types

import pytest

from neuroseq.core import devices as core_devices
from neuroseq.core.devices import DeviceRole
from neuroseq.core.plugins import PluginRegistry


class _Plugin:
    def __init__(self, key: str, roles=()) -> None:
        self.key = key
        self.display_name = key
        self.roles = frozenset(roles)


def test_registry_finds_builtins_in_order_and_records_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = types.ModuleType("neuroseq_test_plugins")
    package.__dict__["BUILTIN"] = ("b", "a", "broken")
    monkeypatch.setitem(sys.modules, "neuroseq_test_plugins", package)
    for name in ("a", "b"):
        module = types.ModuleType(f"neuroseq_test_plugins.{name}.adapter")
        module.__dict__["ADAPTER"] = _Plugin(name, {DeviceRole.IMAGER})
        monkeypatch.setitem(
            sys.modules, f"neuroseq_test_plugins.{name}", types.ModuleType("x")
        )
        monkeypatch.setitem(sys.modules, module.__name__, module)
    registry: PluginRegistry = PluginRegistry("neuroseq_test_plugins", "none.group")
    registry.register(_Plugin("plugin"))
    assert [p.key for p in registry.all()] == ["b", "a", "plugin"]
    assert [p.key for p in registry.with_role(DeviceRole.IMAGER)] == ["b", "a"]
    assert "neuroseq_test_plugins.broken.adapter" in registry.unavailable()
    with pytest.raises(ValueError):
        registry.register(_Plugin("a"))


def test_device_lookup_handles_unknown_keys() -> None:
    assert core_devices.device(None) is None
    assert core_devices.device("no such device") is None


def test_the_bundled_imager_is_registered() -> None:
    imager = core_devices.default_device(DeviceRole.IMAGER)
    assert imager is not None and imager.key == "scanimage"


def test_biological_networks_reach_their_devices_through_the_registry(tmp_path) -> None:
    from neuroseq.project import Project
    from neuroseq.substrates.biological_network.actuator import imager_of
    from neuroseq.substrates.biological_network.actuator import stimulator_of

    project = Project()
    network = project.new_network("biological_network")
    state = network.biological_network_state  # type: ignore[attr-defined]
    assert stimulator_of(state).key == "syscon2" and imager_of(state).key == "scanimage"
    # A plugin that is not installed leaves its role unavailable, saying why.
    state.stimulator = "no such device"
    assert stimulator_of(state) is None
    assert "not installed" in network.why_unavailable("stimulator")  # type: ignore[attr-defined]
    state.stimulator = "syscon2"
    note = " ".join(network.capabilities().notes)
    assert "SysCon2" in note and "ScanImage" in note


def test_the_bundled_processing_tools_are_registered() -> None:
    from neuroseq.core.processing import ProcessingRole
    from neuroseq.core.processing import default_tool

    assert default_tool(ProcessingRole.SEGMENTER).key == "cellpose"
    assert default_tool(ProcessingRole.TRACE_EXTRACTOR).key == "suite2p"
