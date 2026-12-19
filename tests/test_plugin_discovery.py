"""One checkout can contribute independent substrate, device and processing adapters."""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator
from importlib import metadata
from pathlib import Path

import pytest

from neuroseq.core import plugin_discovery
from neuroseq.core.devices import BaseDeviceAdapter
from neuroseq.core.plugin_discovery import private_entry_points
from neuroseq.core.plugins import PluginRegistry


@pytest.fixture
def checkout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Path]:
    monkeypatch.setenv("NEUROSEQ_PRIVATE_SUBSTRATES", "1")
    monkeypatch.setattr(plugin_discovery, "private_plugin_directory", lambda: tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(
        sys.modules, "neuroseq_test_no_devices", types.ModuleType("empty")
    )
    root = tmp_path / "bundle"
    source = root / "src"
    source.mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        '[project.entry-points."neuroseq.substrates"]\n'
        'network = "neuroseq_test_bundle:NETWORK"\n'
        '[project.entry-points."neuroseq.devices"]\n'
        'instrument = "neuroseq_test_bundle:DEVICE"\n'
        '[project.entry-points."neuroseq.processing"]\n'
        'extractor = "neuroseq_test_bundle:EXTRACTOR"\n'
    )
    (source / "neuroseq_test_bundle.py").write_text(
        "from neuroseq.core.devices import BaseDeviceAdapter\n"
        "class Instrument(BaseDeviceAdapter):\n"
        "    kind = 'instrument'\n"
        "    display_name = 'Local instrument'\n"
        "DEVICE = Instrument()\n"
    )
    monkeypatch.delitem(sys.modules, "neuroseq_test_bundle", raising=False)
    yield root
    sys.modules.pop("neuroseq_test_bundle", None)


@pytest.mark.parametrize("family", ["substrates", "devices", "processing"])
def test_one_checkout_declares_each_plugin_family(checkout: Path, family: str) -> None:
    entries = private_entry_points(f"neuroseq.{family}")
    assert len(entries) == 1
    assert entries[0].group == f"neuroseq.{family}"
    assert str(checkout / "src") in sys.path


def test_devices_are_discovered_without_first_loading_substrates(
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("neuroseq.core.plugins.metadata.entry_points", lambda group: [])
    registry = PluginRegistry(
        "neuroseq_test_no_devices", "neuroseq.devices", BaseDeviceAdapter
    )
    device = registry.get("instrument")
    assert device is not None and device.display_name == "Local instrument"


def test_local_device_overrides_installed_entry_with_the_same_name(
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "neuroseq.core.plugins.metadata.entry_points",
        lambda group: [
            metadata.EntryPoint(
                name="instrument", value="missing_backend:DEVICE", group=group
            )
        ],
    )
    registry = PluginRegistry(
        "neuroseq_test_no_devices", "neuroseq.devices", BaseDeviceAdapter
    )
    assert registry.get("instrument") is not None
    assert registry.unavailable() == {}


def test_broken_metadata_does_not_hide_local_devices(
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_metadata(**kwargs):
        raise RuntimeError("Invalid installed metadata")

    monkeypatch.setattr("neuroseq.core.plugins.metadata.entry_points", broken_metadata)
    registry = PluginRegistry(
        "neuroseq_test_no_devices", "neuroseq.devices", BaseDeviceAdapter
    )
    assert registry.get("instrument") is not None


def test_a_broken_checkout_does_not_hide_other_contributions(checkout: Path) -> None:
    broken = checkout.parent / "broken"
    broken.mkdir()
    (broken / "pyproject.toml").write_text(
        '[project.entry-points]\n"neuroseq.devices" = 1\n'
    )
    unavailable: dict[str, str] = {}
    assert len(private_entry_points("neuroseq.devices", unavailable=unavailable)) == 1
    assert "broken" in unavailable


def test_disabling_private_discovery_applies_to_devices_and_processing(
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEUROSEQ_PRIVATE_SUBSTRATES", "0")
    for family in ("substrates", "devices", "processing"):
        assert private_entry_points(f"neuroseq.{family}") == ()
