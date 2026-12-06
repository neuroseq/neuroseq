"""The plugin author kit: neuroseq.plugin_testing and the template package
in examples/neuroseq_plugin_template."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from neuroseq.core.devices import devices
from neuroseq.core.processing import REGISTRY as TOOLS
from neuroseq.core.processing import ProcessingRole
from neuroseq.core.processing import tools
from neuroseq.plugin_testing import assert_conforms
from neuroseq.plugin_testing import check_segmenter
from neuroseq.plugin_testing import check_state_round_trip
from neuroseq.plugin_testing import plugin_problems
from neuroseq.plugin_testing import registered_plugin

TEMPLATE = Path(__file__).parents[1] / "examples" / "neuroseq_plugin_template"


@pytest.fixture
def template(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(TEMPLATE / "src"))
    sys.modules.pop("neuroseq_threshold_segmenter.adapter", None)
    from neuroseq_threshold_segmenter.adapter import ADAPTER

    yield ADAPTER
    sys.modules.pop("neuroseq_threshold_segmenter.adapter", None)
    sys.modules.pop("neuroseq_threshold_segmenter", None)


def test_the_bundled_plugins_pass_the_kit() -> None:
    for plugin in (*devices(), *tools()):
        assert_conforms(plugin)
    check_segmenter(next(p for p in tools() if p.key == "cellpose"))


def test_the_template_plugin_conforms_and_segments(template) -> None:
    assert_conforms(template)
    result = check_segmenter(template)
    assert result.mapping_strategy == "Linear"
    image = np.zeros((20, 20), np.float32)
    image[2:5, 2:5] = 10
    assert len(np.unique(template.segment(image))) == 2


def test_an_installed_template_becomes_a_networks_segmenter(template) -> None:
    from neuroseq.substrates.biological_network.adapter import BiologicalNetwork

    TOOLS._discover()
    TOOLS.register(template)
    try:
        assert registered_plugin("threshold", ProcessingRole.SEGMENTER) is template
        network = BiologicalNetwork(name="Mine")
        network.set_plugin("segmenter", "threshold")
        assert network.segmenter() is template
    finally:
        TOOLS._registry.pop("threshold", None)


class _Broken:
    key = "broken"
    display_name = "Broken"
    roles = frozenset({"segmenter", "telepathy"})

    def read_segmentation(self):  # takes no path
        return None

    segmentation_from_masks = "not a method"


def test_the_kit_names_every_problem() -> None:
    problems = plugin_problems(_Broken())
    assert "segmenter: missing load_image" in problems
    assert "segmenter: segmentation_from_masks must be a method" in problems
    assert any(p.startswith("segmenter: read_segmentation takes 1") for p in problems)
    assert any(p.startswith("unknown role 'telepathy'") for p in problems)
    with pytest.raises(AssertionError, match="Plugin broken"):
        assert_conforms(_Broken())


def test_saved_settings_survive_a_round_trip() -> None:
    from neuroseq.devices.syscon2.biological_network_settings import (
        SysCon2BiologicalNetworkSettings,
    )

    syscon2 = next(p for p in devices() if p.key == "syscon2")
    settings = SysCon2BiologicalNetworkSettings(template_text="PROTOCOL template")
    saved = check_state_round_trip(syscon2, settings)
    assert saved == {"syscon2_export_template_text": "PROTOCOL template"}
