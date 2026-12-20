"""The plugin author kit: neuroseq.plugin_testing and the template package
in examples/neuroseq_plugin_template."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from neuroseq.core.devices import BaseDeviceAdapter
from neuroseq.core.devices import devices
from neuroseq.core.processing import BaseProcessingPlugin
from neuroseq.core.processing import tools
from neuroseq.plugin_testing import assert_conforms
from neuroseq.plugin_testing import check_segmenter
from neuroseq.plugin_testing import plugin_problems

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
    check_segmenter(next(p for p in tools() if p.kind == "cellpose"))


def test_the_template_plugin_conforms_and_segments(template) -> None:
    assert_conforms(template)
    result = check_segmenter(template)
    assert result.mapping_strategy == "Linear"
    image = np.zeros((20, 20), np.float32)
    image[2:5, 2:5] = 10
    assert len(np.unique(template.segment(image))) == 2


class _Broken:
    kind = "broken"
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
    assert any(
        "must subclass neuroseq.core.processing.BaseProcessingPlugin" in p
        for p in problems
    )
    with pytest.raises(AssertionError, match="Plugin broken"):
        assert_conforms(_Broken())


class _KeywordOwnerStimulator(BaseDeviceAdapter):
    kind = "kw"
    display_name = "Keyword owner"
    roles = frozenset({"stimulator"})

    def check_block(self, state, request, stim):
        return None, None

    def write_block(self, state, block, network_name, name):
        return None

    def deliver(self, host, block, result, options, *, owner):
        return True


def test_deliver_may_take_its_owner_by_keyword() -> None:
    assert plugin_problems(_KeywordOwnerStimulator()) == []


def test_a_plugin_spanning_both_families_needs_two_entry_points() -> None:
    from neuroseq.plugin_testing import entry_point_groups

    both = type("Both", (), {"roles": frozenset({"imager", "segmenter"})})()
    assert entry_point_groups(both) == {"neuroseq.devices", "neuroseq.processing"}


class _ImagerThatSegments(BaseDeviceAdapter, BaseProcessingPlugin):
    """A plugin of both families: it must be registered in both groups."""

    kind = "threshold"
    display_name = "Imager that segments"
    roles = frozenset({"imager", "segmenter"})

    def read_segmentation(self, path):
        return None

    def segmentation_from_masks(self, masks, background, image_path):
        return None

    def load_image(self, path):
        return None


def test_a_plugin_of_both_families_subclasses_both_bases() -> None:
    assert plugin_problems(_ImagerThatSegments()) == []


def test_the_bundled_plugins_have_a_well_formed_window_side() -> None:
    from neuroseq.plugin_testing import plugin_gui_problems

    for plugin in (*devices(), *tools()):
        assert plugin_gui_problems(plugin) == []


def test_loose_window_hooks_are_reported(monkeypatch) -> None:
    import types

    from neuroseq.plugin_testing import plugin_gui_problems

    plugin = next(p for p in tools() if p.kind == "cellpose")
    stale = types.ModuleType("stale_gui")
    stale.ACTIONS = ()  # type: ignore[attr-defined]
    monkeypatch.setitem(__import__("sys").modules, "stale_gui", stale)
    monkeypatch.setattr(
        "neuroseq.network_gui_registry.gui_module_name", lambda _plugin: "stale_gui"
    )
    problems = plugin_gui_problems(plugin)
    assert "stale_gui has no PROCESSING_GUI" in problems
    assert any("stale_gui.ACTIONS is not read" in p for p in problems)
