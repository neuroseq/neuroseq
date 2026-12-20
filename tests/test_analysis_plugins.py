from __future__ import annotations

import numpy as np
import pytest
from pytestqt.qtbot import QtBot

from neuroseq.analysis_plugins import discover_analysis_plugins
from neuroseq.data import SpikeData
from neuroseq.visualization.custom_analysis_widget import CustomAnalysisWidget
from neuroseq.visualization.trace_widget import TraceWidget
from neuroseq.visualization_support.constrained_pan_zoom_controller import (
    ConstrainedPanZoomController,
)
from tests.wait_timeout import WAIT_TIMEOUT_MS


def test_discover_analysis_plugins_contains_example_plugin() -> None:
    plugins = discover_analysis_plugins()
    plugin_ids = {plugin.id for plugin in plugins}
    assert "mean_activity" in plugin_ids


def test_trace_widget_context_menu_contains_plugin_actions(qtbot: QtBot) -> None:
    controller = ConstrainedPanZoomController()
    trace_widget = TraceWidget(controller)
    qtbot.addWidget(trace_widget)

    trace_widget._rebuild_custom_analysis_menu()
    actions = trace_widget.context_menu.actions()
    action_texts = [action.text() for action in actions]

    assert "Open analysis in a new window" in action_texts
    open_in_new_action = next(
        action for action in actions if action.text() == "Open analysis in a new window"
    )
    assert open_in_new_action.isChecked()
    assert "Mean activity" in action_texts
    assert "Mean activity (new window)" not in action_texts


def test_trace_widget_analysis_action_allows_no_selection(qtbot: QtBot) -> None:
    controller = ConstrainedPanZoomController()
    trace_widget = TraceWidget(controller)
    qtbot.addWidget(trace_widget)

    trace_widget._rebuild_custom_analysis_menu()
    mean_activity_action = next(
        action
        for action in trace_widget.context_menu.actions()
        if action.text() == "Mean activity"
    )

    with qtbot.waitSignal(
        trace_widget.custom_analysis_requested, timeout=WAIT_TIMEOUT_MS
    ) as blocker:
        mean_activity_action.trigger()

    assert blocker.args[3:] == [None, None]


def test_custom_analysis_widget_runs_example_plugin(
    qtbot: QtBot, make_trace_data
) -> None:
    plugins = discover_analysis_plugins()
    example_plugin = next(plugin for plugin in plugins if plugin.id == "mean_activity")
    custom_analysis_widget = CustomAnalysisWidget()
    qtbot.addWidget(custom_analysis_widget)
    custom_analysis_widget.show()
    qtbot.waitUntil(lambda: custom_analysis_widget.isVisible(), timeout=WAIT_TIMEOUT_MS)

    data = make_trace_data(n_neurons=10, n_timestamps=200, dt=0.001)
    custom_analysis_widget.set_data(
        data,
        example_plugin,
        slice(0, 5),
        slice(10, 100),
    )

    assert custom_analysis_widget.traces is not None
    custom_analysis_widget.clear_data()
    assert custom_analysis_widget.traces is None
    assert custom_analysis_widget.spike_times_ms is None
    assert custom_analysis_widget.spike_indices is None
    assert custom_analysis_widget.spike_neuron_indices is None


USER_PLUGIN = """PLUGIN_ID = "{plugin_id}"
PLUGIN_NAME = "User plugin"

def render_analysis(widget, data, neuron_slice, time_slice):
    pass
"""


def test_discovered_analysis_can_compute_without_a_widget(
    isolate_user_plugin_dir, make_trace_data
):
    from neuroseq.analysis_plugins import evaluate_analysis

    isolate_user_plugin_dir.mkdir(parents=True, exist_ok=True)
    (isolate_user_plugin_dir / "metric.py").write_text(
        USER_PLUGIN.format(plugin_id="routine_metric")
        + '\ndef compute_analysis(data, context):\n    return {"mse": float((data.traces ** 2).mean()) * context["scale"]}\n'
    )
    plugin = next(p for p in discover_analysis_plugins() if p.id == "routine_metric")
    data = make_trace_data(n_neurons=2, n_timestamps=10)
    result = evaluate_analysis(plugin, data, {"scale": 2.0})
    assert result["mse"] == pytest.approx(float((data.traces**2).mean()) * 2)


def test_routine_analysis_rejects_render_only_or_incompatible_plugins(make_trace_data):
    from neuroseq.analysis_plugins import AnalysisPlugin
    from neuroseq.analysis_plugins import evaluate_analysis
    from neuroseq.core.capabilities import ObservableKind

    data = make_trace_data(n_neurons=2, n_timestamps=10)
    plugin = AnalysisPlugin("test", "Test", "", lambda *a: None)
    with pytest.raises(ValueError, match="compute_analysis"):
        evaluate_analysis(plugin, data)
    plugin = AnalysisPlugin(
        "test",
        "Test",
        "",
        lambda *a: None,
        requires=frozenset({ObservableKind.SPIKES}),
        compute=lambda d, c: {},
    )
    with pytest.raises(ValueError, match="analyses"):
        evaluate_analysis(plugin, data, kind=ObservableKind.MEMBRANE_VOLTAGE)


def test_discover_includes_user_plugins_without_shadowing_builtins(
    isolate_user_plugin_dir, caplog
) -> None:
    from neuroseq import analysis_plugins

    isolate_user_plugin_dir.mkdir(parents=True, exist_ok=True)
    (isolate_user_plugin_dir / "my_user_plugin.py").write_text(
        USER_PLUGIN.format(plugin_id="my_user_plugin"), encoding="utf-8"
    )
    # Same filename as a built-in plugin.
    (isolate_user_plugin_dir / "mean_activity.py").write_text(
        USER_PLUGIN.format(plugin_id="shadow_by_name"), encoding="utf-8"
    )
    # Different filename but a built-in PLUGIN_ID.
    (isolate_user_plugin_dir / "sneaky.py").write_text(
        USER_PLUGIN.format(plugin_id="mean_activity"), encoding="utf-8"
    )
    (isolate_user_plugin_dir / "_private.py").write_text(
        USER_PLUGIN.format(plugin_id="private"), encoding="utf-8"
    )

    with caplog.at_level("WARNING"):
        plugins = analysis_plugins.discover_analysis_plugins()

    ids = [plugin.id for plugin in plugins]
    assert "my_user_plugin" in ids
    assert "shadow_by_name" not in ids
    assert "private" not in ids
    assert ids.count("mean_activity") == 1
    mean = next(p for p in plugins if p.id == "mean_activity")
    assert mean.label != "User plugin"
    assert "collides with an installed plugin" in caplog.text


def test_user_plugins_directory_env_override_and_default(monkeypatch, tmp_path):
    from neuroseq import analysis_plugins

    monkeypatch.setenv(analysis_plugins.USER_PLUGIN_DIR_ENV, str(tmp_path / "u"))
    assert analysis_plugins.user_plugins_directory() == tmp_path / "u"
    assert not (tmp_path / "u").exists()
    assert analysis_plugins.user_plugins_directory(create=True).is_dir()

    monkeypatch.delenv(analysis_plugins.USER_PLUGIN_DIR_ENV)
    default = analysis_plugins.user_plugins_directory()
    assert default.parts[-2:] == ("neuroseq", "analysis_plugins")
    assert not default.is_relative_to(analysis_plugins._plugins_directory())


def test_discover_reuses_loaded_plugins_until_a_file_changes(
    isolate_user_plugin_dir, monkeypatch
) -> None:
    import os

    from neuroseq import analysis_plugins

    isolate_user_plugin_dir.mkdir(parents=True, exist_ok=True)
    plugin_file = isolate_user_plugin_dir / "cached_plugin.py"
    plugin_file.write_text(USER_PLUGIN.format(plugin_id="v1"), encoding="utf-8")
    loads: list[str] = []
    original_load = analysis_plugins._load_plugin_module

    def counting_load(path, namespace="neuroseq.analysis_plugin"):
        loads.append(path.stem)
        return original_load(path, namespace)

    monkeypatch.setattr(analysis_plugins, "_load_plugin_module", counting_load)

    first = analysis_plugins.discover_analysis_plugins()
    assert "cached_plugin" in loads
    loads.clear()
    # Opening the context menu again must not re-execute every plugin file.
    assert analysis_plugins.discover_analysis_plugins() == first
    assert loads == []

    plugin_file.write_text(USER_PLUGIN.format(plugin_id="v2"), encoding="utf-8")
    stat = plugin_file.stat()
    os.utime(plugin_file, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    ids = [plugin.id for plugin in analysis_plugins.discover_analysis_plugins()]
    assert "v2" in ids and "v1" not in ids
    assert "cached_plugin" in loads


def test_mean_activity_plugin_bins_spikes_by_millisecond(qtbot: QtBot) -> None:
    plugin = next(p for p in discover_analysis_plugins() if p.id == "mean_activity")
    widget = CustomAnalysisWidget()
    qtbot.addWidget(widget)

    # A lone spike at t=0 used to ask matplotlib for 0 bins.
    at_zero = SpikeData(
        name="s", spike_indices=np.array([0]), spike_times=np.array([0.0])
    )
    widget.set_data(at_zero, plugin, None, None)
    assert len(widget.subplot.patches) == 1

    # Spikes over 100-110 ms: ten 1 ms bins, not ceil(110) narrower ones.
    late = SpikeData(
        name="s",
        spike_indices=np.zeros(3, dtype=int),
        spike_times=np.array([0.100, 0.105, 0.110]),
    )
    widget.set_data(late, plugin, None, None)
    widths = [patch.get_width() for patch in widget.subplot.patches]
    assert len(widths) == 10
    assert widths == pytest.approx([1.0] * 10)
