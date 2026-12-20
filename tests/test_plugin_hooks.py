"""Hooks through which a substrate package extends NeuroSeq without shared
code naming it: taking over networks saved as another kind (adopt),
bringing analysis plugins, toolbar actions and long background tasks."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pytestqt.qtbot import QtBot

from neuroseq import analysis_plugins
from neuroseq import network_gui_registry
from neuroseq.core import substrates
from neuroseq.core.substrates import register_substrate
from neuroseq.network_gui_registry import PluginAction
from neuroseq.network_gui_registry import SubstrateGui
from neuroseq.network_gui_registry import plugin_actions
from neuroseq.network_gui_registry import register_substrate_gui
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from tests.fake_network import FakeAdapter
from tests.fake_network import FakeNetwork
from tests.wait_timeout import WAIT_TIMEOUT_MS


@pytest.fixture
def registries() -> Iterator[None]:
    substrates._reset_registry_for_tests()
    network_gui_registry._reset_registry_for_tests()
    analysis_plugins._discovery_cache = None
    yield
    substrates._reset_registry_for_tests()
    network_gui_registry._reset_registry_for_tests()
    analysis_plugins._discovery_cache = None


class NewNetwork(FakeNetwork):
    substrate = "new"


class AdoptingAdapter(FakeAdapter):
    """Stands for networks saved as "fake" whose name starts with "old"."""

    kind = "new"
    display_name = "New"

    def __init__(self, plugin_dir: Path | None = None) -> None:
        self.analysis_plugin_dirs = (plugin_dir,) if plugin_dir else ()

    def adopt(self, network: Any) -> FakeNetwork | None:
        if network.name == "broken":
            raise RuntimeError("cannot take it")
        if network.substrate == "fake" and network.name.startswith("old"):
            return NewNetwork(n_neurons=2, name="renamed later")
        return None


def test_substrates_take_over_networks_saved_as_another_kind(
    registries: None, caplog: pytest.LogCaptureFixture
) -> None:
    register_substrate(FakeAdapter())
    register_substrate(AdoptingAdapter())
    project = Project()
    old = project.new_network("fake", name="old one")
    kept = project.new_network("fake", name="kept")
    broken = project.new_network("fake", name="broken")
    with caplog.at_level("ERROR"):
        project._adopt_networks()
    networks = list(project.networks.values())
    assert [n.id for n in networks] == [old.id, kept.id, broken.id]
    assert isinstance(networks[0], NewNetwork) and networks[0].name == "old one"
    assert networks[1] is kept and networks[2] is broken
    assert "could not take over 'broken'" in caplog.text


def test_substrates_bring_analysis_plugins(registries: None, tmp_path: Path) -> None:
    (tmp_path / "model_metric.py").write_text(
        'PLUGIN_ID = "model_metric"\n'
        'PLUGIN_NAME = "Model metric"\n'
        "def render_analysis(widget, data, neuron_slice, time_slice):\n"
        "    pass\n"
    )
    (tmp_path / "_helper.py").write_text("X = 1\n")
    register_substrate(AdoptingAdapter(tmp_path))
    ids = {plugin.id for plugin in analysis_plugins.discover_analysis_plugins()}
    assert "model_metric" in ids and "mean_activity" in ids


def test_missing_substrate_gui_is_reported_at_discovery(
    registries: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    register_substrate(AdoptingAdapter())
    original_gui_module_name = network_gui_registry.gui_module_name

    def gui_module_name(adapter: Any) -> str:
        if adapter.kind == "new":
            return "missing_substrate_gui_runtime_test"
        return original_gui_module_name(adapter)

    monkeypatch.setattr(network_gui_registry, "gui_module_name", gui_module_name)
    with caplog.at_level("WARNING"):
        guis = network_gui_registry.substrate_guis()

    assert "new" not in guis
    assert (
        "required module missing_substrate_gui_runtime_test is missing" in caplog.text
    )


def _fails(ws: Any) -> bool:
    raise RuntimeError("predicate broke")


def _gui_with_actions(state: dict) -> SubstrateGui:
    def run(ws, **_kwargs) -> None:
        state["ran"] = state.get("ran", 0) + 1

    return SubstrateGui(
        "new",
        "New network",
        None,
        actions=(
            PluginAction(
                "toolbar",
                "Model protocol",
                run,
                tooltip="Runs the model's own protocol.",
                visible=lambda ws: state["visible"],
                enabled=lambda ws: state["enabled"],
                idle_only=True,
            ),
            PluginAction("toolbar", "Flaky", run, visible=_fails),
        ),
    )


def test_substrates_add_toolbar_actions(registries: None, qtbot: QtBot) -> None:
    state = {"visible": False, "enabled": False}
    register_substrate(AdoptingAdapter())
    gui = _gui_with_actions(state)
    register_substrate_gui(gui)
    # Other installed plugins may add theirs too.
    assert [a.label for a in plugin_actions("toolbar") if a in gui.actions] == [
        "Model protocol",
        "Flaky",
    ]
    ws = ProjectWorkspace()
    qtbot.addWidget(ws)
    try:
        entries = {action.label: qaction for action, qaction in ws.plugin_qactions}
        qprotocol, qflaky = entries["Model protocol"], entries["Flaky"]
        assert qprotocol.toolTip() == "Runs the model's own protocol."
        assert not qprotocol.isVisible() and not qprotocol.isEnabled()
        # A failing predicate shows the entry, disabled.
        assert qflaky.isVisible() and not qflaky.isEnabled()
        state.update(visible=True, enabled=True)
        ws.refresh_plugin_actions()
        assert qprotocol.isVisible() and qprotocol.isEnabled()
        qprotocol.trigger()
        assert state["ran"] == 1
        ws._prepare_background_job("Busy", cancellable=False)
        assert not qprotocol.isEnabled()
        ws._teardown_background_job()
        assert qprotocol.isEnabled()
    finally:
        ws._close_confirmed = True
        ws.close()


@pytest.mark.parametrize("outcome", ["finished", "failed", "cancelled"])
def test_plugins_run_long_tasks_on_the_background_job(
    qtbot: QtBot, qmessagebox_calls: list[dict[str, str]], outcome: str
) -> None:
    ws = ProjectWorkspace()
    qtbot.addWidget(ws)
    results: list[Any] = []

    def task(progress, value):
        progress(0.5)
        if outcome == "failed":
            raise ValueError("bad input")
        if outcome == "cancelled":
            ws._background_job.cancel()
            progress(0.9)  # the next report notices the cancel
        return value * 2

    try:
        assert ws.run_progress_task(
            "Model protocol", "Running…", task, {"value": 21}, results.append
        )
        qtbot.waitUntil(lambda: not ws._background_job.busy, timeout=WAIT_TIMEOUT_MS)
        if outcome == "finished":
            assert results == [42]
        else:
            assert results == []
            name = "critical" if outcome == "failed" else "information"
            texts = [c["text"] for c in qmessagebox_calls if c["name"] == name]
            assert any("Model protocol" in t for t in texts)
    finally:
        ws._close_confirmed = True
        ws.close()


def test_two_substrates_bringing_one_plugin_name_load_it_once(
    registries: None, tmp_path: Path
) -> None:
    plugin = (
        'PLUGIN_ID = "{id}"\n'
        'PLUGIN_NAME = "{id}"\n'
        "def render_analysis(widget, data, neuron_slice, time_slice):\n"
        "    pass\n"
    )
    first, second = tmp_path / "a", tmp_path / "b"
    for folder, plugin_id in ((first, "from_a"), (second, "from_b")):
        folder.mkdir()
        (folder / "metric.py").write_text(plugin.format(id=plugin_id))
    register_substrate(AdoptingAdapter(first))

    class Other(AdoptingAdapter):
        kind = "other"

    register_substrate(Other(second))
    ids = {plugin.id for plugin in analysis_plugins.discover_analysis_plugins()}
    assert "from_a" in ids and "from_b" not in ids


def test_broken_plugin_command_lines_do_not_stop_neuroseq(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys
    import types

    from neuroseq import __main__ as cli

    package = types.ModuleType("brokencli_pkg")
    package.__path__ = [str(tmp_path)]  # type: ignore[attr-defined]
    (tmp_path / "cli.py").write_text("raise RuntimeError('broken at import')\n")
    no_handler = types.ModuleType("nohandler_pkg")
    no_handler.__path__ = [str(tmp_path / "nh")]  # type: ignore[attr-defined]
    (tmp_path / "nh").mkdir()
    (tmp_path / "nh" / "cli.py").write_text("CLI_OPTIONS = ()\n")
    monkeypatch.setitem(sys.modules, "brokencli_pkg", package)
    monkeypatch.setitem(sys.modules, "nohandler_pkg", no_handler)

    def adapter_in(module_name: str) -> object:
        return type("Adapter", (), {"__module__": module_name + ".adapter"})()

    monkeypatch.setattr(
        "neuroseq.core.devices.devices",
        lambda: (adapter_in("brokencli_pkg"), adapter_in("nohandler_pkg")),
    )
    monkeypatch.setattr("neuroseq.core.processing.tools", lambda: ())
    assert cli._plugin_cli_modules() == []
    for name in ("brokencli_pkg.cli", "nohandler_pkg.cli"):
        sys.modules.pop(name, None)


def test_a_substrate_tool_whose_device_failed_is_left_out(
    registries: None, qtbot: QtBot
) -> None:
    from neuroseq.network_gui_registry import ExternalConnection

    def broken(parent: Any) -> Any:
        raise RuntimeError("helper missing")

    def tool(context: Any) -> Any:
        return context.devices.connection("chip")  # would raise KeyError

    device = ExternalConnection(
        "chip", "Chip", "Chip", broken, lambda c: False, lambda c: ()
    )
    register_substrate(AdoptingAdapter())
    register_substrate_gui(
        SubstrateGui(
            "new", "New network", None, connections=(device,), workspace_tool=tool
        )
    )
    ws = ProjectWorkspace()
    qtbot.addWidget(ws)
    try:
        assert "new" not in ws.substrate_tools
        assert "helper missing" in ws.devices.unavailable["chip"]
    finally:
        ws._close_confirmed = True
        ws.close()


def test_user_plugins_cannot_take_a_substrate_plugin_id(
    registries: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin = (
        'PLUGIN_ID = "model_metric"\n'
        'PLUGIN_NAME = "{name}"\n'
        "def render_analysis(widget, data, neuron_slice, time_slice):\n"
        "    pass\n"
    )
    shipped, user = tmp_path / "shipped", tmp_path / "user"
    shipped.mkdir()
    user.mkdir()
    (shipped / "model_metric.py").write_text(plugin.format(name="Shipped"))
    (user / "my_metric.py").write_text(plugin.format(name="Mine"))
    monkeypatch.setenv(analysis_plugins.USER_PLUGIN_DIR_ENV, str(user))
    register_substrate(AdoptingAdapter(shipped))
    labels = [
        p.label
        for p in analysis_plugins.discover_analysis_plugins()
        if p.id == "model_metric"
    ]
    assert labels == ["Shipped"]


def test_substrate_plugins_cannot_take_a_built_in_plugin_id(
    registries: None, tmp_path: Path
) -> None:
    (tmp_path / "my_mean.py").write_text(
        'PLUGIN_ID = "mean_activity"\n'
        'PLUGIN_NAME = "Shadow"\n'
        "def render_analysis(widget, data, neuron_slice, time_slice):\n"
        "    pass\n"
    )
    register_substrate(AdoptingAdapter(tmp_path))
    plugins = analysis_plugins.discover_analysis_plugins()
    assert [p.label for p in plugins if p.id == "mean_activity"] != ["Shadow"]
    assert len([p for p in plugins if p.id == "mean_activity"]) == 1
