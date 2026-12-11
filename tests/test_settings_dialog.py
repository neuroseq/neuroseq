"""One Settings dialog, starting a project with a network, shortcuts (UI 08)."""

from __future__ import annotations

from typing import Any

import pytest
from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

from neuroseq.gui_settings import GuiSettings
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.startup_dialog import StartupDialog
from neuroseq.workspace_menus import shortcuts_text
from tests.public_plugins import without_private


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget._close_confirmed = True


def test_every_setting_has_a_page(gui: ProjectWorkspace) -> None:
    dialog: Any = gui.open_settings()
    assert without_private(dialog.page_widgets) == [
        "General",
        "Assistant",
        "Brian2 model",
        "Biological network",
        "SysCon2 (HOLO4D)",
    ]
    texts = [a.text().replace("&", "") for a in gui.menu_settings.actions()]
    assert texts == ["Settings…", "Theme"]
    general = dialog.page_widgets["General"]
    general.cmb_theme.activated.emit(general.cmb_theme.findData("dark"))
    assert gui.settings.theme == "dark"
    dialog.accept()


def test_the_assistant_page_is_the_llm_settings(gui: ProjectWorkspace) -> None:
    from neuroseq.llm.llm_settings_dialog import LLMSettingsDialog

    gui.open_llm_settings()
    dialogs = gui.findChildren(QtWidgets.QDialog)
    settings = next(d for d in dialogs if d.windowTitle() == "Settings")
    page = settings.stack.currentWidget()  # type: ignore[attr-defined]
    assert isinstance(page, LLMSettingsDialog)
    settings.accept()


def test_biological_network_defaults(
    gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    dialog: Any = gui.open_settings("Biological network")
    page = dialog.page_widgets["Biological network"]
    page.cmb_mode.activated.emit(page.cmb_mode.findData("direct"))
    dialog.accept()
    dialog = gui.open_settings("SysCon2 (HOLO4D)")
    page = dialog.page_widgets["SysCon2 (HOLO4D)"]
    page.edit_folder.setText("/data/exports")
    page._folder_edited()
    dialog.accept()
    assert (
        GuiSettings().plugin_settings_of("biological_network")["execution_mode"]
        == "direct"
    )
    assert (
        GuiSettings().plugin_setting("syscon2", "export_directory") == "/data/exports"
    )
    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getText", lambda *a, **k: ("Network A", True)
    )
    network = gui.project_tree.add_network("biological_network")
    assert network is not None
    assert network.execution_mode == "direct"  # type: ignore[attr-defined]


def test_a_new_project_can_start_with_a_biological_network(
    gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[Any] = []
    monkeypatch.setattr(gui, "load_project", opened.append)
    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getText", lambda *a, **k: ("Network A", True)
    )
    gui.new_project_with("biological_network")
    (project,) = opened
    assert [n.substrate for n in project.networks.values()] == ["biological_network"]
    assert project.active_network().name == "Network A"
    assert not project.dirty
    workspace = ProjectWorkspace()
    workspace.update_project(project)
    # The new network is selected (the panel and structure view show it).
    assert workspace.selection.network_id == project.active_network().id
    workspace._close_confirmed = True
    workspace.close()


def test_the_welcome_offers_starting_with_a_network(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    dialog = StartupDialog(GuiSettings())
    qtbot.addWidget(dialog)
    actions = [
        a
        for a in dialog.new_with_menu.actions()
        if a.text() in without_private([a.text()])
    ]
    labels = [a.text() for a in actions]
    assert labels == [
        "…a Python model (.py)",
        "…a biological network",
    ]
    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getText", lambda *a, **k: ("Network A", True)
    )
    actions[1].trigger()
    assert dialog.chosen_project is not None
    assert [n.substrate for n in dialog.chosen_project.networks.values()] == [
        "biological_network"
    ]
    cancelled = StartupDialog(GuiSettings())
    qtbot.addWidget(cancelled)
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *a, **k: ("", False))
    next(
        a
        for a in cancelled.new_with_menu.actions()
        if a.text() == "…a biological network"
    ).trigger()
    assert cancelled.chosen_project is None


def test_shortcuts_list_the_run_and_network_menus(gui: ProjectWorkspace) -> None:
    text = shortcuts_text(gui)
    assert "Run\n    Run: Ctrl+R\n    Run for…: Ctrl+Shift+R" in text
    assert "Network\n    Edit…: Ctrl+E" in text


def test_examples_are_also_grouped_by_network_kind(gui: ProjectWorkspace) -> None:
    examples = next(
        a.menu()
        for a in gui.menu_file.actions()
        if a.text().replace("&", "") == "Open example project"
    )
    by_kind = next(
        a.menu() for a in examples.actions() if a.text() == "By network &kind"
    )
    kinds = [a.text() for a in by_kind.actions()]
    assert "Brian2 models" in kinds and "Python models" in kinds


def test_close_closes_the_dialog(gui: ProjectWorkspace) -> None:
    dialog: Any = gui.open_settings("Assistant")
    assert dialog.page_widgets["Assistant"].close_button.isHidden()
    buttons = dialog.findChild(QtWidgets.QDialogButtonBox)
    buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Close).click()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted


def test_the_settings_choose_the_plugins_new_biological_networks_start_with(
    qtbot,
) -> None:
    from neuroseq.gui_settings import GuiSettings
    from neuroseq.substrates.biological_network import roles
    from neuroseq.substrates.biological_network.gui.settings_page import (
        BiologicalNetworkSettingsPage,
    )

    settings = GuiSettings()
    page = BiologicalNetworkSettingsPage(settings, None)
    qtbot.addWidget(page)
    try:
        combo = page.role_combos["trace_extractor"]
        combo.setCurrentIndex(combo.findData(""))
        combo.activated.emit(combo.currentIndex())
        assert GuiSettings().plugin_settings_of("biological_network")["roles"] == {
            "trace_extractor": ""
        }
        assert roles.default_plugin_key("trace_extractor") == ""
        combo.setCurrentIndex(combo.findData(None))
        combo.activated.emit(combo.currentIndex())
        assert roles.default_plugin_key("trace_extractor") == "suite2p"
    finally:
        roles.set_default_plugins({})


def test_new_project_with_follows_developer_mode(gui: ProjectWorkspace) -> None:
    from neuroseq.core.substrates import set_developer_mode

    new_with = next(
        a.menu()
        for a in gui.menu_file.actions()
        if a.text().replace("&", "") == "New project with"
    )

    def labels() -> list[str]:
        new_with.aboutToShow.emit()
        return [a.text() for a in new_with.actions()]

    try:
        set_developer_mode(False)
        assert not any("template" in label for label in labels())
        set_developer_mode(True)
        assert any("template" in label for label in labels())
    finally:
        set_developer_mode(False)
