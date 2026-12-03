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


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget._close_confirmed = True


def test_every_setting_has_a_page(gui: ProjectWorkspace) -> None:
    dialog: Any = gui.open_settings()
    assert list(dialog.page_widgets) == [
        "General",
        "Assistant",
        "Brian2 model",
        "BrainScaleS-2 chip",
        "Slice field of view",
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


def test_bss2_defaults_are_saved_without_the_token(gui: ProjectWorkspace) -> None:
    dialog: Any = gui.open_settings("BrainScaleS-2 chip")
    page = dialog.page_widgets["BrainScaleS-2 chip"]
    page.edits["setup_host"].setText("quiggeldy.example")
    page.edits["setup_port"].setText("11717")
    page._save()
    stored = gui.settings.plugin_settings_of("bss2")
    assert stored["setup_host"] == "quiggeldy.example"
    assert stored["setup_port"] == 11717
    assert not any("token" in key for key in GuiSettings().plugin_settings_of("bss2"))
    dialog.accept()


def test_slice_defaults(gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch) -> None:
    dialog: Any = gui.open_settings("Slice field of view")
    page = dialog.page_widgets["Slice field of view"]
    page.cmb_mode.activated.emit(page.cmb_mode.findData("direct"))
    dialog.accept()
    dialog = gui.open_settings("SysCon2 (HOLO4D)")
    page = dialog.page_widgets["SysCon2 (HOLO4D)"]
    page.edit_folder.setText("/data/exports")
    page._folder_edited()
    dialog.accept()
    assert GuiSettings().plugin_settings_of("slice")["execution_mode"] == "direct"
    assert (
        GuiSettings().plugin_setting("syscon2", "export_directory") == "/data/exports"
    )
    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getText", lambda *a, **k: ("Slice A", True)
    )
    network = gui.project_tree.add_network("slice")
    assert network is not None
    assert network.execution_mode == "direct"  # type: ignore[attr-defined]


def test_a_new_project_can_start_with_a_slice_network(
    gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[Any] = []
    monkeypatch.setattr(gui, "load_project", opened.append)
    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getText", lambda *a, **k: ("Slice A", True)
    )
    gui.new_project_with("slice")
    (project,) = opened
    assert [n.substrate for n in project.networks.values()] == ["slice"]
    assert project.active_network().name == "Slice A"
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
    labels = [a.text() for a in dialog.new_with_menu.actions()]
    assert labels == [
        "…a Python model (.py)",
        "…a BrainScaleS-2 chip",
        "…a slice field of view",
    ]
    dialog.new_with_menu.actions()[1].trigger()
    assert dialog.chosen_project is not None
    assert [n.substrate for n in dialog.chosen_project.networks.values()] == ["bss2"]
    cancelled = StartupDialog(GuiSettings())
    qtbot.addWidget(cancelled)
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", lambda *a, **k: ("", False))
    cancelled.new_with_menu.actions()[2].trigger()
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
