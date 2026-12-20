"""One Settings dialog, starting a project with a network, shortcuts (UI 08)."""

from __future__ import annotations

from typing import Any

import pytest
from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.workspace_menus import shortcuts_text


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget._close_confirmed = True


def test_the_assistant_page_is_the_llm_settings(gui: ProjectWorkspace) -> None:
    from neuroseq.llm.llm_settings_dialog import LLMSettingsDialog

    gui.open_llm_settings()
    dialogs = gui.findChildren(QtWidgets.QDialog)
    settings = next(d for d in dialogs if d.windowTitle() == "Settings")
    page = settings.stack.currentWidget()  # type: ignore[attr-defined]
    assert isinstance(page, LLMSettingsDialog)
    settings.accept()


def test_shortcuts_list_the_run_and_network_menus(gui: ProjectWorkspace) -> None:
    text = shortcuts_text(gui)
    assert "Run\n    Run: Ctrl+R\n    Run for…: Ctrl+Shift+R" in text
    assert "Network\n    Edit…: Ctrl+E" in text


def test_close_closes_the_dialog(gui: ProjectWorkspace) -> None:
    dialog: Any = gui.open_settings("Assistant")
    assert dialog.page_widgets["Assistant"].close_button.isHidden()
    buttons = dialog.findChild(QtWidgets.QDialogButtonBox)
    buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Close).click()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted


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
