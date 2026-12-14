"""SysCon2's page of the Settings dialog: the default export folder."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtWidgets

if TYPE_CHECKING:
    from neuroseq.gui_settings import GuiSettings

KIND = "syscon2"


class SysCon2SettingsPage(QtWidgets.QWidget):
    def __init__(self, settings: GuiSettings, parent: QtWidgets.QWidget | None) -> None:
        super().__init__(parent)
        self.settings = settings
        form = QtWidgets.QFormLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.edit_folder = QtWidgets.QLineEdit(
            settings.plugin_setting(KIND, "export_directory", ""), self
        )
        self.edit_folder.setPlaceholderText("a folder next to the project")
        self.edit_folder.editingFinished.connect(self._folder_edited)
        browse = QtWidgets.QPushButton("Browse…", self)
        browse.clicked.connect(self._browse)
        row.addWidget(self.edit_folder, 1)
        row.addWidget(browse)
        form.addRow("Default export folder", row)

    def _folder_edited(self) -> None:
        self.settings.set_plugin_setting(
            KIND, "export_directory", self.edit_folder.text().strip()
        )

    def _browse(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Default SysCon2 export folder", self.edit_folder.text()
        )
        if folder:
            self.edit_folder.setText(folder)
            self._folder_edited()
