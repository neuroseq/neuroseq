"""The slice networks' page of the Settings dialog."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtWidgets

from neuroseq.substrates.slice.adapter import DIRECT
from neuroseq.substrates.slice.adapter import HANDOFF
from neuroseq.substrates.slice.adapter import KIND

if TYPE_CHECKING:
    from neuroseq.gui_settings import GuiSettings


class SliceSettingsPage(QtWidgets.QWidget):
    def __init__(self, settings: GuiSettings, parent: QtWidgets.QWidget | None) -> None:
        super().__init__(parent)
        self.settings = settings
        form = QtWidgets.QFormLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.edit_folder = QtWidgets.QLineEdit(settings.syscon_export_directory, self)
        self.edit_folder.setPlaceholderText("a folder next to the project")
        self.edit_folder.editingFinished.connect(self._folder_edited)
        browse = QtWidgets.QPushButton("Browse…", self)
        browse.clicked.connect(self._browse)
        row.addWidget(self.edit_folder, 1)
        row.addWidget(browse)
        form.addRow("Default export folder", row)
        self.cmb_mode = QtWidgets.QComboBox(self)
        self.cmb_mode.addItem("hand-off (run and record by hand)", HANDOFF)
        self.cmb_mode.addItem("direct (SysCon2 + ScanImage)", DIRECT)
        self.cmb_mode.setCurrentIndex(
            max(
                0,
                self.cmb_mode.findData(
                    settings.substrate_settings_of(KIND).get("execution_mode", HANDOFF)
                ),
            )
        )
        self.cmb_mode.activated.connect(self._mode_chosen)
        form.addRow("New slice networks run", self.cmb_mode)

    def _mode_chosen(self, index: int) -> None:
        values = self.settings.substrate_settings_of(KIND)
        values["execution_mode"] = str(self.cmb_mode.itemData(index))
        self.settings.set_substrate_settings(KIND, values)

    def _folder_edited(self) -> None:
        folder = self.edit_folder.text().strip()
        if folder != self.settings.syscon_export_directory:
            self.settings.syscon_export_directory = folder

    def _browse(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Default SysCon2 export folder", self.edit_folder.text()
        )
        if folder:
            self.edit_folder.setText(folder)
            self._folder_edited()
