"""BrainScaleS-2's page of the Settings dialog: container and setup
defaults (never the EBRAINS token)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtWidgets

from neuroseq.device_control.bss2_protocol import Bss2Settings
from neuroseq.substrates.bss2.adapter import KIND

if TYPE_CHECKING:
    from neuroseq.gui_settings import GuiSettings

FIELDS = (
    ("container_image", "Container image"),
    ("container_app", "Container app"),
    ("setup_host", "Setup host"),
    ("setup_port", "Setup port"),
    ("setup_identifier", "Setup identifier"),
)


class Bss2SettingsPage(QtWidgets.QWidget):
    def __init__(self, settings: GuiSettings, parent: QtWidgets.QWidget | None) -> None:
        super().__init__(parent)
        self.settings = settings
        form = QtWidgets.QFormLayout(self)
        note = QtWidgets.QLabel(
            "Defaults of the BrainScaleS-2 connection (used by tabs opened "
            "afterwards). The EBRAINS token is never stored.",
            self,
        )
        note.setWordWrap(True)
        form.addRow(note)
        current = Bss2Settings.from_dict(settings.substrate_settings_of(KIND)).to_dict()
        self.edits: dict[str, QtWidgets.QLineEdit] = {}
        for key, label in FIELDS:
            edit = QtWidgets.QLineEdit(str(current[key]), self)
            edit.editingFinished.connect(self._save)
            self.edits[key] = edit
            form.addRow(label, edit)

    def _save(self) -> None:
        values = self.settings.substrate_settings_of(KIND)
        for key, edit in self.edits.items():
            text = edit.text().strip()
            values[key] = int(text) if key == "setup_port" and text.isdigit() else text
        merged = Bss2Settings.from_dict(values).to_dict()
        if merged != self.settings.substrate_settings_of(KIND):
            self.settings.set_substrate_settings(KIND, merged)
