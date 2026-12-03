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
        self.cmb_mode = QtWidgets.QComboBox(self)
        self.cmb_mode.addItem("hand-off (run and record by hand)", HANDOFF)
        self.cmb_mode.addItem("direct (stimulator + imager)", DIRECT)
        self.cmb_mode.setCurrentIndex(
            max(
                0,
                self.cmb_mode.findData(
                    settings.plugin_settings_of(KIND).get("execution_mode", HANDOFF)
                ),
            )
        )
        self.cmb_mode.activated.connect(self._mode_chosen)
        form.addRow("New slice networks run", self.cmb_mode)

    def _mode_chosen(self, index: int) -> None:
        values = self.settings.plugin_settings_of(KIND)
        values["execution_mode"] = str(self.cmb_mode.itemData(index))
        self.settings.set_plugin_settings(KIND, values)
