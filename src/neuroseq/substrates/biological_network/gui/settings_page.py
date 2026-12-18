"""The biological networks' page of the Settings dialog."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtWidgets

from neuroseq.substrates.biological_network import roles
from neuroseq.substrates.biological_network.adapter import DIRECT
from neuroseq.substrates.biological_network.adapter import HANDOFF
from neuroseq.substrates.biological_network.adapter import KIND

if TYPE_CHECKING:
    from neuroseq.gui_settings import GuiSettings


class BiologicalNetworkSettingsPage(QtWidgets.QWidget):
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
        form.addRow("New biological networks run", self.cmb_mode)
        # The plugin each role of a new network starts with.
        chosen = settings.plugin_settings_of(KIND).get("roles", {})
        self.role_combos: dict[str, QtWidgets.QComboBox] = {}
        for role in roles.ROLES:
            combo = QtWidgets.QComboBox(self)
            combo.addItem("(first available)", None)
            combo.addItem("(none)", "")
            for plugin in roles.plugins_for(role):
                combo.addItem(plugin.display_name, plugin.kind)
            if role in chosen:
                if combo.findData(chosen[role]) < 0:
                    combo.addItem(f"{chosen[role]} (unavailable)", chosen[role])
                combo.setCurrentIndex(combo.findData(chosen[role]))
            combo.activated.connect(
                lambda index, r=role, c=combo: self._role_chosen(r, c.itemData(index))
            )
            self.role_combos[role] = combo
            form.addRow(f"New networks' {roles.ROLE_LABELS[role].lower()}", combo)

    def _role_chosen(self, role: str, key: str | None) -> None:
        values = self.settings.plugin_settings_of(KIND)
        chosen = dict(values.get("roles", {}))
        if key is None:
            chosen.pop(role, None)
        else:
            chosen[role] = key
        values["roles"] = chosen
        self.settings.set_plugin_settings(KIND, values)

    def _mode_chosen(self, index: int) -> None:
        values = self.settings.plugin_settings_of(KIND)
        values["execution_mode"] = str(self.cmb_mode.itemData(index))
        self.settings.set_plugin_settings(KIND, values)
