"""Brian2's page of the Settings dialog."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtWidgets

from neuroseq.background_jobs import SimulationGuard
from neuroseq.settings_dialog import ram_spin

if TYPE_CHECKING:
    from neuroseq.gui_settings import GuiSettings

BACKENDS = ("numpy", "cython")


class Brian2SettingsPage(QtWidgets.QWidget):
    def __init__(self, settings: GuiSettings, parent: QtWidgets.QWidget | None) -> None:
        super().__init__(parent)
        self.settings = settings
        form = QtWidgets.QFormLayout(self)
        self.cmb_backend = QtWidgets.QComboBox(self)
        self.cmb_backend.addItems(BACKENDS)
        self.cmb_backend.setCurrentText(settings.brian2_backend)
        self.cmb_backend.setToolTip("Code generation target of Brian2 simulations")
        self.cmb_backend.activated.connect(self._backend_chosen)
        form.addRow("Simulation backend", self.cmb_backend)
        self.spn_synapse_ram = ram_spin(settings.max_ram_synapse_plot_matrix, self)
        self.spn_synapse_ram.valueChanged.connect(
            lambda v: setattr(settings, "max_ram_synapse_plot_matrix", int(v))
        )
        form.addRow("Synapse matrix RAM limit", self.spn_synapse_ram)

    def _backend_chosen(self, index: int) -> None:
        backend = BACKENDS[index]
        if backend == self.settings.brian2_backend:
            return
        if SimulationGuard.held_by() is not None:
            QtWidgets.QMessageBox.information(
                self,
                "Brian2 backend",
                "A simulation is running; change the backend once it has finished.",
            )
            self.cmb_backend.setCurrentText(self.settings.brian2_backend)
            return
        self.settings.set_brian2_backend(backend)
