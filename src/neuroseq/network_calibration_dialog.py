"""Editing how a network turns drive (0-1) into its native units, per input."""

from __future__ import annotations

from typing import Any

from qtpy import QtWidgets

from neuroseq.core.calibration import DRIVE_UNIT
from neuroseq.core.calibration import ChannelCalibration
from neuroseq.core.capabilities import modality_for_stim_type

COLUMNS = ("Input", "Type", "Native unit", "Gain (native per unit drive)")


class NetworkCalibrationDialog(QtWidgets.QDialog):
    """One row per input port of ``network`` (a network with
    ``port_calibration``) that a stim array feeds. Accepting stores the
    edited unit and gain of each row in ``calibrations``; the caller applies
    them with ``network.set_port_calibration``."""

    def __init__(
        self,
        network: Any,
        stim_arrays: dict[str, Any],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Calibration of {network.name}")
        self.network = network
        self.calibrations: dict[str, ChannelCalibration] = {}
        consumes = getattr(network, "consumes", lambda name: True)
        self._ports = [name for name in stim_arrays if consumes(name)]
        self._stim_arrays = stim_arrays

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(
            QtWidgets.QLabel(
                "Drive arrays (0 off .. 1 full) reach the model as gain × drive in "
                "the native unit. Arrays in their own units are used as they are."
            )
        )
        self.table = QtWidgets.QTableWidget(len(self._ports), len(COLUMNS), self)
        self.table.setHorizontalHeaderLabels(COLUMNS)
        for row, port in enumerate(self._ports):
            stim = stim_arrays[port]
            stored = network.port_calibration.get(port)
            unit = (
                stored.native_unit
                if stored
                else ("" if stim.units == DRIVE_UNIT else stim.units)
            )
            gain = stored.gain if stored else 1.0
            self.table.setItem(row, 0, _readonly(port))
            self.table.setItem(row, 1, _readonly(str(stim.stim_type)))
            self.table.setItem(row, 2, QtWidgets.QTableWidgetItem(unit))
            self.table.setItem(row, 3, QtWidgets.QTableWidgetItem(f"{gain:g}"))
        self.table.resizeColumnsToContents()
        layout.addWidget(self.table)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def accept(self) -> None:
        calibrations: dict[str, ChannelCalibration] = {}
        for row, port in enumerate(self._ports):
            unit = self.table.item(row, 2).text().strip()
            text = self.table.item(row, 3).text().strip()
            try:
                gain = float(text)
            except ValueError:
                QtWidgets.QMessageBox.critical(
                    self, "Invalid gain", f"The gain of '{port}' is not a number."
                )
                return
            if not unit:
                continue  # left uncalibrated
            if gain <= 0:
                QtWidgets.QMessageBox.critical(
                    self, "Invalid gain", f"The gain of '{port}' must be positive."
                )
                return
            modality = modality_for_stim_type(int(self._stim_arrays[port].stim_type))
            calibrations[port] = ChannelCalibration(modality, unit, gain)
        self.calibrations = calibrations
        super().accept()


def _readonly(text: str) -> QtWidgets.QTableWidgetItem:
    item = QtWidgets.QTableWidgetItem(text)
    item.setFlags(item.flags() & ~item.flags().ItemIsEditable)
    return item
