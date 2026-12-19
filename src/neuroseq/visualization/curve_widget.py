"""A relation y(x) (CurveData) as points joined by a line, e.g. the
strength-duration curve of a rheobase routine."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from qtpy import QtWidgets

from neuroseq import theme as theme_module
from neuroseq.data import CurveData


def _axis_label(label: str, units: str) -> str:
    return f"{label} ({units})" if units else label


class CurveWidget(QtWidgets.QWidget):
    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plot = pg.PlotWidget(parent=self)
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        layout.addWidget(self.plot)
        self.data: CurveData | None = None
        self._theme = theme_module.normalize_theme(None)
        self.apply_theme(self._theme)

    def set_data(self, data: CurveData | None) -> None:
        self.data = data
        self.plot.clear()
        if data is None:
            self.plot.setTitle("")
            return
        order = np.argsort(data.x, kind="stable")
        _face, text = theme_module.mpl_colors(self._theme)
        self.plot.plot(
            data.x[order],
            data.y[order],
            pen=pg.mkPen(theme_module.accent_color(self._theme), width=2),
            symbol="o",
            symbolSize=8,
            symbolBrush=theme_module.accent_color(self._theme),
        )
        self.plot.setLabel("bottom", _axis_label(data.x_label, data.x_units))
        self.plot.setLabel("left", _axis_label(data.y_label, data.y_units))
        self.plot.setTitle(data.name, color=text)

    def clear_data(self) -> None:
        self.set_data(None)

    def apply_theme(self, theme: str) -> None:
        self._theme = theme_module.normalize_theme(theme)
        face, text = theme_module.mpl_colors(self._theme)
        self.plot.setBackground(face)
        for side in ("bottom", "left"):
            axis = self.plot.getAxis(side)
            axis.setPen(text)
            axis.setTextPen(text)
        if self.data is not None:
            self.set_data(self.data)
