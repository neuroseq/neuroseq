"""The data view's "Delivered input" lane: what a network received, on the
data's time axis (read only).

It shows one input (InputData) of a data group, rows by the neuron each
channel drove, in the network's own units. A block that is running shows at
once as a dimmed layer (its input is known when it is submitted) until its
data are stored.
"""

from __future__ import annotations

import numpy as np
from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq.data import InputData
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.visualization.stim_widget import StimWidget
from neuroseq.visualization_support.constrained_pan_zoom_controller import (
    ConstrainedPanZoomController,
)


def _stim_type(value: int) -> StimType:
    try:
        return StimType(int(value))
    except ValueError:
        return StimType.Excitation


class DeliveredInputWidget(QtWidgets.QWidget):
    """A read-only input lane with its own scroll bars; ``controller`` is the
    data time axis the trace, spike and data panels link to."""

    def __init__(
        self,
        controller: ConstrainedPanZoomController,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.controller = controller
        self.input: InputData | None = None
        self.group: str | None = None
        layout = QtWidgets.QGridLayout(self)
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)
        self.stim_widget = StimWidget(controller=controller, parent=self)
        self.stim_widget.subplot.title = "Delivered input"
        layout.addWidget(self.stim_widget, 0, 0, 1, 1)
        self.y_scrollbar = QtWidgets.QScrollBar(QtCore.Qt.Orientation.Vertical)
        controller.connect_y_scroll_bar(self.y_scrollbar)
        layout.addWidget(self.y_scrollbar, 0, 1)
        self.x_scrollbar = QtWidgets.QScrollBar(QtCore.Qt.Orientation.Horizontal)
        controller.connect_x_scroll_bar(self.x_scrollbar)
        layout.addWidget(self.x_scrollbar, 1, 0)
        self.label = QtWidgets.QLabel(self)
        self.label.setContentsMargins(4, 0, 4, 0)
        layout.addWidget(self.label, 2, 0, 1, 2)
        self._pending: tuple[np.ndarray, float, float, str, int] | None = None
        self.show_empty()

    def show_empty(self) -> None:
        self.input = None
        self.group = None
        self.stim_widget.clear_data()
        self.label.setText("No input delivered in this data group.")
        self._draw_pending()

    def set_input(self, group: str | None, data: InputData | None) -> None:
        """Show ``data`` (an input of data group ``group``), or nothing."""
        if data is None or not data.segments:
            self.show_empty()
            self.group = group
            return
        self.input = data
        self.group = group
        values = data.by_neuron()
        self.stim_widget.clear_data()
        self.stim_widget.set_data(
            StimArray(
                data.name, _stim_type(data.stim_type), values, data.units, data.dt
            )
        )
        runs = len({s.run_id for s in data.segments})
        protocols = sorted({s.protocol for s in data.segments if s.protocol})
        self.label.setText(
            f"'{data.name}' in {data.units or 'a.u.'} — {runs} run(s)"
            + (f", from {', '.join(protocols)}" if protocols else "")
        )
        self._draw_pending()

    def set_pending(
        self,
        values: np.ndarray | None,
        t0_s: float = 0.0,
        dt: float = 1.0,
        units: str = "",
        stim_type: int = 1,
    ) -> None:
        """Show the input of a block in flight (by neuron, block-local, from
        ``t0_s``) dimmed; None clears it."""
        self._pending = (
            None
            if values is None
            else (
                np.asarray(values, np.float32),
                float(t0_s),
                float(dt),
                units,
                stim_type,
            )
        )
        if self.input is None:
            self.stim_widget.clear_data()
        self._draw_pending()

    def _draw_pending(self) -> None:
        widget = self.stim_widget
        for graphic in list(widget.background_graphics):
            widget.subplot.delete_graphic(graphic)
        widget.background_graphics.clear()
        widget._background_stim_arrays.clear()
        for graphic in list(widget._background_minimum_size_graphics):
            widget.subplot.delete_graphic(graphic)
        widget._background_minimum_size_graphics.clear()
        if self._pending is None:
            return
        values, t0, dt, units, stim_type = self._pending
        lead = int(round(t0 / dt))
        timed = np.zeros((lead + values.shape[0], values.shape[1]), np.float32)
        timed[lead:] = values
        widget.set_background_data(
            StimArray("pending", _stim_type(stim_type), timed, units, dt)
        )

    @property
    def pending(self) -> bool:
        return self._pending is not None

    def closeEvent(self, event) -> None:
        self.stim_widget.close()
        super().closeEvent(event)
