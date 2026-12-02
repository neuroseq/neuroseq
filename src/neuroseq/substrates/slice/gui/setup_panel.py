"""The Setup section of a slice network (filled in UI phase 04)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtWidgets

if TYPE_CHECKING:
    from neuroseq.network_gui_registry import NetworkPanelContext
    from neuroseq.project import Project
    from neuroseq.substrates.slice.adapter import SliceNetwork


class SliceSetupPanel(QtWidgets.QWidget):
    def __init__(
        self,
        network: SliceNetwork,
        project: Project,
        context: NetworkPanelContext,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.network = network
        layout = QtWidgets.QFormLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        state = network.slice_state
        preparation = state.preparation or {}
        prep = ", ".join(f"{k}: {v}" for k, v in preparation.items()) or "not described"
        rows = [
            ("Preparation", prep),
            ("Segmentation", f"{len(network.neurons())} ROI(s)"),
            ("Imaging", f"{len(state.calcium_videos)} recording(s)"),
            ("Delivery", f"{network.execution_mode}"),
        ]
        for label, value in rows:
            text = QtWidgets.QLabel(value, self)
            text.setWordWrap(True)
            layout.addRow(label, text)
