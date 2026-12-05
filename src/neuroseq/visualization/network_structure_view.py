"""The Network structure view: what the selected network is made of.

Tabs appear only when the network reports the data (see
``neuroseq.core.structure``): Neurons (always), Connectivity (the heatmap
widget, reused, on a SynapseData selected in the Project tree, the
network's weights over time or its current weights) and Layout (positions
coloured by population). Reads core types only; imports no substrate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyqtgraph as pg
from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq.core.structure import NetworkStructure
from neuroseq.core.structure import network_structure
from neuroseq.data import SynapseData

if TYPE_CHECKING:
    from neuroseq.core.network import NeuralNetwork
    from neuroseq.project import Project
    from neuroseq.visualization.heatmap_widget import HeatmapWidget

NEURON_COLUMNS = ("Id", "Label", "Group", "Locator", "Tags")
_PALETTE = (
    (31, 119, 180),
    (255, 127, 14),
    (44, 160, 44),
    (214, 39, 40),
    (148, 103, 189),
    (140, 86, 75),
    (227, 119, 194),
    (127, 127, 127),
)


def locator_text(entry) -> str:
    data = dict(entry.locator.data)
    return ", ".join(f"{k}={v}" for k, v in data.items() if k != "groups")


class NetworkStructureView(QtWidgets.QWidget):
    #: A neuron was clicked in the Layout tab (its id).
    neuron_clicked = QtCore.Signal(int)

    def __init__(
        self, heatmap_widget: HeatmapWidget, parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.heatmap_widget = heatmap_widget
        self.structure: NetworkStructure | None = None
        self.network: NeuralNetwork | None = None
        #: What the Connectivity tab shows: "selected", "over_time", "static".
        self.connectivity_source = ""
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.tabs = QtWidgets.QTabWidget(self)
        self.tabs.setDocumentMode(True)
        self.title = QtWidgets.QLabel(self.tabs)
        self.title.setContentsMargins(6, 0, 6, 0)
        self.tabs.setCornerWidget(self.title, QtCore.Qt.Corner.TopRightCorner)
        layout.addWidget(self.tabs)

        self.neuron_table = QtWidgets.QTableWidget(0, len(NEURON_COLUMNS), self)
        self.neuron_table.setHorizontalHeaderLabels(NEURON_COLUMNS)
        self.neuron_table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.neuron_table.verticalHeader().setVisible(False)
        self.neuron_table.horizontalHeader().setStretchLastSection(True)
        self.tabs.addTab(self.neuron_table, "Neurons")

        self.tabs.addTab(heatmap_widget, "Connectivity")
        self.connectivity_tab = heatmap_widget

        self.layout_plot = pg.PlotWidget(self)
        self.layout_plot.setAspectLocked(True)
        self.layout_plot.invertY(True)
        self.layout_plot.addLegend(offset=(5, 5))
        self.scatter_items: list[pg.ScatterPlotItem] = []
        self.tabs.addTab(self.layout_plot, "Layout")
        self.show_network(None, None)

    # ------------------------------------------------------------------ view
    def show_network(
        self,
        project: Project | None,
        network: NeuralNetwork | None,
        selected_synapse: SynapseData | None = None,
    ) -> None:
        """Show ``network`` (None: nothing selected). ``selected_synapse`` is
        a SynapseData chosen in the Project tree, shown in Connectivity."""
        self.network = network
        if network is None or project is None:
            self.structure = None
            self.title.setText("No network selected")
            self._fill_neurons(None)
            self.tabs.setTabVisible(1, selected_synapse is not None)
            self.tabs.setTabVisible(2, False)
            self.connectivity_source = "selected" if selected_synapse else ""
            return
        try:
            structure = network_structure(network)
        except Exception:  # a broken model must not break the window
            structure = NetworkStructure(network.neurons())
        self.structure = structure
        self.title.setText(f"{network.name} · {len(structure.neurons)} neurons")
        self._fill_neurons(structure)
        self.tabs.setTabVisible(
            1, self._fill_connectivity(project, structure, selected_synapse)
        )
        has_layout = structure.positions is not None and len(structure.positions) > 0
        self.tabs.setTabVisible(2, has_layout)
        if has_layout:
            self._fill_layout(structure)

    def tab_titles(self) -> list[str]:
        """Titles of the tabs this network has data for."""
        return [
            self.tabs.tabText(i)
            for i in range(self.tabs.count())
            if self.tabs.isTabVisible(i)
        ]

    def show_connectivity(self) -> None:
        self.tabs.setTabVisible(1, True)
        self.tabs.setCurrentWidget(self.connectivity_tab)

    def _fill_neurons(self, structure: NetworkStructure | None) -> None:
        table = self.neuron_table
        entries = list(structure.neurons) if structure is not None else []
        table.setRowCount(len(entries))
        for row, entry in enumerate(entries):
            values = (
                str(int(entry.id)),
                entry.label,
                structure.group_of(entry.id) if structure is not None else "",
                locator_text(entry),
                ", ".join(sorted(entry.tags)),
            )
            for column, value in enumerate(values):
                table.setItem(row, column, QtWidgets.QTableWidgetItem(value))
        table.resizeColumnsToContents()

    def _fill_connectivity(
        self,
        project: Project,
        structure: NetworkStructure,
        selected: SynapseData | None,
    ) -> bool:
        """Put the connectivity to show into the heatmap; False if none."""
        if selected is not None:
            self.connectivity_source = "selected"
            return True  # the workspace already shows it in the heatmap
        source = structure.connectivity
        if source is None:
            self.connectivity_source = ""
            return False
        if source.over_time:
            for experiment in project.experiments.values():
                if experiment.network_id != self.network.id:  # type: ignore[union-attr]
                    continue
                for datum in experiment.data:
                    if (
                        isinstance(datum, SynapseData)
                        and datum.name == source.over_time
                    ):
                        self.heatmap_widget.set_data(datum)
                        if getattr(self.heatmap_widget, "data", None) is not None:
                            self.connectivity_source = "over_time"
                            return True
        matrix = source.static()
        if matrix is None or np.asarray(matrix).size == 0:
            self.connectivity_source = ""
            return False
        matrix = np.asarray(matrix, dtype=np.float32)
        self.heatmap_widget.set_data(
            SynapseData(
                source.unit or "connectivity",
                matrix[:, :, None],
                np.zeros(1, dtype=np.float32),
            )
        )
        self.connectivity_source = "static"
        return True

    def _fill_layout(self, structure: NetworkStructure) -> None:
        plot = self.layout_plot
        for item in self.scatter_items:
            plot.removeItem(item)
        self.scatter_items = []
        legend = plot.plotItem.legend
        if legend is not None:
            legend.clear()
        positions = np.asarray(structure.positions, dtype=float)
        ids = [int(entry.id) for entry in structure.neurons]
        by_group: dict[str, list[int]] = {}
        for row, entry in enumerate(structure.neurons):
            if not np.isfinite(positions[row]).all():
                continue  # no position (e.g. not mapped to a cell)
            group = structure.group_of(entry.id) or "neurons"
            by_group.setdefault(group, []).append(row)
        for k, (group, rows) in enumerate(by_group.items()):
            color = _PALETTE[k % len(_PALETTE)]
            item = pg.ScatterPlotItem(
                x=positions[rows, 0],
                y=positions[rows, 1],
                data=[ids[r] for r in rows],
                size=9,
                brush=pg.mkBrush(*color, 200),
                pen=pg.mkPen(None),
                name=group,
            )
            item.sigClicked.connect(self._on_points_clicked)
            plot.addItem(item)
            self.scatter_items.append(item)
        plot.autoRange()

    def _on_points_clicked(self, _item, points, *_args) -> None:
        if len(points):
            self.neuron_clicked.emit(int(points[0].data()))
