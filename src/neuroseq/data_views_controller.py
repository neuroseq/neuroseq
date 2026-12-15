"""What the data views say about their data (UI phases 05-06).

Badges over the Traces, Spikes and All data views (where the data came
from), the input editor's header (what the input drives, on which
networks), "Compare broadcast" and the Network structure view's network.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq import theme as theme_module
from neuroseq.data_badges import badge
from neuroseq.data_badges import broadcast_traces
from neuroseq.data_badges import stim_header
from neuroseq.data_names import NAME_SEPARATOR
from neuroseq.qt_helpers import FloatingBadge
from neuroseq.visualization.trace_comparison_window import TraceComparisonWindow
from neuroseq.visualization_support.trace_comparison import build_trace_comparison
from neuroseq.workspace_selection import split_any_data

if TYPE_CHECKING:
    from neuroseq.project_workspace import ProjectWorkspace


class DataViewsController(QtCore.QObject):
    def __init__(self, workspace: ProjectWorkspace) -> None:
        super().__init__(workspace)
        self.ws = workspace
        self.badges = {
            "trace": FloatingBadge(workspace.trace_widget),
            "spike": FloatingBadge(workspace.spike_widget),
            "any_data": FloatingBadge(workspace.data_widget),
        }
        self.input_header = FloatingBadge(workspace.stim_editor)

    def show_badges(self) -> None:
        """Badge each data view with where its data came from (UI phase 06)."""
        for field, label in self.badges.items():
            name, _type = split_any_data(getattr(self.ws.selection, field))
            group, _, dataset = name.partition(NAME_SEPARATOR)
            if group not in self.ws.project.experiments:
                label.set_badge("")
                continue
            # The swatch sits on the badge, coloured like the plot under it.
            on_dark = theme_module.plots_are_dark(self.ws.settings.theme)
            found = badge(
                self.ws.project, group, dataset, "dark" if on_dark else "light"
            )
            label.set_badge(found.text, found.color, found.tooltip)

    def apply_theme(self, theme: str) -> None:
        """Recolour the badges for ``theme`` (and their network swatches)."""
        for label in (*self.badges.values(), self.input_header):
            label.set_theme(theme)
        self.show_badges()

    def show_input_header(self) -> None:
        """Say what the shown input array drives and on which networks."""
        stim = self.ws._current_stim_array()
        text = stim_header(self.ws.project, stim) if stim is not None else ""
        self.input_header.set_badge(text, tooltip=text)

    def compare_broadcast(self, broadcast_id: str) -> QtWidgets.QWidget | None:
        """Line up the traces of every group of one broadcast (UI phase 06)."""
        arrays = broadcast_traces(self.ws.project, broadcast_id)
        if not arrays:
            QtWidgets.QMessageBox.information(
                self.ws, "Compare broadcast", "These runs recorded no traces."
            )
            return None
        neurons = sorted({int(i) for _, data in arrays for i in data.indices})
        window = TraceComparisonWindow(
            build_trace_comparison(arrays, neurons),
            theme=self.ws.settings.theme,
            parent=self.ws,
        )
        window.setWindowTitle(self.ws._popup_title(f"Broadcast {broadcast_id[:7]}"))
        window.show()
        return window

    def show_network_structure(self) -> None:
        """The Network structure view shows the selected network (with the
        SynapseData chosen in the Project tree, if any, in Connectivity)."""
        network = self.ws.project.networks.get(self.ws.selection.network_id or "")
        synapse = self.ws.selection.data(self.ws.project, "synapse")
        group, _, _ = (self.ws.selection.synapse or "").partition(NAME_SEPARATOR)
        experiment = self.ws.project.experiments.get(group)
        if (
            network is not None
            and getattr(experiment, "network_id", None) != network.id
        ):
            synapse = None  # another network's weights
        self.ws.network_structure_view.show_network(self.ws.project, network, synapse)
