"""The imaging views (Cell segmentation, Imaging) and what feeds them.

They show the focused biological network (the one selected in the Project tree;
see Project.focus_biological_network): its segmentation, its videos and which one is
shown. Imaging imports are pointed at a biological network here too.
"""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING

from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq.core.extensions import KeepsImagingState
from neuroseq.core.substrates import imaging_ops
from neuroseq.core.substrates import imaging_substrate
from neuroseq.importers.biological_network_target import NEW_BIOLOGICAL_NETWORK
from neuroseq.importers.biological_network_target import ask_biological_network_target
from neuroseq.network_gui_registry import substrate_guis
from neuroseq.segmentation import clone_segmentation
from neuroseq.visualization.calcium_video_widget import CalciumVideoWidget

if TYPE_CHECKING:
    from neuroseq.project_workspace import ProjectWorkspace


class BiologicalNetworkViewsController(QtCore.QObject):
    def __init__(self, workspace: ProjectWorkspace) -> None:
        super().__init__(workspace)
        self.ws = workspace

    def refresh(self) -> None:
        """Show the focused biological network's segmentation and imaging."""
        if not hasattr(self.ws, "spatial_footprint_widget"):
            return
        if imaging_ops() is None:
            self.ws.last_segmentation_import = None
            self.ws.spatial_footprint_widget.set_data(None)
            self.refresh_videos()
            self.show_source()
            return
        state = imaging_ops().biological_network_state(self.ws.project)
        if state.cell_segmentation is not self.ws.last_segmentation_import:
            self.ws.last_segmentation_import = clone_segmentation(
                state.cell_segmentation
            )
            state.cell_segmentation = self.ws.last_segmentation_import
        self.ws.spatial_footprint_widget.set_data(
            imaging_ops().biological_network_state(self.ws.project).cell_segmentation
        )
        self.refresh_videos()
        self.show_source()

    def choose_biological_network_for_import(self, what: str) -> bool:
        """Point imaging imports at a biological network: the selected one; else,
        with several biological networks, the one the user picks (or a new one).
        False when the user cancelled."""
        if imaging_ops() is None:
            QtWidgets.QMessageBox.information(
                self.ws,
                "Imaging substrate unavailable",
                "Install a substrate plugin that supports biological imaging to import "
                + what
                + ".",
            )
            return False
        selected = self.ws.project.networks.get(self.ws.selection.network_id or "")
        networks = [
            n
            for n in self.ws.project.networks.values()
            if isinstance(n, KeepsImagingState)
        ]
        if selected in networks or len(networks) < 2:
            return True
        current = imaging_ops().current_network(self.ws.project)
        choice = ask_biological_network_target(
            self.ws,
            [(n.id, n.name) for n in networks],
            current.id if current is not None else None,
            what,
        )
        if choice is None:
            return False
        if choice == NEW_BIOLOGICAL_NETWORK:
            adapter = imaging_substrate()
            gui = substrate_guis().get(adapter.kind) if adapter is not None else None
            add = gui.add if gui is not None else None
            network = add(self.ws.project, self.ws) if add is not None else None
            if network is None:
                return False
            choice = network.id
        self.ws.selection.set_network_id(choice)
        imaging_ops().focus_biological_network(self.ws.project, choice)
        self.ws.update_project(self.ws.project, preserve_dynamic_input=True)
        return True

    def show_source(self) -> None:
        if not hasattr(self.ws, "spatial_footprint_widget"):
            return
        ops = imaging_ops()
        network = ops.current_network(self.ws.project) if ops is not None else None
        if network is None:
            text, tip = (
                "",
                "No biological network yet: importing a segmentation adds one.",
            )
        else:
            text = network.name
            tip = (
                f"Segmentation and imaging of the biological network '{network.name}'."
            )
        self.ws.spatial_footprint_widget.set_source(text, tip)

    def remove_video(self) -> None:
        if imaging_ops() is None:
            return
        imaging_ops().remove_calcium_video(self.ws.project)
        self.refresh_videos()

    def locate_video(self, *, path: pathlib.Path | None = None) -> None:
        """Let the user point the selected video at its files' new place, e.g.
        after opening the project on another computer."""
        if imaging_ops() is None:
            return
        video = imaging_ops().selected_calcium_video(self.ws.project)
        if video is None or not video["paths"]:
            return
        missing = [p for p in video["paths"] if not pathlib.Path(p).is_file()]
        if path is None:
            first_missing = pathlib.Path(missing[0] if missing else video["paths"][0])
            start = (
                self.ws.project.filepath.parent
                if self.ws.project.filepath is not None
                else pathlib.Path.home()
            )
            suffix = first_missing.suffix or ".tif"
            chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
                self.ws,
                f"Locate {first_missing.name}",
                str(start / first_missing.name),
                f"{first_missing.name} (*{suffix});;All files (*)",
            )
            if not chosen:
                return
            path = pathlib.Path(chosen)
        try:
            still_missing = imaging_ops().relocate_calcium_video(
                self.ws.project, video["id"], path
            )
        except ValueError as error:
            QtWidgets.QMessageBox.warning(self.ws, "Wrong imaging file", str(error))
            return
        self.refresh_videos()
        if still_missing:
            QtWidgets.QMessageBox.warning(
                self.ws,
                "Imaging files missing",
                "These files of the imaging data were not found next to the chosen "
                "one:\n" + "\n".join(str(p) for p in still_missing),
            )

    def set_channels(self, channels: int, shown_channel: int) -> None:
        if imaging_ops() is None:
            return
        imaging_ops().set_calcium_video_channels(
            self.ws.project, channels, shown_channel
        )
        for widget in self.ws.findChildren(CalciumVideoWidget):
            widget.set_channels(channels, shown_channel)

    def videos_state(self) -> tuple:
        """Which movies the project lists and which one is selected."""
        if imaging_ops() is None:
            return (), None
        return (
            tuple(
                video["id"]
                for video in imaging_ops()
                .biological_network_state(self.ws.project)
                .calcium_videos
            ),
            imaging_ops()
            .biological_network_state(self.ws.project)
            .selected_calcium_video_id,
        )

    def refresh_videos(self) -> None:
        self.ws._calcium_videos_shown = self.videos_state()
        if imaging_ops() is None:
            for widget in self.ws.findChildren(CalciumVideoWidget):
                widget.set_cell_segmentation(None)
                widget.set_stim_arrays(self.ws.project.stim_arrays)
                widget.set_video_paths([], None)
            return
        for widget in self.ws.findChildren(CalciumVideoWidget):
            widget.set_cell_segmentation(
                imaging_ops()
                .biological_network_state(self.ws.project)
                .cell_segmentation
            )
            widget.set_stim_arrays(self.ws.project.stim_arrays)
            widget.set_video_paths(
                imaging_ops().calcium_video_paths(self.ws.project),
                imaging_ops().calcium_video_fps(self.ws.project),
                recording_index=imaging_ops().calcium_recording_index(self.ws.project),
                channel=self.ws._recorded_imaging_channel(
                    imaging_ops().calcium_recording_index(self.ws.project),
                    self.ws.selected_imaging_channel(),
                ),
                channels=imaging_ops().calcium_video_channels(self.ws.project)[0],
                shown_channel=imaging_ops().calcium_video_channels(self.ws.project)[1],
            )

    def select_video(self, video_id: str | None) -> None:
        """Show a video of the focused biological network in the Imaging view."""
        if (
            imaging_ops() is None
            or video_id is None
            or video_id
            == imaging_ops()
            .biological_network_state(self.ws.project)
            .selected_calcium_video_id
        ):
            return
        # Missing files are shown in the video panel with a "Locate file…" button.
        imaging_ops().select_calcium_video(self.ws.project, video_id)
        self.refresh_videos()
        self.ws._auto_show_widget(self.ws.calcium_video_widget)
