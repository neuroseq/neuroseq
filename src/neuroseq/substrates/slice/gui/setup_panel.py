"""The Setup section of a slice network: preparation, segmentation,
imaging and delivery, all of this one field of view."""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING

from qtpy import QtWidgets

from neuroseq.devices.syscon2.slice_settings import settings_of
from neuroseq.substrates.slice.adapter import DIRECT
from neuroseq.substrates.slice.adapter import HANDOFF
from neuroseq.substrates.slice.gui.preparation_dialog import SlicePreparationDialog

if TYPE_CHECKING:
    from neuroseq.network_gui_registry import NetworkPanelContext
    from neuroseq.project import Project
    from neuroseq.substrates.slice.adapter import SliceNetwork

MODE_TEXT = {
    HANDOFF: "hand-off (write the .seq; run and record it by hand)",
    DIRECT: "direct (deliver with SysCon2 and record with ScanImage)",
}


def _group(
    title: str, parent: QtWidgets.QWidget
) -> tuple[QtWidgets.QGroupBox, QtWidgets.QFormLayout]:
    group = QtWidgets.QGroupBox(title, parent)
    form = QtWidgets.QFormLayout(group)
    form.setContentsMargins(6, 4, 6, 4)
    return group, form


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
        self.project = project
        self.context = context
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        # Preparation: the SlicePreparationDialog fields, inline.
        group, form = _group("Preparation", self)
        self.preparation_edits: dict[str, QtWidgets.QLineEdit] = {}
        for key, label in SlicePreparationDialog.FIELDS:
            edit = QtWidgets.QLineEdit(group)
            edit.editingFinished.connect(self._preparation_edited)
            self.preparation_edits[key] = edit
            form.addRow(label, edit)
        layout.addWidget(group)

        # Segmentation
        group, form = _group("Segmentation", self)
        self.lbl_segmentation = QtWidgets.QLabel(group)
        self.lbl_segmentation.setWordWrap(True)
        form.addRow(self.lbl_segmentation)
        self.btn_segment = QtWidgets.QPushButton("Segment…", group)
        self.btn_segment.setToolTip(
            "Import or run a Cellpose segmentation for this slice."
        )
        self.btn_segment.clicked.connect(lambda: context.segment())
        form.addRow(self.btn_segment)
        layout.addWidget(group)

        # Imaging
        group, form = _group("Imaging", self)
        self.videos = QtWidgets.QListWidget(group)
        self.videos.setMaximumHeight(110)
        self.videos.setToolTip("Click a recording to show it in the Imaging view.")
        self.videos.itemClicked.connect(self._video_clicked)
        form.addRow(self.videos)
        self.btn_record = QtWidgets.QPushButton("Record…", group)
        self.btn_record.setToolTip("Open the ScanImage controls to record this slice.")
        self.btn_record.clicked.connect(lambda: context.show_device("scanimage"))
        form.addRow(self.btn_record)
        layout.addWidget(group)

        # Delivery
        group, form = _group("Delivery", self)
        self.cmb_mode = QtWidgets.QComboBox(group)
        for mode in (HANDOFF, DIRECT):
            self.cmb_mode.addItem(MODE_TEXT[mode], mode)
        self.cmb_mode.activated.connect(self._mode_chosen)
        form.addRow("Mode", self.cmb_mode)
        self.lbl_power = QtWidgets.QLabel(group)
        form.addRow("Target power", self.lbl_power)
        self.lbl_luts = QtWidgets.QLabel(group)
        self.lbl_luts.setWordWrap(True)
        form.addRow("Power LUTs", self.lbl_luts)
        self.lbl_template = QtWidgets.QLabel(group)
        form.addRow("Template", self.lbl_template)
        self.lbl_folder = QtWidgets.QLabel(group)
        self.lbl_folder.setWordWrap(True)
        form.addRow("Export folder", self.lbl_folder)
        row = QtWidgets.QHBoxLayout()
        self.btn_export_settings = QtWidgets.QPushButton("Export settings…", group)
        self.btn_export_settings.clicked.connect(lambda: context.open_export_settings())
        self.btn_syscon2 = QtWidgets.QPushButton("SysCon2…", group)
        self.btn_syscon2.setToolTip("Open the SysCon2 (HOLO4D) controls.")
        self.btn_syscon2.clicked.connect(lambda: context.show_device("syscon2"))
        row.addWidget(self.btn_export_settings)
        row.addWidget(self.btn_syscon2)
        form.addRow(row)
        self.pending = QtWidgets.QListWidget(group)
        self.pending.setMaximumHeight(80)
        self.pending.setToolTip("Blocks handed off and waiting for their recording.")
        form.addRow("Pending runs", self.pending)
        layout.addWidget(group)
        self.refresh()

    # ----------------------------------------------------------------- view
    def refresh(self) -> None:
        state = self.network.slice_state
        preparation = state.preparation or {}
        for key, edit in self.preparation_edits.items():
            value = preparation.get(key, "")
            if isinstance(value, list | tuple):
                value = ", ".join(str(v) for v in value)
            edit.setText(str(value))
        cellpose = state.cell_segmentation
        if cellpose is None:
            self.lbl_segmentation.setText("No segmentation yet.")
        else:
            mapping = cellpose.stimulus_to_roi or {}
            strategy = getattr(cellpose, "mapping_strategy", "") or "—"
            self.lbl_segmentation.setText(
                f"{len(self.network.neurons())} ROI(s), {len(mapping)} mapped "
                f"neuron(s); mapping: {strategy}"
            )
        self.videos.clear()
        for video in state.calcium_videos:
            item = QtWidgets.QListWidgetItem(str(video.get("name", video["id"])))
            item.setData(256, video["id"])
            self.videos.addItem(item)
            if video["id"] == state.selected_calcium_video_id:
                self.videos.setCurrentItem(item)
        if not state.calcium_videos:
            self.videos.addItem("No recordings yet.")
        self.cmb_mode.setCurrentIndex(
            max(0, self.cmb_mode.findData(state.execution_mode))
        )
        settings = settings_of(state).export_settings
        self.lbl_power.setText(
            f"{settings.target_power_mw:g} mW" if settings is not None else "defaults"
        )
        luts = [
            f"{wavelength} nm" + (f" ({lut.description})" if lut.description else "")
            for wavelength, lut in sorted(settings_of(state).power_luts.items())
        ]
        self.lbl_luts.setText(", ".join(luts) or "none")
        self.lbl_template.setText(
            "imported" if settings_of(state).template_text else "default"
        )
        folder = state.device_folders.get("syscon_export", "")
        self.lbl_folder.setText(folder or "not chosen yet")
        self.pending.clear()
        for run in self.network.pending_runs():
            seq = pathlib.Path(str(run.get("seq_path", ""))).name
            self.pending.addItem(f"{run.get('label', run['run_id'])} ({seq})")

    # -------------------------------------------------------------- actions
    def _preparation_edited(self) -> None:
        state = self.network.slice_state
        preparation = dict(state.preparation or {})
        for key, edit in self.preparation_edits.items():
            text = edit.text().strip()
            if not text:
                preparation.pop(key, None)
            elif key == "opsins":
                preparation[key] = [p.strip() for p in text.split(",") if p.strip()]
            elif key == "div" and text.isdigit():
                preparation[key] = int(text)
            else:
                preparation[key] = text
        if preparation != state.preparation:
            state.preparation = preparation
            self.project.mark_dirty()

    def _video_clicked(self, item: QtWidgets.QListWidgetItem) -> None:
        video_id = item.data(256)
        if video_id:
            self.context.select_video(str(video_id))

    def _mode_chosen(self, index: int) -> None:
        mode = self.cmb_mode.itemData(index)
        if mode and mode != self.network.execution_mode:
            self.project.set_execution_mode(self.network.id, str(mode))
            self.context.refresh()
