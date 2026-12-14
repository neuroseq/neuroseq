"""The Setup section of a biological network: preparation, segmentation,
imaging and delivery, all of this one field of view."""

from __future__ import annotations

import pathlib
from typing import TYPE_CHECKING

from qtpy import QtWidgets

from neuroseq.calcium_traces import extraction_methods
from neuroseq.substrates.biological_network import roles
from neuroseq.substrates.biological_network.actuator import imager_of
from neuroseq.substrates.biological_network.actuator import stimulator_of
from neuroseq.substrates.biological_network.adapter import DIRECT
from neuroseq.substrates.biological_network.adapter import HANDOFF
from neuroseq.substrates.biological_network.gui.preparation_dialog import (
    PreparationDialog,
)

if TYPE_CHECKING:
    from neuroseq.network_gui_registry import NetworkPanelContext
    from neuroseq.project import Project
    from neuroseq.substrates.biological_network.adapter import BiologicalNetwork


def mode_text(network: BiologicalNetwork) -> dict[str, str]:
    """How the run modes read for this network's devices."""
    stimulator = stimulator_of(network.biological_network_state)
    imager = imager_of(network.biological_network_state)
    deliver = stimulator.short_name if stimulator is not None else "the stimulator"
    record = imager.short_name if imager is not None else "the imager"
    return {
        HANDOFF: "hand-off (write the stimulator's files; run and record by hand)",
        DIRECT: f"direct (deliver with {deliver} and record with {record})",
    }


def _group(
    title: str, parent: QtWidgets.QWidget
) -> tuple[QtWidgets.QGroupBox, QtWidgets.QFormLayout]:
    group = QtWidgets.QGroupBox(title, parent)
    form = QtWidgets.QFormLayout(group)
    form.setContentsMargins(6, 4, 6, 4)
    return group, form


class BiologicalNetworkSetupPanel(QtWidgets.QWidget):
    def __init__(
        self,
        network: BiologicalNetwork,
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

        # Preparation: the PreparationDialog fields, inline.
        group, form = _group("Preparation", self)
        self.preparation_edits: dict[str, QtWidgets.QLineEdit] = {}
        for key, label in PreparationDialog.FIELDS:
            edit = QtWidgets.QLineEdit(group)
            edit.editingFinished.connect(self._preparation_edited)
            self.preparation_edits[key] = edit
            form.addRow(label, edit)
        layout.addWidget(group)

        # Plugins: who stimulates, images, segments and extracts traces.
        group, form = _group("Plugins", self)
        #: Set when a role changed: the Network panel rebuilds this panel.
        self.needs_rebuild = False
        self.role_combos: dict[str, QtWidgets.QComboBox] = {}
        self.role_reasons: dict[str, QtWidgets.QLabel] = {}
        for role in roles.ROLES:
            combo = QtWidgets.QComboBox(group)
            combo.addItem("(none)", "")
            for plugin in roles.plugins_for(role):
                combo.addItem(plugin.display_name, plugin.kind)
            chosen = network.plugin_key(role)
            if chosen and combo.findData(chosen) < 0:
                combo.addItem(f"{chosen} (unavailable)", chosen)
            combo.setCurrentIndex(max(0, combo.findData(chosen)))
            combo.activated.connect(
                lambda index, r=role, c=combo: self._plugin_chosen(r, c.itemData(index))
            )
            reason = QtWidgets.QLabel(group)
            reason.setWordWrap(True)
            reason.setStyleSheet("color: #b03030;")
            why = network.why_unavailable(role) if chosen else None
            reason.setText(why or "")
            reason.setVisible(bool(why))
            self.role_combos[role] = combo
            self.role_reasons[role] = reason
            form.addRow(roles.ROLE_LABELS[role], combo)
            form.addRow(reason)
        layout.addWidget(group)

        # Segmentation
        group, form = _group("Segmentation", self)
        self.lbl_segmentation = QtWidgets.QLabel(group)
        self.lbl_segmentation.setWordWrap(True)
        form.addRow(self.lbl_segmentation)
        self.btn_segment = QtWidgets.QPushButton("Segment…", group)
        self.btn_segment.setToolTip(
            "Import or run a cell segmentation for this network."
        )
        self.btn_segment.clicked.connect(lambda: context.segment())
        self.btn_segment.setEnabled(network.segmenter() is not None)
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
        imager = imager_of(network.biological_network_state)
        imager_name = imager.short_name if imager is not None else "imager"
        self.btn_record.setToolTip(
            f"Open the {imager_name} controls to record this network."
        )
        self.btn_record.clicked.connect(
            lambda: context.show_device(imager.kind if imager is not None else "")
        )
        self.btn_record.setEnabled(imager is not None)
        form.addRow(self.btn_record)
        layout.addWidget(group)

        # Delivery
        group, form = _group("Delivery", self)
        self.cmb_mode = QtWidgets.QComboBox(group)
        texts = mode_text(network)
        for mode in (HANDOFF, DIRECT):
            self.cmb_mode.addItem(texts[mode], mode)
        self.cmb_mode.activated.connect(self._mode_chosen)
        form.addRow("Mode", self.cmb_mode)
        # What the stimulator reports about this network (its settings, files).
        self.summary_labels: dict[str, QtWidgets.QLabel] = {}
        stimulator = stimulator_of(network.biological_network_state)
        rows = (
            stimulator.summary(network.biological_network_state)
            if stimulator is not None
            else []
        )
        for title, _text in rows:
            label = QtWidgets.QLabel(group)
            label.setWordWrap(True)
            self.summary_labels[title] = label
            form.addRow(title, label)
        row = QtWidgets.QHBoxLayout()
        self.btn_export_settings = QtWidgets.QPushButton("Export settings…", group)
        self.btn_export_settings.clicked.connect(lambda: context.open_export_settings())
        name = stimulator.short_name if stimulator is not None else "Stimulator"
        self.btn_stimulator = QtWidgets.QPushButton(f"{name}…", group)
        self.btn_stimulator.setToolTip(f"Open the {name} controls.")
        self.btn_stimulator.clicked.connect(
            lambda: context.show_device(
                stimulator.kind if stimulator is not None else ""
            )
        )
        self.btn_export_settings.setEnabled(stimulator is not None)
        self.btn_stimulator.setEnabled(stimulator is not None)
        row.addWidget(self.btn_export_settings)
        row.addWidget(self.btn_stimulator)
        form.addRow(row)
        # How direct runs record each block (routines measure these readouts).
        self.spn_tail_s = QtWidgets.QDoubleSpinBox(group)
        self.spn_tail_s.setRange(0.0, 600.0)
        self.spn_tail_s.setDecimals(1)
        self.spn_tail_s.setSuffix(" s")
        self.spn_tail_s.setToolTip(
            "How long the imager keeps recording after a direct block, so the "
            "calcium response of its last pulses is captured."
        )
        self.cmb_extraction = QtWidgets.QComboBox(group)
        # The network's own trace extractor, or the plain ROI average.
        for method, label in extraction_methods([network.trace_extractor()]).items():
            self.cmb_extraction.addItem(label, method)
        self.cmb_extraction.setToolTip(
            "How the ΔF/F traces of a recorded block are extracted from its movie."
        )
        self.spn_spike_threshold = QtWidgets.QDoubleSpinBox(group)
        self.spn_spike_threshold.setRange(0.001, 100.0)
        self.spn_spike_threshold.setDecimals(3)
        self.spn_spike_threshold.setSingleStep(0.05)
        self.spn_spike_threshold.setSuffix(" ΔF/F")
        self.spn_spike_threshold.setToolTip(
            "Threshold of the spikes deconvolved from each block's ΔF/F."
        )
        self.chk_remove_artefact = QtWidgets.QCheckBox(
            "Remove the stimulation artefact", group
        )
        for signal in (
            self.spn_tail_s.editingFinished,
            self.cmb_extraction.activated,
            self.spn_spike_threshold.editingFinished,
            self.chk_remove_artefact.toggled,
        ):
            signal.connect(self._direct_options_edited)
        form.addRow("Record after block", self.spn_tail_s)
        form.addRow("Trace extraction", self.cmb_extraction)
        form.addRow("Spike threshold", self.spn_spike_threshold)
        form.addRow(self.chk_remove_artefact)
        self.pending = QtWidgets.QListWidget(group)
        self.pending.setMaximumHeight(80)
        self.pending.setToolTip("Blocks handed off and waiting for their recording.")
        form.addRow("Pending runs", self.pending)
        layout.addWidget(group)
        self.refresh()

    # ----------------------------------------------------------------- view
    def refresh(self) -> None:
        state = self.network.biological_network_state
        preparation = state.preparation or {}
        for key, edit in self.preparation_edits.items():
            value = preparation.get(key, "")
            if isinstance(value, list | tuple):
                value = ", ".join(str(v) for v in value)
            edit.setText(str(value))
        cells = state.cell_segmentation
        if cells is None:
            self.lbl_segmentation.setText("No segmentation yet.")
        else:
            mapping = cells.stimulus_to_roi or {}
            strategy = getattr(cells, "mapping_strategy", "") or "—"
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
        options = self.network.direct_options()
        for widget in (
            self.spn_tail_s,
            self.cmb_extraction,
            self.spn_spike_threshold,
            self.chk_remove_artefact,
        ):
            widget.blockSignals(True)
        self.spn_tail_s.setValue(float(options["tail_s"]))
        index = self.cmb_extraction.findData(options["extraction"])
        self.cmb_extraction.setCurrentIndex(max(0, index))
        self.spn_spike_threshold.setValue(float(options["spike_threshold"]))
        self.chk_remove_artefact.setChecked(bool(options["remove_artefact"]))
        for widget in (
            self.spn_tail_s,
            self.cmb_extraction,
            self.spn_spike_threshold,
            self.chk_remove_artefact,
        ):
            widget.blockSignals(False)
        stimulator = stimulator_of(state)
        for title, text in stimulator.summary(state) if stimulator is not None else ():
            if title in self.summary_labels:
                self.summary_labels[title].setText(text)
        self.pending.clear()
        for run in self.network.pending_runs():
            handed = pathlib.Path(str(run.get("seq_path", ""))).name
            self.pending.addItem(f"{run.get('label', run['run_id'])} ({handed})")

    # -------------------------------------------------------------- actions
    def _preparation_edited(self) -> None:
        state = self.network.biological_network_state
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

    def _direct_options_edited(self, *_args: object) -> None:
        """The recording options of direct runs, kept with the network."""
        edited = {
            "tail_s": float(self.spn_tail_s.value()),
            "extraction": str(self.cmb_extraction.currentData()),
            "spike_threshold": float(self.spn_spike_threshold.value()),
            "remove_artefact": bool(self.chk_remove_artefact.isChecked()),
        }
        options = dict(self.network.biological_network_state.direct_options)
        if all(options.get(key) == value for key, value in edited.items()):
            return
        options.update(edited)
        self.network.biological_network_state.direct_options = options
        self.project.mark_dirty()

    def _video_clicked(self, item: QtWidgets.QListWidgetItem) -> None:
        video_id = item.data(256)
        if video_id:
            self.context.select_video(str(video_id))

    def _plugin_chosen(self, role: str, key: str) -> None:
        if key != self.network.plugin_key(role):
            self.project.set_network_plugin(self.network.id, role, str(key))
            self.needs_rebuild = True
            self.context.refresh()

    def _mode_chosen(self, index: int) -> None:
        mode = self.cmb_mode.itemData(index)
        if mode and mode != self.network.execution_mode:
            self.project.set_execution_mode(self.network.id, str(mode))
            self.context.refresh()
