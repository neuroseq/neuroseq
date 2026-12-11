from __future__ import annotations

from qtpy import QtWidgets

from neuroseq.data import Data
from neuroseq.data import Experiment
from neuroseq.data import SpikeData
from neuroseq.data import SynapseData
from neuroseq.data import TraceData
from neuroseq.data_names import group_name_problem
from neuroseq.project import Project


def describe_data(data: Data) -> str:
    if isinstance(data, TraceData):
        return f"Trace data '{data.name}': {data.traces.shape[0]} neurons, {data.traces.shape[1]} timestamps"
    elif isinstance(data, SpikeData):
        return f"Spike data '{data.name}': {len(data.spike_indices)} spikes"
    elif isinstance(data, SynapseData):
        return f"Synapse data '{data.name}': {data.values.shape[0]}x{data.values.shape[1]} synapses, {data.values.shape[2]} timestamps"
    return ""


def describe_experiment(experiment: Experiment) -> str:
    description = f"Importing {experiment.duration}s of experimental data:\n\n"
    for datum in experiment.data:
        description += f"  - {describe_data(datum)}\n"
    return description


#: cmb_network data of "New recorded network…".
NEW_RECORDED_NETWORK = "__new_recorded__"


class AddExperimentDataDialog(QtWidgets.QDialog):
    """A dialog that allows the user to import data, either as a new Experiment or appended to an existing one."""

    def __init__(
        self,
        experiment: Experiment,
        project: Project,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.project = project
        self.existing_experiments = list(project.experiments.values())

        self.experiment = experiment
        self.append_to_experiment = False
        self.append_experiment_name: str = ""
        self.offset: float = 0.0

        self.setWindowTitle("Import data")
        self.setModal(True)

        self.layout = QtWidgets.QVBoxLayout()
        self.setLayout(self.layout)

        self.lbl_description = QtWidgets.QLabel(describe_experiment(self.experiment))
        self.layout.addWidget(self.lbl_description)

        self.rad_new = QtWidgets.QRadioButton("Create new experiment")
        self.layout.addWidget(self.rad_new)
        self.rad_append = QtWidgets.QRadioButton("Apply to existing experiment")
        self.layout.addWidget(self.rad_append)
        self.rad_new.setChecked(True)

        self.new_box = QtWidgets.QWidget()
        layout_new_box = QtWidgets.QVBoxLayout(self.new_box)
        layout_new_box.addWidget(QtWidgets.QLabel("Experiment name:"))
        self.txt_new_name = QtWidgets.QLineEdit()
        layout_new_box.addWidget(self.txt_new_name)
        self.layout.addWidget(self.new_box)
        self.txt_new_name.setText(self.experiment.name)

        self.append_box = QtWidgets.QWidget()
        layout_append_box = QtWidgets.QVBoxLayout(self.append_box)
        layout_append_box.addWidget(QtWidgets.QLabel("Existing experiment:"))
        self.cmb_experiments = QtWidgets.QComboBox()
        self.cmb_experiments.addItems(
            [experiment.name for experiment in self.existing_experiments]
        )
        layout_append_box.addWidget(self.cmb_experiments)
        layout_append_box.addWidget(QtWidgets.QLabel("Timepoint to insert data:"))
        self.cmb_offset = QtWidgets.QComboBox()
        layout_append_box.addWidget(self.cmb_offset)
        self.layout.addWidget(self.append_box)
        self.append_box.setVisible(False)

        # Which network the data came from (refactor phase 12).
        network_row = QtWidgets.QHBoxLayout()
        network_row.addWidget(QtWidgets.QLabel("Recorded from network:"))
        self.cmb_network = QtWidgets.QComboBox()
        self.cmb_network.addItem("None", None)
        for network in getattr(project, "networks", {}).values():
            self.cmb_network.addItem(
                f"{network.name} ({network.substrate})", network.id
            )
        self.cmb_network.addItem("New recorded network…", NEW_RECORDED_NETWORK)
        self.cmb_network.setToolTip(
            "The network this data comes from: a biological network imaged in this project, "
            "or a new 'recorded' network for data NeuroSeq did not control."
        )
        network_row.addWidget(self.cmb_network)
        self.layout.addLayout(network_row)

        self.lbl_error = QtWidgets.QLabel("")
        self.lbl_error.setStyleSheet("color: red")
        self.layout.addWidget(self.lbl_error)

        self.layout.addStretch()

        button_layout = QtWidgets.QHBoxLayout()
        self.save_button = QtWidgets.QPushButton("Import")
        self.cancel_button = QtWidgets.QPushButton("Cancel")
        button_layout.addWidget(self.save_button)
        button_layout.addWidget(self.cancel_button)
        self.layout.addLayout(button_layout)

        if not self.existing_experiments:
            self.rad_append.setEnabled(False)

        self.rad_new.toggled.connect(self.rad_new_append_toggled)
        self.txt_new_name.textEdited.connect(self.new_name_text_edited)
        self.cmb_experiments.currentIndexChanged.connect(
            self.cmb_experiments_index_changed
        )
        self.cmb_offset.currentIndexChanged.connect(self.cmb_offset_index_changed)
        self.save_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        self._apply_default_selection()
        self.resize(800, 600)

    @property
    def network_choice(self) -> str | None:
        """A network id, NEW_RECORDED_NETWORK, or None."""
        data = self.cmb_network.currentData()
        return str(data) if data else None

    def _apply_default_selection(self) -> None:
        if not self.existing_experiments:
            self.rad_new.setChecked(True)
            self.cmb_experiments_index_changed(0)
            self.new_name_text_edited(self.txt_new_name.text())
            return

        matching_index = next(
            (
                i
                for i, experiment in enumerate(self.existing_experiments)
                if experiment.name == self.experiment.name
            ),
            -1,
        )
        if matching_index >= 0:
            self.rad_append.setChecked(True)
            self.cmb_experiments.setCurrentIndex(matching_index)
            self.cmb_experiments_index_changed(matching_index)
        else:
            self.rad_new.setChecked(True)
            self.cmb_experiments_index_changed(0)
        self.new_name_text_edited(self.txt_new_name.text())

    def rad_new_append_toggled(self):
        self.append_to_experiment = self.rad_append.isChecked()
        self.new_box.setVisible(not self.append_to_experiment)
        self.txt_new_name.setEnabled(not self.append_to_experiment)
        self.append_box.setVisible(self.append_to_experiment)
        self.cmb_experiments.setEnabled(self.append_to_experiment)
        self.cmb_offset.setEnabled(self.append_to_experiment)
        if self.append_to_experiment:
            self.cmb_experiments_index_changed(self.cmb_experiments.currentIndex())
            self._refresh_append_error()
        else:
            self.new_name_text_edited(self.txt_new_name.text())

    def cmb_offset_index_changed(self, index: int) -> None:
        if index < 0:
            self.offset = 0.0
            return
        experiment_index = self.cmb_experiments.currentIndex()
        if experiment_index < 0 or experiment_index >= len(self.existing_experiments):
            self.offset = 0.0
            return
        self.offset = self.existing_experiments[experiment_index].timepoints[index]
        self._refresh_append_error()

    def cmb_experiments_index_changed(self, index: int) -> None:
        self.cmb_offset.clear()
        if index < 0 or index >= len(self.existing_experiments):
            return
        self.append_experiment_name = self.existing_experiments[index].name
        timepoints = list(self.existing_experiments[index].timepoints)
        option_labels = []
        for i, timepoint in enumerate(timepoints):
            label = f"{timepoint * 1000:.5g} ms"
            if i == len(timepoints) - 1:
                label = f"{label} (Append)"
            else:
                label = f"{label} ({self._insert_mode_label(index, timepoint)})"
            option_labels.append(label)
        self.cmb_offset.addItems(option_labels)
        # if there is only start/end, default to start; otherwise default to append
        if self.cmb_offset.count() > 0:
            default_offset_index = 0 if len(timepoints) <= 2 else len(timepoints) - 1
            self.cmb_offset.setCurrentIndex(default_offset_index)
        # check if appending this data to the selected experiment is valid
        self._refresh_append_error()

    def new_name_text_edited(self, text: str) -> None:
        self.experiment.name = text
        if self.rad_append.isChecked():
            return  # appending: the append check decides (_refresh_append_error)
        # The same rules as renaming a group (no '::', not empty, unused).
        problem = group_name_problem(text, (e.name for e in self.existing_experiments))
        self.lbl_error.setText(problem)
        self.save_button.setEnabled(not problem)

    def _insert_mode_label(self, experiment_index: int, offset: float) -> str:
        if experiment_index < 0 or experiment_index >= len(self.existing_experiments):
            return "partially replace + insert"
        existing_experiment = self.existing_experiments[experiment_index]
        if offset >= existing_experiment.duration:
            return "Append"

        has_overlap = False
        has_new_only = False

        for new_datum in self.experiment.data:
            existing_datum = next(
                (
                    datum
                    for datum in existing_experiment.data
                    if datum.name == new_datum.name and type(datum) is type(new_datum)
                ),
                None,
            )
            if existing_datum is None:
                continue
            if isinstance(existing_datum, TraceData) and isinstance(
                new_datum, TraceData
            ):
                existing_ids = set(map(int, existing_datum.indices))
                new_ids = set(map(int, new_datum.indices))
            elif isinstance(existing_datum, SpikeData) and isinstance(
                new_datum, SpikeData
            ):
                existing_ids = set(map(int, existing_datum.spike_indices))
                new_ids = set(map(int, new_datum.spike_indices))
            elif isinstance(existing_datum, SynapseData) and isinstance(
                new_datum, SynapseData
            ):
                return "overwrite"
            else:
                continue
            if existing_ids & new_ids:
                has_overlap = True
            if new_ids - existing_ids:
                has_new_only = True

        if has_overlap and has_new_only:
            return "partially replace + insert"
        if has_overlap:
            return "overwrite"
        return "insert alongside existing data"

    def _refresh_append_error(self) -> None:
        error = self.project.issues_with_appending_experimental_data(
            self.append_experiment_name,
            self.experiment.data,
        )
        self.lbl_error.setText(error)
        self.save_button.setEnabled(error == "")
