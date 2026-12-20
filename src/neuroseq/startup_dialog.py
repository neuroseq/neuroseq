from __future__ import annotations

import os
import pathlib
import random
import shutil
import tempfile
from typing import TYPE_CHECKING

from qtpy import QtCore
from qtpy import QtGui
from qtpy import QtWidgets
from qtpy.compat import getopenfilename

from neuroseq import console_art
from neuroseq.gui_settings import GuiSettings

if TYPE_CHECKING:
    from neuroseq.project import Project

BLANK_STIM_DURATION_SECONDS = 5.0
# Matches the neuron count "Create input array" (StimEditor) starts from.
BLANK_STIM_NEURONS = 10


def start_with() -> list[tuple[str, str]]:
    """ "New project with…": (kind, "…a biological network") for each
    substrate whose GUI offers it (``SubstrateGui.start_label``)."""
    from neuroseq.network_gui_registry import addable_substrate_guis

    return [
        (kind, f"…{gui.start_label}")
        for kind, gui in addable_substrate_guis().items()
        if gui.start_label
    ]


def new_project_with(kind: str, parent: QtWidgets.QWidget) -> Project | None:
    """A blank project with one network of ``kind`` (asking what that kind
    needs); None when the user cancelled."""
    from neuroseq.network_gui_registry import substrate_guis

    project = new_blank_project(with_default_networks=False)
    add = substrate_guis()[kind].add
    if add is None or add(project, parent) is None:
        return None
    project.dirty = False
    return project


def new_blank_project(with_default_networks: bool = True) -> Project:
    """An empty project holding a blank (all-zero) 5 s input array, so
    there is something to draw on right away instead of an empty plot that
    first needs "Design static/dynamic input" followed by "Clear" (#584).
    It starts with the networks of substrates that ask for it
    (``in_new_projects``: an empty simulator model); without
    ``with_default_networks`` it has none (one of another kind is added
    next)."""
    import numpy as np

    from neuroseq.core.substrates import substrates
    from neuroseq.project import Project
    from neuroseq.stimulation.stim import StimArray
    from neuroseq.stimulation.stim import StimType
    from neuroseq.stimulation.stim_timing import DEFAULT_STIM_DT_SECONDS
    from neuroseq.stimulation.stim_timing import seconds_to_samples_ceil

    project = Project()
    for adapter in substrates() if with_default_networks else ():
        if adapter.in_new_projects:
            project.new_network(adapter.kind)
    project.add_stim_array(
        StimArray(
            "stimulus",
            StimType.Excitation,
            np.zeros(
                (
                    seconds_to_samples_ceil(
                        BLANK_STIM_DURATION_SECONDS, DEFAULT_STIM_DT_SECONDS
                    ),
                    BLANK_STIM_NEURONS,
                )
            ),
            "nS",
            DEFAULT_STIM_DT_SECONDS,
        )
    )
    # add_stim_array marks dirty as a side effect; a fresh project that
    # hasn't been touched yet shouldn't prompt to save on close.
    project.dirty = False
    return project


_BRAIN_ICON_HEIGHT = 48


class StartupDialog(QtWidgets.QDialog):
    """Shown once at app launch (when no project file was given on the
    command line) so the user picks how to start: a blank project,
    a project of a selected substrate kind, an existing file, or a template."""

    def __init__(
        self,
        settings: GuiSettings,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Welcome to NeuroSeq")
        self.settings = settings
        # The dialog's outcome: either a ready-to-use Project (New /
        # Quick load), or a file path for the caller to load (Load / Recent).
        # Exactly one of these is set once the dialog is accepted.
        self.chosen_project: Project | None = None
        self.chosen_filename: str | None = None

        layout = QtWidgets.QVBoxLayout(self)

        title_row = QtWidgets.QHBoxLayout()
        title_row.addWidget(self._brain_icon(mirrored=True))
        title = QtWidgets.QLabel("<h2>Welcome to NeuroSeq</h2>")
        title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        title_row.addWidget(title, stretch=1)
        title_row.addWidget(self._brain_icon(mirrored=False))
        layout.addLayout(title_row)

        self.btn_new = QtWidgets.QPushButton("New Project")
        self.btn_new.clicked.connect(self._choose_new)
        # "New project with…" a network of another kind.
        self.new_with_menu = QtWidgets.QMenu(self)
        for kind, label in start_with():
            action = self.new_with_menu.addAction(label)
            assert action is not None
            action.triggered.connect(lambda _c=False, k=kind: self._choose_new_with(k))
        self.btn_new.setToolTip("A new project with an empty simulator model")
        self.btn_new_with = QtWidgets.QPushButton("New project with…")
        self.btn_new_with.setToolTip(
            "A new project starting with another kind of network"
        )
        self.btn_new_with.setMenu(self.new_with_menu)
        layout.addWidget(self.btn_new)
        layout.addWidget(self.btn_new_with)

        self.btn_load = QtWidgets.QPushButton("Load Project…")
        self.btn_load.clicked.connect(self._choose_load)
        layout.addWidget(self.btn_load)

        template = settings.quick_load_template
        self.btn_quick_load = QtWidgets.QPushButton("Quick Load from Template")
        self.btn_quick_load.clicked.connect(self._choose_quick_load)
        self.btn_quick_load.setEnabled(
            bool(template and pathlib.Path(template).is_file())
        )
        if template:
            self.btn_quick_load.setToolTip(template)
        layout.addWidget(self.btn_quick_load)

        self.btn_set_quick_load = QtWidgets.QPushButton("Set Quick Load")
        self.btn_set_quick_load.clicked.connect(self._choose_quick_load_template)
        layout.addWidget(self.btn_set_quick_load)

        # Stale entries (moved/deleted files) are simply dropped here rather
        # than pruned from settings, so a file that reappears later (e.g. a
        # remounted drive) still shows back up without extra bookkeeping.
        self.recent_paths = [
            path for path in settings.recent_projects if pathlib.Path(path).exists()
        ]
        if self.recent_paths:
            layout.addWidget(QtWidgets.QLabel("Recent Projects:"))
            self.recent_list = QtWidgets.QListWidget()
            self.recent_list.setMaximumHeight(120)
            for path in self.recent_paths:
                item = QtWidgets.QListWidgetItem(pathlib.Path(path).name)
                item.setToolTip(path)
                item.setData(QtCore.Qt.ItemDataRole.UserRole, path)
                self.recent_list.addItem(item)
            self.recent_list.itemDoubleClicked.connect(self._choose_recent)
            layout.addWidget(self.recent_list)

    def _brain_icon(self, mirrored: bool) -> QtWidgets.QLabel:
        """A small randomly-retinted brain (see console_widget.py for the
        console's own), flanking the title - mirrored on one side so the
        pair faces inward, toward the title, instead of both facing the
        same way."""
        image = QtGui.QImage()
        image.loadFromData(
            console_art.tinted_brain_image_bytes(
                random.Random(), console_art.startup_brain_image_path()
            )
        )
        if mirrored:
            image = image.mirrored(True, False)
        pixmap = QtGui.QPixmap.fromImage(image).scaledToHeight(
            _BRAIN_ICON_HEIGHT, QtCore.Qt.TransformationMode.SmoothTransformation
        )
        label = QtWidgets.QLabel(self)
        label.setPixmap(pixmap)
        return label

    def _choose_load(self) -> None:
        filename, _ = getopenfilename(
            self,
            "load project",
            "project.nseq",
            "neuroseq project (*.nseq)",
        )
        if filename:
            self.chosen_filename = filename
            self.accept()

    def _choose_new(self) -> None:
        self.chosen_project = new_blank_project()
        self.accept()

    def _choose_new_with(self, kind: str) -> None:
        project = new_project_with(kind, self)
        if project is not None:
            self.chosen_project = project
            self.accept()

    def _choose_recent(self, item: QtWidgets.QListWidgetItem) -> None:
        self.chosen_filename = item.data(QtCore.Qt.ItemDataRole.UserRole)
        self.accept()

    def _choose_quick_load_template(self) -> None:
        filename, _ = getopenfilename(
            self,
            "choose quick-load template",
            "template.nseq",
            "neuroseq project (*.nseq)",
        )
        if not filename:
            return
        path = pathlib.Path(filename).resolve()
        self.settings.quick_load_template = str(path)
        self.btn_quick_load.setEnabled(path.is_file())
        self.btn_quick_load.setToolTip(str(path))

    def _choose_quick_load(self) -> None:
        template = pathlib.Path(self.settings.quick_load_template)
        if not template.is_file():
            QtWidgets.QMessageBox.warning(
                self,
                "Template unavailable",
                "The quick-load template no longer exists. Choose it again with "
                '"Set Quick Load".',
            )
            self.btn_quick_load.setEnabled(False)
            return

        from neuroseq.project import Project

        fd, copy_name = tempfile.mkstemp(
            prefix=f".{template.stem}-copy-", suffix=".nseq"
        )
        os.close(fd)
        pathlib.Path(copy_name).unlink()
        try:
            shutil.copy2(template, copy_name)
            project = Project(copy_name)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                "Could not open template",
                f"The quick-load template could not be opened:\n{exc}",
            )
            return
        finally:
            pathlib.Path(copy_name).unlink(missing_ok=True)
        project.filepath = None
        project.dirty = False
        self.chosen_project = project
        self.accept()
