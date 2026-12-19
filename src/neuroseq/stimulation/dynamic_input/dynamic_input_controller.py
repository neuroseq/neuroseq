from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import Literal

from qtpy import QtCore

from neuroseq.dynamic_input_plugins import DynamicInputDesigner
from neuroseq.dynamic_input_plugins import discover_dynamic_input_designers
from neuroseq.stimulation.dynamic_input.dynamic_input_routine import DynamicInputDialog
from neuroseq.stimulation.dynamic_input.rheobase_dialog import RheobaseDialog
from neuroseq.stimulation.dynamic_input.routine_overview_dialog import (
    RoutineSelectorDialog,
)
from neuroseq.stimulation.dynamic_input.stdp_synaptic_tuning_dialog import (
    StdpSynapticTuningDialog,
)
from neuroseq.stimulation.dynamic_input.stdp_window_dialog import StdpWindowDialog

if TYPE_CHECKING:
    from neuroseq.project import Project
    from neuroseq.stimulation.stim_editor import StimEditor


class DynamicInputController(QtCore.QObject):
    """Own dynamic-input routines, using the editor as an editing service."""

    #: A routine dialog's "change…": show the active-network picker.
    change_network_requested = QtCore.Signal()
    #: A routine started or every routine ended (the active network is locked).
    routine_running_changed = QtCore.Signal(bool)

    # Dynamic-input routines offered when the user opens the designer.
    STDP_SYNAPTIC_TUNING_ROUTINE = "STDP synaptic tuning"
    RHEOBASE_ROUTINE = "Minimal input for spiking (rheobase)"
    STDP_WINDOW_ROUTINE = "STDP timing window (LTP/LTD vs Δt)"
    DYNAMIC_INPUT_ROUTINES = (
        STDP_SYNAPTIC_TUNING_ROUTINE,
        RHEOBASE_ROUTINE,
        STDP_WINDOW_ROUTINE,
    )
    #: Preselected when the designer opens.
    DEFAULT_ROUTINE = RHEOBASE_ROUTINE

    def __init__(
        self, editor: StimEditor, parent: QtCore.QObject | None = None
    ) -> None:
        super().__init__(parent)
        self.editor = editor
        self._stdp_synaptic_tuning_dialog: StdpSynapticTuningDialog | None = None
        self._rheobase_dialog: RheobaseDialog | None = None
        self._stdp_window_dialog: StdpWindowDialog | None = None
        self._routine_selector_dialog: RoutineSelectorDialog | None = None
        self._dynamic_input_theme = "light"
        #: Routine dialogs with a run in progress; the editor stays locked
        #: (array selection, undo/redo) while any is running.
        self._running_dialogs: set[QtCore.QObject] = set()
        self._plugin_designers: dict[str, DynamicInputDesigner] = {}
        self._plugin_dialogs: dict[str, Any] = {}

    def open_dynamic_input_designer(self) -> None:
        if self.editor.current_stim_modifier is None or self.editor.project is None:
            return
        # A single selector window shows the routine dropdown with an always-on
        # preview (goal, parameters, sample plot) beneath it; the real routine
        # dialog opens only when the user clicks Continue.
        self._discover_designers()
        dialog = RoutineSelectorDialog(
            [*self.DYNAMIC_INPUT_ROUTINES, *self._plugin_designers],
            self._dynamic_input_theme,
            default=self.DEFAULT_ROUTINE,
            overviews={name: d.overview for name, d in self._plugin_designers.items()},
        )
        dialog.routine_chosen.connect(self._open_routine_dialog_for)
        dialog.finished.connect(lambda _result: self._forget_routine_selector(dialog))
        dialog.finished.connect(dialog.deleteLater)
        self._routine_selector_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _forget_routine_selector(self, dialog: RoutineSelectorDialog) -> None:
        # The selector deletes itself once closed; drop the reference so
        # discard_dynamic_input_dialogs does not close a deleted C++ object.
        if self._routine_selector_dialog is dialog:
            self._routine_selector_dialog = None

    def _open_routine_dialog_for(self, routine: str) -> None:
        if routine == self.STDP_SYNAPTIC_TUNING_ROUTINE:
            self._show_routine_dialog(
                "_stdp_synaptic_tuning_dialog", StdpSynapticTuningDialog
            )
        elif routine == self.RHEOBASE_ROUTINE:
            self._show_routine_dialog("_rheobase_dialog", RheobaseDialog)
        elif routine == self.STDP_WINDOW_ROUTINE:
            self._show_routine_dialog("_stdp_window_dialog", StdpWindowDialog)
        else:
            self._discover_designers()
            designer = self._plugin_designers.get(routine)
            if designer is None:
                return
            dialog = self._plugin_dialogs.get(designer.id)
            if dialog is None:
                dialog = designer.create_dialog(self.editor, None)
                dialog.change_network_requested.connect(self.change_network_requested)
                dialog.running_changed.connect(
                    lambda running, d=dialog: self._routine_running_changed(d, running)
                )
                self._plugin_dialogs[designer.id] = dialog
            dialog.apply_theme(self._dynamic_input_theme)
            dialog.refresh()
            dialog.show()
            dialog.raise_()
            dialog.activateWindow()

    def _discover_designers(self) -> None:
        self._plugin_designers = {
            d.label: d
            for d in discover_dynamic_input_designers()
            if d.label not in self.DYNAMIC_INPUT_ROUTINES
        }

    def open_plugin_designer(self, designer_id: str) -> None:
        """Open a discovered designer by stable id (e.g. a plugin shortcut)."""
        self._discover_designers()
        for label, designer in self._plugin_designers.items():
            if designer.id == designer_id:
                self._open_routine_dialog_for(label)
                return
        raise ValueError(f"Dynamic input designer '{designer_id}' is unavailable.")

    def _show_routine_dialog(
        self,
        attr_name: Literal[
            "_stdp_synaptic_tuning_dialog", "_rheobase_dialog", "_stdp_window_dialog"
        ],
        cls: type[StdpSynapticTuningDialog]
        | type[RheobaseDialog]
        | type[StdpWindowDialog],
    ) -> None:
        dialog = getattr(self, attr_name)
        if dialog is None:
            # No Qt parent: a parent sets WM_TRANSIENT_FOR to the main
            # window, and on X11/KWin the routine dialog and its own two
            # popups (also parentless - see StimHeatmapWindow's
            # construction in stdp_synaptic_tuning_dialog.py) would then all
            # share one owner. KWin can treat that whole chain as a single
            # "raise group" tied to the app's own foreground status, so
            # none of them can be individually brought to the front of the
            # others by clicking - not even this one.
            dialog = cls(self.editor, None)
            dialog.change_network_requested.connect(self.change_network_requested)
            dialog.running_changed.connect(
                lambda running, d=dialog: self._routine_running_changed(d, running)
            )
            setattr(self, attr_name, dialog)
        dialog.apply_theme(self._dynamic_input_theme)
        dialog.refresh()
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _routine_running_changed(self, dialog: QtCore.QObject, running: bool) -> None:
        was_locked = bool(self._running_dialogs)
        if running:
            self._running_dialogs.add(dialog)
        else:
            self._running_dialogs.discard(dialog)
        if bool(self._running_dialogs) != was_locked:
            self.editor.set_routine_running(bool(self._running_dialogs))
            self.routine_running_changed.emit(bool(self._running_dialogs))

    def update_project(self, project: Project) -> None:
        """Keep the routine dialogs unless ``project`` replaces the editor's.

        Call before the stim editor switches to ``project``: discarding a
        running routine trims the array it ran in, which must be the old
        project's, not the new one's. Rebuilding views of the same project
        (data deleted or imported, model edited) keeps a running routine.
        """
        if project is not self.editor.project:
            self.discard_dynamic_input_dialogs()

    def discard_dynamic_input_dialogs(self) -> None:
        """Drop any cached Design dynamic input dialogs.

        Called when the project is replaced so the designer does not carry a
        previous run's state (plots, log, history) into a new project. Dialogs
        are rebuilt fresh the next time they are opened.
        """
        for dialog in self._plugin_dialogs.values():
            dialog.dispose()
            dialog.close()
            dialog.deleteLater()
        self._plugin_dialogs.clear()
        for attr_name in (
            "_stdp_synaptic_tuning_dialog",
            "_rheobase_dialog",
            "_stdp_window_dialog",
            "_routine_selector_dialog",
        ):
            dialog = getattr(self, attr_name)
            if dialog is not None:
                # Release a SysCon2 block still in flight for this routine.
                dispose = getattr(dialog, "dispose", None)
                if dispose is not None:
                    dispose()
                dialog.close()
                dialog.deleteLater()
                setattr(self, attr_name, None)
        if self._running_dialogs:
            self._running_dialogs.clear()
            self.editor.set_routine_running(False)

    def apply_dynamic_input_theme(self, theme: str) -> None:
        self._dynamic_input_theme = theme
        for dialog in self._dynamic_input_dialogs():
            dialog.apply_theme(theme)

    def _dynamic_input_dialogs(
        self,
    ) -> list[DynamicInputDialog]:
        return [
            dialog
            for dialog in (
                self._stdp_synaptic_tuning_dialog,
                self._rheobase_dialog,
                self._stdp_window_dialog,
                *self._plugin_dialogs.values(),
            )
            if dialog is not None
        ]

    def refresh(self) -> None:
        for dialog in self._dynamic_input_dialogs():
            dialog.refresh()
