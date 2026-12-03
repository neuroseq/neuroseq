"""Shared prompts for dynamic-input routines."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtWidgets

if TYPE_CHECKING:
    from neuroseq.stimulation.stim_editor import StimEditor


def routine_start_blocked(editor: StimEditor) -> str | None:
    """Why a routine cannot start now, or None.

    Only one routine may run at a time: each writes its blocks into the
    locked input array, so two would overwrite each other's blocks and share
    one simulation's finished/failed notifications.
    """
    if not editor.routine_running:
        return None
    name = editor.routine_stim_name or "the input array"
    return (
        f"Another dynamic input routine is running on '{name}'. Stop it "
        "before starting this one."
    )


def confirm_start_routine(
    dialog: QtWidgets.QWidget, editor: StimEditor, *, offer_new: bool = False
) -> str:
    """Ask how to start a dynamic-input routine, shared by all three routine
    dialogs' Start handlers.

    A stim array with no stimuli at all needs no prompt - just start. When
    it already holds stimuli (including from a previous run of this or
    another routine), ask whether to clear it and start from the
    beginning, or continue appending after the last existing stimulus -
    which keeps a previous run's progress. "Continue" only trims any
    unsimulated tail first (a manually drawn pattern, or a routine stopped
    mid-run), same as reset_stim_array() - it never touches simulated
    content. With ``offer_new``, a third choice starts the run in new input
    and data arrays, keeping the previous run's. Returns "clear", "continue",
    "new" (only with ``offer_new``) or "cancel".
    """
    if editor.current_stim_modifier is None:
        return "continue"
    if not editor.current_stim_array_has_any_data():
        return "continue"
    name = editor.current_stim_modifier.stim_array.name
    # Parented to whichever top-level window is actually active, not to
    # `dialog` - see clear_stim_array()'s docstring for why: the routine
    # dialogs are created without a Qt parent (_show_routine_dialog), so a
    # box that is not explicitly raised/activated can end up shown behind
    # them, and this box is now shown far more often than the old
    # unsimulated-tail-only check it replaced (every routine start on an
    # array that already has any content, not just a rare edge case) - a
    # modal QMessageBox stuck behind another window blocks the whole
    # application with no visible way to dismiss it.
    box = QtWidgets.QMessageBox(QtWidgets.QApplication.activeWindow() or dialog)
    box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
    box.setWindowTitle("Existing input")
    box.setText(f"'{name}' already contains input.")
    box.setInformativeText(
        "Clear the array and start from the beginning, continue after the "
        "last existing input (keeping progress from a previous run), "
        + (
            "start in a new input array with new trace and spike data (keeping "
            "the previous run's), "
            if offer_new
            else ""
        )
        + "or cancel."
    )
    clear_button = box.addButton(
        "Clear and start over", QtWidgets.QMessageBox.ButtonRole.DestructiveRole
    )
    continue_button = box.addButton(
        "Continue after last input", QtWidgets.QMessageBox.ButtonRole.AcceptRole
    )
    new_button = (
        box.addButton(
            "Start in new arrays", QtWidgets.QMessageBox.ButtonRole.AcceptRole
        )
        if offer_new
        else None
    )
    cancel_button = box.addButton(QtWidgets.QMessageBox.StandardButton.Cancel)
    box.setDefaultButton(cancel_button)
    box.show()
    box.raise_()
    box.activateWindow()
    box.exec()
    clicked = box.clickedButton()
    if clicked is clear_button:
        return "clear"
    if clicked is continue_button:
        return "continue"
    if new_button is not None and clicked is new_button:
        return "new"
    return "cancel"


def routine_start_sample(editor: StimEditor, choice: str) -> int:
    """Where a routine places its first block: at 0 after clearing the array
    (``choice == "clear"``), else right after its last stimulus (a network
    that keeps its state runs from its clock, so earlier input is delivered
    with the first block)."""
    if choice == "clear":
        editor.zero_current_stim_array()
        editor.reset_stim_array()
        return 0
    return editor.current_stim_array_last_stimulus_sample()
