"""Shared prompts for dynamic-input routines."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neuroseq.stimulation.stim_editor import StimEditor


def routine_start_blocked(editor: StimEditor) -> str | None:
    """Why a routine cannot start now, or None.

    Only one routine may run at a time: they would share the network's
    clock and one simulation's finished/failed notifications.
    """
    if not editor.routine_running:
        return None
    name = editor.routine_stim_name or "the input array"
    return (
        f"Another dynamic input routine is running on '{name}'. Stop it "
        "before starting this one."
    )
