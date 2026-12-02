"""Which slice network an import goes to (fed with plain (id, name) pairs,
so importers stay free of substrates)."""

from __future__ import annotations

from collections.abc import Sequence

from qtpy import QtWidgets

#: The choice that asks for a new slice network.
NEW_SLICE = "__new_slice__"
NEW_SLICE_TEXT = "New slice network…"


class SliceTargetCombo(QtWidgets.QComboBox):
    """The slice networks of the project, plus "New slice network…"."""

    def __init__(
        self,
        choices: Sequence[tuple[str, str]],
        current: str | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        for network_id, name in choices:
            self.addItem(name, network_id)
        self.addItem(NEW_SLICE_TEXT, NEW_SLICE)
        index = self.findData(current) if current is not None else 0
        self.setCurrentIndex(max(0, index))

    def target(self) -> str:
        return str(self.currentData())


def ask_slice_target(
    parent: QtWidgets.QWidget,
    choices: Sequence[tuple[str, str]],
    current: str | None,
    what: str,
) -> str | None:
    """Ask which slice network ``what`` belongs to: its id, NEW_SLICE, or
    None when cancelled."""
    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle("Slice network")
    layout = QtWidgets.QFormLayout(dialog)
    label = QtWidgets.QLabel(f"Which field of view is {what} of?", dialog)
    label.setWordWrap(True)
    layout.addRow(label)
    combo = SliceTargetCombo(choices, current, dialog)
    layout.addRow("Slice network", combo)
    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok
        | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
        parent=dialog,
    )
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addRow(buttons)
    if not dialog.exec():
        return None
    return combo.target()
