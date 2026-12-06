"""Biological metadata of a biological network (Qt)."""

from __future__ import annotations

from qtpy import QtWidgets


class PreparationDialog(QtWidgets.QDialog):
    """Biological metadata of a biological network (makes later links possible)."""

    FIELDS = (
        ("preparation_id", "Preparation id"),
        ("div", "Days in vitro"),
        ("indicator", "Calcium indicator"),
        ("opsins", "Opsin(s), comma separated"),
        ("notes", "Notes"),
    )

    def __init__(self, preparation: dict, parent: QtWidgets.QWidget | None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Preparation")
        form = QtWidgets.QFormLayout(self)
        self.edits: dict[str, QtWidgets.QLineEdit] = {}
        for key, label in self.FIELDS:
            value = preparation.get(key, "")
            if isinstance(value, list | tuple):
                value = ", ".join(str(v) for v in value)
            edit = QtWidgets.QLineEdit(str(value), self)
            self.edits[key] = edit
            form.addRow(label, edit)
        self._extra = {k: v for k, v in preparation.items() if k not in self.edits}
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def preparation(self) -> dict:
        result = dict(self._extra)
        for key, edit in self.edits.items():
            text = edit.text().strip()
            if not text:
                continue
            if key == "opsins":
                result[key] = [part.strip() for part in text.split(",") if part.strip()]
            elif key == "div" and text.isdigit():
                result[key] = int(text)
            else:
                result[key] = text
        return result
