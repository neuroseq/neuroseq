"""Shared Qt helpers."""

from __future__ import annotations

from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

from neuroseq.qt_helpers import TabCornerLabel


def _tabs(qtbot: QtBot, width: int) -> QtWidgets.QTabWidget:
    tabs = QtWidgets.QTabWidget()
    tabs.addTab(QtWidgets.QWidget(), "Neurons")
    tabs.addTab(QtWidgets.QWidget(), "Layout")
    tabs.resize(width, 200)
    qtbot.addWidget(tabs)
    tabs.show()
    return tabs


def test_tab_label_sits_right_of_the_tabs_on_the_tab_row(qtbot: QtBot) -> None:
    tabs = _tabs(qtbot, 600)
    label = TabCornerLabel(tabs)
    label.setText("Biological network · 10 neurons")
    bar = tabs.tabBar().geometry()
    assert label.isVisible() and label.text() == "Biological network · 10 neurons"
    assert label.geometry().left() >= bar.left() + tabs.tabBar().sizeHint().width()
    assert label.geometry().right() < tabs.width()
    # Centred on the tab row, not cutting into the pane under it.
    assert abs(label.geometry().center().y() - bar.center().y()) <= 1
    # It is not a corner widget, so the tab row keeps its full width.
    assert tabs.cornerWidget() is None


def test_tab_label_elides_when_narrow_and_hides_when_empty(qtbot: QtBot) -> None:
    tabs = _tabs(qtbot, 600)
    label = TabCornerLabel(tabs)
    label.setText("Biological network · 10 neurons")
    tabs.resize(tabs.tabBar().sizeHint().width() + 80, 200)
    qtbot.waitUntil(lambda: label.geometry().right() < tabs.width())
    assert label.text() == "Biological network · 10 neurons"  # kept in full
    assert QtWidgets.QLabel.text(label).endswith("…")  # shown shortened
    label.setText("")
    assert not label.isVisible()
