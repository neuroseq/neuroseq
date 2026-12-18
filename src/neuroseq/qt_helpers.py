"""Generic Qt widgets and window helpers shared across NeuroSeq dialogs."""

from __future__ import annotations

import sys
from collections.abc import Callable

from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq import theme as theme_module


class SelfRaisingDialog(QtWidgets.QDialog):
    """A non-modal QDialog that raises itself above its siblings whenever it
    is activated (clicked into focus).

    Several window managers raise an entire transient-dialog chain as one
    unit on click, rather than reordering siblings within it - so clicking
    one of several sibling popups (all transient for the same parent
    routine dialog: the parameters dialog, its plots window, and its
    stim-pattern heatmap window) does not bring it in front of the others;
    the whole group just moves together, at whatever relative order the
    window manager already had. Explicitly re-raising on ActivationChange
    bypasses that window-manager heuristic and enforces the expected
    last-clicked-is-on-top order.
    """

    def changeEvent(self, event: QtCore.QEvent | None) -> None:
        super().changeEvent(event)
        if (
            event is not None
            and event.type() == QtCore.QEvent.Type.ActivationChange
            and self.isActiveWindow()
        ):
            self.raise_()


def set_native_minimized_position(hwnd: int, x: int, y: int) -> bool:
    """Set a Windows iconic-window position without changing restore geometry."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class WindowPlacement(ctypes.Structure):
        _fields_ = [
            ("length", wintypes.UINT),
            ("flags", wintypes.UINT),
            ("show_cmd", wintypes.UINT),
            ("min_position", wintypes.POINT),
            ("max_position", wintypes.POINT),
            ("normal_position", wintypes.RECT),
        ]

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    get_placement = user32.GetWindowPlacement
    get_placement.argtypes = [wintypes.HWND, ctypes.POINTER(WindowPlacement)]
    get_placement.restype = wintypes.BOOL
    set_placement = user32.SetWindowPlacement
    set_placement.argtypes = [wintypes.HWND, ctypes.POINTER(WindowPlacement)]
    set_placement.restype = wintypes.BOOL
    placement = WindowPlacement()
    placement.length = ctypes.sizeof(WindowPlacement)
    if not get_placement(hwnd, ctypes.byref(placement)):
        return False
    placement.flags |= 0x0001  # WPF_SETMINPOSITION
    placement.min_position = wintypes.POINT(int(x), int(y))
    return bool(set_placement(hwnd, ctypes.byref(placement)))


class WheelToScrollFilter(QtCore.QObject):
    """Redirect wheel events from value widgets to a scroll area.

    Spin boxes and combo boxes change their value on a wheel scroll, which makes
    scrolling the parameter panel accidentally edit fields. This filter forwards
    the wheel to the scroll area so the panel scrolls and values stay put.
    """

    def __init__(self, scroll_area: QtWidgets.QScrollArea) -> None:
        super().__init__(scroll_area)
        self._scroll_area = scroll_area

    def eventFilter(
        self, obj: QtCore.QObject | None, event: QtCore.QEvent | None
    ) -> bool:
        if event is not None and event.type() == QtCore.QEvent.Type.Wheel:
            QtWidgets.QApplication.sendEvent(self._scroll_area.viewport(), event)
            return True
        return super().eventFilter(obj, event)


def wrap_in_scroll_area(
    widget: QtWidgets.QWidget, parent: QtWidgets.QWidget | None = None
) -> QtWidgets.QScrollArea:
    """Wrap a plot widget (already given its own minimum size) in a
    QScrollArea, shared by every routine dialog's plots window.

    setWidgetResizable(True) still lets the widget fill extra space when
    the window is larger than its minimum - but Qt never shrinks it below
    that minimum, so a window made smaller than the plot needs (e.g. a
    short screen) scrolls the content instead of squeezing the figure
    until axis labels overlap or get clipped off, which is what putting
    the widget directly in a layout does.
    """
    scroll = QtWidgets.QScrollArea(parent)
    scroll.setWidget(widget)
    scroll.setWidgetResizable(True)
    return scroll


class StableSizeTabWidget(QtWidgets.QTabWidget):
    """A QTabWidget whose size hint doesn't change when switching tabs.

    QTabWidget bases sizeHint()/minimumSizeHint() on the *current* page
    alone, so an enclosing QSplitter reflows every time the user switches to
    a tab whose content has a different natural size - e.g. the Cell
    segmentation and Video tabs visibly bounced around on every switch.
    Basing it on the largest page instead keeps the splitter's allocation
    stable regardless of which tab is showing.
    """

    def _combined_page_size(
        self, hint_of: Callable[[QtWidgets.QWidget], QtCore.QSize]
    ) -> QtCore.QSize:
        width = 0
        height = 0
        for index in range(self.count()):
            page = self.widget(index)
            if page is None:
                continue
            size = hint_of(page)
            width = max(width, size.width())
            height = max(height, size.height())
        bar = self.tabBar()
        bar_size = bar.sizeHint() if bar is not None else QtCore.QSize(0, 0)
        # The default (North) tab position stacks the bar above the pages.
        return QtCore.QSize(max(width, bar_size.width()), height + bar_size.height())

    def sizeHint(self) -> QtCore.QSize:
        return self._combined_page_size(lambda w: w.sizeHint())

    def minimumSizeHint(self) -> QtCore.QSize:
        return self._combined_page_size(lambda w: w.minimumSizeHint())


class TabCornerLabel(QtWidgets.QLabel):
    """A line of text at the right end of a tab widget's tab row (what the
    tabs show). It floats over the row, transparent, so the row's own
    background and border run on under it (a corner widget would cut them),
    is centred on the tabs' text, and is elided where the tabs leave too
    little room."""

    MARGIN = 6

    def __init__(self, tabs: QtWidgets.QTabWidget) -> None:
        super().__init__(tabs)
        self._tabs = tabs
        self._text = ""
        self.setStyleSheet("QLabel { background: transparent; }")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        tabs.installEventFilter(self)
        tabs.tabBar().installEventFilter(self)

    def text(self) -> str:
        return self._text

    def setText(self, text: str | None) -> None:
        self._text = text or ""
        self._place()

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if event.type() in (
            QtCore.QEvent.Type.Resize,
            QtCore.QEvent.Type.Show,
            QtCore.QEvent.Type.LayoutRequest,
        ):
            self._place()
        return False

    def _place(self) -> None:
        bar = self._tabs.tabBar()
        geometry = bar.geometry()
        left = geometry.left() + bar.sizeHint().width() + self.MARGIN
        room = self._tabs.width() - left - self.MARGIN
        shown = self.fontMetrics().elidedText(
            self._text, QtCore.Qt.TextElideMode.ElideRight, max(room, 0)
        )
        super().setText(shown)
        if not self._text or room <= self.fontMetrics().averageCharWidth() * 3:
            self.hide()
            return
        self.adjustSize()
        x = self._tabs.width() - self.width() - self.MARGIN
        y = geometry.top() + (geometry.height() - self.height()) // 2
        self.move(max(x, left), y)
        self.show()
        self.raise_()


class FloatingBadge(QtWidgets.QLabel):
    """A small label floating over a widget's top-left corner (outside any
    layout, so aligned panels keep their geometry): where the shown data
    came from, or what an input array drives."""

    def __init__(self, host: QtWidgets.QWidget) -> None:
        super().__init__(host)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.setContentsMargins(4, 1, 4, 1)
        self.move(6, 4)
        self.hide()
        self._theme = theme_module.LIGHT
        self._apply_style()

    def set_theme(self, theme: str) -> None:
        """Colour the badge like the plots of ``theme`` (it floats on them)."""
        self._theme = theme_module.normalize_theme(theme)
        self._apply_style()

    def _apply_style(self) -> None:
        background, text = theme_module.badge_colors(self._theme)
        self.setStyleSheet(
            f"QLabel {{ background: {background}; color: {text};"
            " border-radius: 3px; font-size: 11px; }"
        )

    def set_badge(self, text: str, color: str = "", tooltip: str = "") -> None:
        if not text:
            self.hide()
            return
        swatch = f"<span style='color:{color}'>●</span> " if color else ""
        self.setText(swatch + text)
        self.setToolTip(tooltip)
        self.adjustSize()
        self.show()
        self.raise_()
