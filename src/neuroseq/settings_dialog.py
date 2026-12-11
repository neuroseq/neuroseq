"""One Settings dialog: General, Assistant and a page per kind of network.

Each page writes its GuiSettings fields as they change (GuiSettings saves
each key as it is set). Substrate and device pages come from their GUIs (settings_page).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from qtpy import QtWidgets

from neuroseq import theme as theme_module
from neuroseq.network_gui_registry import device_guis
from neuroseq.network_gui_registry import substrate_guis

if TYPE_CHECKING:
    from neuroseq.gui_settings import GuiSettings

THEMES = (
    ("Light", theme_module.LIGHT),
    ("Dark", theme_module.DARK),
    ("Retro light (beta)", theme_module.RETRO),
)


def ram_spin(value: int, parent: QtWidgets.QWidget) -> QtWidgets.QSpinBox:
    spin = QtWidgets.QSpinBox(parent)
    spin.setRange(0, 1_000_000)
    spin.setSuffix(" MB")
    spin.setSpecialValueText("no limit")
    spin.setValue(int(value))
    return spin


class GeneralPage(QtWidgets.QWidget):
    def __init__(
        self,
        settings: GuiSettings,
        apply_theme: Callable[[str], None],
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        form = QtWidgets.QFormLayout(self)
        self.cmb_theme = QtWidgets.QComboBox(self)
        for label, name in THEMES:
            self.cmb_theme.addItem(label, name)
        self.cmb_theme.setCurrentIndex(
            max(
                0, self.cmb_theme.findData(theme_module.normalize_theme(settings.theme))
            )
        )
        self.cmb_theme.activated.connect(
            lambda i: apply_theme(str(self.cmb_theme.itemData(i)))
        )
        form.addRow("Theme", self.cmb_theme)
        self.spn_padding = QtWidgets.QSpinBox(self)
        self.spn_padding.setRange(0, 3600)
        self.spn_padding.setSuffix(" s")
        self.spn_padding.setValue(int(settings.stim_padding_secs))
        self.spn_padding.setToolTip(
            "Seconds of zero input added past the run time when inputs are shorter"
        )
        self.spn_padding.valueChanged.connect(
            lambda v: setattr(settings, "stim_padding_secs", int(v))
        )
        form.addRow("Input automatic padding", self.spn_padding)
        self.spn_trace_ram = ram_spin(settings.max_ram_trace_plot_matrix, self)
        self.spn_trace_ram.valueChanged.connect(
            lambda v: setattr(settings, "max_ram_trace_plot_matrix", int(v))
        )
        form.addRow("Trace plot RAM limit", self.spn_trace_ram)
        self.chk_developer = QtWidgets.QCheckBox("Offer developer substrates", self)
        self.chk_developer.setChecked(bool(settings.developer_mode))
        self.chk_developer.setToolTip(
            "Also offer substrates meant for developers in “Add network” and "
            "“New project with…”: the template substrate to copy for a new one."
        )
        self.chk_developer.toggled.connect(
            lambda on: setattr(settings, "developer_mode", bool(on))
        )
        form.addRow("Developer mode", self.chk_developer)


class SettingsDialog(QtWidgets.QDialog):
    """Pages on the left, the chosen page on the right."""

    def __init__(
        self,
        settings: GuiSettings,
        *,
        apply_theme: Callable[[str], None],
        assistant_page: Callable[[], QtWidgets.QWidget] | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.resize(720, 480)
        outer = QtWidgets.QVBoxLayout(self)
        layout = QtWidgets.QHBoxLayout()
        outer.addLayout(layout, 1)
        self.pages = QtWidgets.QListWidget(self)
        self.pages.setMaximumWidth(190)
        self.stack = QtWidgets.QStackedWidget(self)
        layout.addWidget(self.pages)
        layout.addWidget(self.stack, 1)
        # Every page saves as it changes; Close only closes.
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Close, parent=self
        )
        buttons.rejected.connect(self.accept)
        outer.addWidget(buttons)
        self.page_widgets: dict[str, QtWidgets.QWidget] = {}
        self.add_page("General", GeneralPage(settings, apply_theme, self))
        if assistant_page is not None:
            self.add_page("Assistant", assistant_page())
        for gui in substrate_guis().values():
            if gui.settings_page is not None:
                self.add_page(gui.label.rstrip("…"), gui.settings_page(settings, self))
        for device in device_guis().values():
            if device.settings_page is not None:
                self.add_page(device.name, device.settings_page(settings, self))
        self.pages.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.pages.setCurrentRow(0)

    def add_page(self, title: str, widget: QtWidgets.QWidget) -> None:
        self.page_widgets[title] = widget
        self.pages.addItem(title)
        self.stack.addWidget(widget)

    def show_page(self, title: str) -> QtWidgets.QWidget:
        row = list(self.page_widgets).index(title)
        self.pages.setCurrentRow(row)
        return self.page_widgets[title]
