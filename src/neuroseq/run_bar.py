"""The run bar: run the active network.

    [network ▾]  ▶ Run   Run for…   ■ Stop   mode ▾   clock   ⚑ n

A thin view of :class:`RunBarState`; every control asks the
:class:`RunController`. Disabled controls carry the reason as tooltip.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq.core.capabilities import ExecutionMode
from neuroseq.icon_manager import icons
from neuroseq.run_bar_state import MODE_LABELS
from neuroseq.run_bar_state import RunBarState

if TYPE_CHECKING:
    from neuroseq.run_controller import RunController

_ID_ROLE = QtCore.Qt.ItemDataRole.UserRole


class RunBar(QtWidgets.QToolBar):
    def __init__(
        self, controller: RunController, parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__("Run", parent)
        self.controller = controller
        self.state: RunBarState | None = None
        self.setObjectName("run_bar")
        self.setIconSize(QtCore.QSize(20, 20))
        self.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.cmb_network = QtWidgets.QComboBox(self)
        self.cmb_network.setMinimumWidth(180)
        # Fits the network names whenever they change (not only those there
        # at its first show), so a theme switch does not resize it.
        self.cmb_network.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self.cmb_network.setToolTip("The active network: Run acts on it.")
        self.cmb_network.activated.connect(self._on_network_chosen)
        self.addWidget(self.cmb_network)
        self.action_run = self.addAction("Run")
        assert self.action_run is not None
        icons.set_action_icon(self.action_run, "mdi6.play")
        self.action_run.triggered.connect(lambda _c=False: controller.run())
        self.action_run_for = self.addAction("Run for…")
        assert self.action_run_for is not None
        icons.set_action_icon(self.action_run_for, "mdi6.timer-play-outline")
        self.action_run_for.triggered.connect(lambda _c=False: controller.run_for())
        self.action_stop = self.addAction("Stop")
        assert self.action_stop is not None
        icons.set_action_icon(self.action_stop, "mdi6.stop")
        self.action_stop.triggered.connect(lambda _c=False: controller.stop())
        self.addSeparator()
        self.lbl_mode = QtWidgets.QLabel(" mode ", self)
        self._mode_label_action = self.addWidget(self.lbl_mode)
        self.cmb_mode = QtWidgets.QComboBox(self)
        self.cmb_mode.setToolTip(
            "direct: NeuroSeq delivers the block and records it; hand-off: "
            "NeuroSeq writes the block for you to run and record by hand."
        )
        self.cmb_mode.activated.connect(self._on_mode_chosen)
        self._mode_action = self.addWidget(self.cmb_mode)
        self.lbl_clock = QtWidgets.QLabel(self)
        self.lbl_clock.setToolTip("Network time of the active network.")
        self.lbl_clock.setContentsMargins(8, 0, 8, 0)
        self.addWidget(self.lbl_clock)
        self.btn_pending = QtWidgets.QToolButton(self)
        self.btn_pending.setPopupMode(
            QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup
        )
        self.btn_pending.setToolButtonStyle(
            QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        icons.set_widget_icon(self.btn_pending, "mdi6.flag-outline")
        self.pending_menu = QtWidgets.QMenu(self.btn_pending)
        self.pending_menu.aboutToShow.connect(self._fill_pending_menu)
        self.btn_pending.setMenu(self.pending_menu)
        self._pending_action = self.addWidget(self.btn_pending)

    # ------------------------------------------------------------------ view
    def set_state(self, state: RunBarState) -> None:
        self.state = state
        self.cmb_network.blockSignals(True)
        self.cmb_network.clear()
        model = self.cmb_network.model()
        for choice in state.choices:
            self.cmb_network.addItem(choice.label, choice.network_id)
            index = self.cmb_network.count() - 1
            if choice.reason is not None:
                item = model.item(index)  # type: ignore[union-attr]
                item.setEnabled(False)
                item.setToolTip(choice.reason)
            if choice.network_id == state.network_id:
                self.cmb_network.setCurrentIndex(index)
        if not state.choices:
            self.cmb_network.addItem("No network")
        self.cmb_network.setEnabled(bool(state.choices))
        self.cmb_network.blockSignals(False)

        reason = state.why_not or ""
        for action in (self.action_run, self.action_run_for):
            action.setEnabled(state.can_run)
        self.action_run.setToolTip(
            reason or f"Run {state.network_name} for {state.suggested_s:g} s (Ctrl+R)"
        )
        self.action_run_for.setToolTip(
            reason or f"Run {state.network_name} for a chosen time (Ctrl+Shift+R)"
        )
        self.action_stop.setToolTip("Stop the running block.")

        show_modes = bool(state.modes)
        self._mode_label_action.setVisible(show_modes)
        self._mode_action.setVisible(show_modes)
        self.cmb_mode.blockSignals(True)
        self.cmb_mode.clear()
        for mode in state.modes:
            self.cmb_mode.addItem(MODE_LABELS[mode], str(mode))
            if mode == state.mode:
                self.cmb_mode.setCurrentIndex(self.cmb_mode.count() - 1)
        self.cmb_mode.blockSignals(False)

        self.lbl_clock.setText(state.clock_text)
        self._pending_action.setVisible(bool(state.pending))
        self.btn_pending.setText(f"{len(state.pending)} pending")
        self.btn_pending.setToolTip(
            "Blocks handed off and waiting for their recording."
        )

    def set_busy(self, busy: bool) -> None:
        self.action_stop.setEnabled(busy)
        if not busy:
            self.action_stop.setToolTip("Nothing is running.")

    # --------------------------------------------------------------- actions
    def _on_network_chosen(self, index: int) -> None:
        network_id = self.cmb_network.itemData(index, _ID_ROLE)
        if network_id:
            self.controller.set_active_network(str(network_id))

    def _on_mode_chosen(self, index: int) -> None:
        mode = self.cmb_mode.itemData(index, _ID_ROLE)
        if mode:
            self.controller.set_execution_mode(str(ExecutionMode(mode)))

    def _fill_pending_menu(self) -> None:
        self.pending_menu.clear()
        if self.state is None:
            return
        for run in self.state.pending:
            sub = self.pending_menu.addMenu(run.text)
            assert sub is not None
            sub.setToolTip(run.seq_path)
            info = sub.addAction(run.seq_path or "(no file)")
            assert info is not None
            info.setEnabled(False)
            attach = sub.addAction("Attach a data group…")
            assert attach is not None
            attach.triggered.connect(
                lambda _c=False, r=run: self.controller.attach_pending_run(
                    r.network_id, r.run_id
                )
            )
