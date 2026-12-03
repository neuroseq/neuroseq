"""The Setup section of a BrainScaleS-2 network: what is sent to the chip and
read back, and Deliver. The connection is device level (status bar)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from qtpy import QtWidgets

if TYPE_CHECKING:
    from neuroseq.core.network import NeuralNetwork
    from neuroseq.network_gui_registry import NetworkPanelContext
    from neuroseq.project import Project


class Bss2SetupPanel(QtWidgets.QWidget):
    """Hosts the workspace's BrainScaleS-2 delivery controls (one per tab;
    they move into whichever BSS-2 network's panel is shown)."""

    def __init__(
        self,
        network: NeuralNetwork,
        project: Project,
        context: NetworkPanelContext,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.network = network
        tool = context.tools.get(network.substrate)
        self.delivery = getattr(tool, "delivery_widget", None)
        #: Where the shared controls go back to when this panel is dropped.
        self._home = self.delivery.parentWidget() if self.delivery else None
        self._layout = QtWidgets.QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        hint = QtWidgets.QLabel(
            "Connect to the chip with the BSS-2 indicator in the status bar.", self
        )
        hint.setWordWrap(True)
        self._layout.addWidget(hint)
        self.claim()

    def claim(self) -> None:
        """Show the shared delivery controls here."""
        if self.delivery is not None and self.delivery.parent() is not self:
            self._layout.addWidget(self.delivery)
            self.delivery.show()

    def release(self) -> None:
        """Give the shared controls back before this panel is deleted."""
        if self.delivery is not None and self.delivery.parent() is self:
            self.delivery.setParent(self._home)
            self.delivery.hide()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt override)
        self.claim()
        super().showEvent(event)
