"""Launch external imaging tools (Fiji/ImageJ) from the GUI.

Shared entry points so the main-window toolbar buttons launch the same tools
the import dialogs do. Each returns ``True`` when the tool was started and
surfaces failures via a message box on ``parent``.
"""

from __future__ import annotations

import logging

from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq.fiji import resolve_fiji_path

logger = logging.getLogger(__name__)


def launch_fiji(parent: QtWidgets.QWidget | None = None) -> bool:
    """Launch Fiji/ImageJ, prompting for its path if not yet configured."""
    fiji_path = resolve_fiji_path(parent)
    if not fiji_path:
        return False
    try:
        started = QtCore.QProcess.startDetached(fiji_path, [])
        if not started:
            raise RuntimeError(f"QProcess.startDetached({fiji_path!r}) returned False")
        return True
    except Exception as exc:
        logger.exception("Failed to launch Fiji")
        QtWidgets.QMessageBox.critical(
            parent,
            "Failed to launch Fiji",
            f"Could not launch Fiji:\n{exc}",
        )
        return False
