"""Start the Cellpose GUI from NeuroSeq (Tools ▸ Open Cellpose)."""

from __future__ import annotations

import importlib.util
import logging
import subprocess
import sys

from qtpy import QtWidgets

logger = logging.getLogger(__name__)


def launch_cellpose(parent: QtWidgets.QWidget | None = None) -> bool:
    """Launch the Cellpose GUI from the current Python environment."""
    if importlib.util.find_spec("cellpose") is None:
        QtWidgets.QMessageBox.information(
            parent,
            "Install Cellpose",
            "Cellpose is not installed in the current Python environment.",
        )
        return False
    try:
        # ``-m cellpose`` starts the Cellpose GUI as a detached process.
        subprocess.Popen(
            [sys.executable, "-m", "cellpose"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        # If PyTorch has no GPU backend, Cellpose's "use GPU" box is disabled;
        # explain why and how to fix it (once per session).
        from neuroseq.gpu import warn_if_gpu_unavailable

        warn_if_gpu_unavailable(parent)
        return True
    except Exception as exc:
        logger.exception("Failed to launch Cellpose")
        QtWidgets.QMessageBox.critical(
            parent,
            "Failed to launch Cellpose",
            f"Could not launch Cellpose:\n{exc}\n\n"
            "Make sure cellpose is installed in the current Python environment.",
        )
        return False
