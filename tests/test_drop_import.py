"""Importing files dropped onto the main window (issue #597)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from neuroseq.project_workspace import ProjectWorkspace

LEGACY_SEQ = Path(__file__).parent / "data" / "legacy_cellpose_v1" / "legacy_export.seq"


@pytest.fixture
def gui(qtbot: QtBot):
    window = ProjectWorkspace()
    qtbot.addWidget(window)
    yield window
    window._close_confirmed = True
    window.close()
