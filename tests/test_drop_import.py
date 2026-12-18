"""Importing files dropped onto the main window (issue #597)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pytestqt.qtbot import QtBot
from qtpy import QtCore
from qtpy import QtGui
from qtpy import QtWidgets

from neuroseq.project_workspace import DROP_SEGMENT
from neuroseq.project_workspace import DROP_TRACES
from neuroseq.project_workspace import DROP_VIDEO
from neuroseq.project_workspace import ProjectWorkspace
from tests.wait_timeout import WAIT_TIMEOUT_MS

LEGACY_SEQ = Path(__file__).parent / "data" / "legacy_cellpose_v1" / "legacy_export.seq"


@pytest.fixture
def gui(qtbot: QtBot):
    window = ProjectWorkspace()
    qtbot.addWidget(window)
    yield window
    window._close_confirmed = True
    window.close()


@pytest.fixture
def calls(
    gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[str, dict]]:
    """Record the import handlers a drop reaches instead of opening dialogs."""
    recorded: list[tuple[str, dict]] = []
    for name in (
        "load_project",
        "btn_import_patch_clamp_input_clicked",
        "btn_import_patch_clamp_output_clicked",
        "btn_import_segmentation_clicked",
        "btn_import_tif_clicked",
        "_on_calcium_video_import_requested",
    ):

        def _record(*args: Any, _name: str = name, **kwargs: Any) -> None:
            recorded.append((_name, {"args": args, **kwargs}))

        monkeypatch.setattr(gui, name, _record)

    # Plugin imports (e.g. SysCon2 sequences) are recorded by function name.
    import dataclasses

    from neuroseq.network_gui_registry import plugin_actions

    def _actions(menu: str | None = None) -> list:
        def _recorder(name: str) -> Any:
            def _run(*args: Any, **kwargs: Any) -> None:
                recorded.append((name, {"args": args[1:], **kwargs}))

            return _run

        return [
            dataclasses.replace(action, run=_recorder(action.run.__name__))
            for action in plugin_actions(menu)
        ]

    monkeypatch.setattr("neuroseq.project_workspace.plugin_actions", _actions)
    return recorded


def test_file_types_go_to_their_import(gui: ProjectWorkspace, calls: list) -> None:
    gui.import_dropped_files(
        [Path("p.nseq"), Path("s.seq"), Path("w.ibw"), Path("t.csv")], target=None
    )
    assert calls == [
        ("load_project", {"args": (Path("p.nseq"),)}),
        ("import_sequence", {"args": (), "path": Path("s.seq")}),
        (
            "btn_import_patch_clamp_output_clicked",
            {"args": (), "path": Path("w.ibw")},
        ),
        (
            "btn_import_patch_clamp_output_clicked",
            {"args": (), "path": Path("t.csv")},
        ),
    ]


def test_waves_dropped_on_the_input_array_become_inputs(
    gui: ProjectWorkspace, calls: list
) -> None:
    gui.import_dropped_files([Path("w.pxp"), Path("t.txt")], target="input")
    assert [name for name, _ in calls] == [
        "btn_import_patch_clamp_input_clicked",
        "btn_import_patch_clamp_input_clicked",
    ]
    assert calls[1][1]["path"] == Path("t.txt")


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("segmentation", "btn_import_segmentation_clicked"),
        ("traces", "btn_import_tif_clicked"),
        ("imaging", "_on_calcium_video_import_requested"),
    ],
)
def test_imaging_files_follow_the_panel(
    gui: ProjectWorkspace,
    calls: list,
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    expected: str,
) -> None:
    prompts: list[str] = []

    def _get_item(_parent, title, _label, items, *args):
        prompts.append(title)
        return items[1], True  # the second Cellpose model

    monkeypatch.setattr(QtWidgets.QInputDialog, "getItem", _get_item)
    gui.import_dropped_files([Path("fov.tif")], target=target)

    assert [name for name, _ in calls] == [expected]
    assert prompts == []
    if expected == "btn_import_segmentation_clicked":
        # The segmentation dialog opens with the file waiting (issue #658).
        assert calls[0][1] == {"args": (), "prefill": Path("fov.tif")}


def test_dropped_image_waits_in_the_segmentation_dialog(
    gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A drop opens the full segmentation dialog with the file prefilled, so
    its model and brightness options apply (issue #658)."""
    from neuroseq.processing.cellpose.gui.import_dialog import CellposeImportDialog

    opened: list[CellposeImportDialog] = []

    def _exec(dialog: CellposeImportDialog) -> int:
        opened.append(dialog)
        return QtWidgets.QDialog.DialogCode.Rejected

    monkeypatch.setattr(CellposeImportDialog, "exec", _exec)
    fov = tmp_path / "fov.tif"
    gui.import_dropped_files([fov], target="segmentation")

    assert len(opened) == 1
    dialog = opened[0]
    assert dialog._prefilled_segmentation_file == str(fov)
    assert dialog.segment_prefilled_button.text() == "Segment fov.tif"
    assert not dialog.segment_prefilled_button.isHidden()
    assert gui.import_folders.directory() == str(tmp_path)
    dialog.deleteLater()


def test_imaging_files_elsewhere_ask_what_to_do(
    gui: ProjectWorkspace, calls: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    offered: list[list[str]] = []

    def _get_item(_parent, _title, _label, items, *args):
        offered.append(list(items))
        return DROP_VIDEO, True

    monkeypatch.setattr(QtWidgets.QInputDialog, "getItem", _get_item)
    gui.import_dropped_files([Path("a.tif"), Path("b.gif")], target=None)
    assert offered == [[DROP_SEGMENT, DROP_TRACES, DROP_VIDEO]]
    assert calls == [
        (
            "_on_calcium_video_import_requested",
            {"args": (), "paths": [Path("a.tif"), Path("b.gif")]},
        )
    ]

    offered.clear()
    gui.import_dropped_files([Path("snapshot.png")], target="imaging")
    assert offered == [[DROP_SEGMENT]]  # a PNG is no movie


def test_unknown_files_are_reported(
    gui: ProjectWorkspace, calls: list, qmessagebox_calls: list[dict[str, str]]
) -> None:
    gui.import_dropped_files([Path("notes.docx")], target=None)
    assert calls == []
    assert qmessagebox_calls[-1]["title"] == "Cannot import these files"
    assert "notes.docx" in qmessagebox_calls[-1]["text"]


def test_dropping_on_a_panel(
    gui: ProjectWorkspace, calls: list, qtbot: QtBot, tmp_path: Path
) -> None:
    """A real drop event, routed by the panel under the cursor."""
    with qtbot.waitExposed(gui, timeout=WAIT_TIMEOUT_MS):
        gui.show()
    gui._auto_show_widget(gui.stim_editor)

    def stim_editor_centre() -> QtCore.QPoint:
        return gui.stim_editor.mapTo(gui, gui.stim_editor.rect().center())

    # the shown panel is laid out (and so found under the cursor) later
    qtbot.waitUntil(
        lambda: gui._drop_target(stim_editor_centre()) == "input",
        timeout=WAIT_TIMEOUT_MS,
    )
    path = tmp_path / "wave.ibw"
    path.write_bytes(b"")
    mime = QtCore.QMimeData()
    mime.setUrls([QtCore.QUrl.fromLocalFile(str(path))])
    centre = stim_editor_centre()

    enter = QtGui.QDragEnterEvent(
        centre,
        QtCore.Qt.DropAction.CopyAction,
        mime,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    QtWidgets.QApplication.sendEvent(gui, enter)
    assert enter.isAccepted()
    drop = QtGui.QDropEvent(
        QtCore.QPointF(centre),
        QtCore.Qt.DropAction.CopyAction,
        mime,
        QtCore.Qt.MouseButton.LeftButton,
        QtCore.Qt.KeyboardModifier.NoModifier,
    )
    QtWidgets.QApplication.sendEvent(gui, drop)
    qtbot.waitUntil(lambda: bool(calls), timeout=WAIT_TIMEOUT_MS)
    assert calls == [
        ("btn_import_patch_clamp_input_clicked", {"args": (), "path": path})
    ]


def test_dropped_seq_file_is_loaded_in_the_dialog(
    gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from neuroseq.devices.syscon2.gui.import_dialog import Syscon2ImportDialog

    seen: list[str] = []

    def _exec(dialog: Syscon2ImportDialog) -> int:
        seen.append(dialog.file_path)
        return QtWidgets.QDialog.DialogCode.Rejected

    monkeypatch.setattr(Syscon2ImportDialog, "exec", _exec)
    from neuroseq.devices.syscon2.gui import import_sequence

    import_sequence(gui, path=LEGACY_SEQ)
    assert seen == [str(LEGACY_SEQ)]


def test_menu_imports_still_ask_for_files(
    gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The menu actions pass Qt's "checked" flag; the new keyword-only file
    parameters must not pick it up."""
    from neuroseq.processing.cellpose.gui.import_dialog import CellposeImportDialog
    from neuroseq.processing.suite2p.gui.tif_dialog import TifImportDialog

    opened: list[str] = []

    def _cellpose_exec(dialog: CellposeImportDialog) -> int:
        opened.append("cellpose")
        return QtWidgets.QDialog.DialogCode.Rejected

    def _tif_exec(dialog: TifImportDialog) -> int:
        opened.append(f"tif:{len(dialog._tif_paths)}")
        return QtWidgets.QDialog.DialogCode.Rejected

    monkeypatch.setattr(CellposeImportDialog, "exec", _cellpose_exec)
    monkeypatch.setattr(TifImportDialog, "exec", _tif_exec)
    actions = {action.text(): action for action in gui.findChildren(QtWidgets.QAction)}
    actions["Cell &segmentation"].trigger()
    actions["&Calcium Imaging (raw .tif)"].trigger()
    assert opened == ["cellpose", "tif:0"]


def test_dropped_files_wait_for_their_import_to_be_available(
    gui: ProjectWorkspace, monkeypatch: pytest.MonkeyPatch, qmessagebox_calls
) -> None:
    import dataclasses

    from neuroseq.network_gui_registry import plugin_actions

    ran: list = []
    state = {"enabled": False}
    actions = [
        dataclasses.replace(
            action,
            run=lambda *a, **k: ran.append(k),
            enabled=lambda ws: state["enabled"],
            idle_only=True,
        )
        for action in plugin_actions()
        if ".seq" in action.file_suffixes
    ]
    assert actions
    monkeypatch.setattr(
        "neuroseq.project_workspace.plugin_actions", lambda menu=None: actions
    )
    gui.import_dropped_files([Path("s.seq")], target=None)
    assert ran == []
    assert qmessagebox_calls[-1]["title"] == "Cannot import these files now"
    state["enabled"] = True
    monkeypatch.setattr(gui, "_background_job_busy", lambda: True)
    gui.import_dropped_files([Path("s.seq")], target=None)
    assert ran == []
    monkeypatch.setattr(gui, "_background_job_busy", lambda: False)
    gui.import_dropped_files([Path("s.seq")], target=None)
    assert ran == [{"path": Path("s.seq")}]
