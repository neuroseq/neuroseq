from __future__ import annotations

import io

import pytest
from PIL import Image
from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

from neuroseq import startup_dialog
from neuroseq.gui_settings import GuiSettings
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.startup_dialog import StartupDialog


def _asymmetric_test_image_bytes() -> bytes:
    """An image already at ``_BRAIN_ICON_HEIGHT``, so ``scaledToHeight()`` is
    a no-op and mirroring can be tested via exact pixel equality, without
    smooth-resampling artifacts that could make mirror-then-scale and
    scale-then-mirror differ by a pixel or two for the real bundled art."""
    height = startup_dialog._BRAIN_ICON_HEIGHT
    image = Image.new("RGBA", (height * 2, height), (0, 0, 0, 0))
    image.putpixel((0, 0), (255, 0, 0, 255))
    image.putpixel((image.width - 1, 0), (0, 0, 255, 255))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_startup_dialog_flanks_the_title_with_two_mirrored_brain_icons(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixed_bytes = _asymmetric_test_image_bytes()
    monkeypatch.setattr(
        startup_dialog.console_art,
        "tinted_brain_image_bytes",
        lambda rng, image_path=None: fixed_bytes,
    )
    dialog = StartupDialog(GuiSettings())
    qtbot.addWidget(dialog)

    left = dialog._brain_icon(mirrored=False)
    right = dialog._brain_icon(mirrored=True)
    assert not left.pixmap().isNull()
    assert not right.pixmap().isNull()
    assert right.pixmap().toImage() == left.pixmap().toImage().mirrored(True, False)


def test_startup_dialog_load_button_sets_chosen_filename(
    qtbot: QtBot, tmp_config_dir, monkeypatch
) -> None:
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        lambda *a: ("/some/project.nseq", "neuroseq project (*.nseq)"),
    )
    dialog = StartupDialog(GuiSettings())
    qtbot.addWidget(dialog)

    dialog.btn_load.click()

    assert dialog.chosen_filename == "/some/project.nseq"
    assert dialog.chosen_project is None
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted


def test_startup_dialog_set_quick_load_persists_selected_template(
    qtbot: QtBot, tmp_config_dir, tmp_path, monkeypatch
) -> None:
    template = tmp_path / "template.nseq"
    template.write_bytes(b"template")
    monkeypatch.setattr(
        startup_dialog,
        "getopenfilename",
        lambda *a: (str(template), "neuroseq project (*.nseq)"),
    )
    dialog = StartupDialog(GuiSettings())
    qtbot.addWidget(dialog)

    dialog._choose_quick_load_template()

    assert dialog.settings.quick_load_template == str(template.resolve())
    assert dialog.btn_quick_load.isEnabled()
    assert dialog.btn_quick_load.toolTip() == str(template.resolve())


def test_startup_dialog_quick_load_opens_uncoupled_project_copy(
    qtbot: QtBot, tmp_config_dir, tmp_path
) -> None:
    template = tmp_path / "template.nseq"
    source = Project()
    source.project_name = "Template copy"
    source.save(template, SaveLoadOptions(True, True, True, True))
    settings = GuiSettings()
    settings.quick_load_template = str(template)
    dialog = StartupDialog(settings)
    qtbot.addWidget(dialog)

    dialog._choose_quick_load()

    assert isinstance(dialog.chosen_project, Project)
    assert dialog.chosen_project.project_name == "Template copy"
    assert dialog.chosen_project.filepath is None
    assert not dialog.chosen_project.dirty
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    assert template.is_file()


def test_startup_dialog_load_button_cancelled_does_not_accept(
    qtbot: QtBot, tmp_config_dir, monkeypatch
) -> None:
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        lambda *a: ("", ""),
    )
    dialog = StartupDialog(GuiSettings())
    qtbot.addWidget(dialog)

    dialog.btn_load.click()

    assert dialog.chosen_filename is None
    assert dialog.result() != QtWidgets.QDialog.DialogCode.Accepted


def test_startup_dialog_has_no_recent_section_when_empty(
    qtbot: QtBot, tmp_config_dir
) -> None:
    dialog = StartupDialog(GuiSettings())
    qtbot.addWidget(dialog)
    assert not hasattr(dialog, "recent_list")


def test_startup_dialog_lists_recent_projects_that_still_exist(
    qtbot: QtBot, tmp_config_dir, tmp_path
) -> None:
    existing = tmp_path / "existing.nseq"
    existing.write_text("not a real archive, just needs to exist")
    settings = GuiSettings()
    settings.recent_projects = [str(existing), "/does/not/exist.nseq"]

    dialog = StartupDialog(settings)
    qtbot.addWidget(dialog)

    assert dialog.recent_paths == [str(existing)]
    assert dialog.recent_list.count() == 1
    assert dialog.recent_list.item(0).text() == "existing.nseq"


def test_startup_dialog_double_clicking_recent_sets_chosen_filename(
    qtbot: QtBot, tmp_config_dir, tmp_path
) -> None:
    existing = tmp_path / "existing.nseq"
    existing.write_text("placeholder")
    settings = GuiSettings()
    settings.recent_projects = [str(existing)]

    dialog = StartupDialog(settings)
    qtbot.addWidget(dialog)
    dialog._choose_recent(dialog.recent_list.item(0))

    assert dialog.chosen_filename == str(existing)
    assert dialog.chosen_project is None
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted


def test_gui_opens_the_blank_startup_project_with_its_stim_array_selected(
    qtbot: QtBot,
) -> None:
    from neuroseq.gui import Gui
    from neuroseq.startup_dialog import new_blank_project

    gui = Gui()
    qtbot.addWidget(gui)
    gui.load_project(new_blank_project())

    modifier = gui.stim_editor.current_stim_modifier
    assert modifier is not None
    assert modifier.stim_array.name == "stimulus"
    assert modifier.stim_array.values.shape == (5000, 10)
