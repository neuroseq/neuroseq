from types import SimpleNamespace

import pytest
from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq import dynamic_input_plugins as discovery
from neuroseq.dynamic_input_plugins import DynamicInputDesigner
from neuroseq.stimulation.dynamic_input.dynamic_input_controller import (
    DynamicInputController,
)
from neuroseq.stimulation.dynamic_input.routine_overview_dialog import RoutineOverview

PROVIDER = """from neuroseq.dynamic_input_plugins import DynamicInputDesigner
from neuroseq.stimulation.dynamic_input.routine_overview_dialog import RoutineOverview
DESIGNERS = (DynamicInputDesigner("test", "Test routine", lambda e, p: None,
    RoutineOverview("Test routine", "Test goal", ())),)
"""


def test_substrate_designer_discovery_isolates_failures_and_duplicates(
    tmp_path, monkeypatch, caplog
):
    (tmp_path / "a.py").write_text(PROVIDER)
    (tmp_path / "b.py").write_text(PROVIDER)
    (tmp_path / "broken.py").write_text("raise RuntimeError('broken provider')")
    (tmp_path / "_ignored.py").write_text(PROVIDER.replace('"test"', '"ignored"'))
    monkeypatch.setattr(
        discovery,
        "substrates",
        lambda: [SimpleNamespace(kind="test", dynamic_input_plugin_dirs=(tmp_path,))],
    )
    monkeypatch.setattr(discovery, "private_entry_points", lambda group: ())
    monkeypatch.setattr(discovery.metadata, "entry_points", lambda **kw: ())
    designers = discovery.discover_dynamic_input_designers()
    assert [d.id for d in designers] == ["test"]
    assert "duplicate" in caplog.text
    assert "broken provider" in caplog.text


def test_independent_designer_entry_points_prefer_local_provider(monkeypatch):
    designer = DynamicInputDesigner(
        "test", "Test", lambda e, p: None, RoutineOverview("Test", "Goal", ())
    )
    groups = []
    local = SimpleNamespace(name="test", load=lambda: designer)

    def installed_load():
        pytest.fail("Installed copy should not shadow the local checkout")

    installed = SimpleNamespace(name="test", load=installed_load)

    def local_entries(group):
        groups.append(group)
        return (local,)

    monkeypatch.setattr(discovery, "substrates", lambda: ())
    monkeypatch.setattr(discovery, "private_entry_points", local_entries)
    monkeypatch.setattr(discovery.metadata, "entry_points", lambda **kw: (installed,))
    assert discovery.discover_dynamic_input_designers() == [designer]
    assert groups == ["neuroseq.dynamic_input_designers"]


def test_controller_integrates_discovered_dialog_lifecycle(qtbot, monkeypatch):
    from neuroseq.stimulation.dynamic_input import dynamic_input_controller as module

    events = []

    class Dialog(QtWidgets.QDialog):
        running_changed = QtCore.Signal(bool)
        change_network_requested = QtCore.Signal()

        def refresh(self):
            events.append("refresh")

        def apply_theme(self, theme):
            events.append(theme)

        def dispose(self):
            events.append("dispose")
            self.running_changed.emit(False)

    def factory(editor, parent):
        events.append("create")
        dialog = Dialog(parent)
        return dialog

    designer = DynamicInputDesigner(
        "test", "Test routine", factory, RoutineOverview("Test routine", "Goal", ())
    )
    monkeypatch.setattr(module, "discover_dynamic_input_designers", lambda: [designer])
    editor = SimpleNamespace(
        project=object(),
        current_stim_modifier=object(),
        set_routine_running=lambda running: events.append(running),
    )
    controller = DynamicInputController(editor)
    controller.open_dynamic_input_designer()
    selector = controller._routine_selector_dialog
    selector.cmb_routine.setCurrentText("Test routine")
    assert selector.btn_continue.isEnabled()
    assert selector.lbl_goal.text() == "Goal"
    selector.btn_continue.click()
    dialog = controller._plugin_dialogs["test"]
    dialog.running_changed.emit(True)
    assert events[-1] is True
    controller.open_plugin_designer("test")
    assert events.count("create") == 1
    controller.apply_dynamic_input_theme("dark")
    controller.discard_dynamic_input_dialogs()
    assert events[-3:] == ["dark", "dispose", False]
    assert not controller._plugin_dialogs
