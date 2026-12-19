from __future__ import annotations

import logging
import threading
from pathlib import Path
from types import MethodType
from types import SimpleNamespace
from typing import Any

import numpy as np
from pytest import MonkeyPatch
from pytest import approx
from pytestqt.qtbot import QtBot
from qtpy import QtCore
from qtpy import QtWidgets

import neuroseq
import neuroseq.export.stimulus_export_dialog as stimulus_export_dialog_module
import neuroseq.run_controller
import neuroseq.stimulation.stim
import neuroseq.stimulation.stim_editor
from neuroseq import detached_panels
from neuroseq.data import Experiment
from neuroseq.data import InputData
from neuroseq.data import InputSegment
from neuroseq.data import SpikeData
from neuroseq.data import SynapseData
from neuroseq.data import TraceData
from neuroseq.example_projects import example_projects
from neuroseq.gui import Gui
from neuroseq.project import Project
from neuroseq.project_workspace import DetachedPanelWindow
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.project_workspace import ToolbarProgressWidget
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.segmentation import Segmentation
from neuroseq.stimulation.dynamic_input.dynamic_input_controller import (
    DynamicInputController,
)
from neuroseq.stimulation.static_input.static_input_controller import (
    StaticInputController,
)
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.stimulation.stim_editor import DrawMode
from neuroseq.stimulation.stim_editor import StimEditor
from neuroseq.utils import InteractMode
from neuroseq.visualization.data_widget import DataWidget
from neuroseq.visualization.trace_widget import TraceWidget
from neuroseq.workspace_selection import WorkspaceSelection
from tests.wait_timeout import WAIT_TIMEOUT_MS


def _settings_page(gui: ProjectWorkspace, title: str) -> tuple[Any, Any]:
    """Open Settings… on ``title`` (exec shows it in tests)."""
    dialog = gui.open_settings(title)
    return dialog, dialog.page_widgets[title]


def _open_getting_started_from_file(qtbot, tmp_path, monkeypatch) -> ProjectWorkspace:
    """Open a sample with editable input from disk, independently of plugins."""
    from tests.python_model_stub import create_project

    path = tmp_path / "project.nseq"
    create_project().save(path, SaveLoadOptions(True, True, True, True))
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui, timeout=WAIT_TIMEOUT_MS):
        gui.show()
    gui.load_project(Project(path), new_tab=False)
    monkeypatch.setattr(
        neuroseq.project_workspace,
        "AddExperimentDataDialog",
        MockAddExperimentDataDialog,
    )
    return gui


def test_gui_click_exit(qtbot: QtBot) -> None:
    gui = ProjectWorkspace()
    gui.show()
    qtbot.addWidget(gui)
    qtbot.waitUntil(lambda: gui.isVisible(), timeout=WAIT_TIMEOUT_MS)
    gui.btn_exit_clicked()
    qtbot.waitUntil(lambda: not gui.isVisible(), timeout=WAIT_TIMEOUT_MS)


def _find_action(menu: QtWidgets.QMenu, text: str) -> QtWidgets.QAction:
    return next(a for a in menu.actions() if a.text().replace("&", "") == text)


def test_gui_open_fiji_and_cellpose_buttons(
    qtbot: QtBot, monkeypatch: MonkeyPatch
) -> None:
    import neuroseq.external_tools as external_tools
    import neuroseq.processing.cellpose.gui.launch as cellpose_launch

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)

    fiji_action = _find_action(gui.menu_tools, "Open Fiji")
    cellpose_action = _find_action(gui.menu_tools, "Open Cellpose")

    fiji_calls: list[object] = []
    cellpose_calls: list[object] = []
    monkeypatch.setattr(
        external_tools, "launch_fiji", lambda parent: fiji_calls.append(parent)
    )
    monkeypatch.setattr(
        cellpose_launch, "launch_cellpose", lambda parent: cellpose_calls.append(parent)
    )

    fiji_action.trigger()
    cellpose_action.trigger()
    assert fiji_calls == [gui]
    assert cellpose_calls == [gui]


def test_tools_menu_holds_fiji_cellpose_and_change_fiji_path(
    qtbot: QtBot,
) -> None:
    """Open Fiji / Open Cellpose / Change Fiji Path moved out of the Data

    toolbar and Settings menu into their own Tools menu, between Settings
    and Help (issue #535).
    """
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)

    menu_bar = gui.menuBar()
    assert menu_bar is not None
    top_level_menus = [a.menu() for a in menu_bar.actions()]
    settings_index = top_level_menus.index(gui.menu_settings)
    tools_index = top_level_menus.index(gui.menu_tools)
    help_index = top_level_menus.index(gui.menu_help)
    assert settings_index < tools_index < help_index

    texts = [a.text().replace("&", "") for a in gui.menu_tools.actions()]
    assert texts[0] == "Open Fiji"
    assert texts[1] == "Open Cellpose"
    assert gui.menu_tools.actions()[2].isSeparator()
    assert texts[3] == "Change Fiji Path…"

    settings_texts = [a.text().replace("&", "") for a in gui.menu_settings.actions()]
    assert "Change Fiji Path…" not in settings_texts


def test_stim_array_ops_button_opens_data_toolbar_with_full_menu(
    qtbot: QtBot,
) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)

    actions = gui.toolbar_data.actions()
    # The data pickers moved into the Project tree; the button opens the
    # toolbar and also serves as the tree's menu for input arrays.
    ops_button_index = next(
        i
        for i, action in enumerate(actions)
        if gui.toolbar_data.widgetForAction(action) is gui.btn_stim_array_ops
    )
    assert ops_button_index == 0
    assert gui.project_tree.input_menu is gui.stim_array_ops_menu

    menu_actions = gui.stim_array_ops_menu.actions()
    assert menu_actions[0] is gui.stim_editor.action_create_stim_array
    assert menu_actions[1] is gui.stim_editor.action_edit_stim_array
    assert menu_actions[2] is gui.stim_editor.action_delete_stim_array
    assert menu_actions[3] is gui.stim_editor.action_clear_stim_array
    assert menu_actions[4].isSeparator()
    assert menu_actions[5] is gui.stim_editor.action_trim_to_mapped_neurons
    assert menu_actions[6].isSeparator()
    assert menu_actions[7] is gui.stim_editor.action_pad_stim_array
    assert menu_actions[8] is gui.stim_editor.action_trim_stim_array
    assert menu_actions[9] is gui.stim_editor.action_loop_stim_array


def test_view_toolbar_has_separator_before_toggle_selection_text(
    qtbot: QtBot,
) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)

    actions = gui.toolbar_view.actions()
    index = next(
        i
        for i, action in enumerate(actions)
        if action.text() == "Toggle Selection Text"
    )
    assert actions[index - 1].isSeparator()


def test_show_all_stim_arrays_action_is_in_the_view_toolbar(qtbot: QtBot) -> None:
    """Moved out of the stim editor's left toolbar (issue #535); reused by

    reference rather than duplicated, so it stays the same QAction that
    toggle_show_all_stim_arrays() checks/toggles.
    """
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)

    action = gui.stim_editor.action_show_all_stim_arrays
    assert action in gui.toolbar_view.actions()
    assert action in gui.menu_view.actions()
    assert action.isChecked()


def test_design_static_and_dynamic_buttons_are_in_the_view_toolbar(
    qtbot: QtBot, monkeypatch: MonkeyPatch
) -> None:
    """Moved out of the stim editor's left toolbar (issue #535); unlike their

    icon-only neighbors, these carry a text label beside their icon.
    """
    static_calls: list[int] = []
    dynamic_calls: list[int] = []
    # Patched on the class before the button's clicked signal connects to a
    # bound method of it, so the connection picks up the patched version.
    monkeypatch.setattr(
        StaticInputController,
        "open_pattern_designer",
        lambda self: static_calls.append(1),
    )
    monkeypatch.setattr(
        DynamicInputController,
        "open_dynamic_input_designer",
        lambda self: dynamic_calls.append(1),
    )
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)

    for button in (gui.btn_design_static_input, gui.btn_design_dynamic_input):
        assert button.parentWidget() is gui.toolbar_view
        assert not button.icon().isNull()
        assert button.text()

    assert gui.btn_design_static_input.text() == "Design static input"
    assert gui.btn_design_dynamic_input.text() == "Design dynamic input"

    gui.btn_design_static_input.click()
    gui.btn_design_dynamic_input.click()
    assert static_calls == [1]
    assert dynamic_calls == [1]
    design_actions = [
        action
        for action in gui.stim_editor.context_menu.actions()
        if action.text() in {"Design static input", "Design dynamic input"}
    ]
    assert [action.text() for action in design_actions] == [
        "Design static input",
        "Design dynamic input",
    ]
    for action in design_actions:
        action.trigger()
    assert static_calls == [1, 1]
    assert dynamic_calls == [1, 1]


def test_file_toolbar_holds_only_project_file_actions(qtbot: QtBot) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)

    actions = gui.toolbar_file.actions()
    texts = [a.text().replace("&", "") for a in actions if not a.isSeparator()]
    assert texts == ["New", "Open Project", "Import from Project", "Save Project"]
    assert actions[[a.text() for a in actions].index("&Save Project") - 1].isSeparator()
    data_texts = [a.text().replace("&", "") for a in gui.toolbar_data.actions()]
    assert data_texts[-2:] == ["Generate Synthetic Data...", "Manage Data"]


def test_playback_toolbar_separates_speed_from_transport_controls(
    qtbot: QtBot,
) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)

    actions = gui.toolbar_playback.actions()
    index = next(
        i for i, a in enumerate(actions) if a.text().replace("&", "") == "Skip to Start"
    )
    assert actions[index - 1].isSeparator()


def test_data_toolbar_has_no_data_pickers(qtbot: QtBot) -> None:
    """The Project tree replaced the toolbar's data combos (UI phase 01)."""
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    toolbar = gui.toolbar_data
    widgets = [toolbar.widgetForAction(a) for a in toolbar.actions()]
    assert not any(
        isinstance(w, QtWidgets.QComboBox | QtWidgets.QLabel) for w in widgets
    )
    assert gui.project_tree.isVisibleTo(gui)


def test_manage_data_action_is_in_the_data_menu(
    qtbot: QtBot,
) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)

    actions = gui.menu_data.actions()
    manage = next(a for a in actions if a.text().replace("&", "") == "Manage Data")
    manage.trigger()
    # Data is managed in the Project tree now: the action shows its Data branch.
    assert gui.project_tree.isVisibleTo(gui)
    assert gui.project_tree.view.currentIndex() == gui.project_tree.index_of(
        "section:data"
    )


def _make_gui_cellpose_result(
    mapping: dict[int, int] | None = None,
) -> Segmentation:
    segmentation = np.array(
        [
            [0, 0, 1],
            [0, 2, 2],
            [-1, -1, -1],
        ],
        dtype=np.int32,
    )
    return Segmentation(
        image_path=Path("cellpose.png"),
        label_image=segmentation,
        overlay_image=np.zeros((3, 3, 3), dtype=np.uint8),
        trace_data=None,
        spike_data=None,
        roi_ids=np.array([0, 1, 2], dtype=np.int32),
        stimulus_to_roi=mapping,
    )


def test_detach_context_menu_installed_on_panel_canvases(qtbot: QtBot) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)

    for widget in (
        gui.data_widget,
        gui.data_widget.heatmap_widget.widget,
        gui.heatmap_widget.widget,
        gui.custom_analysis_widget.canvas,
        gui.console_widget,
        gui.chat_widget.history_view,
    ):
        assert (
            widget.contextMenuPolicy() == QtCore.Qt.ContextMenuPolicy.CustomContextMenu
        )

    # The Spatial Footprints panel's own rendering canvas is excluded - a
    # right click there is its lasso-select gesture, not a detach request
    # (see test_overlay_view_left_click_selects_right_click_does_not in
    # tests/test_spatial_footprint_widget.py).
    assert (
        gui.spatial_footprint_widget.overlay_widget.overlay_view.widget.contextMenuPolicy()
        != QtCore.Qt.ContextMenuPolicy.CustomContextMenu
    )
    assert (
        gui.spatial_footprint_widget.overlay_widget.contextMenuPolicy()
        == QtCore.Qt.ContextMenuPolicy.CustomContextMenu
    )

    assert (
        gui.stim_editor.stim_widget.contextMenuPolicy()
        != QtCore.Qt.ContextMenuPolicy.CustomContextMenu
    )


def test_detached_chat_continues_the_docked_conversation(qtbot: QtBot) -> None:
    from neuroseq.llm.backend import Message
    from neuroseq.llm.backend import Role

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    gui.chat_widget._history = [Message(Role.USER, "hi"), Message(Role.ASSISTANT, "yo")]

    detached = detached_panels.build_fresh_chat_widget(gui)
    qtbot.addWidget(detached)

    assert detached._history == gui.chat_widget._history
    assert detached._project is gui.project
    assert "yo" in detached.history_view.toPlainText()


def test_detach_custom_analysis_before_anything_analyzed_shows_message(
    qtbot: QtBot,
    qmessagebox_calls: list,
) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)

    gui.detach_panel(gui.custom_analysis_widget, keep_original=False)

    assert qmessagebox_calls[-1]["name"] == "information"
    assert "nothing to detach" in qmessagebox_calls[-1]["title"].lower()
    assert gui.findChildren(DetachedPanelWindow) == []
    gui._close_confirmed = True


def _make_timed_project(n_timepoints: int, dt: float = 0.01) -> Project:
    project = Project()
    traces = TraceData(
        name="trace",
        traces=np.zeros((2, n_timepoints), dtype=np.float32),
        indices=np.arange(2, dtype=np.uint32),
        units="mV",
        dt=dt,
    )
    project.add_experiment(
        Experiment(
            name="exp",
            duration=n_timepoints * dt,
            timepoints=[],
            data=[traces],
        )
    )
    return project


def test_switching_project_tabs_restores_each_tabs_own_time_slider_position(
    qtbot: QtBot,
) -> None:
    gui = Gui()
    qtbot.addWidget(gui)
    # Give both tabs explicit time ranges, independently of startup providers.
    gui.active_workspace.load_project(_make_timed_project(100, dt=0.01), new_tab=False)
    tab1_project = _make_timed_project(500, dt=0.01)  # 5.0s

    gui._add_workspace(tab1_project)
    assert gui.time_slider.t_ms == 0  # a freshly opened tab has no history

    gui.time_slider.set_current_time_ms(3000)
    gui.project_tabs.setCurrentIndex(0)
    assert gui.time_slider.t_ms == 0  # tab0 was never scrubbed

    gui.time_slider.set_current_time_ms(200)
    gui.project_tabs.setCurrentIndex(1)
    assert gui.time_slider.t_ms == 3000

    gui.project_tabs.setCurrentIndex(0)
    assert gui.time_slider.t_ms == 200


def test_switching_to_tab_with_no_stim_arrays_still_updates_time_slider_range(
    qtbot: QtBot,
) -> None:
    # StimEditor.set_project() only emits limits_modified (which historically
    # drove the time-slider range) when the project has stim arrays. A tab
    # with none previously left the slider's range stale from whichever
    # project was active before it.
    gui = Gui()
    qtbot.addWidget(gui)
    tab1_project = _make_timed_project(500, dt=0.01)  # 5.0s
    assert not tab1_project.stim_arrays

    gui._add_workspace(tab1_project)

    assert gui.time_slider.t_max_ms == 5000


def test_closing_the_only_dirty_tab_prompts_to_save_then_opens_example_project(
    monkeypatch: MonkeyPatch, qtbot: QtBot
) -> None:
    gui = Gui()
    qtbot.addWidget(gui)
    assert len(gui.workspaces) == 1
    gui.project.mark_dirty()

    warn_calls: list[tuple] = []

    def _fake_warning(*args, **kwargs):
        warn_calls.append(args)
        return QtWidgets.QMessageBox.StandardButton.Discard

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _fake_warning)

    gui._close_tab(0)

    assert len(warn_calls) == 1  # asked about saving before replacing the tab
    assert len(gui.workspaces) == 1
    assert gui.project.project_name == "Getting Started Project"


def test_closing_the_only_clean_tab_opens_example_project_without_prompting(
    monkeypatch: MonkeyPatch, qtbot: QtBot
) -> None:
    gui = Gui()
    qtbot.addWidget(gui)
    assert len(gui.workspaces) == 1
    assert not gui.project.dirty

    warn_calls: list[tuple] = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *args, **kwargs: warn_calls.append(args),
    )

    gui._close_tab(0)

    assert warn_calls == []  # nothing unsaved, so no prompt was needed
    assert len(gui.workspaces) == 1
    assert gui.project.project_name == "Getting Started Project"


def _delivered(values: np.ndarray, name: str = "stim") -> InputData:
    """An input delivered on 3 neurons from t = 0 (one run)."""
    return InputData(
        name,
        "nS",
        0.001,
        (0, 1, 2),
        [InputSegment(0.0, np.asarray(values, np.float32), "run1", name)],
    )


def _stim_trace_overlay_project(
    delivered: np.ndarray | None = None,
) -> tuple[Project, TraceData]:
    """A design array and a data group whose traces came with the input
    ``delivered`` (zeros by default)."""
    project = Project()
    project.add_stim_array(
        StimArray(
            "stim",
            StimType.Excitation,
            np.zeros((10, 3), dtype=np.float32),
            "mV",
            0.001,
        )
    )
    trace_data = TraceData(
        name="traces",
        traces=np.zeros((3, 10), dtype=np.float32),
        indices=np.arange(3, dtype=np.uint32),
        units="mV",
        dt=0.001,
    )
    values = np.zeros((10, 3), np.float32) if delivered is None else delivered
    project.add_experiment(
        Experiment(
            name="Experiment",
            duration=0.01,
            timepoints=[0.01],
            data=[trace_data, _delivered(values)],
        )
    )
    return project, trace_data


def test_toggle_stim_trace_overlay_replaces_the_delivered_input_lane(
    qtbot: QtBot,
) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    project, _ = _stim_trace_overlay_project()
    gui.update_project(project)
    gui._apply_trace_selection("Experiment :: traces")
    gui._view_actions[gui.delivered_input_widget].trigger()
    lane = gui.delivered_input_widget

    assert gui.trace_widget._stim_overlay_graphic is None
    assert not lane.isHidden()

    gui.action_overlay_stim_on_traces.trigger()

    assert gui.trace_widget._stim_overlay_enabled
    assert gui.trace_widget._stim_overlay_graphic is not None
    assert lane.isHidden()
    # The input designer is not a data view: it stays.
    assert not gui.stim_editor.isHidden()

    gui.action_overlay_stim_on_traces.trigger()

    assert not gui.trace_widget._stim_overlay_enabled
    assert gui.trace_widget._stim_overlay_graphic is None
    assert not lane.isHidden()


def test_toggle_stim_trace_overlay_respects_a_hidden_lane(qtbot: QtBot) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    project, _ = _stim_trace_overlay_project()
    gui.update_project(project)
    gui._apply_trace_selection("Experiment :: traces")
    lane = gui.delivered_input_widget
    assert lane.isHidden()

    gui.action_overlay_stim_on_traces.trigger()
    assert lane.isHidden()

    gui.action_overlay_stim_on_traces.trigger()
    assert lane.isHidden()  # stays hidden, as it was before the overlay


def _overlay_values(widget) -> np.ndarray:
    assert widget._stim_overlay_graphic is not None
    return np.asarray(widget._stim_overlay_graphic.data.value)


def _all_data_trace_overlay_gui(qtbot: QtBot) -> tuple[ProjectWorkspace, Project]:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    delivered = np.zeros((10, 3), np.float32)
    delivered[2:4, 1] = 3.0
    project, _ = _stim_trace_overlay_project(delivered)
    gui.update_project(project)
    gui._apply_trace_selection("Experiment :: traces")
    gui.selection.set_any_data("Experiment :: traces [trace]")
    gui._view_actions[gui.data_widget].trigger()  # show the All data panel
    assert gui.data_widget.trace_widget.n_neurons == 3
    return gui, project


def test_trace_overlay_shows_the_input_delivered_in_the_data_group(
    qtbot: QtBot,
) -> None:
    """The overlay is what the network received with these traces, not the
    design array selected in the input designer."""
    gui, project = _all_data_trace_overlay_gui(qtbot)
    gui.action_overlay_stim_on_data_traces.trigger()
    rendered = _overlay_values(gui.data_widget.trace_widget)
    assert np.all(rendered[1, 2:4] == 3.0)

    # Editing (or switching) the design leaves the delivered input alone.
    project.replace_stim_values("stim", np.full((10, 3), 7.0, np.float32))
    gui.selection.set_input("stim")
    assert np.all(_overlay_values(gui.data_widget.trace_widget)[1, 2:4] == 3.0)
    assert not np.any(_overlay_values(gui.data_widget.trace_widget) == 7.0)


def test_trace_overlay_follows_the_shown_data_group(qtbot: QtBot) -> None:
    gui, project = _all_data_trace_overlay_gui(qtbot)
    other = np.zeros((10, 3), np.float32)
    other[0:5, 0] = 5.0
    project.add_experiment(
        Experiment(
            "Other",
            0.01,
            [0.01],
            [
                TraceData("traces", np.zeros((3, 10)), np.arange(3), "mV", 0.001),
                _delivered(other),
            ],
        )
    )
    gui.update_project(project)
    gui.action_overlay_stim_on_traces.trigger()
    gui.selection.set_trace("Other :: traces")
    assert np.all(_overlay_values(gui.trace_widget)[0, 0:5] == 5.0)
    gui.selection.set_trace("Experiment :: traces")
    assert np.all(_overlay_values(gui.trace_widget)[1, 2:4] == 3.0)


def test_all_data_trace_overlay_toggles_independently(qtbot: QtBot) -> None:
    """Issue #663: the All data panel's traces get their own input overlay."""
    gui, project = _all_data_trace_overlay_gui(qtbot)
    data_traces = gui.data_widget.trace_widget
    assert data_traces._stim_overlay_graphic is None

    gui.action_overlay_stim_on_data_traces.trigger()

    assert data_traces._stim_overlay_array is not None
    assert data_traces._stim_overlay_array.units == "nS"
    rendered = _overlay_values(data_traces)
    assert rendered.shape == (3, 10)
    assert np.all(rendered[1, 2:4] == 3.0)
    assert gui.trace_widget._stim_overlay_graphic is None
    assert not gui.action_overlay_stim_on_traces.isChecked()

    gui.action_overlay_stim_on_traces.trigger()
    gui.action_overlay_stim_on_data_traces.trigger()

    assert gui.trace_widget._stim_overlay_graphic is not None
    assert data_traces._stim_overlay_graphic is None


def test_trace_view_context_menu_toggles_overlay_and_syncs_toolbar(
    qtbot: QtBot,
) -> None:
    gui, _ = _all_data_trace_overlay_gui(qtbot)
    data_traces = gui.data_widget.trace_widget
    gui._view_actions[gui.delivered_input_widget].trigger()

    data_traces._rebuild_custom_analysis_menu()
    overlay_action = next(
        a
        for a in data_traces.context_menu.actions()
        if a.text() == "Overlay input on traces"
    )
    assert not overlay_action.isChecked()
    overlay_action.trigger()

    assert data_traces.stim_overlay_enabled
    assert data_traces._stim_overlay_graphic is not None
    assert gui.action_overlay_stim_on_data_traces.isChecked()
    assert not gui.action_overlay_stim_on_traces.isChecked()

    gui.trace_widget._rebuild_custom_analysis_menu()
    main_action = next(
        a
        for a in gui.trace_widget.context_menu.actions()
        if a.text() == "Overlay input on traces"
    )
    main_action.trigger()
    assert gui.action_overlay_stim_on_traces.isChecked()
    assert gui.trace_widget._stim_overlay_graphic is not None
    assert gui.delivered_input_widget.isHidden()


def test_detached_trace_views_keep_their_own_input_overlay(qtbot: QtBot) -> None:
    gui, project = _all_data_trace_overlay_gui(qtbot)
    gui.action_overlay_stim_on_data_traces.trigger()

    gui.detach_panel(gui.data_widget, keep_original=True)
    data_copy = gui._detached_panel_windows[-1].panel_widget
    assert isinstance(data_copy, DataWidget)
    assert data_copy.trace_widget.stim_overlay_enabled
    assert data_copy.trace_widget._stim_overlay_graphic is not None

    gui.detach_panel(gui.trace_widget, keep_original=True)
    trace_copy = gui._detached_panel_windows[-1].panel_widget
    assert isinstance(trace_copy, TraceWidget)
    assert not trace_copy.stim_overlay_enabled

    trace_copy.set_stim_overlay_enabled(True)
    data_copy.trace_widget.set_stim_overlay_enabled(False)
    assert trace_copy._stim_overlay_graphic is not None
    assert data_copy.trace_widget._stim_overlay_graphic is None
    assert gui.data_widget.trace_widget._stim_overlay_graphic is not None
    assert np.all(_overlay_values(trace_copy)[1, 2:4] == 3.0)


def test_gui_choose_fiji_path_forces_prompt(
    qtbot: QtBot, monkeypatch: MonkeyPatch
) -> None:
    import neuroseq.fiji as fiji_module

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)

    calls: list[dict] = []
    monkeypatch.setattr(
        fiji_module,
        "resolve_fiji_path",
        lambda parent, *, force_prompt=False: calls.append(
            {"parent": parent, "force_prompt": force_prompt}
        ),
    )
    gui.choose_fiji_path()
    assert calls == [{"parent": gui, "force_prompt": True}]


def test_gui_theme_menu_toggles_theme_and_persists(
    qtbot: QtBot, tmp_config_dir
) -> None:
    from neuroseq import theme as theme_module

    gui = ProjectWorkspace()
    gui.show()
    qtbot.addWidget(gui)
    qtbot.waitUntil(lambda: gui.isVisible(), timeout=WAIT_TIMEOUT_MS)

    # locate the Theme submenu in the Settings menu
    theme_menu = next(
        (
            action.menu()
            for action in gui.menu_settings.actions()
            if action.menu() is not None and "Theme" in action.text().replace("&", "")
        ),
        None,
    )
    assert theme_menu is not None
    labels = {action.text().replace("&", ""): action for action in theme_menu.actions()}
    assert set(labels) == {"Light", "Dark", "Retro light theme (beta)"}

    labels["Dark"].trigger()
    assert gui.settings.theme == theme_module.DARK
    assert gui.trace_widget._theme == theme_module.DARK
    assert gui.data_widget.spike_widget._theme == theme_module.DARK
    assert labels["Dark"].isChecked()

    app = QtWidgets.QApplication.instance()
    labels["Retro light theme (beta)"].trigger()
    assert gui.settings.theme == theme_module.RETRO
    assert gui.trace_widget._theme == theme_module.RETRO
    assert labels["Retro light theme (beta)"].isChecked()
    # the retro skin is driven by an application-wide stylesheet
    assert app is not None
    assert app.styleSheet() == theme_module.app_stylesheet(theme_module.RETRO)

    labels["Light"].trigger()
    # ... which is cleared again when leaving the retro skin
    assert app.styleSheet() == ""
    assert gui.settings.theme == theme_module.LIGHT
    assert gui.trace_widget._theme == theme_module.LIGHT
    assert labels["Light"].isChecked()


def test_gui_applies_persisted_theme_on_startup(qtbot: QtBot, tmp_config_dir) -> None:
    from neuroseq import theme as theme_module
    from neuroseq.gui_settings import GuiSettings

    # Persist a dark theme to the (temporary) config before launching.
    GuiSettings().theme = theme_module.DARK

    gui = ProjectWorkspace()
    gui.show()
    qtbot.addWidget(gui)
    qtbot.waitUntil(lambda: gui.isVisible(), timeout=WAIT_TIMEOUT_MS)

    assert gui.settings.theme == theme_module.DARK
    assert gui.trace_widget._theme == theme_module.DARK
    assert gui._theme_actions[theme_module.DARK].isChecked()


def test_gui_starts_in_retro_theme_without_config(qtbot: QtBot, tmp_config_dir) -> None:
    from neuroseq import theme as theme_module

    # No config has been written, so the GUI must come up in the default theme.
    gui = ProjectWorkspace()
    gui.show()
    qtbot.addWidget(gui)
    qtbot.waitUntil(lambda: gui.isVisible(), timeout=WAIT_TIMEOUT_MS)

    assert theme_module.DEFAULT == theme_module.RETRO
    assert gui.settings.theme == theme_module.RETRO
    assert gui.trace_widget._theme == theme_module.RETRO
    assert gui._theme_actions[theme_module.RETRO].isChecked()
    app = QtWidgets.QApplication.instance()
    assert app is not None
    assert app.styleSheet() == theme_module.app_stylesheet(theme_module.RETRO)
    gui.close()
    # leave the shared QApplication unskinned for the rest of the suite
    theme_module.apply_app_theme(app, theme_module.LIGHT)


def test_timeseries_panels_and_slider_share_one_width(qtbot: QtBot) -> None:
    """Stim editor, traces, spikes and the time slider must line up exactly.

    They share a time axis, so a sample at a given x in one panel has to sit
    at the same x in the others and under the slider handle. They live in one
    vertical splitter for that reason; the synapse / cell-segmentation column
    sits beside the whole stack rather than beside the stim editor alone.
    """
    gui = ProjectWorkspace()
    gui.show()
    qtbot.addWidget(gui)
    qtbot.waitUntil(lambda: gui.isVisible(), timeout=WAIT_TIMEOUT_MS)
    gui.trace_widget.setVisible(True)
    gui.spike_widget.setVisible(True)
    gui.data_widget.setVisible(True)
    qtbot.waitUntil(lambda: gui.spike_widget.isVisible(), timeout=WAIT_TIMEOUT_MS)

    panels: list[QtWidgets.QWidget] = [
        gui.stim_editor,
        gui.trace_widget,
        gui.spike_widget,
        gui.data_widget,
        gui.time_slider,
    ]
    widths = {panel.width() for panel in panels}
    lefts = {panel.mapTo(gui, QtCore.QPoint(0, 0)).x() for panel in panels}
    assert len(widths) == 1, f"panels have differing widths: {widths}"
    assert len(lefts) == 1, f"panels have differing left edges: {lefts}"
    # ...and they are genuinely narrower than the window, i.e. the right-hand
    # column is beside them rather than below.
    assert next(iter(widths)) < gui._main_scroll.widget().width()


def test_retro_time_slider_elapsed_side_is_green(qtbot: QtBot) -> None:
    from neuroseq import theme as theme_module

    stylesheet = theme_module.app_stylesheet(theme_module.RETRO)
    sub_page = stylesheet.split("QSlider::sub-page:horizontal")[1].split("}")[0]
    # The elapsed side of the groove is lit LCD green, not the dim groove color.
    assert theme_module._RETRO_LCD_FG in sub_page


def test_gui_open_example_project_menu_has_subsections(qtbot: QtBot) -> None:
    gui = ProjectWorkspace()
    gui.show()
    qtbot.addWidget(gui)
    qtbot.waitUntil(lambda: gui.isVisible(), timeout=WAIT_TIMEOUT_MS)

    # locate the "Open example project" submenu in the File menu
    example_menu = next(
        (
            action.menu()
            for action in gui.menu_file.actions()
            if action.menu() is not None
            and "Open example project" in action.text().replace("&", "")
        ),
        None,
    )
    assert example_menu is not None

    # its child submenus are the sections, each containing one action per project
    section_menus = {
        action.text().replace("&", ""): action.menu()
        for action in example_menu.actions()
        if action.menu() is not None
        and action.text().replace("&", "") != "By network kind"
    }
    assert list(section_menus) == list(example_projects)
    assert sum(len(menu.actions()) for menu in section_menus.values()) == sum(
        len(section_projects) for section_projects in example_projects.values()
    )
    assert "Getting Started Project" in example_projects["Basics"]


def test_gui_cellpose_import_action_is_in_the_data_menu(qtbot: QtBot) -> None:
    """Data coming in (imports, segmentation) lives in the Data menu (UI 02)."""
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)

    data_action_texts = [action.text() for action in gui.menu_data.actions()]
    assert "Cell &segmentation" in data_action_texts
    import_menu = next(
        action.menu()
        for action in gui.menu_data.actions()
        if action.menu() is not None and action.text() == "&Import"
    )
    assert import_menu is not None
    import_texts = [action.text() for action in import_menu.actions()]
    assert "&Input" in import_texts and "&Output" in import_texts
    assert "Cell &segmentation" not in import_texts
    file_texts = [action.text() for action in gui.menu_file.actions()]
    assert "&Import data" not in file_texts


def test_gui_has_no_export_graphics_menu(qtbot: QtBot) -> None:
    gui = ProjectWorkspace()
    gui.show()
    qtbot.addWidget(gui)
    qtbot.waitUntil(lambda: gui.isVisible(), timeout=WAIT_TIMEOUT_MS)

    submenus = {
        action.text().replace("&", ""): action.menu()
        for action in gui.menu_file.actions()
        if action.menu() is not None
    }
    assert "Export graphics" not in submenus

    assert "Export" in submenus
    assert submenus["Export"] is not None
    export_actions = {
        action.text().replace("&", "") for action in submenus["Export"].actions()
    }
    assert "Traces" not in export_actions
    assert "Spikes" not in export_actions


class _MainThreadCancelTrigger(QtCore.QObject):
    """Relay ``BackgroundIOWorker.progress`` (emitted on the worker thread)
    into a ``canceled`` emission that runs on the main thread, the way a
    real Cancel-button click would.

    Connecting the worker's cross-thread signal straight to a plain lambda
    (as this test used to) runs that lambda - and therefore its
    ``progress_dialog.canceled.emit()`` call, and everything ``_on_cancel``
    does in response, including direct QWidget mutations - on whichever
    thread emits ``progress``. Qt's AutoConnection can only auto-queue a
    cross-thread call onto a *QObject* receiver's own thread; a bare
    function/lambda has no thread affinity for it to detect, so PyQt just
    runs it synchronously, in-thread, instead. A bound method of a QObject
    living on the main thread (this class) gives AutoConnection something
    to detect, so it correctly queues the call onto the main thread instead
    - avoiding a background-thread QWidget mutation that is undefined
    behaviour in Qt and has been observed to hang/crash intermittently on
    macOS CI specifically (never reproduced on Linux, which tends to
    tolerate the violation silently)."""

    def __init__(self, progress_dialog: ToolbarProgressWidget) -> None:
        super().__init__()
        self._progress_dialog = progress_dialog

    @QtCore.Slot(int)
    def trigger(self, _value: int) -> None:
        self._progress_dialog.canceled.emit()


def test_create_new_project_calls_gc_collect(monkeypatch: MonkeyPatch) -> None:
    collect_calls = [0]
    sentinel_project = Project()
    loaded_project: list[Project] = []

    monkeypatch.setattr(
        "neuroseq.project_workspace.gc.collect",
        lambda: collect_calls.__setitem__(0, collect_calls[0] + 1),
    )
    monkeypatch.setattr(
        "neuroseq.project_workspace.default_project", lambda: sentinel_project
    )

    fake_gui: Any = SimpleNamespace(
        load_project=lambda project: loaded_project.append(project)
    )
    ProjectWorkspace._create_new_project(fake_gui)

    assert collect_calls[0] == 1
    assert loaded_project == [sentinel_project]


def test_prompt_save_before_action_branches(monkeypatch: MonkeyPatch) -> None:
    proceeded = [0]
    save_events: list[str] = []
    answer_box = {"answer": QtWidgets.QMessageBox.StandardButton.Cancel}

    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning", lambda *a, **k: answer_box["answer"]
    )

    def make_fake_gui() -> Any:
        project = Project()
        project.dirty = True

        def fake_save(on_success: Any = None) -> bool:
            save_events.append("save")
            project.dirty = False
            if on_success is not None:
                on_success(None)
            return True

        fake: Any = SimpleNamespace(_save_project=fake_save, project=project)
        fake._prompt_save_before_action = lambda title, message, proceed: (
            ProjectWorkspace._prompt_save_before_action(fake, title, message, proceed)
        )
        return fake

    def proceed() -> None:
        proceeded[0] += 1

    # Cancel: neither save nor proceed.
    ProjectWorkspace._prompt_save_before_action(make_fake_gui(), "T", "M", proceed)
    assert proceeded[0] == 0
    assert save_events == []

    # Discard: proceed immediately, without saving.
    answer_box["answer"] = QtWidgets.QMessageBox.StandardButton.Discard
    ProjectWorkspace._prompt_save_before_action(make_fake_gui(), "T", "M", proceed)
    assert proceeded[0] == 1
    assert save_events == []

    # Save: save first, then proceed via the on_success chain.
    answer_box["answer"] = QtWidgets.QMessageBox.StandardButton.Save
    ProjectWorkspace._prompt_save_before_action(make_fake_gui(), "T", "M", proceed)
    assert save_events == ["save"]
    assert proceeded[0] == 2


def test_prompt_save_before_action_asks_again_after_edits_during_save(
    monkeypatch: MonkeyPatch,
) -> None:
    """An edit made while the save ran keeps the project dirty: ask again
    instead of proceeding and dropping it."""
    answers = [
        QtWidgets.QMessageBox.StandardButton.Save,
        QtWidgets.QMessageBox.StandardButton.Cancel,
    ]
    prompts: list[object] = []

    def _fake_warning(*a: object, **k: object) -> QtWidgets.QMessageBox.StandardButton:
        prompts.append(a)
        return answers.pop(0)

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _fake_warning)
    project = Project()
    project.mark_dirty()

    def save_while_editing(on_success: Any = None) -> bool:
        change_count = project._change_count
        project.mark_dirty()  # edit lands while the save is writing
        if project._change_count == change_count:
            project.dirty = False
        on_success(None)
        return True

    fake: Any = SimpleNamespace(project=project, _save_project=save_while_editing)
    fake._prompt_save_before_action = lambda title, message, proceed: (
        ProjectWorkspace._prompt_save_before_action(fake, title, message, proceed)
    )
    proceeded = [0]

    ProjectWorkspace._prompt_save_before_action(
        fake, "T", "M", lambda: proceeded.__setitem__(0, 1)
    )

    assert len(prompts) == 2
    assert proceeded == [0]
    assert project.dirty


def test_prompt_save_before_action_skips_prompt_when_not_dirty(
    monkeypatch: MonkeyPatch,
) -> None:
    """No unsaved changes -> proceed right away, no Save/Discard/Cancel

    prompt at all (issue #535)."""
    warning_calls: list[object] = []

    def _fake_warning(*a: object, **k: object) -> QtWidgets.QMessageBox.StandardButton:
        warning_calls.append(a)
        return QtWidgets.QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _fake_warning)
    fake_gui: Any = SimpleNamespace(project=Project())  # dirty=False by default
    proceeded = [0]

    ProjectWorkspace._prompt_save_before_action(
        fake_gui, "T", "M", lambda: proceeded.__setitem__(0, 1)
    )

    assert warning_calls == []
    assert proceeded == [1]


def test_prompt_save_before_close_branches(monkeypatch: MonkeyPatch) -> None:
    save_callbacks: list[Any] = []
    closed = [0]
    answer_box = {"answer": QtWidgets.QMessageBox.StandardButton.Cancel}

    monkeypatch.setattr(
        QtWidgets.QMessageBox, "warning", lambda *a, **k: answer_box["answer"]
    )

    def fake_save(on_success: Any = None) -> bool:
        save_callbacks.append(on_success)
        return True

    dirty_project = Project()
    dirty_project.dirty = True
    fake_gui: Any = SimpleNamespace(
        _close_confirmed=False,
        _save_project=fake_save,
        close=lambda: closed.__setitem__(0, closed[0] + 1),
        project=dirty_project,
    )

    # Cancel: keep the app open.
    assert not ProjectWorkspace._prompt_save_before_close(fake_gui)
    assert not fake_gui._close_confirmed
    assert save_callbacks == []
    assert closed == [0]

    # Discard: close immediately.
    answer_box["answer"] = QtWidgets.QMessageBox.StandardButton.Discard
    assert ProjectWorkspace._prompt_save_before_close(fake_gui)
    assert fake_gui._close_confirmed
    assert save_callbacks == []
    assert closed == [0]

    # Save: block the current close, then close from the save success callback.
    fake_gui._close_confirmed = False
    answer_box["answer"] = QtWidgets.QMessageBox.StandardButton.Save
    assert not ProjectWorkspace._prompt_save_before_close(fake_gui)
    assert not fake_gui._close_confirmed
    assert len(save_callbacks) == 1
    assert closed == [0]

    # The callback closes again through the prompt instead of confirming
    # outright, so edits made during the save are asked about.
    save_callbacks[0](None)
    assert not fake_gui._close_confirmed
    assert closed == [1]


def test_prompt_save_before_close_skips_prompt_when_no_tab_is_dirty(
    monkeypatch: MonkeyPatch,
) -> None:
    """No open tab has unsaved changes -> close proceeds right away, no

    Save/Discard/Cancel prompt at all (issue #535)."""
    warning_calls: list[object] = []

    def _fake_warning(*a: object, **k: object) -> QtWidgets.QMessageBox.StandardButton:
        warning_calls.append(a)
        return QtWidgets.QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _fake_warning)
    # A standalone workspace owns one clean project.
    fake_gui: Any = SimpleNamespace(
        _close_confirmed=False,
        project=Project(),
    )

    assert ProjectWorkspace._prompt_save_before_close(fake_gui)

    assert warning_calls == []
    assert fake_gui._close_confirmed


def test_qmessagebox_calls_fixture_accepts_the_buttons_and_default_button_args(
    qmessagebox_calls: list[dict[str, str]],
) -> None:
    """Regression test: _prompt_save_before_close/_prompt_save_before_action
    call QMessageBox.warning(self, title, text, buttons, default_button) -
    5 positional args. The qmessagebox_calls fixture's mock used to accept
    only 3, so a dirty tab's close/save prompt raised a TypeError from
    inside a Qt event handler (e.g. closeEvent, or qtbot's end-of-test
    auto-close of a leftover widget) - a real crash risk, since an exception
    escaping a Qt virtual method override there is undefined behaviour
    rather than a normal test failure."""
    QtWidgets.QMessageBox.warning(
        None,
        "Close tab",
        "Closing this tab will discard any unsaved changes.",
        QtWidgets.QMessageBox.StandardButton.Save
        | QtWidgets.QMessageBox.StandardButton.Discard
        | QtWidgets.QMessageBox.StandardButton.Cancel,
        QtWidgets.QMessageBox.StandardButton.Save,
    )
    assert qmessagebox_calls == [
        {
            "name": "warning",
            "title": "Close tab",
            "text": "Closing this tab will discard any unsaved changes.",
        }
    ]


def test_load_example_project_calls_gc_collect(monkeypatch: MonkeyPatch) -> None:
    collect_calls = [0]
    generator_calls = [0]
    sentinel_project = Project()
    loaded_project: list[Project] = []

    monkeypatch.setattr(
        "neuroseq.project_workspace.gc.collect",
        lambda: collect_calls.__setitem__(0, collect_calls[0] + 1),
    )

    def generator() -> Project:
        generator_calls[0] += 1
        return sentinel_project

    fake_gui: Any = SimpleNamespace(
        load_project=lambda project: loaded_project.append(project)
    )
    ProjectWorkspace._load_example_project(fake_gui, generator)

    assert collect_calls[0] == 1
    assert generator_calls[0] == 1
    assert loaded_project == [sentinel_project]


def test_gui_toggle_grid(qtbot: QtBot) -> None:
    gui = ProjectWorkspace()
    gui.show()
    qtbot.addWidget(gui)
    qtbot.waitUntil(lambda: gui.isVisible(), timeout=WAIT_TIMEOUT_MS)
    widgets = [
        gui.stim_editor.stim_widget,
        gui.trace_widget,
        gui.spike_widget,
        gui.data_widget.trace_widget,
        gui.data_widget.spike_widget,
    ]
    assert all(widget.show_grid for widget in widgets)
    gui.toggle_grid(False)
    assert all(not widget.show_grid for widget in widgets)
    gui.toggle_grid(True)
    assert all(widget.show_grid for widget in widgets)


def test_gui_toggle_minimum_stimulus_size(qtbot: QtBot) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    stim_widget = gui.stim_editor.stim_widget
    assert stim_widget.keep_short_stimuli_visible
    gui.toggle_minimum_stimulus_size(False)
    assert not stim_widget.keep_short_stimuli_visible
    gui.toggle_minimum_stimulus_size(True)
    assert stim_widget.keep_short_stimuli_visible


class MockSaveLoadOptionsDialog:
    options = SaveLoadOptions(
        include_stim_arrays=True,
        include_model=True,
        include_simulation_data=True,
        include_experimental_data=True,
    )

    def __init__(self, *args, **kwargs) -> None:
        pass

    def exec(self) -> bool:
        return True


def test_gui_export_igor2_single_wave_csv(
    tmp_path: Path, monkeypatch: MonkeyPatch, qmessagebox_calls: list
) -> None:
    project = Project()
    stim_values = np.array(
        [
            [0.0, 10.0],
            [1.0, 20.0],
            [0.0, 30.0],
        ],
        dtype=np.float32,
    )
    project.add_stim_array(
        StimArray("stim", StimType.Excitation, stim_values, "pA", 0.001)
    )

    class MockIgor2SingleWaveExportDialog:
        def __init__(self, stim_name: str, stim_array: StimArray, parent=None) -> None:
            assert stim_name == "stim"
            assert stim_array is project.stim_arrays["stim"]
            self.experiment_name = "one_neuron_stim_example"
            self.selected_neuron_index = 1
            self.unit_override: str | None = None
            self.scaling_factor: float = 1.0
            self.as_sweeps: bool = False

        def exec(self) -> int:
            return QtWidgets.QDialog.DialogCode.Accepted

    output_path = tmp_path / "igor_export.csv"
    monkeypatch.setattr(
        stimulus_export_dialog_module,
        "Igor2SingleWaveExportDialog",
        MockIgor2SingleWaveExportDialog,
    )
    monkeypatch.setattr(
        stimulus_export_dialog_module,
        "getsavefilename",
        lambda *args: (f"{output_path}", "CSV file (*.csv)"),
    )

    fake_gui: Any = SimpleNamespace(
        project=project,
        selection=SimpleNamespace(input="stim"),
        logger=logging.getLogger("test_gui_export_igor2_single_wave_csv"),
    )

    stimulus_export_dialog_module.show_stimulus_export_dialog(
        fake_gui.project,
        "igor-single",
        parent=fake_gui,
        current_stim_name=fake_gui.selection.input,
    )

    assert output_path.exists()
    assert (
        output_path.read_text(encoding="utf-8")
        == "one_neuron_stim_example\n10.0\n20.0\n30.0\n"
    )
    assert len(qmessagebox_calls) == 1
    assert qmessagebox_calls[0]["name"] == "information"
    assert "export successful" in qmessagebox_calls[0]["title"].lower()


def test_gui_export_igor2_single_wave_ibw(
    tmp_path: Path, monkeypatch: MonkeyPatch, qmessagebox_calls: list
) -> None:
    import importlib

    binarywave = importlib.import_module("igor2.binarywave")
    project = Project()
    stim_values = np.array(
        [
            [0.0, 10.0],
            [1.0, 20.0],
            [0.0, 30.0],
        ],
        dtype=np.float32,
    )
    project.add_stim_array(
        StimArray("stim", StimType.Excitation, stim_values, "pA", 0.001)
    )

    class MockDialog:
        def __init__(self, stim_name: str, stim_array: StimArray, parent=None) -> None:
            assert stim_name == "stim"
            assert stim_array is project.stim_arrays["stim"]
            self.experiment_name = "stim_neuron_1"
            self.selected_neuron_index = 1
            self.unit_override: str | None = None
            self.scaling_factor: float = 1.0
            self.as_sweeps: bool = False

        def exec(self) -> int:
            return QtWidgets.QDialog.DialogCode.Accepted

    output_path = tmp_path / "stim_neuron_1.ibw"
    monkeypatch.setattr(
        stimulus_export_dialog_module, "Igor2SingleWaveExportDialog", MockDialog
    )
    monkeypatch.setattr(
        stimulus_export_dialog_module,
        "getsavefilename",
        lambda *args: (str(output_path), "Igor Binary Wave (*.ibw)"),
    )

    fake_gui: Any = SimpleNamespace(
        project=project,
        selection=SimpleNamespace(input="stim"),
        logger=logging.getLogger("test_gui_export_ibw"),
    )

    stimulus_export_dialog_module.show_stimulus_export_dialog(
        fake_gui.project,
        "igor-single",
        parent=fake_gui,
        current_stim_name=fake_gui.selection.input,
    )

    assert output_path.exists()
    loaded = binarywave.load(output_path)
    wave_data = loaded["wave"]["wData"].astype(np.float32)
    np.testing.assert_array_almost_equal(
        wave_data,
        np.array([10.0, 20.0, 30.0], dtype=np.float32),
        decimal=5,
    )
    assert len(qmessagebox_calls) == 1
    assert qmessagebox_calls[0]["name"] == "information"
    assert "export successful" in qmessagebox_calls[0]["title"].lower()


def test_gui_export_igor2_single_wave_ibw_with_as_sweeps_succeeds(
    tmp_path: Path, monkeypatch: MonkeyPatch, qmessagebox_calls: list
) -> None:
    import importlib

    binarywave = importlib.import_module("igor2.binarywave")
    project = Project()
    stim_values = np.tile(
        np.array([[1.0], [2.0], [3.0]], dtype=np.float32),
        (4, 1),
    )
    project.add_stim_array(
        StimArray("stim", StimType.Excitation, stim_values, "pA", 0.001)
    )

    class MockDialog:
        def __init__(self, stim_name: str, stim_array: StimArray, parent=None) -> None:
            self.experiment_name = "stim_sweeps"
            self.selected_neuron_index = 0
            self.unit_override: str | None = None
            self.scaling_factor: float = 1.0
            self.as_sweeps = True

        def exec(self) -> int:
            return QtWidgets.QDialog.DialogCode.Accepted

    output_path = tmp_path / "stim_sweeps.ibw"
    monkeypatch.setattr(
        stimulus_export_dialog_module, "Igor2SingleWaveExportDialog", MockDialog
    )
    monkeypatch.setattr(
        stimulus_export_dialog_module,
        "getsavefilename",
        lambda *args: (str(output_path), "Igor Binary Wave (*.ibw)"),
    )

    fake_gui: Any = SimpleNamespace(
        project=project,
        selection=SimpleNamespace(input="stim"),
        logger=logging.getLogger("test_gui_export_ibw_sweeps"),
    )

    stimulus_export_dialog_module.show_stimulus_export_dialog(
        fake_gui.project,
        "igor-single",
        parent=fake_gui,
        current_stim_name=fake_gui.selection.input,
    )

    loaded = binarywave.load(output_path)
    wave_data = loaded["wave"]["wData"].astype(np.float32)
    assert wave_data.shape == (3, 4)
    assert "Split into 4 sweeps × 3 samples." in qmessagebox_calls[0]["text"]


def test_gui_export_igor2_single_wave_ibw_as_sweeps_falls_back_for_non_periodic(
    tmp_path: Path, monkeypatch: MonkeyPatch, qmessagebox_calls: list
) -> None:
    import importlib

    binarywave = importlib.import_module("igor2.binarywave")
    project = Project()
    stim_values = np.arange(7, dtype=np.float32).reshape(7, 1)
    project.add_stim_array(
        StimArray("stim", StimType.Excitation, stim_values, "pA", 0.001)
    )

    class MockDialog:
        def __init__(self, stim_name: str, stim_array: StimArray, parent=None) -> None:
            self.experiment_name = "stim_aperiodic"
            self.selected_neuron_index = 0
            self.unit_override: str | None = None
            self.scaling_factor: float = 1.0
            self.as_sweeps = True

        def exec(self) -> int:
            return QtWidgets.QDialog.DialogCode.Accepted

    output_path = tmp_path / "stim_aperiodic.ibw"
    monkeypatch.setattr(
        stimulus_export_dialog_module, "Igor2SingleWaveExportDialog", MockDialog
    )
    monkeypatch.setattr(
        stimulus_export_dialog_module,
        "getsavefilename",
        lambda *args: (str(output_path), "Igor Binary Wave (*.ibw)"),
    )

    info_messages: list[str] = []
    monkeypatch.setattr(
        stimulus_export_dialog_module.logger,
        "info",
        lambda message, *args: info_messages.append(message % args),
    )
    fake_gui: Any = SimpleNamespace(
        project=project,
        selection=SimpleNamespace(input="stim"),
        logger=SimpleNamespace(
            info=lambda message, *args: info_messages.append(message % args)
        ),
    )

    stimulus_export_dialog_module.show_stimulus_export_dialog(
        fake_gui.project,
        "igor-single",
        parent=fake_gui,
        current_stim_name=fake_gui.selection.input,
    )

    loaded = binarywave.load(output_path)
    wave_data = loaded["wave"]["wData"].astype(np.float32)
    assert wave_data.ndim == 1
    assert any("no period was detected" in message for message in info_messages)


def test_gui_export_igor2_single_wave_requires_stim_data(
    qmessagebox_calls: list,
) -> None:
    fake_gui: Any = SimpleNamespace(
        project=Project(),
        selection=SimpleNamespace(input=""),
        logger=logging.getLogger(
            "test_gui_export_igor2_single_wave_requires_stim_data"
        ),
    )

    stimulus_export_dialog_module.show_stimulus_export_dialog(
        fake_gui.project,
        "igor-single",
        parent=fake_gui,
        current_stim_name=fake_gui.selection.input,
    )

    assert len(qmessagebox_calls) == 1
    assert qmessagebox_calls[0]["name"] == "information"
    assert "no input entities" in qmessagebox_calls[0]["title"].lower()


def test_gui_export_igor2_pxp_stim(
    tmp_path: Path, monkeypatch: MonkeyPatch, qmessagebox_calls: list
) -> None:
    project = Project()
    project.add_stim_array(
        StimArray(
            "exc",
            StimType.Excitation,
            np.ones((3, 2), dtype=np.float32),
            "pA",
            0.001,
        )
    )
    project.add_stim_array(
        StimArray(
            "inh",
            StimType.Inhibition,
            np.ones((3, 1), dtype=np.float32),
            "pA",
            0.001,
        )
    )

    class MockPxpDialog:
        def __init__(self, current_project: Project, parent=None) -> None:
            assert current_project is project
            self.selected_array_names = ["exc", "inh"]
            self.unit_override: str | None = None
            self.scaling_factor: float = 1.0

        def exec(self) -> int:
            return QtWidgets.QDialog.DialogCode.Accepted

    output_path = tmp_path / "stim_arrays.pxp"
    monkeypatch.setattr(
        stimulus_export_dialog_module, "Igor2PxpStimExportDialog", MockPxpDialog
    )
    monkeypatch.setattr(
        stimulus_export_dialog_module,
        "getsavefilename",
        lambda *args: (str(output_path), "Igor Packed Experiment (*.pxp)"),
    )

    fake_gui: Any = SimpleNamespace(project=project)

    stimulus_export_dialog_module.show_stimulus_export_dialog(
        fake_gui.project, "igor-pxp", parent=fake_gui
    )

    assert output_path.exists()
    assert len(qmessagebox_calls) == 1
    assert qmessagebox_calls[0]["name"] == "information"
    assert "export complete" in qmessagebox_calls[0]["title"].lower()


def test_gui_export_igor2_pxp_stim_requires_selection(
    monkeypatch: MonkeyPatch, qmessagebox_calls: list
) -> None:
    project = Project()
    project.add_stim_array(
        StimArray(
            "stim",
            StimType.Excitation,
            np.ones((3, 1), dtype=np.float32),
            "pA",
            0.001,
        )
    )

    class MockPxpDialog:
        def __init__(self, current_project: Project, parent=None) -> None:
            assert current_project is project
            self.selected_array_names: list[str] = []
            self.unit_override: str | None = None
            self.scaling_factor: float = 1.0

        def exec(self) -> int:
            return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(
        stimulus_export_dialog_module, "Igor2PxpStimExportDialog", MockPxpDialog
    )
    fake_gui: Any = SimpleNamespace(project=project)

    stimulus_export_dialog_module.show_stimulus_export_dialog(
        fake_gui.project, "igor-pxp", parent=fake_gui
    )

    assert len(qmessagebox_calls) == 1
    assert qmessagebox_calls[0]["name"] == "warning"
    assert "nothing selected" in qmessagebox_calls[0]["title"].lower()


def test_gui_export_igor2_single_wave_ibw_passes_unit_and_scaling(
    tmp_path: Path, monkeypatch: MonkeyPatch, qmessagebox_calls: list
) -> None:
    """Single-wave dialog's unit_override and scaling_factor reach the .ibw exporter."""
    import importlib

    binarywave = importlib.import_module("igor2.binarywave")
    project = Project()
    project.add_stim_array(
        StimArray(
            "stim",
            StimType.Excitation,
            np.array([[1.0], [2.0], [3.0]], dtype=np.float32),
            "pA",
            0.001,
        )
    )

    class MockDialog:
        def __init__(self, stim_name: str, stim_array: StimArray, parent=None) -> None:
            self.experiment_name = "scaled_wave"
            self.selected_neuron_index = 0
            self.unit_override = "mW/mm^2"
            self.scaling_factor = 10.0
            self.as_sweeps = False

        def exec(self) -> int:
            return QtWidgets.QDialog.DialogCode.Accepted

    output_path = tmp_path / "scaled_wave.ibw"
    monkeypatch.setattr(
        stimulus_export_dialog_module, "Igor2SingleWaveExportDialog", MockDialog
    )
    monkeypatch.setattr(
        stimulus_export_dialog_module,
        "getsavefilename",
        lambda *args: (str(output_path), "Igor Binary Wave (*.ibw)"),
    )

    fake_gui: Any = SimpleNamespace(
        project=project,
        selection=SimpleNamespace(input="stim"),
        logger=logging.getLogger("test_gui_export_ibw_extras"),
    )

    stimulus_export_dialog_module.show_stimulus_export_dialog(
        fake_gui.project,
        "igor-single",
        parent=fake_gui,
        current_stim_name=fake_gui.selection.input,
    )

    loaded = binarywave.load(output_path)
    wave_data = loaded["wave"]["wData"].astype(np.float32)
    np.testing.assert_array_almost_equal(
        wave_data,
        np.array([10.0, 20.0, 30.0], dtype=np.float32),
        decimal=5,
    )
    extended = bytes(loaded["wave"]["data_units"]).decode("ascii")
    assert extended == "mW/mm^2"


def test_gui_export_igor2_pxp_stim_passes_unit_and_scaling(
    tmp_path: Path, monkeypatch: MonkeyPatch, qmessagebox_calls: list
) -> None:
    """Dialog's unit_override and scaling_factor must flow into export_igor2_pxp."""
    project = Project()
    project.add_stim_array(
        StimArray(
            "exc",
            StimType.Excitation,
            np.ones((3, 1), dtype=np.float32),
            "pA",
            0.001,
        )
    )

    class MockPxpDialog:
        def __init__(self, current_project: Project, parent=None) -> None:
            assert current_project is project
            self.selected_array_names = ["exc"]
            self.unit_override = "mW/mm^2"
            self.scaling_factor = 3.0

        def exec(self) -> int:
            return QtWidgets.QDialog.DialogCode.Accepted

    output_path = tmp_path / "scaled.pxp"
    monkeypatch.setattr(
        stimulus_export_dialog_module, "Igor2PxpStimExportDialog", MockPxpDialog
    )
    monkeypatch.setattr(
        stimulus_export_dialog_module,
        "getsavefilename",
        lambda *args: (str(output_path), "Igor Packed Experiment (*.pxp)"),
    )

    captured: dict[str, Any] = {}

    def _fake_export(out, stims, **kwargs):
        captured["out"] = out
        captured["array_names"] = kwargs.get("array_names")
        captured["unit_override"] = kwargs.get("unit_override")
        captured["scaling_factor"] = kwargs.get("scaling_factor")
        out.write_bytes(b"")
        from neuroseq.export.exporter_igor2 import Igor2PxpExport

        return Igor2PxpExport(path=out, wave_names=["exc_n0"])

    monkeypatch.setattr(stimulus_export_dialog_module, "export_igor2_pxp", _fake_export)

    fake_gui: Any = SimpleNamespace(project=project)
    stimulus_export_dialog_module.show_stimulus_export_dialog(
        fake_gui.project, "igor-pxp", parent=fake_gui
    )

    assert captured["array_names"] == ["exc"]
    assert captured["unit_override"] == "mW/mm^2"
    assert captured["scaling_factor"] == 3.0


def _bind_import_helpers(fake_gui: Any) -> Any:
    """Give a SimpleNamespace GUI double the real import-completion helpers."""
    if not hasattr(fake_gui, "import_folders"):
        fake_gui.import_folders = None
    fake_gui._complete_import = MethodType(ProjectWorkspace._complete_import, fake_gui)
    fake_gui.complete_stimulus_import = MethodType(
        ProjectWorkspace.complete_stimulus_import, fake_gui
    )
    return fake_gui


def test_gui_import_igor2_wave_updates_selected_stim(
    monkeypatch: MonkeyPatch,
) -> None:
    project = Project()

    class MockPatchClampDataInputImportDialog:
        def __init__(
            self, dialog_project: Project, parent=None, import_folders=None
        ) -> None:
            assert dialog_project is project
            self.project = dialog_project
            self.selected_stim_name = "igor_wave"

        def deleteLater(self) -> None:
            pass

        def exec(self) -> int:
            self.project.add_stim_array(
                StimArray(
                    "igor_wave",
                    StimType.External,
                    np.array([[1.0], [2.0]], dtype=np.float32),
                    "pA",
                    0.001,
                )
            )
            return QtWidgets.QDialog.DialogCode.Accepted

    class FakeComboBox:
        def __init__(self) -> None:
            self._items: list[str] = []
            self._current_text = ""

        def clear(self) -> None:
            self._items = []
            self._current_text = ""

        def addItems(self, items: list[str]) -> None:
            self._items.extend(items)

        def setCurrentText(self, text: str) -> None:
            self._current_text = text

        def currentText(self) -> str:
            return self._current_text

    stim_combo = FakeComboBox()

    def _update_project(updated_project: Project) -> None:
        stim_combo.clear()
        stim_combo.addItems(list(updated_project.stim_arrays.keys()))

    fake_gui: Any = SimpleNamespace(
        project=project,
        selection=WorkspaceSelection(),
        update_project=_update_project,
    )

    monkeypatch.setattr(
        neuroseq.project_workspace,
        "PatchClampDataInputImportDialog",
        MockPatchClampDataInputImportDialog,
    )
    _bind_import_helpers(fake_gui)
    ProjectWorkspace.btn_import_patch_clamp_input_clicked(fake_gui)

    assert fake_gui.selection.input == "igor_wave"
    assert "igor_wave" in project.stim_arrays


def test_gui_import_igor2_trace_updates_selected_trace(
    monkeypatch: MonkeyPatch,
) -> None:
    import neuroseq.importers.patch_clamp_data_output_import_dialog

    project = Project()
    captured_data: list[TraceData | None] = []
    trace_widget = SimpleNamespace(n_neurons=0)

    def _set_trace_data(data: TraceData | None) -> None:
        captured_data.append(data)
        trace_widget.n_neurons = 0 if data is None else int(np.max(data.indices)) + 1

    trace_widget.set_data = _set_trace_data

    class MockPatchClampDataOutputImportDialog:
        def __init__(
            self, dialog_project: Project, parent=None, import_folders=None
        ) -> None:
            assert dialog_project is project
            self.project = dialog_project
            self.selected_experiment_name = "Experiment A"
            self.selected_trace_name = "Igor Trace"

        def deleteLater(self) -> None:
            pass

        def exec(self) -> int:
            self.project.add_experiment(
                Experiment(
                    name="Experiment A",
                    duration=0.002,
                    timepoints=[],
                    data=[
                        TraceData(
                            name="Igor Trace",
                            traces=np.array([[1.0, 2.0]], dtype=np.float32),
                            indices=np.array([0], dtype=np.uint32),
                            units="mV",
                            dt=0.001,
                        )
                    ],
                )
            )
            return QtWidgets.QDialog.DialogCode.Accepted

    class FakeComboBox:
        def __init__(self) -> None:
            self._items: list[str] = []
            self._current_text = ""

        def clear(self) -> None:
            self._items = []
            self._current_text = ""

        def addItems(self, items: list[str]) -> None:
            self._items.extend(items)

        def setCurrentText(self, text: str) -> None:
            self._current_text = text

        def currentText(self) -> str:
            return self._current_text

    trace_combo = FakeComboBox()

    def _update_project(updated_project: Project) -> None:
        trace_combo.clear()
        trace_combo.addItems(updated_project.get_data_names(TraceData))

    selection = WorkspaceSelection()
    fake_gui: Any = SimpleNamespace(
        project=project,
        selection=selection,
        trace_widget=trace_widget,
        update_project=_update_project,
        _focus_neuron_range=lambda n_neurons: None,
        _keep_cell_selection=lambda widget: None,
    )
    fake_gui._apply_trace_selection = lambda cmb_name: (
        ProjectWorkspace._apply_trace_selection(  # type: ignore[attr-defined]
            fake_gui, cmb_name
        )
    )
    # As the workspace does: a new trace selection is shown.
    selection.subscribe(
        lambda field, value: (
            fake_gui._apply_trace_selection(value) if field == "trace" else None
        )
    )

    monkeypatch.setattr(
        neuroseq.importers.patch_clamp_data_output_import_dialog,
        "PatchClampDataOutputImportDialog",
        MockPatchClampDataOutputImportDialog,
    )
    _bind_import_helpers(fake_gui)
    ProjectWorkspace.btn_import_patch_clamp_output_clicked(fake_gui)

    assert (fake_gui.selection.trace or "") == "Experiment A :: Igor Trace"
    assert "Experiment A" in project.experiments
    assert project.stim_arrays == {}
    assert captured_data[-1] is not None
    assert captured_data[-1].name == "Igor Trace"


def test_gui_import_igor2_trace_refreshes_existing_selected_trace_plot(
    monkeypatch: MonkeyPatch,
) -> None:
    import neuroseq.importers.patch_clamp_data_output_import_dialog

    project = Project()
    project.add_experiment(
        Experiment(
            name="Experiment A",
            duration=0.002,
            timepoints=[],
            data=[
                TraceData(
                    name="Igor Trace",
                    traces=np.array([[1.0, 2.0]], dtype=np.float32),
                    indices=np.array([0], dtype=np.uint32),
                    units="mV",
                    dt=0.001,
                )
            ],
        )
    )

    class MockPatchClampDataOutputImportDialog:
        def __init__(
            self, dialog_project: Project, parent=None, import_folders=None
        ) -> None:
            assert dialog_project is project
            self.project = dialog_project
            self.selected_experiment_name = "Experiment A"
            self.selected_trace_name = "Igor Trace"

        def deleteLater(self) -> None:
            pass

        def exec(self) -> int:
            trace_data = self.project.get_data("Experiment A :: Igor Trace", TraceData)
            assert trace_data is not None
            trace_data.traces = np.array(
                [[1.0, 2.0], [3.0, 4.0]],
                dtype=np.float32,
            )
            trace_data.indices = np.array([0, 5], dtype=np.uint32)
            return QtWidgets.QDialog.DialogCode.Accepted

    class FakeComboBox:
        def __init__(self, initial_text: str) -> None:
            self._items: list[str] = []
            self._current_text = initial_text

        def clear(self) -> None:
            self._items = []

        def addItems(self, items: list[str]) -> None:
            self._items.extend(items)

        def setCurrentText(self, text: str) -> None:
            self._current_text = text

        def currentText(self) -> str:
            return self._current_text

    captured_data: list[TraceData | None] = []
    focus_calls: list[int] = []
    trace_combo = FakeComboBox("Experiment A :: Igor Trace")
    selection = WorkspaceSelection()
    selection.set_trace("Experiment A :: Igor Trace")
    trace_widget = SimpleNamespace(n_neurons=0)

    def _set_trace_data_2(data: TraceData | None) -> None:
        captured_data.append(data)
        trace_widget.n_neurons = 0 if data is None else int(np.max(data.indices)) + 1

    trace_widget.set_data = _set_trace_data_2

    def _update_project(updated_project: Project) -> None:
        trace_combo.clear()
        trace_combo.addItems(updated_project.get_data_names(TraceData))

    fake_gui: Any = SimpleNamespace(
        project=project,
        selection=selection,
        trace_widget=trace_widget,
        update_project=_update_project,
        _focus_neuron_range=lambda n_neurons: focus_calls.append(n_neurons),
        _keep_cell_selection=lambda widget: None,
    )
    fake_gui._apply_trace_selection = lambda cmb_name: (
        ProjectWorkspace._apply_trace_selection(  # type: ignore[attr-defined]
            fake_gui, cmb_name
        )
    )

    monkeypatch.setattr(
        neuroseq.importers.patch_clamp_data_output_import_dialog,
        "PatchClampDataOutputImportDialog",
        MockPatchClampDataOutputImportDialog,
    )

    _bind_import_helpers(fake_gui)
    ProjectWorkspace.btn_import_patch_clamp_output_clicked(fake_gui)

    assert (fake_gui.selection.trace or "") == "Experiment A :: Igor Trace"
    assert captured_data[-1] is not None
    assert captured_data[-1].traces.shape == (2, 2)
    np.testing.assert_array_equal(
        captured_data[-1].indices,
        np.array([0, 5], dtype=np.uint32),
    )
    assert focus_calls[-1] == 6


def test_gui_imported_igor_stim_can_be_edited_by_click(
    monkeypatch: MonkeyPatch,
) -> None:
    class MockPatchClampDataInputImportDialog:
        def __init__(
            self, dialog_project: Project, parent=None, import_folders=None
        ) -> None:
            self.project = dialog_project
            self.selected_stim_name = "igor_wave"

        def deleteLater(self) -> None:
            pass

        def exec(self) -> int:
            self.project.add_stim_array(
                StimArray(
                    "igor_wave",
                    StimType.External,
                    np.zeros((4, 1), dtype=np.float32),
                    "pA",
                    0.001,
                )
            )
            return QtWidgets.QDialog.DialogCode.Accepted

    project = Project()
    draw_value = 3.0

    fake_editor: Any = SimpleNamespace(
        logger=SimpleNamespace(debug=lambda *args, **kwargs: None),
        current_stim_modifier=SimpleNamespace(
            stim_array=StimArray(
                "igor_wave",
                StimType.External,
                np.zeros((4, 1), dtype=np.float32),
                "pA",
                0.001,
            )
        ),
        mode=InteractMode.DRAW,
        draw_mode=DrawMode.DRAW,
        draw_stim_length=1,
        draw_stim=SimpleNamespace(
            draw_stim_type=neuroseq.stimulation.stim.DrawStimType.Constant
        ),
        _is_valid_slice=lambda neuron_slice, time_slice: True,
        draw_stim_region=lambda neuron_slice, time_slice, erase=False: (
            project.stim_arrays["igor_wave"].values.__setitem__(
                (time_slice, neuron_slice), 0.0 if erase else draw_value
            )
        ),
        _draw_drag_origin_time_index=None,
    )

    class FakeComboBox:
        def __init__(self) -> None:
            self._items: list[str] = []
            self._current_text = ""

        def clear(self) -> None:
            self._items = []
            self._current_text = ""

        def addItems(self, items: list[str]) -> None:
            self._items.extend(items)

        def setCurrentText(self, text: str) -> None:
            self._current_text = text
            if text in project.stim_arrays:
                fake_editor.current_stim_modifier = SimpleNamespace(
                    stim_array=project.stim_arrays[text]
                )

        def currentText(self) -> str:
            return self._current_text

    stim_combo = FakeComboBox()

    def _update_project(updated_project: Project) -> None:
        stim_combo.clear()
        stim_combo.addItems(list(updated_project.stim_arrays.keys()))

    fake_gui: Any = SimpleNamespace(
        project=project,
        selection=WorkspaceSelection(),
        update_project=_update_project,
    )
    monkeypatch.setattr(
        neuroseq.project_workspace,
        "PatchClampDataInputImportDialog",
        MockPatchClampDataInputImportDialog,
    )

    _bind_import_helpers(fake_gui)
    ProjectWorkspace.btn_import_patch_clamp_input_clicked(fake_gui)

    assert fake_editor.current_stim_modifier is not None
    assert fake_editor.current_stim_modifier.stim_array.name == "igor_wave"
    assert fake_gui.selection.input == "igor_wave"

    StimEditor.stim_widget_mouse_clicked(fake_editor, 0, 0, 1)  # type: ignore[arg-type]

    assert project.stim_arrays["igor_wave"].values[0, 0] == approx(draw_value)


def test_gui_set_neuron_refocuses_to_selected_trace_range() -> None:
    trace_data = TraceData(
        name="cellpose traces",
        traces=np.array([[1.0, 2.0]], dtype=np.float32),
        indices=np.array([0], dtype=np.uint32),
        units="mV",
        dt=0.1,
    )
    focus_calls: list[int] = []
    captured_data: list[TraceData | None] = []
    trace_widget = SimpleNamespace(n_neurons=0)

    def _set_trace_data(data: TraceData | None) -> None:
        captured_data.append(data)
        trace_widget.n_neurons = 0 if data is None else int(np.max(data.indices)) + 1

    trace_widget.set_data = _set_trace_data
    fake_gui: Any = SimpleNamespace(
        project=SimpleNamespace(
            get_data=lambda name, data_type: (
                trace_data if data_type is TraceData else None
            )
        ),
        trace_widget=trace_widget,
        _focus_neuron_range=lambda n_neurons: focus_calls.append(n_neurons),
        _keep_cell_selection=lambda widget: None,
    )

    ProjectWorkspace._apply_trace_selection(fake_gui, "Cellpose :: traces")

    assert captured_data == [trace_data]
    assert focus_calls == [1]


def test_gui_set_spike_refocuses_to_selected_spike_range() -> None:
    spike_data = SpikeData(
        name="cellpose spikes",
        spike_indices=np.array([0, 0, 0], dtype=np.int32),
        spike_times=np.array([0.1, 0.2, 0.3], dtype=np.float32),
    )
    focus_calls: list[int] = []
    captured_data: list[SpikeData | None] = []
    spike_widget = SimpleNamespace(n_neurons=0)

    def _set_spike_data(data: SpikeData | None) -> None:
        captured_data.append(data)
        spike_widget.n_neurons = (
            0 if data is None else int(np.max(data.spike_indices)) + 1
        )

    spike_widget.set_data = _set_spike_data
    fake_gui: Any = SimpleNamespace(
        project=SimpleNamespace(
            get_data=lambda name, data_type: (
                spike_data if data_type is SpikeData else None
            )
        ),
        spike_widget=spike_widget,
        _focus_neuron_range=lambda n_neurons: focus_calls.append(n_neurons),
        _keep_cell_selection=lambda widget: None,
    )

    ProjectWorkspace._apply_spike_selection(fake_gui, "Cellpose :: spikes")

    assert captured_data == [spike_data]
    assert focus_calls == [1]


def test_apply_spike_selection_does_not_auto_show_for_a_never_simulated_monitor() -> (
    None
):
    # A model that defines a spike monitor but was never simulated yields a
    # real (non-None) SpikeData with zero spikes - SpikeWidget.set_data()
    # itself treats that as empty and leaves .data unset. Auto-show must key
    # off that, not off get_data()'s non-None return, or every such project
    # pops the panel open with nothing in it.
    empty_spike_data = SpikeData(
        name="P",
        spike_indices=np.array([], dtype=np.int32),
        spike_times=np.array([], dtype=np.float32),
    )
    auto_show_calls: list[Any] = []
    spike_widget = SimpleNamespace(data=None, n_neurons=0)

    def _set_spike_data(data: SpikeData | None) -> None:
        spike_widget.data = (
            None if data is None or data.spike_times.shape[0] == 0 else data
        )

    spike_widget.set_data = _set_spike_data
    fake_gui: Any = SimpleNamespace(
        project=SimpleNamespace(get_data=lambda name, data_type: empty_spike_data),
        spike_widget=spike_widget,
        _focus_neuron_range=lambda n_neurons: None,
        _keep_cell_selection=lambda widget: None,
        _auto_show_widget=lambda widget: auto_show_calls.append(widget),
    )

    ProjectWorkspace._apply_spike_selection(fake_gui, "Simulation :: P")

    assert spike_widget.data is None
    assert auto_show_calls == []


def test_set_synapse_does_not_auto_show_for_a_never_simulated_monitor() -> None:
    empty_synapse_data = SynapseData(
        name="Ce / we",
        values=np.zeros((0, 0, 0), dtype=np.float32),
        timestamps=np.array([], dtype=np.float32),
    )
    auto_show_calls: list[Any] = []
    heatmap_widget = SimpleNamespace(data=None)

    def _set_heatmap_data(data: SynapseData | None) -> None:
        heatmap_widget.data = (
            None if data is None or data.values.shape[0] == 0 else data
        )

    heatmap_widget.set_data = _set_heatmap_data
    fake_gui: Any = SimpleNamespace(
        settings=SimpleNamespace(max_ram_synapse_plot_matrix=0),
        project=SimpleNamespace(
            max_ram_synapse_plot_matrix=0,
            get_data=lambda name, data_type: empty_synapse_data,
        ),
        heatmap_widget=heatmap_widget,
        _auto_show_widget=lambda widget: auto_show_calls.append(widget),
        data_views=SimpleNamespace(show_network_structure=lambda: None),
    )

    # set_synapse is @with_wait_cursor-wrapped, which touches the live
    # QApplication cursor - call the unwrapped function so this test doesn't
    # need a real Qt application.
    ProjectWorkspace.set_synapse.__wrapped__(fake_gui, "Simulation :: Ce / we")  # type: ignore[attr-defined]

    assert heatmap_widget.data is None
    assert auto_show_calls == []


def test_gui_set_data_refocuses_combined_trace_view() -> None:
    trace_data = TraceData(
        name="cellpose traces",
        traces=np.array([[1.0, 2.0]], dtype=np.float32),
        indices=np.array([0], dtype=np.uint32),
        units="mV",
        dt=0.1,
    )
    focus_calls: list[int] = []
    captured_data: list[TraceData | SpikeData | None] = []
    trace_widget = SimpleNamespace(n_neurons=0)
    spike_widget = SimpleNamespace(n_neurons=0)
    data_widget = SimpleNamespace(
        isVisible=lambda: True,
        trace_widget=trace_widget,
        spike_widget=spike_widget,
    )

    def _set_combined_data(data: TraceData | SpikeData | None) -> None:
        captured_data.append(data)
        trace_widget.n_neurons = 0
        spike_widget.n_neurons = 0
        if isinstance(data, TraceData):
            trace_widget.n_neurons = int(np.max(data.indices)) + 1
        elif isinstance(data, SpikeData):
            spike_widget.n_neurons = int(np.max(data.spike_indices)) + 1

    data_widget.set_data = _set_combined_data
    fake_gui: Any = SimpleNamespace(
        project=SimpleNamespace(
            get_data=lambda name, data_type: (
                trace_data if data_type is TraceData else None
            )
        ),
        data_widget=data_widget,
        _focus_neuron_range=lambda n_neurons: focus_calls.append(n_neurons),
        _keep_cell_selection=lambda widget: None,
    )

    ProjectWorkspace._apply_data_selection(fake_gui, "Cellpose :: traces [trace]")

    assert captured_data == [trace_data]
    assert focus_calls == [1]


class _RemapFakeGui:
    def __init__(self, project: Project) -> None:
        self.project = project
        self.last_segmentation_import: Segmentation | None = None

    def update_limits(self) -> None:
        pass


def _cellpose_result_with_mapping(
    mapping: dict[int, int] | None,
) -> Segmentation:
    return Segmentation(
        image_path=Path("dummy.png"),
        label_image=np.zeros((2, 2), dtype=np.int32),
        overlay_image=np.zeros((2, 2, 3), dtype=np.uint8),
        trace_data=None,
        spike_data=None,
        stimulus_to_roi=mapping,
    )


class MockAddExperimentDataDialog:
    append_to_experiment = False
    network_choice = None

    def __init__(self, *args, **kwargs) -> None:
        pass

    def exec(self) -> bool:
        return True


def test_gui_simulate_external_model(
    monkeypatch: MonkeyPatch,
    qtbot: QtBot,
    qmessagebox_calls: list,
    tmp_path: Path,
) -> None:
    sim_path = tmp_path / "model.py"
    sim_path.write_text(
        "from tests.python_model_stub import simulate_all_data as simulate\n"
    )
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    with qtbot.waitExposed(gui, timeout=WAIT_TIMEOUT_MS):
        gui.show()
    # load external simulation function
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(sim_path), "Python (*.py)"),
    )
    design_ms = (
        gui.stim_editor.stim_widget.n_timestamps * gui.stim_editor.stim_widget.dt_ms
    )
    assert design_ms == approx(2000, rel=2)
    # simulate for 10 seconds
    simulation_time_secs = 10
    gui.project_tree.add_network("python_model")  # Network ▸ Add ▸ Python model
    monkeypatch.setattr(
        neuroseq.run_controller,
        "ask_run_duration",
        lambda *a, **k: (simulation_time_secs, False),
    )
    monkeypatch.setattr(
        neuroseq.project_workspace,
        "AddExperimentDataDialog",
        MockAddExperimentDataDialog,
    )
    gui.run_controller.run_for()  # the loaded model is active
    qtbot.waitUntil(lambda: not gui._background_job.busy, timeout=WAIT_TIMEOUT_MS)
    simulation_time_ms = simulation_time_secs * 1000
    # The run delivers a copy of the protocol: the design keeps its length.
    assert (
        gui.stim_editor.stim_widget.n_timestamps * gui.stim_editor.stim_widget.dt_ms
        == approx(design_ms)
    )
    # select the newly added simulation data in the dropdowns
    gui.set_neuron(gui.selection.options(gui.project, "trace")[-1])
    gui.set_spike(gui.selection.options(gui.project, "spike")[-1])
    gui.set_synapse(gui.selection.options(gui.project, "synapse")[-1])
    assert gui.trace_widget.n_neurons == 32
    assert gui.trace_widget.n_timestamps == 2000
    assert gui.spike_widget.n_neurons == 32
    assert gui.spike_widget.dt_ms == approx(simulation_time_ms / 2000, rel=2)
    assert gui.heatmap_widget.data is not None
    assert gui.heatmap_widget.timestamps is not None
    assert gui.heatmap_widget.timestamps[-1] == approx(simulation_time_ms, rel=2)


def test_a_routine_block_on_a_busy_tab_fails_instead_of_stalling(
    qtbot: QtBot,
) -> None:
    """Routine blocks run on the tab's background job: when it is busy the
    block fails with the reason (the routine stops instead of stalling)."""
    from neuroseq.stimulation.dynamic_input.routine_session import RoutineSession
    from tests.python_model_stub import create_project

    gui = ProjectWorkspace()
    gui.load_project(create_project(), new_tab=False)
    qtbot.addWidget(gui)
    gui.show()
    qtbot.waitUntil(gui.isVisible, timeout=WAIT_TIMEOUT_MS)
    release = threading.Event()
    gui._dispatch_io_task(
        lambda report: release.wait(WAIT_TIMEOUT_MS / 1000), "Busy", lambda _: None
    )
    gui.run_controller.attach_executors()
    network = gui.project.active_network()
    assert network is not None
    session = RoutineSession(gui.project, network.id, group="routine")
    stim = next(iter(gui.project.stim_arrays.values()))
    failures: list[str] = []
    handle = session.run_idle(stim, 0.01)
    handle.on_failed(failures.append)

    assert failures == ["another operation is already in progress"]
    release.set()
    qtbot.waitUntil(lambda: not gui._background_job.busy, timeout=WAIT_TIMEOUT_MS)


def test_toolbar_progress_does_not_auto_hide_at_maximum(qtbot: QtBot) -> None:
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    gui.show()
    qtbot.waitUntil(gui.isVisible, timeout=WAIT_TIMEOUT_MS)
    pd = gui.progress_dialog
    pd.setRange(0, 100)
    pd.setValue(50)
    pd.show()
    qtbot.wait(10)  # let the deferred show settle (offscreen QPA)

    # Reaching the maximum must not hide the bar mid-operation.
    pd.setValue(100)
    assert pd.isVisible()
    assert pd.value() == 100

    # Teardown still hides it explicitly.
    pd.reset()
    assert pd.isHidden()


def _gui_chip(project, continuity=None):
    """A fake spiking network standing in for a neuromorphic chip (refactor 09)."""
    from neuroseq.core.capabilities import StateContinuity
    from tests.fake_network import FakeNetwork
    from tests.fake_network import spiking_capabilities
    from tests.fake_network import threshold_readout

    network = FakeNetwork(
        n_neurons=2,
        name="Chip",
        capabilities=spiking_capabilities(continuity or StateContinuity.EPISODIC),
        readout_factory=threshold_readout(0.5),
    )
    project.add_network(network)
    return network


def _routine_inputs(project, network) -> list:
    """The inputs stored in the network's routine data groups."""
    return [
        d
        for name, group in project.experiments.items()
        if group.network_id == network.id and "rheobase" in name
        for d in group.data
        if isinstance(d, InputData)
    ]


def test_file_export_offers_traces_and_spikes_as_numpy_arrays(
    qtbot: QtBot, mocker
) -> None:
    from neuroseq.export import numpy_export_dialog

    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    submenus = {
        action.text().replace("&", ""): action.menu()
        for action in gui.menu_file.actions()
        if action.menu() is not None
    }
    actions = {
        action.text().replace("&", ""): action
        for action in submenus["Export"].actions()
    }
    opened = mocker.patch.object(numpy_export_dialog.NumpyExportDialog, "exec")
    for label in ("Traces as NumPy Array…", "Spikes as NumPy Array…"):
        actions[label].trigger()
    assert opened.call_count == 2


def test_renaming_a_data_group_in_the_tree_updates_the_selection(
    qtbot: QtBot, test_experiments: list[Experiment], monkeypatch: MonkeyPatch
) -> None:
    """#654: a rename in the Project tree shows up in the shown data names."""
    gui = ProjectWorkspace()
    qtbot.addWidget(gui)
    gui.project.add_experiment(test_experiments[0])
    gui.update_project(gui.project)
    trace_name = test_experiments[0].data[0].name
    gui.btn_manage_data_clicked()
    assert gui.project_tree.isVisibleTo(gui)
    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getText", lambda *a, **k: ("Calcium", True)
    )
    gui.project_tree.rename(gui.project_tree.require_node("group:e1"))
    names = lambda: gui.selection.options(gui.project, "trace")  # noqa: E731
    assert f"Calcium :: {trace_name}" in names()
    assert gui.selection.trace == f"Calcium :: {trace_name}"
    assert all(not item.startswith("e1 ::") for item in names())
    gui.project.history.undo()
    qtbot.waitUntil(
        lambda: gui.project_tree.node("group:e1") is not None,
        timeout=WAIT_TIMEOUT_MS,
    )
    assert f"e1 :: {trace_name}" in names()
    gui._close_confirmed = True


def _import_patch_clamp(gui, tmp_path, monkeypatch, *, pxp_then_escape: bool):
    """Import a patch-clamp recording as a new data group "patch": a CSV file
    (the dialog accepts itself) or one wave of a .pxp session that the user
    then dismisses with Escape, which rejects the dialog."""
    import neuroseq.importers.patch_clamp_data_output_import_dialog as module
    from neuroseq.importers.importer_patch_clamp_data import IgorPxpLoadReport
    from neuroseq.importers.importer_patch_clamp_data import IgorWave

    values = np.linspace(-70, 20, 2000)
    if pxp_then_escape:
        path = tmp_path / "recording.pxp"
        path.write_bytes(b"fake")
        wave = IgorWave("vm", values, 1e-4, "mV", "s", "ibw")
        monkeypatch.setattr(module, "is_pxp_file", lambda _: True)
        monkeypatch.setattr(
            module,
            "load_igor_pxp_file",
            lambda _: IgorPxpLoadReport(waves={"root/vm": wave}, skipped=[]),
        )
    else:
        path = tmp_path / "patch.csv"
        path.write_text("vm\n" + "\n".join(str(v) for v in values))

    def run(dialog):
        dialog._load_file(str(path))
        dialog.new_experiment_name_edit.setText("patch")
        if pxp_then_escape:
            dialog.pxp_wave_list.setCurrentRow(0)
        dialog._import_file()
        if pxp_then_escape:
            assert not dialog.result()  # the session keeps the dialog open
            dialog.reject()
        return dialog.result()

    monkeypatch.setattr(module.PatchClampDataOutputImportDialog, "exec", run)
    gui.btn_import_patch_clamp_output_clicked()


def _assert_inputs_and_data_shown(gui: ProjectWorkspace, *groups: str) -> None:
    editor = gui.stim_editor
    assert gui.selection.options(gui.project, "input") == ["offset"]
    assert gui.selection.input == "offset"
    assert editor.stim_widget.graphic is not None
    traces = gui.selection.options(gui.project, "trace")
    for group in groups:
        assert any(label.startswith(f"{group} ::") for label in traces), traces


def test_patch_clamp_import_dismissed_after_import_still_refreshes(
    qtbot, tmp_path, monkeypatch
):
    gui = _open_getting_started_from_file(qtbot, tmp_path, monkeypatch)

    _import_patch_clamp(gui, tmp_path, monkeypatch, pxp_then_escape=True)

    assert "patch" in gui.project.experiments
    _assert_inputs_and_data_shown(gui, "patch")
    assert gui.selection.trace == "patch :: vm"
    gui._close_confirmed = True
