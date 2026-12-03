"""Menus and toolbars of a project workspace, by object:

    File · Network · Run · Data · Routines · View · Settings · Tools · Help

File is about the project file, Network about the networks, Run about
running the active network (the run bar is its toolbar), Data about data
coming in and its management, Routines about designing inputs. The actions
call the workspace and its controllers; nothing here holds state.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import qtawesome as qta
from qtpy import QtCore
from qtpy import QtGui
from qtpy import QtWidgets

from neuroseq import theme as theme_module
from neuroseq.example_projects import example_projects
from neuroseq.icon_manager import icons
from neuroseq.network_gui_registry import add_unavailable_reason
from neuroseq.network_gui_registry import addable_substrate_guis
from neuroseq.project_tree_model import Action
from neuroseq.run_bar import RunBar
from neuroseq.startup_dialog import start_with
from neuroseq.utils import add_action

if TYPE_CHECKING:
    from neuroseq.project_workspace import ProjectWorkspace

#: Top-level menus in menu-bar order (attribute name, title).
MENUS = (
    ("menu_file", "&File"),
    ("menu_network", "&Network"),
    ("menu_run", "&Run"),
    ("menu_data", "&Data"),
    ("menu_routines", "R&outines"),
    ("menu_view", "&View"),
    # Tools sits between Settings and Help (issue #535).
    ("menu_settings", "Se&ttings"),
    ("menu_tools", "&Tools"),
    ("menu_help", "&Help"),
)


def _toolbar(ws: ProjectWorkspace, title: str) -> QtWidgets.QToolBar:
    toolbar = QtWidgets.QToolBar(title)
    ws._configure_toolbar_icon_style(toolbar)
    return toolbar


def create_menus_and_toolbars(ws: ProjectWorkspace) -> None:
    """The menu bar, the toolbars and the run bar (before the panes exist)."""
    menu_bar = ws.menuBar()
    assert menu_bar is not None
    menu_bar.setStyleSheet("QMenuBar::item { padding: 3px 6px; margin: 0px; }")
    for attribute, title in MENUS:
        menu = menu_bar.addMenu(title)
        assert menu is not None
        setattr(ws, attribute, menu)
    ws.toolbar_file = _toolbar(ws, "File")
    ws.addToolBar(ws.toolbar_file)
    ws.run_bar = RunBar(ws.run_controller, ws)
    ws.addToolBar(ws.run_bar)
    ws.toolbar_playback = _toolbar(ws, "Playback")
    ws.addToolBar(ws.toolbar_playback)
    ws.toolbar_data = _toolbar(ws, "Data")
    ws.addToolBar(ws.toolbar_data)
    ws.toolbar_view = _toolbar(ws, "View")
    ws.addToolBarBreak()
    ws.addToolBar(ws.toolbar_view)
    _data_toolbar(ws, ws.toolbar_data)


def create_actions(ws: ProjectWorkspace) -> None:
    """Fill the menus and toolbars (after the panes exist)."""
    _file(ws, ws.menu_file, ws.toolbar_file)
    _network(ws, ws.menu_network)
    _run(ws, ws.menu_run)
    _data(ws, ws.menu_data, ws.toolbar_data)
    _routines(ws, ws.menu_routines)
    _view(ws, ws.menu_view, ws.toolbar_view)
    _settings(ws, ws.menu_settings)
    _tools(ws, ws.menu_tools)
    _help(ws, ws.menu_help)
    _replay_analysis(ws)


# ---------------------------------------------------------------------- File
def _file(ws: ProjectWorkspace, menu: QtWidgets.QMenu, toolbar: QtWidgets.QToolBar):
    add_action(
        "&New", ws.btn_new_clicked, menu, toolbar, shortcut="Ctrl+N", icon="mdi6.file"
    )
    examples = menu.addMenu("Open example &project")
    assert examples is not None
    for section, section_projects in example_projects.items():
        section_menu = examples.addMenu(section)
        assert section_menu is not None
        for name, generator in section_projects.items():
            add_action(
                name,
                lambda _checked=False, g=generator: ws._load_example_project(g),
                section_menu,
            )
    _examples_by_kind(ws, examples)
    new_with = menu.addMenu("New project &with")
    assert new_with is not None
    for kind, label in start_with():
        add_action(
            label.lstrip("…"),
            lambda _c=False, k=kind: ws.new_project_with(k),
            new_with,
        )
    add_action(
        "&Open Project",
        ws.btn_open_clicked,
        menu,
        toolbar,
        shortcut="Ctrl+O",
        icon="mdi6.folder-open",
    )
    add_action(
        "Import &from Project",
        ws.btn_import_clicked,
        menu,
        toolbar,
        shortcut="None",
        icon="mdi6.file-import",
    )
    toolbar.addSeparator()
    add_action(
        "&Save Project",
        ws.btn_save_clicked,
        menu,
        toolbar,
        shortcut="Ctrl+S",
        icon="mdi6.content-save",
    )
    add_action(
        "Save Project &As...",
        ws.btn_save_as_clicked,
        menu,
        icon="mdi6.content-save-edit",
    )
    export_menu = menu.addMenu("E&xport")
    assert export_menu is not None
    add_action(
        "&Patch Clamp Input",
        ws.btn_export_patch_clamp_stim_clicked,
        export_menu,
        icon="mdi6.waveform",
    )
    add_action(
        "&Optogenetic Input",
        ws.btn_export_light_stimulus_clicked,
        export_menu,
        icon="mdi6.file-code",
    )
    export_menu.addSeparator()
    add_action(
        "&Traces as NumPy Array…",
        lambda: ws.btn_export_numpy_clicked("traces"),
        export_menu,
        icon="mdi6.chart-line",
    )
    add_action(
        "&Spikes as NumPy Array…",
        lambda: ws.btn_export_numpy_clicked("spikes"),
        export_menu,
        icon="mdi6.chart-scatter-plot",
    )
    menu.addSeparator()
    add_action("E&xit", ws.btn_exit_clicked, menu, icon="mdi6.exit-to-app")


# ------------------------------------------------------------------- Network
def _network(ws: ProjectWorkspace, menu: QtWidgets.QMenu) -> None:
    add_menu = menu.addMenu("&Add")
    assert add_menu is not None
    add_menu.setToolTipsVisible(True)

    def fill_add_menu() -> None:
        add_menu.clear()
        for kind, gui in addable_substrate_guis().items():
            action = add_menu.addAction(icons.icon(gui.icon), gui.label)
            assert action is not None
            reason = add_unavailable_reason(ws.project, kind)
            action.setEnabled(reason is None)
            if reason:
                action.setToolTip(reason)
            action.triggered.connect(
                lambda _c=False, k=kind: ws.project_tree.add_network(k)
            )

    add_menu.aboutToShow.connect(fill_add_menu)
    fill_add_menu()
    ws.action_edit_network = add_action(
        "&Edit…",
        lambda: _edit_menu_network(ws),
        menu,
        shortcut="Ctrl+E",
        icon="ph.polygon-light",
    )
    tree = ws.project_tree
    ws.action_rename_network = add_action(
        "&Rename…", lambda: tree.act_on_menu_network("rename"), menu
    )
    ws.action_remove_network = add_action(
        "Re&move…", lambda: tree.act_on_menu_network("remove"), menu
    )
    ws.action_make_active = add_action(
        "Make &active", lambda: tree.act_on_menu_network("make_active"), menu
    )
    menu.addSeparator()
    ws.action_calibration = add_action(
        "&Calibration…", ws.edit_network_calibration, menu
    )
    menu.addSeparator()
    ws.action_store_checkpoint = add_action(
        "&Store checkpoint",
        ws.run_controller.store_checkpoint,
        menu,
        shortcut="Ctrl+Shift+S",
        icon="mdi6.timeline-check-outline",
    )
    ws.action_restore_checkpoint = add_action(
        "Res&tore checkpoint",
        ws.run_controller.restore_checkpoint,
        menu,
        icon="mdi.ray-start-arrow",
    )
    menu.addSeparator()
    add_action("&Links…", tree.show_links, menu, icon="mdi6.link-variant")
    add_action("Show in &Project tree", ws.show_networks, menu)
    menu.aboutToShow.connect(lambda: refresh_network_actions(ws))


def refresh_network_actions(ws: ProjectWorkspace) -> None:
    """Enable the Network menu's actions for the network it acts on."""
    node = ws.project_tree.menu_network_node()
    ws.action_rename_network.setEnabled(node is not None)
    ws.action_remove_network.setEnabled(node is not None)
    ws.action_make_active.setEnabled(
        node is not None and Action.MAKE_ACTIVE in node.actions
    )
    checkpoints = ws.run_controller.checkpoint_network() is not None
    for action in (ws.action_store_checkpoint, ws.action_restore_checkpoint):
        action.setEnabled(checkpoints)
        action.setToolTip(
            "" if checkpoints else "No network of this project supports checkpoints."
        )


def _edit_menu_network(ws: ProjectWorkspace) -> None:
    """Network ▸ Edit…: the network's configuration editor (the Brian2 model
    editor for Brian2 networks and for a project without networks)."""
    node = ws.project_tree.menu_network_node()
    if node is None or node.payload["substrate"] == "brian2":
        ws.btn_edit_clicked()
    elif node.payload["substrate"] == "python_model":
        ws.project.set_active_network(node.payload["network_id"])
        ws.btn_edit_clicked()
    else:
        ws.project_tree.edit_network(node)


# ----------------------------------------------------------------------- Run
def _run(ws: ProjectWorkspace, menu: QtWidgets.QMenu) -> None:
    bar = ws.run_bar
    controller = ws.run_controller
    for action, shortcut in (
        (bar.action_run, "Ctrl+R"),
        (bar.action_run_for, "Ctrl+Shift+R"),
        (bar.action_stop, None),
    ):
        if shortcut:
            action.setShortcut(QtGui.QKeySequence(shortcut))
            action.setShortcutContext(QtCore.Qt.ShortcutContext.WindowShortcut)
        menu.addAction(action)
    menu.addSeparator()
    ws.menu_run_on = QtWidgets.QMenu("Run &on…", menu)
    ws.menu_run_on.aboutToShow.connect(controller.fill_run_on_menu)
    menu.addMenu(ws.menu_run_on)
    add_action("Run on &several networks…", controller.run_on_several_networks, menu)
    menu.addSeparator()
    playback = menu.addMenu("&Playback")
    assert playback is not None
    _playback(ws, playback, ws.toolbar_playback)


def _playback(
    ws: ProjectWorkspace, menu: QtWidgets.QMenu, toolbar: QtWidgets.QToolBar
) -> None:
    slider = ws.time_slider
    add_action(
        "&Set Playback Speed",
        ws.btn_playback_speed_clicked,
        menu,
        toolbar,
        icon="mdi6.speedometer",
    )
    menu.addSeparator()
    toolbar.addSeparator()
    add_action(
        "&Skip to Start", slider.skip_to_start, menu, toolbar, icon="mdi6.skip-previous"
    )
    add_action("&Stop", slider.stop, menu, toolbar, icon="mdi6.stop")
    add_action(
        "&Play / Pause",
        slider.toggle_pause,
        menu,
        toolbar,
        shortcut="Space",
        icon="mdi6.play-pause",
    )
    add_action("&Skip to End", slider.skip_to_end, menu, toolbar, icon="mdi6.skip-next")


# ---------------------------------------------------------------------- Data
def _data_toolbar(ws: ProjectWorkspace, toolbar: QtWidgets.QToolBar) -> None:
    # The input array operations button goes here once the input editor
    # exists (ProjectWorkspace._add_stim_array_ops_button_to_data_toolbar).
    # What the views show is picked in the Project tree.
    ws._stim_array_ops_anchor_action = toolbar.addSeparator()
    ws.action_overlay_stim_on_traces = add_action(
        "Overlay input on traces",
        ws._toggle_stim_trace_overlay,
        None,
        toolbar,
        icon="mdi6.layers-outline",
        checkable=True,
    )
    ws.action_overlay_stim_on_data_traces = add_action(
        "Overlay input on All data traces",
        ws._toggle_data_stim_trace_overlay,
        None,
        toolbar,
        icon="mdi6.layers-outline",
        checkable=True,
    )


def _data(
    ws: ProjectWorkspace, menu: QtWidgets.QMenu, toolbar: QtWidgets.QToolBar
) -> None:
    import_menu = menu.addMenu("&Import")
    assert import_menu is not None
    inputs = import_menu.addMenu("&Input")
    assert inputs is not None
    add_action(
        "&Optogenetics",
        ws.btn_import_syscon2_seq_clicked,
        inputs,
        icon="mdi6.file-import-outline",
    )
    add_action(
        "&Patch Clamp",
        ws.btn_import_patch_clamp_input_clicked,
        inputs,
        icon="mdi6.waveform",
    )
    outputs = import_menu.addMenu("&Output")
    assert outputs is not None
    add_action(
        "&Calcium Imaging (raw .tif)",
        ws.btn_import_tif_clicked,
        outputs,
        icon="mdi.waves",
    )
    add_action(
        "Calcium Imaging (&Suite2p outputs)",
        ws.btn_import_suite2p_data_clicked,
        outputs,
        icon="mdi.waves",
    )
    add_action(
        "&Patch Clamp",
        ws.btn_import_patch_clamp_output_clicked,
        outputs,
        icon="mdi6.waveform",
    )
    toolbar.addSeparator()
    add_action(
        "Generate Synthetic &Data...",
        ws.btn_generate_synthetic_data_clicked,
        menu,
        toolbar,
        shortcut="Ctrl+G",
        icon="mdi6.microsoft-xbox-controller-view" if hasattr(qta, "icon") else None,
    )
    add_action(
        "Cell &segmentation",
        ws.btn_import_cellpose_data_clicked,
        menu,
        icon="mdi6.image-edit-outline",
    )
    menu.addSeparator()
    add_action(
        "&Manage Data", ws.btn_manage_data_clicked, menu, toolbar, icon="mdi6.beaker"
    )


# ------------------------------------------------------------------ Routines
def _routines(ws: ProjectWorkspace, menu: QtWidgets.QMenu) -> None:
    add_action(
        "Design &static input…",
        ws.static_input_controller.open_pattern_designer,
        menu,
        icon="mdi6.pencil-box-outline",
    )
    add_action(
        "Design &dynamic input…",
        ws.dynamic_input_controller.open_dynamic_input_designer,
        menu,
        icon="mdi6.pencil-box-multiple-outline",
    )


# ---------------------------------------------------------------------- View
def _view(
    ws: ProjectWorkspace, menu: QtWidgets.QMenu, toolbar: QtWidgets.QToolBar
) -> None:
    ws._view_actions = {}
    ws._view_actions[ws.project_tree] = add_action(
        "Show &Project tree",
        ws._set_project_tree_visible,
        menu,
        toolbar,
        icon="mdi6.file-tree-outline",
        checkable=True,
        is_checked=ws.settings.project_tree_visible,
    )
    ws._view_actions[ws.network_panel] = add_action(
        "Show &Network panel",
        lambda toggled: _set_network_panel_visible(ws, toggled),
        menu,
        toolbar,
        icon="mdi6.card-account-details-outline",
        checkable=True,
        is_checked=ws.settings.network_panel_visible,
    )
    for name, widget, icon, is_checked in [
        ("&Input", ws.stim_editor, "mdi6.chart-timeline", True),
        ("&Traces", ws.trace_widget, "mdi.waves", False),
        ("&Spikes", ws.spike_widget, "ph.barcode-light", False),
        ("&Data", ws.data_widget, "mdi6.chart-donut", False),
        ("Network s&tructure", ws.network_structure_view, "mdi6.graph-outline", False),
        ("&Slice views", ws.spatial_footprint_widget, "mdi6.movie-open", True),
        ("&Custom Analysis", ws.custom_analysis_widget, "mdi6.chart-histogram", False),
        ("&Console", ws.console_widget, "mdi6.console", True),
        ("&Chat", ws.chat_widget, "mdi6.robot-happy-outline", False),
    ]:
        w: QtWidgets.QWidget = widget  # type: ignore[assignment]
        ws._view_actions[w] = add_action(
            f"Show {name}",
            lambda toggled, w=w: ws._set_widget_visible(w, toggled),
            menu,
            toolbar,
            icon=icon,
            checkable=True,
            is_checked=is_checked,
        )
    # Keep the child handle addressable for existing integrations and
    # detach requests; both imaging tabs belong to the same panel action.
    ws._view_actions[ws.calcium_video_widget] = ws._view_actions[
        ws.spatial_footprint_widget
    ]
    # The heatmap is the structure view's Connectivity tab.
    ws._view_actions[ws.heatmap_widget] = ws._view_actions[ws.network_structure_view]
    menu.addSeparator()
    toolbar.addSeparator()
    add_action(
        "Toggle Selection Text",
        ws.toggle_selection_text,
        menu,
        toolbar,
        icon="mdi6.format-text",
        checkable=True,
        is_checked=True,
    )
    add_action(
        "Toggle Grid",
        ws.toggle_grid,
        menu,
        toolbar,
        icon="mdi6.grid",
        checkable=True,
        is_checked=True,
    )
    add_action(
        "Keep Short Inputs Visible (4 px)",
        ws.toggle_minimum_stimulus_size,
        menu,
        toolbar,
        icon="mdi6.square-medium",
        checkable=True,
        is_checked=True,
    )
    menu.addSeparator()
    toolbar.addSeparator()
    # A genuine toggle, so it joins the other view actions directly
    # (reused by reference - see stim_editor.py's comment on the action).
    menu.addAction(ws.stim_editor.action_show_all_stim_arrays)
    toolbar.addAction(ws.stim_editor.action_show_all_stim_arrays)
    _design_buttons(ws, toolbar)


def _set_network_panel_visible(ws: ProjectWorkspace, toggled: bool) -> None:
    ws._set_widget_visible(ws.network_panel, toggled)
    if ws.settings.network_panel_visible != toggled:
        ws.settings.network_panel_visible = toggled


def _design_buttons(ws: ProjectWorkspace, toolbar: QtWidgets.QToolBar) -> None:
    """Design static/dynamic input as labelled buttons (issue #535): a plain
    icon glyph for "start designing a stimulus" is not self-explanatory."""
    ws.btn_design_static_input = QtWidgets.QPushButton("Design static input")
    ws.btn_design_static_input.setToolTip(
        "Draw a static input pattern across neurons and time"
    )
    icons.set_widget_icon(ws.btn_design_static_input, "mdi6.pencil-box-outline")
    ws.btn_design_static_input.clicked.connect(
        ws.static_input_controller.open_pattern_designer
    )
    toolbar.addWidget(ws.btn_design_static_input)
    ws.btn_design_dynamic_input = QtWidgets.QPushButton("Design dynamic input")
    ws.btn_design_dynamic_input.setToolTip(
        "Design a dynamic input routine (e.g. STDP, rheobase)"
    )
    icons.set_widget_icon(
        ws.btn_design_dynamic_input, "mdi6.pencil-box-multiple-outline"
    )
    ws.btn_design_dynamic_input.clicked.connect(
        ws.dynamic_input_controller.open_dynamic_input_designer
    )
    toolbar.addWidget(ws.btn_design_dynamic_input)


# ------------------------------------------------------ Tools/Settings/Help
def _tools(ws: ProjectWorkspace, menu: QtWidgets.QMenu) -> None:
    add_action("&Open Fiji", ws.btn_open_fiji_clicked, menu, icon="mdi6.microscope")
    add_action(
        "Open &Cellpose", ws.btn_open_cellpose_clicked, menu, icon="mdi6.dots-hexagon"
    )
    menu.addSeparator()
    add_action("&Change Fiji Path…", ws.choose_fiji_path, menu)


def _settings(ws: ProjectWorkspace, menu: QtWidgets.QMenu) -> None:
    add_action(
        "&Settings…",
        lambda: ws.open_settings(),
        menu,
        shortcut="Ctrl+,",
        icon="mdi6.cog-outline",
    )
    theme_menu = menu.addMenu("&Theme")
    assert theme_menu is not None
    ws._theme_action_group = QtGui.QActionGroup(ws)
    ws._theme_action_group.setExclusive(True)
    current = theme_module.normalize_theme(ws.settings.theme)
    ws._theme_actions = {}
    for label, name in (
        ("&Light", theme_module.LIGHT),
        ("&Dark", theme_module.DARK),
        ("&Retro light theme (beta)", theme_module.RETRO),
    ):
        action = add_action(
            label,
            lambda _checked=False, theme=name: ws.apply_theme(theme),
            theme_menu,
            checkable=True,
            is_checked=(name == current),
        )
        ws._theme_action_group.addAction(action)
        ws._theme_actions[name] = action


def _help(ws: ProjectWorkspace, menu: QtWidgets.QMenu) -> None:
    add_action(
        "&Documentation",
        ws.open_documentation,
        menu,
        shortcut="F1",
        icon="mdi6.book-open-variant",
    )
    add_action(
        "&Keyboard shortcuts",
        lambda: show_shortcuts(ws),
        menu,
        icon="mdi6.keyboard-outline",
    )
    add_action("&Source Code", ws.open_source_code, menu, icon="mdi6.code-braces")
    menu.addSeparator()
    add_action("&About", ws.about, menu)


#: Example projects whose network is not a Brian2 model (by title).
EXAMPLE_KINDS = {
    "ELISE Sequence Learning Network": "Python models",
    "Sinus Offset External Simulator": "Python models",
    "PyNN AdEx Neuromorphic Network": "Python models",
    "Brian2 run as a Python model": "Python models",
}


def _examples_by_kind(ws: ProjectWorkspace, examples: QtWidgets.QMenu) -> None:
    """The example projects again, grouped by the kind of network they use."""
    examples.addSeparator()
    by_kind = examples.addMenu("By network &kind")
    assert by_kind is not None
    groups: dict[str, list] = {}
    for section_projects in example_projects.values():
        for name, generator in section_projects.items():
            kind = EXAMPLE_KINDS.get(name, "Brian2 models")
            groups.setdefault(kind, []).append((name, generator))
    for kind, entries in groups.items():
        sub = by_kind.addMenu(kind)
        assert sub is not None
        for name, generator in entries:
            add_action(
                name,
                lambda _c=False, g=generator: ws._load_example_project(g),
                sub,
            )


def shortcuts_text(ws: ProjectWorkspace) -> str:
    """Every menu action with a keyboard shortcut, menu by menu."""
    lines = []
    for attribute, title in MENUS:
        menu = getattr(ws, attribute)
        entries = [
            (a.text().replace("&", ""), a.shortcut().toString())
            for a in _leaf_actions(menu)
            if not a.shortcut().isEmpty()
        ]
        if entries:
            lines.append(title.replace("&", ""))
            lines += [f"    {text}: {keys}" for text, keys in entries]
    return "\n".join(lines)


def _leaf_actions(menu: QtWidgets.QMenu) -> list:
    actions = []
    for action in menu.actions():
        sub = action.menu()
        actions.extend(_leaf_actions(sub) if sub is not None else [action])
    return actions


def show_shortcuts(ws: ProjectWorkspace) -> None:
    QtWidgets.QMessageBox.information(ws, "Keyboard shortcuts", shortcuts_text(ws))


def _replay_analysis(ws: ProjectWorkspace) -> None:
    """Left-toolbar one-click ELiSe target MSE."""
    ws.elise_replay_action = add_action(
        "Analyse ELiSe Replay (target MSE)",
        ws._analyse_elise_replay,
        toolbar=ws.toolbar_stim_editor,
        icon="mdi6.delta",
    )
    ws.elise_replay_action.setToolTip(
        "Compute the paper-style replay MSE and correlation against "
        "the binary teaching pattern, on the output-neuron firing "
        "rate. Requires an ELiSe project with a completed simulation."
    )
    ws.elise_protocol_action = add_action(
        "Run ELiSe Protocol (learning curves)",
        ws._run_elise_protocol,
        toolbar=ws.toolbar_stim_editor,
        icon="mdi6.school-outline",
    )
    ws.elise_protocol_action.setToolTip(
        "Train the ELiSe network on the teaching pattern and measure the "
        "paper's train + replay learning curves (Kriener et al. 2024, "
        "Fig. 2b/c). Requires an ELiSe project with 'opsin_exc' and "
        "'opsin_inh' inputs."
    )
    ws._refresh_elise_replay_action()
