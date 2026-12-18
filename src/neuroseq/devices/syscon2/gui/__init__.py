"""Qt contributions of the SysCon2 device plugin: the device (status-bar
indicator) and its tool of each project tab, the SysCon2 panel."""

from __future__ import annotations

from typing import Any

from neuroseq.network_gui_registry import ExternalConnection
from neuroseq.network_gui_registry import PluginAction
from neuroseq.network_gui_registry import WorkspaceTool


def _create(parent: Any) -> Any:
    from neuroseq.devices.syscon2.session import SysCon2Link

    return SysCon2Link(parent)


def _tool(context: Any) -> WorkspaceTool:
    """This tab's SysCon2 panel: its connection controls, the host that
    delivers stimulation blocks (recorded by the imager's acquisition) and
    the export settings."""
    from neuroseq.devices.syscon2.gui.panel import SysCon2Panel
    from neuroseq.devices.syscon2.session import SysCon2Session

    panel = SysCon2Panel(
        parent=context.parent,
        settings=context.settings,
        manager=SysCon2Session(context.devices, context.parent),
    )
    panel.set_current_stim_provider(context.current_stim)
    return WorkspaceTool(
        panel,
        connection_kind="syscon2",
        connection_widget=panel.connection_widget,
        set_project=panel.set_project,
        busy_reason=lambda: panel.busy_reason,
        shutdown=panel.shutdown,
        stimulation_host=panel.stimulation_host,
        lease_holder=panel.lease_holder,
        recording_metadata=panel.recording_metadata,
        open_export_settings=panel.open_export_settings,
        targets_changed=panel.targets_changed,
    )


def _settings_page(settings: Any, parent: Any) -> Any:
    from neuroseq.devices.syscon2.gui.settings_page import SysCon2SettingsPage

    return SysCon2SettingsPage(settings, parent)


def import_sequence(workspace: Any, path: Any = None) -> None:
    """Import ▸ Input ▸ Optogenetics: a SysCon2 sequence as an input array."""
    from neuroseq.devices.syscon2.gui.import_dialog import Syscon2ImportDialog

    dialog = Syscon2ImportDialog(
        workspace.project, parent=workspace, import_folders=workspace.import_folders
    )
    workspace.complete_stimulus_import(dialog, path)


DEVICE_GUI = ExternalConnection(
    "syscon2",
    "SysCon2 (HOLO4D)",
    "SysCon2",
    _create,
    lambda link: bool(link.is_connected),
    lambda link: (link.manager.connected, link.manager.disconnected),
    workspace_tool=_tool,
    settings_page=_settings_page,
    actions=(
        PluginAction(
            "import_input",
            "&Optogenetics",
            import_sequence,
            icon="mdi6.file-import-outline",
            file_suffixes=(".seq",),
            file_description="SysCon2 sequences (.seq)",
        ),
    ),
)
