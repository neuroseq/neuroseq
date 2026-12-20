# Software-agnostic core: lab software lives in device and processing plugins

NeuroSeq's shared code names no lab software. SysCon2/HOLO4D and ScanImage are
**device plugins**, Cellpose and Suite2p are **processing plugins**, and network
substrates stay **substrate plugins**. Each is a package with an `adapter.py`
exposing `ADAPTER` and an optional `gui/` exposing its Qt contributions.

Handoff: `.ai_dev/handoffs/software_agnostic_core.txt`. Review: `.ai_dev/reviews/software_agnostic_core.txt`.

## Layout

| Path                                                      | Role                                                                                                                                                         |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `core/plugins.py`                                         | `PluginRegistry` (bundled modules + entry points; failures listed with their reason)                                                                         |
| `core/devices.py`, `core/processing.py`                   | registries: `devices()`, `device(key)`, `devices_with_role` (`DeviceRole.STIMULATOR` / `IMAGER`); `tools()` (`ProcessingRole.SEGMENTER` / `TRACE_EXTRACTOR`) |
| `segmentation.py`                                         | generic `Segmentation` (`label_image`, `roi_ids`, `stimulus_to_roi`) + AOI types; archive keys unchanged                                                     |
| `devices/syscon2/`, `devices/scanimage/`                  | everything of that software: client/connection, exporter/importer, panels; `gui/` gives `DEVICE_GUI` (`LabDevice`), `ACTIONS`, optional `cli.py`             |
| `processing/cellpose/`, `processing/suite2p/`             | segmentation and trace extraction; the raw-TIFF pipeline asks the registry for a segmenter and a trace extractor                                             |
| `substrates/slice/`                                       | generic slice: stimulator/imager by device key; `device_settings[key]`; slice operations in `project_ops.py` (off `Project`)                                 |
| `network_gui_registry.py`                                 | `LabDevice`, `PluginAction` (menus, toolbar, dropped file suffixes; `visible` / `enabled` / `idle_only`), `SubstrateGui`                                     |
| `device_control/workspace_devices.py`, `device_status.py` | app-level connections from `lab_devices()`; status-bar indicators and popovers                                                                               |

## Behaviour

- **Rules** (`tests/test_import_layering.py`): R6, shared code names no lab software (empty allowlist); R7, plugins never import each other.
- **Slice device settings.** Each device reads and writes its own keys of a slice's state (`state_from_metadata` / `state_to_metadata`). Keys no available device claims (its plugin is missing) are kept in `SliceState.unclaimed_metadata` and saved back; devices declare their keys with `state_metadata_keys()`.
- **Robust startup.** A plugin `cli` module that fails to import or has no `handle_cli` is logged and skipped. A device whose connection fails is left out (`WorkspaceDevices.unavailable` holds the reason; opening it says why), and so are substrate tools that need it. Without an imager the Imaging views use channel 1 (`selected_imaging_channel`).
- **Dropped files** run their plugin action only when its menu entry could: visible, enabled, and idle if `idle_only`; otherwise the user is told why.
- **Import from another project.** A network an existing one can `adopt` is taken over; the others go through `add_network` (fresh id on collision, unique name, per-project limit; the left-out ones are listed). Imported data groups and their runs' provenance follow their network's id.
- **Unavailable networks** give only their own substrate's reason.
- **Analysis plugins** brought by substrates are checked against the built-in ids and reserve their own against user plugins; a name or id brought twice loads once.
- **Settings.** `GuiSettings.plugin_settings` per plugin key; adapters migrate old config keys.

## Known follow-ups

- A version-2 project's flat SysCon2 keys are lost on save when the SysCon2 plugin itself fails to load (keeping them would name lab software in slice code).
- `read_import` reads every network to keep the simulated ones (rare, one extra read).
- CLAUDE.md and docs/ still list the moved modules (docs pass).

## Tests

`test_import_layering.py` (R6, R7), `test_plugin_hooks.py` (actions, CLI modules, plugin names/ids, tools of failed devices), `test_device_status.py` (failing devices on a whole tab), `test_drop_import.py`, `test_slice_adapter.py` (missing device's settings), `test_project_archive_v3.py` (import ids/names/limit/data, unavailable reason), `test_analysis_plugins.py`, `test_archive_compat.py`.
