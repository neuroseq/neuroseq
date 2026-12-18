# Biological network — four plugin roles, "slice" renamed

A biological network (formerly the "slice" substrate) is built from up to four
plugins, one per **role**: a **stimulator** delivers input blocks, an
**imager** records the field of view, a **segmenter** finds the cells and a
**trace extractor** turns recordings into per-cell traces. Every role is
optional; what the network can do follows from which roles are filled. The
network stores plugin **keys** (plus each plugin's settings) and looks the
plugins up when they are used, so users connect their own software by
installing a plugin package (entry point), not by forking NeuroSeq.

Handoff: `.ai_dev/handoffs/biological_network_roles.txt`. Review: `.ai_dev/reviews/biological_network_roles.txt`.
Commits: B1 6fc31586, B2 2e0a598e, B3 bde3b9a0, B4 2ecfb4e3, B5 9eb45e54, B6 ece425eb, B7 12230977, review fixes fa12fef8 (PR #686).

## Files

| Path                                                                   | Change                                                                                                                                                                                                                                                               |
| ---------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `substrates/biological_network/` (was `substrates/slice/`)             | `BiologicalNetwork`, `BiologicalNetworkState`, `BiologicalNetworkAdapter`, `biological_network_ops`, setup panel and views controller renamed; kind `"biological_network"`, `legacy_kinds = ("slice",)`                                                              |
| `core/substrates.py`                                                   | legacy kinds: `current_kind()` maps a former kind to the adapter now registering it; archives naming `"slice"` load                                                                                                                                                  |
| `gui_settings.py`                                                      | settings stored under a former kind are read (migrated) for the current one                                                                                                                                                                                          |
| `core/roles.py` (new)                                                  | role names; `Stimulator` / `Imager` / `Segmenter` / `TraceExtractor` protocols; `REQUIRED` / `OPTIONAL` members; `conformance(plugin, role)` → missing members                                                                                                       |
| `core/plugins.py`, `core/devices.py`, `core/processing.py`             | `PluginRegistry.with_role` leaves out plugins that do not conform (one warning each); `devices_with_role` / `tools_with_role`                                                                                                                                        |
| `substrates/biological_network/roles.py` (new)                         | `plugins_for`, `first_plugin_key`, `default_plugin_key`, `set_default_plugins`, `chosen_key`, `plugin_of`, `why_unavailable`, `fill_defaults`, `ROLE_LABELS`                                                                                                         |
| `substrates/biological_network/state.py`                               | `roles` dict saved per network (`None` = default, `""` = none); `device_settings` → `plugin_settings` (all four roles); `state_from_metadata(saved=True)` keeps the pre-roles meaning (first plugin of each role); `preparation_id` (old `slice_id` read)            |
| `substrates/biological_network/adapter.py`                             | accessors `stimulator()` / `imager()` / `segmenter()` / `trace_extractor()`, `plugin_key`, `set_plugin`; capabilities from the roles; `apply_settings` → default plugins; `attach_network` fills defaults; `direct_options()` names only the network's own extractor |
| `substrates/biological_network/project_ops.py`, `imaging_ops`          | `role_plugin` / `why_role_unavailable`; imports, recordings, segmentation and extraction use the network's plugins (data-only use keeps the default tool)                                                                                                            |
| `project.py`                                                           | `Project.set_network_plugin(network_id, role, key)`                                                                                                                                                                                                                  |
| `substrates/biological_network/gui/setup_panel.py`, `network_panel.py` | Plugins section: one row per role (picker incl. None, the plugin's settings, the unavailable reason); panel sets `needs_rebuild`, NetworkPanel rebuilds it                                                                                                           |
| `substrates/biological_network/gui/settings_page.py`                   | Settings ▸ Biological network: default plugin per role                                                                                                                                                                                                               |
| `core/capabilities.py`, `devices/syscon2/adapter.py`                   | `min_pulse_s` capability; SysCon2 `min_pulse_s = 0.0166` (spiral period); hand-off members used through getattr fallbacks                                                                                                                                            |
| `segmentation.py`                                                      | `segmentation_from_masks` shared; Cellpose delegates to it                                                                                                                                                                                                           |
| `plugin_testing.py` (new)                                              | `plugin_problems`, `assert_conforms`, `check_segmenter`, `check_state_round_trip`, `registered_plugin`, `entry_point_groups`, `ENTRY_POINT_GROUPS`                                                                                                                   |
| `examples/neuroseq_plugin_template/` (new)                             | threshold segmenter package: entry point `neuroseq.processing: threshold`, adapter, conformance tests, README (step-by-step guide until docs/)                                                                                                                       |

## Behaviour

- **Roles and conformance.** A plugin is offered for a role only when it lists the role in `roles` and has every `REQUIRED` member (stimulator: `check_block`, `write_block`; imager: none; segmenter: `read_segmentation`, `segmentation_from_masks`, `load_image`; trace extractor: `extraction_label`, `extract_block`). Callers check `OPTIONAL` members (`deliver`, `handoff_file`, `handoff_instructions`, `segmentation_background`, `deconvolve`, …) before using them. One plugin may fill several roles; device roles register in `neuroseq.devices`, processing roles in `neuroseq.processing`.
- **Choosing plugins.** A new network takes the per-user defaults (Settings ▸ Biological network, else the first plugin of each role). Networks attached implicitly (v2 archives, a project's first imaging data) get the defaults too. Files written before the roles keep the plugins they used. A role whose plugin is missing is unavailable, with the reason (not installed, cannot fill the role, lacks members, or registered in the other entry-point group); the network still opens and its plugin settings are kept.
- **Capabilities.** Inputs and hand-off execution need a stimulator; direct execution needs `deliver` and an imager; ΔF/F needs recordings (imager or imported) and cells (segmenter); deconvolved spikes need an extractor with `deconvolve`. Routines refuse with the reason. Input pulses shorter than `min_pulse_s` are refused at compile.
- **Direct runs.** An extractor without `deconvolve` yields traces without spikes; a stored extraction naming another extractor falls back to ROI average.
- **Rename.** User-visible "slice" → "biological network" ("Slice id" → "Preparation id"). Python slices, ScanImage z-slices and the tissue (organotypic slice cultures) are unchanged.

## Known follow-ups

- The docs/ guide (one page per role, SysCon2/ScanImage/Cellpose/Suite2p as worked examples) and CLAUDE.md waits for the user's "don't touch the docs" to be lifted; the template README is the guide until then.
- Direct delivery through a biological network is not yet verified on the HOLO4D rig.

## Tests

`test_core_roles.py` (protocols, conformance, registry filtering), `test_plugin_testing.py`, `test_biological_network_adapter.py` (roles state, defaults, legacy files, capabilities, direct options), `test_biological_network_panel.py` (Plugins section), `test_core_substrates.py` (legacy kinds), `test_gui_settings.py` (settings migration), `test_settings_dialog.py` (Settings pages), `test_archive_compat.py` (frozen archives with kind `"slice"`), `examples/neuroseq_plugin_template/tests/test_conformance.py`.
