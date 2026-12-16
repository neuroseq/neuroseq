# Private substrates: public NeuroSeq holds only thin adapters

Two substrates are available only to people given access. Public NeuroSeq
contains a thin adapter per substrate (`substrates/bss2/adapter.py`,
`substrates/private_model/adapter.py`); the implementations live in a separate private
package.

Handoff: `.ai_dev/handoffs/private_substrates.txt`. Review: `.ai_dev/reviews/software_agnostic_core.txt` (with the plugin hooks).

## Behaviour

- **Loading.** A shim calls `core.substrates.private_adapter(kind, module, display_name)`. It imports the private module and checks that its `ADAPTER` has that kind. If the module is missing it raises `PrivateBackendMissing` ("… is available on request"). The registry then lists the kind in `unavailable_substrates()` with that reason.
- **Without the package.** The substrate is greyed out in menus. Saved networks of that kind open as `UnavailableNetwork`, give their own substrate's reason, and are saved back byte for byte.
- **GUI.** The private adapter's `gui_module` points at its own gui package. Public code has no gui for either substrate.
- **Generic hooks the private packages use:** `SubstrateGui.actions` (`PluginAction`), `SubstrateGui.devices` / `workspace_tool`, `background_jobs.ProgressWorker`, adapter `analysis_plugin_dirs`, adapter `adopt()` (takes over networks saved as another kind), `register_example_project(kind=...)`.
- **Rule R8** (`tests/test_import_layering.py`): public code never imports the private packages, and the shims stay small.

## Known follow-ups

- The git history purge waits for the repository admin (runbook in the private repo).
- docs/ and CLAUDE.md still describe both substrates (docs pass).

## Tests

The public suite runs green with and without the private packages. The private tests live in the private repo.
