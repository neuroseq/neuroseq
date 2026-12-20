# NeuroSeq plugin template: connect your own software

A biological network in NeuroSeq is built from four **roles**, each filled by
a plugin you choose per network (Setup panel ▸ Plugins) or as a default
(Settings ▸ Biological network):

| Role            | Does                                  | Bundled plugin |
| --------------- | ------------------------------------- | -------------- |
| Stimulator      | delivers input blocks                 | SysCon2        |
| Imager          | records the field of view             | ScanImage      |
| Segmenter       | finds the cells                       | Cellpose       |
| Trace extractor | turns recordings into per-cell traces | Suite2p        |

Any role may stay empty (for example, a network without a stimulator only
observes). To use other software for a role, write a small Python package with
an **adapter**. You do not need to change or fork NeuroSeq. This folder is such
a package: a threshold segmenter.

## Steps

1. **Copy this folder** and rename the package (`neuroseq_threshold_segmenter`)
   and the project name in `pyproject.toml`.
2. **Write the adapter** (`adapter.py`): a subclass of
   `neuroseq.core.processing.BaseProcessingPlugin` (segmenters, trace
   extractors) or `neuroseq.core.devices.BaseDeviceAdapter` (stimulators,
   imagers) with `kind`, `display_name`, `roles` and the members its roles
   need. NeuroSeq refuses a plugin that does not subclass its base class.
   The optional members have defaults on the base class; override the ones
   your plugin offers. `deliver` and `deconvolve` have none: providing them
   turns on direct runs and spike estimates. `neuroseq/core/roles.py` lists
   the members with their signatures (`REQUIRED`, `OPTIONAL`, and the
   `Stimulator`, `Imager`, `Segmenter`, `TraceExtractor` protocols):

   | Role            | Required                                                     | Optional                                                                                                                                     |
   | --------------- | ------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------- |
   | Stimulator      | `check_block`, `write_block`                                 | `deliver` (direct runs), `handoff_file`, `handoff_instructions`, `unit_calibration`, `sample_dt_s`, `min_pulse_s`, `summary`, saved settings |
   | Imager          | –                                                            | `compact_index` (recording itself runs in the plugin's GUI tool)                                                                             |
   | Segmenter       | `read_segmentation`, `segmentation_from_masks`, `load_image` | `segmentation_background`                                                                                                                    |
   | Trace extractor | `extraction_label`, `extract_block`                          | `deconvolve` (spikes)                                                                                                                        |

   One adapter may fill several roles; one filling roles of both families
   subclasses both base classes. Keep it free of Qt; GUI parts
   (connection controls, settings pages, import dialogs) go in a `gui`
   package, see `neuroseq/network_gui_registry.py`.

3. **Register it** with an entry point in `pyproject.toml`:
   `neuroseq.processing` for segmenters and trace extractors,
   `neuroseq.devices` for stimulators and imagers. The entry-point name is
   the plugin's kind. A plugin filling roles of both families (say an imager
   that also segments) needs an entry point in each group;
   `neuroseq.plugin_testing.entry_point_groups(ADAPTER)` lists them.
4. **Test it** with the checks NeuroSeq ships (`neuroseq.plugin_testing`):
   `assert_conforms(ADAPTER)` for every plugin, and `check_segmenter` or
   `check_state_round_trip` where they apply (see `tests/`).
5. **Install it** into the environment NeuroSeq runs in:

   ```bash
   uv pip install -e path/to/your_plugin   # or pip install -e …
   ```

   Restart NeuroSeq. The plugin appears in the role pickers. Projects that use
   it still open on computers without it: that role shows as unavailable,
   with the reason, and its settings are kept.
