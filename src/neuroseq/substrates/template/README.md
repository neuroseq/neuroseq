# The template substrate

A small leaky integrate-and-fire network that is a complete NeuroSeq
substrate: it creates networks, compiles and runs blocks (in-process, on
the app's background job, or in a separate helper program), records spikes
and membrane voltage, keeps checkpoints, and saves and loads its networks.
It exists to be copied. Menus offer it only in developer mode
(Settings > General > Developer mode); scripts can always use it:
`project.new_network("template")`.

## Start a new substrate from it

1. Copy `src/neuroseq/substrates/template/` to a new package: a bundled
   substrate under `src/neuroseq/substrates/<kind>/` (add `<kind>` to
   `BUILTIN` in `substrates/__init__.py`), or your own package
   (`my_substrate/`), registered with an entry point in its
   `pyproject.toml`:

   ```toml
   [project.entry-points."neuroseq.substrates"]
   my_kind = "my_substrate.adapter:ADAPTER"
   ```

2. Rename the kind (`KIND` in `__init__.py`) and the imports
   (`neuroseq.substrates.template` -> your package), and remove
   `developer_only = True` from the adapter.
3. Replace `engine.py` with calls into your simulator or device, and adapt
   `config.py`, `compile.py` (request -> your native plan) and `readout.py`
   (your result -> SpikeData/TraceData).
4. Run the kit in your tests: `assert_conforms()` from `testing.py`, or
   `neuroseq.substrate_testing.assert_substrate_conforms(ADAPTER)`.

## The files

| File                        | Role                                                            |
| --------------------------- | --------------------------------------------------------------- |
| `__init__.py`               | `KIND`, `VERSION`; nothing heavy                                |
| `adapter.py`                | `BaseAdapter` subclass + `ADAPTER`: create, save, load          |
| `network.py`                | `BaseNetwork` subclass: description and the three native steps  |
| `config.py`                 | settings dataclass, lenient reader, `problems()`; never secrets |
| `compile.py`                | block request -> native plan + compile report (pure)            |
| `backend.py`                | which backend runs the plan and what it sends                   |
| `engine.py`                 | the simulation itself (numpy only; the helper imports it)       |
| `readout.py`                | native result -> Readout (pure)                                 |
| `archive.py`                | manifest schema, blobs, migrations                              |
| `helper/template_helper.py` | the helper program (runs without NeuroSeq)                      |
| `gui/__init__.py`           | `SUBSTRATE_GUI`: "Add network" entry, icon, ...                 |
| `testing.py`                | the kit for your tests and a canned backend                     |

## The contract

`neuroseq.core.extensions.CONTRACT` lists every member NeuroSeq may use,
with its level (adapter or network), how it is provided and its meaning:

- required: the adapter's identity and four methods; the network's
  `neurons()`, `capabilities()`, `calibration()`;
- shared and final: the network lifecycle (`prepare`, `compile`, `submit`,
  state): never override it;
- optional with a default: override only what your substrate has to say
  (this template overrides the clock, structure, describe and the
  executor);
- opt-in features: subclass the mixin or implement the protocol. The
  template uses `PortCalibrations` (named inputs and the project's stim
  arrays), `Checkpointable` and `Inspectable`. Other network features are
  `SwitchesExecutionMode`, `AwaitsImports` and `DeliversThroughHost`
  (direct runs and hand-off, see the biological network),
  `HasPluginRoles`, `KeepsImagingState`, `KeepsHistory`, `DrivesGroups`,
  `IncludesImportedData`, `MigratesProjects` and `AdoptsImports`. Adapter
  features are `KeepsProjectState`, `ReadsOlderFiles` and
  `AdoptsOtherKinds`;
- presentation lives in the substrate's required `SUBSTRATE_GUI` (`gui/`): icon,
  menus, the background job's texts, a window title, console names.

Units: an input in a.u. becomes the native unit through its port's
calibration; an input already in a native unit must be in the unit the
engine takes, so `compile.py` refuses any other.
