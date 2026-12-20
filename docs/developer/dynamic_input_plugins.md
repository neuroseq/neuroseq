# Dynamic input plugins

Plugins can contribute dynamic input designers to **Design dynamic input**,
alongside the built-in rheobase and STDP routines. Each designer provides
a stable id, a label, a preview, and a lazy dialog factory:

```python
from neuroseq.dynamic_input_plugins import DynamicInputDesigner
from neuroseq.stimulation.dynamic_input.routine_overview_dialog import RoutineOverview


def create_dialog(editor, parent):
    from my_package.dialog import MyRoutineDialog
    return MyRoutineDialog(editor, parent)


DESIGNERS = (
    DynamicInputDesigner(
        id="my_learning_routine",
        label="My learning routine",
        create_dialog=create_dialog,
        overview=RoutineOverview(
            title="My learning routine",
            goal="Train a network and evaluate its response after each block.",
            parameters=(("Blocks", "number of training blocks"),),
        ),
    ),
)
```

Substrate adapters can set `dynamic_input_plugin_dirs` to a tuple of folders
containing Python modules that export `DESIGNERS`. Files starting with `_`
are skipped. Packages that contribute designers independently of a substrate
can register an entry point instead:

```toml
[project.entry-points."neuroseq.dynamic_input_designers"]
my_routines = "my_package.designers:DESIGNERS"
```

The entry point may load one descriptor or a sequence. Installed packages and
local checkouts in the private plugin folder use the same contract. Discovery
logs broken providers and rejects duplicate ids or labels; the first provider
wins. A local checkout takes precedence over its installed entry point.

## Dialog lifecycle

The dialog must provide `refresh()`, `apply_theme(theme)`, and `dispose()`,
plus Qt signals `running_changed(bool)` and `change_network_requested()`.
The workspace controller forwards theme and project changes, caches one dialog
per designer, and locks network/input selection while a routine runs.

Before starting, check `routine_start_blocked(editor)` and validate the active
network. Emit `running_changed(True)` before submitting work and emit `False`
on every completion or failure path. Keep the dialog alive until a running
block finishes when stopping. On disposal, detach late callbacks and cancel
pending work so a replaced project's results cannot enter a new routine.

## Delivering and evaluating blocks

Use `RoutineSession(project, network_id, group=...)` so the shared project
pipeline compiles inputs, executes the network, and stores readouts, delivered
inputs, and provenance. `queue_block()` / `deliver()` supports a single driven
input. `submit_inputs(arrays, label=...)` delivers coordinated block-local
`StimArray` objects in one run, retaining their individual timesteps and channel
counts. Inputs must have equal durations and distinct names; omitted project
inputs receive zeros. The original input designs are left untouched.

Subscribe to the returned `RunHandle` for completion, failure and cancellation.
Callbacks must verify that the handle still belongs to the current routine.
Schedule the next block on the owning event loop to support pause/stop and
avoid recursion when an executor completes synchronously.

Use `discover_analysis_plugins()` to offer computation-capable analyses, then
`evaluate_analysis()` on each relevant readout. Define the required context
and result keys explicitly; plotting callbacks cannot provide numeric results
to a routine. Details are in [Analysis plugins](analysis_plugins.md).

The sequence-learning plugin supplies substrate-independent learning and recall
(designer ids `sequence_learning` and `sequence_recall`). They remain packaged
with the plugin and use only public NeuroSeq interfaces. `SequenceRoutineConfig`
binds teaching array names, a separate one-channel plasticity input, and a
response dataset name. `SequenceRoutine` takes an explicit `TraceData` reference
and an `AnalysisPlugin`; it never inspects a simulator or changes network params.
The reference's neuron ids select response rows. Spike datasets are passed to
analysis plugins as spikes, so the chosen analysis owns conversion and scoring.

ELiSe-specific reference preparation is separate, in
`elise_neuroseq_plugin.sequence_targets`. The example project prepares a reference
before the designer is used. Other substrates supply their own reference data;
no ELiSe model object or reference builder is needed to run the same designer.
