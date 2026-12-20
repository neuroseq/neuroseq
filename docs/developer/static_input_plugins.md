# Static input plugins

Static input designers are pure generators registered with the shared
**Design static input** dialog. Built-in and plugin patterns use the same
scope, timing, magnitude, repeat, start-time, and undo/redo controls.

```python
from neuroseq.static_input_plugins import StaticInputDesigner
from neuroseq.stimulation.static_input.stim_patterns import generate_simultaneous


def generate(context, params):
    # Return samples × neurons, with the full width of the selected array.
    return generate_simultaneous(
        n_neurons=context.n_neurons,
        pulse_ms=params.pulse_ms,
        ipi_ms=params.ipi_ms,
        magnitude=params.magnitude,
        repeats=params.repeats,
        dt_seconds=context.dt_seconds,
    )


DESIGNERS = (
    StaticInputDesigner(
        id="my_constant_pattern",
        label="My constant pattern",
        generate=generate,
        tooltip="Write pulses with a constant magnitude.",
    ),
)
```

`StaticInputContext` provides `stim_name`, `units`, `dt_seconds`, and
`n_neurons`. `StaticInputParameters` provides `pulse_ms`, `ipi_ms`,
`magnitude`, `repeats`, `neuron_indices` (a tuple, or `None` for all neurons),
`pulse_repetitions`, `value1`, `value2`, and optional `end_pulse_ms`.
The generator should validate its own timing and repetition constraints;
`pattern_total_samples` in `stimulation.static_input.stim_patterns` provides
the common pulse timing validation and sample count.

The descriptor controls which shared fields are shown. Set `uses_value_pair`
for first/last magnitudes, `uses_pulse_repetitions` for pulses within each
event, and `supports_duration_gradient` for first/last pulse durations.
Labels are configurable through `pulse_label`, `ipi_label`, `value1_label`,
`value2_label`, `repeats_label`, and `pulse_repetitions_label`.
`supports_specific_neurons=False` restricts a fixed-channel pattern to
**All neurons**. `hide_for_single_neuron` and `single_neuron_label` control
how a pattern is presented for a one-neuron scope.

The dialog rejects empty, incorrectly shaped, and non-finite results before
writing. It limits writes to the selected neurons, applies the result as
one undoable edit, and advances the start-time cursor only on success.
Designer ids and shared control values are remembered per input array.
If a previously selected plugin is unavailable, the dialog selects its
built-in default.

## Discovery

A substrate adapter can set `static_input_plugin_dirs` to a tuple of folders
containing Python modules that export `DESIGNERS`. Independent packages can
declare an entry point:

```toml
[project.entry-points."neuroseq.static_input_designers"]
my_patterns = "my_package.patterns:DESIGNERS"
```

The entry point may load one descriptor or a sequence. Installed packages and
local private checkouts share this contract; local checkouts take precedence
over installed entry points with the same name. Built-in ids and labels are
reserved. Duplicate ids or labels use the first provider; broken providers
are logged without blocking other designers. Discovery runs when the static
designer dialog is created and does not execute generators.

The sequence-learning plugin registers **Für Elise** through this interface.
Its score lives in `elise_neuroseq_plugin.stim_patterns.FUER_ELISE_INTRO`,
shared by the plugin's static generator and simulator. Core NeuroSeq has no
copy of the score and no special case for this pattern.

For closed-loop routines with their own dialog and execution lifecycle, see
[Dynamic input plugins](dynamic_input_plugins.md).
