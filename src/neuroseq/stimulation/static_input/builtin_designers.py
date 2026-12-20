"""Built-in generators registered through the static input designer contract."""

from __future__ import annotations

from neuroseq.static_input_plugins import StaticInputContext
from neuroseq.static_input_plugins import StaticInputDesigner
from neuroseq.static_input_plugins import StaticInputParameters
from neuroseq.stimulation.static_input.stim_patterns import generate_per_neuron
from neuroseq.stimulation.static_input.stim_patterns import generate_ramp
from neuroseq.stimulation.static_input.stim_patterns import generate_sequential
from neuroseq.stimulation.stim import DrawStimType


def _sequential(context: StaticInputContext, params: StaticInputParameters):
    return generate_sequential(
        n_neurons=context.n_neurons,
        pulse_ms=params.pulse_ms,
        ipi_ms=params.ipi_ms,
        magnitude=params.magnitude,
        dt_seconds=context.dt_seconds,
        neuron_index=params.neuron_indices,
        repeats=params.repeats,
        pulse_repetitions=params.pulse_repetitions,
    )


def _simultaneous(context: StaticInputContext, params: StaticInputParameters):
    return _pulses(context, params, gradient=False)


def _linear(context: StaticInputContext, params: StaticInputParameters):
    return _pulses(context, params, gradient=True)


def _pulses(context, params, *, gradient):
    return generate_per_neuron(
        neuron_index=params.neuron_indices
        if params.neuron_indices is not None
        else tuple(range(context.n_neurons)),
        n_neurons=context.n_neurons,
        pulse_ms=params.pulse_ms,
        ipi_ms=params.ipi_ms,
        profile=DrawStimType.Linear if gradient else DrawStimType.Constant,
        value1=params.value1 if gradient else params.magnitude,
        value2=params.value2 if gradient else 0.0,
        repeats=params.repeats,
        dt_seconds=context.dt_seconds,
        end_pulse_ms=params.end_pulse_ms if gradient else None,
    )


def _ramp(context: StaticInputContext, params: StaticInputParameters):
    return generate_ramp(
        n_neurons=context.n_neurons,
        ramp_ms=params.pulse_ms,
        ipi_ms=params.ipi_ms,
        start_magnitude=params.value1,
        end_magnitude=params.value2,
        repeats=params.repeats,
        dt_seconds=context.dt_seconds,
        neuron_index=params.neuron_indices,
    )


DESIGNERS = (
    StaticInputDesigner(
        "sequential",
        "Sequential",
        _sequential,
        tooltip="One neuron after another, each firing its pulses in turn.",
        uses_pulse_repetitions=True,
        hide_for_single_neuron=True,
        repeats_label="Sequence repetitions:",
    ),
    StaticInputDesigner(
        "simultaneous",
        "Simultaneous",
        _simultaneous,
        tooltip="All neurons of the scope fire together, with the same magnitude every pulse.",
        single_neuron_label="Constant",
    ),
    StaticInputDesigner(
        "linear",
        "Linear gradient",
        _linear,
        tooltip="Step the magnitude and optionally the pulse duration from first to last pulse.",
        uses_value_pair=True,
        supports_duration_gradient=True,
    ),
    StaticInputDesigner(
        "ramp",
        "Ramp",
        _ramp,
        tooltip="A continuous linear ramp of the magnitude, repeated.",
        uses_value_pair=True,
        pulse_label="Ramp duration (ms):",
        ipi_label="Interval between ramps (ms):",
        value1_label="Start magnitude:",
        value2_label="End magnitude:",
        repeats_label="Number of ramps:",
    ),
)
