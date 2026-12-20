# Dynamic input

A dynamic input routine runs an experiment step by step: construct an input
block, deliver it, read the response, choose the next block. The input designs
remain editable; the delivered blocks are saved with the responses in the
routine's data group. Test a routine on a simulator simulation, then switch its
**Stimulation target** to run the same protocol on hardware.

## Starting a routine

1. Select the input design to use as the routine's reference.
2. Click **Design dynamic input** (View toolbar or the editor's right-click
   menu), pick a routine and click **Continue**.
3. Set the parameters and click **Start** (**Start routine** for STDP tuning).

Each block starts at the network's current time. Recorded inputs and responses
accumulate in the routine's data group, separately from the input design.
For hardware workflows that offer **Clear and start over**, **Continue after
last input**, or **Start in new arrays**, choose how to prepare the hardware
input arrays before starting.

One routine runs at a time: **Start** in another routine is refused until the
running one stops. Its input array stays selected while the routine runs.

**Pause** and **Stop** act before the next block (a running simulator run is not
cancelled). **Clear input array** zeroes the array; **Reset input array**
trims it back to the simulated time. The log records every probe and decision;
live plots open in a separate window.

Choose a network that declares the trace or spike readout required by the
routine. Configure that readout in the substrate's model editor.

## Sequence learning and recall

The sequence-learning plugin supplies **Sequence learning** and **Sequence
recall** through discovery. These designers work on any compatible substrate.
Select the active network with **Runs on**. It must accept the selected inputs,
report a response, and preserve continuous state between blocks.

Configure the experiment using the shared controls:

- **Teaching inputs**: select the input arrays that carry one teaching cycle.
  The arrays may have different timesteps; each must cover one reference cycle.
- **Plasticity input (one channel)**: select a separate global control signal.
  A 1D array is represented internally as `(time, 1)`, with no broadcast to
  neuron channels. Set the values that the substrate interprets as plasticity
  enabled and disabled (defaults: 1 and 0). The substrate implements the effect
  of this input; the designer does not edit model parameters.
- **Reference (one response cycle)**: select an existing trace dataset or
  **Load reference .npy** (`signals x samples`; a 1D file is one signal).
  Set its timestep, units, and one **Reference / response neuron id** per row.
  The reference describes the expected response, in response units. Its
  duration determines the cycle length and must align with the input grids.
- **Response dataset name**: choose or type the name returned by the substrate.
  For traces, reference neuron ids select and order the response rows. You can
  enter the name before the first run if the project has no recorded response.
- **Performance analysis**: choose a discovered plugin with `compute_analysis`.
  It receives the selected response, reference, timestep, units, and neuron ids.

Learning repeats the teaching arrays for **Cycles per training block**, enables
plasticity, then validates with teaching inputs zeroed and plasticity disabled.
This repeats for **Training blocks**. Recall continues the current network
without teaching and with plasticity disabled for every block. The input designs
and model parameters stay unchanged. Unexpected network replacement or a clock
reset stops the routine.

The default **Sequence target MSE** supports traces and spikes. It resamples the
reference to the response grid and scores at least two cycles using time-shift
alignment. Trace units must match the reference. For spikes, references in Hz
use firing rates; dimensionless references use spike counts per reference bin.
Choose another discovered analysis for a different response representation.

The ELiSe example supplies a one-channel `neuromodulation` input and a prepared
reference dataset. Its model-specific reference calculation lives separately in
`elise_neuroseq_plugin.sequence_targets`; it is not part of the designer. If model
settings affecting the expected response change, choose an updated reference.

Metrics are saved as curve datasets beside recorded inputs and activity.
**Plot performance** shows MSE and correlation across blocks; **Plot block
analysis** displays the selected analysis of the latest evaluated response.
Open plots update as measurements arrive. **Export metrics CSV** includes the
run settings and analysis id; **Export block cycles CSV** saves per-cycle
metrics when provided by the analysis. Optionally stop at a target MSE.
**Pause** and **Stop** take effect between blocks.

## Stimulation targets

| Target                       | Routines              | Amplitude means                            |
| ---------------------------- | --------------------- | ------------------------------------------ |
| simulator simulation         | all                   | Input array units                          |
| SysCon2 (calcium imaging)    | rheobase, STDP window | Fraction (0-1) of the export target power  |
| BrainScaleS-2 (neuromorphic) | rheobase              | Fraction (0-1) of the tab's `i_offset` max |

For SysCon2, **Hardware settings** sets power, laser, spots, recording tail
(3 s), artefact removal and trace extraction (Suite2p or ROI average). With
**Run blocks automatically and record them with ScanImage** (default) each
block is run, recorded and extracted for you. Unticked, you run, record and
import each block, then click **Calcium data imported** (rheobase) or **Block
done / data imported** (STDP window). **Use SysCon2 dt** sets the array
timestep to the SysCon2 grid. Details:
[Holographic stimulation](../networks/holographic_stimulation.md),
[ScanImage acquisition](../networks/imaging_acquisition.md),
[BrainScaleS-2](../networks/neuromorphic_hardware.md).

## Minimal input for spiking (rheobase)

Finds the smallest input that makes one neuron spike, by bisection rather than
a full grid scan. Each probe is a recovery period, a pulse, and a post-pulse
window in which spikes are counted. The search tests the maximum amplitude (no
spike: stop, raise it), then the minimum (spike: threshold is at or below it),
then halves the bracket until it is below the tolerance or **Maximum
iterations** (25) is reached.

**Sweeping strategy**:

- **Amplitude and duration**: rheobase at the longest duration, then the
  chronaxie (duration at twice the rheobase) by bisecting duration.
- **Fixed duration, varying amplitude**: threshold at one duration.
- **Fixed amplitude, varying duration**: shortest spiking duration.

| Parameter                        | simulator       | SysCon2            |
| -------------------------------- | --------------- | ------------------ |
| Amplitude range / tolerance      | 1-100 / 0.05    | 0.1-1.0 / 0.05     |
| Fixed pulse amplitude            | 10              | 0.5                |
| Pulse duration range / tolerance | 10-50 ms / 1 ms | 16.7-100 ms / 1 ms |
| Recovery time                    | 200 ms          | 1000 ms            |
| Post-pulse window                | 20 ms           | 300 ms             |
| Repeats per probe                | 1               | 3                  |

With several repeats a probe counts as a response when most trials respond.
simulator counts crossings of **Spike threshold** (-20 mV). SysCon2 uses the
**Calcium readout**: a ΔF/F rise of at least **Response threshold** (20 %), or
OASIS-deconvolved spikes above **Spike threshold** (0.1 ΔF/F). BrainScaleS-2
starts with the hardware amplitudes and repeats and counts the chip neuron's
spikes; connect from the dialog or the BrainScaleS-2 tab.

## STDP timing window (LTP/LTD vs Δt)

Sweeps Δt = t_post − t_pre and measures the synaptic change at each point. Use
a suprathreshold amplitude (the rheobase routine can find one).

- **Readout**: **EPSP amplitude change (%)** (five presynaptic probe pulses
  after each point) or **Synaptic weight change (%)** (reads the synapse
  weight directly; use it on recurrent networks).
- **Sweep mode**: **Reset to baseline each Δt** restores a simulator checkpoint
  before every point. **Continuous sweep** keeps one synapse and visits Δt by
  increasing magnitude, alternating sign. SysCon2 is always continuous, with a
  calcium readout.

Defaults: amplitude 100 (0.8 on SysCon2), pulse 5 ms, Δt -100 to 100 ms in 21
points (Δt = 0 excluded), 1 pairing per point, recovery 150 ms, post-pulse
window 50 ms.

## STDP synaptic tuning

Drives one synapse's EPSP to a target relative to its initial size. Choose a
substrate that exposes voltage traces and synaptic plasticity, then select its
input array, trace, and presynaptic/postsynaptic neurons.

1. Five presynaptic probe pulses, 100 ms apart; their mean EPSP is the 100 %
   baseline.
2. Outside the **Tolerance window** (1 %) of **Target relative EPSP amplitude**
   (120 %), append one pairing: pre before post below target, post before pre
   above.
3. Probe again; repeat until within tolerance or after **Maximum plasticity
   induction iterations** (20). **Run until the last iteration regardless of
   convergence** keeps pairing.

**Pairing strategy**: **Fixed pre-post pairing time** (30 ms) uses the same
interval each time. **Adaptive (single parameter, dt increment)** starts at
30 ms and shrinks the interval by **dt increment** (1 ms) when the remaining
error exceeds the last EPSP change, otherwise grows it (between one sample and
1000 ms).

Pulses default to 100 (array units) for 5 ms. EPSPs are measured with the
**EPSP amplitudes** plugin; the routine stops if the trace lacks the
postsynaptic neuron or an EPSP is missed. It assumes excitatory EPSPs and
pre-before-post potentiation, and timings snap to the array timestep.
