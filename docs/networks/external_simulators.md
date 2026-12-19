# Python-based simulators

A Python-based simulator receives the project's input arrays, runs its own
network, and returns a data group. New integrations are provided by substrate
plugins, such as the universal example and ELiSe.

## Connect and run

1. Make the substrate plugin available in NeuroSeq's environment or as a local
   checkout under `src/neuroseq/substrates/private/`, then restart NeuroSeq.
2. Select the plugin under **Network → Add**, **File → New project with…**, or
   open one of its example projects.
3. Edit its input arrays and parameters, and select the active network.
4. Use the Run controls. Results are stored in that network's data group.

The network definition is saved with the project. The generic Python-model
file picker has been removed. Existing projects containing file-based
Python-model networks can still load and run when their source files are present.

## Data passed to the simulator

```python
{"stim_name": {"array": ndarray, "dt": seconds}}
```

The returned `Data` group may hold trace, spike, synapse or other supported data.

## Errors

A failing run reports an error; typical causes are a missing backend dependency,
an input array name the simulator expects but the project lacks, or an exception
in the backend. A plugin that cannot load is listed as unavailable, and its saved
networks retain their archive contents. To write a simulator plugin, see
[Custom simulators](../developer/custom_simulators.md).
