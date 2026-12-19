# Custom simulators

Any network (a simulator, a neuromorphic chip, a remote rig) can act as a
NeuroSeq backend: it receives the input arrays and returns a `Data` group.
Package it as a substrate plugin so it needs no core changes. Using one from
the GUI is described in [Python-based simulators](../networks/external_simulators.md).

## Substrates from separate repositories

For a complete substrate (networks, project persistence, GUI contributions and
examples), expose a `BaseAdapter` instance or subclass through a standard entry
point in the repository's `pyproject.toml`:

```toml
[project.entry-points."neuroseq.substrates"]
my_substrate = "my_package.adapter:ADAPTER"
```

Place local repositories directly under `src/neuroseq/substrates/private/`.
NeuroSeq reads each checkout's entry points at startup and makes its `src/`
directory and repository root importable. Library
checkouts without substrate entry points can live alongside the adapters as
dependencies. Install any other dependencies in the `neuroseq` environment.
Restart NeuroSeq after adding or changing checkouts.

One repository can also supply devices and processing tools alongside its
substrate. Declare each contribution in its own entry-point group:

```toml
[project.entry-points."neuroseq.devices"]
my_device = "my_package.devices.instrument.adapter:ADAPTER"

[project.entry-points."neuroseq.processing"]
my_processor = "my_package.processing.adapter:ADAPTER"
```

Discovery reads all three groups from local checkouts and installed packages.
Devices declare their roles through `BaseDeviceAdapter` and provide optional
connection controls through `DEVICE_GUI`. The application owns shared
connections; substrate networks refer to devices by registry key. Device
discovery works before any substrate is loaded. A local entry takes precedence
over an installed entry with the same name within its own group.

The private directory is ignored by Git and excluded from NeuroSeq's wheel,
source distribution, public architecture checks and coverage. Installed substrate
packages use the same entry-point group; a local entry takes precedence over an
installed entry with the same name. An adapter that cannot load is reported as
unavailable, and its saved networks remain preserved when opening projects.

## The `simulate` contract

The former `Experiment` class is now called `Data`; individual dataset types
are described by the `DataType` union. Existing simulator plugins must update
their imports and return annotations.

```python
from neuroseq.data import Data


def simulate(stims_dict, simulation_time, params=None, progress=None) -> Data:
    ...
```

- `stims_dict`: `{name: {"array": ndarray (time × neurons), "dt": seconds}}`.
- `simulation_time`: seconds to simulate in this call.
- `params`: flat `{name: value}` from the Python-model network's parameters.
- `progress` (optional keyword): call `progress(fraction)` with a value in
  [0, 1] to drive the progress bar. It raises when the user cancels; let that
  propagate. Omit the keyword if you do not report progress.
- Return a `Data` group with `TraceData`, `SpikeData` and/or `SynapseData`
  (`neuroseq.data`) for this chunk only. The GUI offers to import it as a new
  experiment or append it to an existing one.

For a complete simulator example, see the optional universal example plugin
described below. Plugins can reuse `PythonModelNetwork` with an importable
`module:<package.module>` source, or provide their simulator object directly.
The generic Python-model substrate supplies execution, persistence, and parameter
editing, but has no entry in **Network → Add** or **New project with…**.

Existing projects with file-based Python models remain loadable and runnable.
The lower-level `add_python_model_network(project, source, params)` helper and
legacy `neuroseq:<module>` sources remain available for compatibility and scripts.

## Stateful Python simulators

Use an ordinary Python class for a simulator with state between runs. There is
no simulator base class to inherit. `PythonModelNetwork`, which inherits
`BaseNetwork`, handles validation, compilation, background execution and
conversion of the returned `Data` group to a readout. The simulator owns its
parameters, runtime objects and simulation clock.

For module sources, expose `get_simulator()` returning the object, or a
module-level `simulate` function. File sources expose a module-level `simulate`.

| Member                                                              | Role                                                                      |
| ------------------------------------------------------------------- | ------------------------------------------------------------------------- |
| `simulate(stims_dict, simulation_time, params=None, progress=None)` | Run one chunk and return a `Data` group                                   |
| `simulated_time_seconds` (optional property)                        | Report the cumulative simulation time; enables continuous-state execution |
| `migrate_network(network, project)` (optional)                      | Upgrade a loaded network and its inputs                                   |
| `observable_kinds()` (optional)                                     | Map dataset names to observable kinds                                     |
| `neuron_count()` (optional)                                         | Report neuron count independently of input arrays                         |

Keep parameter schema keys and values simple: the parameter editor reads the
schema passed to `add_python_model_network`. Parameter updates and reset logic
are implemented by the simulator itself.

```python
from neuroseq.data import Data

DEFAULT_PARAMS = {
    "gain": {"value": 1.0, "default": 1.0, "type": "float",
             "group": "General", "description": "Input gain."},
}


class MyBackend:
    def __init__(self) -> None:
        self._params = {k: v["default"] for k, v in DEFAULT_PARAMS.items()}
        self._runtime = None
        self._simulated_time_s = 0.0

    @property
    def simulated_time_seconds(self) -> float:
        return self._simulated_time_s

    def reset(self) -> None:
        self._runtime = None
        self._simulated_time_s = 0.0

    def simulate(self, stims_dict, simulation_time, params=None, progress=None) -> Data:
        merged = {k: v["default"] for k, v in DEFAULT_PARAMS.items()}
        merged.update(params or {})
        if merged != self._params:
            self._params = merged
            self.reset()
        # build or reuse self._runtime, run, update self._simulated_time_s
        raise NotImplementedError


_SIMULATOR = MyBackend()


def get_simulator() -> MyBackend:
    return _SIMULATOR


def simulate(stims_dict, simulation_time, params=None, progress=None) -> Data:
    return _SIMULATOR.simulate(stims_dict, simulation_time, params=params, progress=progress)
```

The optional `universal_example_neuroseq_plugin.model` module is a complete
example. Its checkout lives under
`src/neuroseq/substrates/private/universal_example_neuroseq_plugin/` and owns
the sinus-offset simulator, project factory, adapter, and tests. The main
NeuroSeq package contains no bundled simulator; without an example provider,
the initial and Getting Started projects are blank workspaces.
Backends previously inheriting `NN` should become plain classes and initialize
their own parameters and clock. Replace module entry points named `NN` with
`get_simulator()`.

To ship a backend with an example project, keep the factory in its plugin,
decorate it with `@register_example_project`, and import it from the plugin's
adapter module. Declare the adapter in the `neuroseq.substrates` entry-point
group. NeuroSeq discovers installed packages and local checkouts under
`substrates/private/` using that declaration. New Python-model sources can
name an importable model with `module:<package.module>`; plugins moving a
previously bundled model can register a legacy source alias with
`register_source_alias()` from `neuroseq.substrates.python_model.loading`.

An example can opt into the Getting Started project with `default=True` on
its registration decorator, and supply the initial workspace with
`register_default_project()`. Both hooks live in
`neuroseq.example_projects._registry`.
