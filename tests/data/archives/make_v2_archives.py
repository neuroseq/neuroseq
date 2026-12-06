"""Write the reference .nseq archives and their expected fingerprints.

Run by hand, NOT by pytest, from the repository root:

    uv run python -m tests.data.archives.make_v2_archives

It must only ever be run with the code from BEFORE the substrate-agnostic
refactor changes how projects are stored (phase 01 of
.ai_dev/handoffs/substrate_agnostic_*.txt). The archives and
v2_expected.json are frozen: later phases must keep loading them to the
same fingerprints (tests/test_archive_compat.py), so do not regenerate
them after phase 01 unless you deliberately want to re-baseline.
"""

from __future__ import annotations

import json
import pathlib

import brian2 as b2
import numpy as np

from neuroseq.data import Experiment
from neuroseq.data import SpikeData
from neuroseq.data import TraceData
from neuroseq.devices.syscon2 import biological_network_settings as syscon2_settings
from neuroseq.devices.syscon2.export_service import DEFAULT_SYSCON2_CONFIG_TEXT
from neuroseq.devices.syscon2.export_service import SysconExportSettings
from neuroseq.devices.syscon2.power_lut import PowerLut
from neuroseq.example_projects import _getting_started_cellpose_data
from neuroseq.example_projects import default_project
from neuroseq.example_projects import single_lif_neuron
from neuroseq.example_projects import sinus_offset_project
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.substrates.biological_network import project_ops as biological_network_ops
from tests.archive_fingerprint import fingerprint

HERE = pathlib.Path(__file__).resolve().parent
ALL = SaveLoadOptions(
    include_stim_arrays=True,
    include_model=True,
    include_simulation_data=True,
    include_experimental_data=True,
)
NO_SIMULATION = SaveLoadOptions(
    include_stim_arrays=True,
    include_model=True,
    include_simulation_data=False,
    include_experimental_data=True,
)


def brian2_simulated() -> Project:
    project = default_project()
    project.b2_model.set_seed(1)
    project.run_simulation(0.2)
    project.store_checkpoint("after run")
    return project


def brian2_model_only() -> Project:
    return single_lif_neuron()


def bio_only() -> Project:
    rng = np.random.default_rng(0)
    project = Project()
    n_cells, n_frames, fps = 20, 90, 30.0
    traces = TraceData(
        name="dF/F",
        traces=rng.normal(0.0, 0.05, (n_cells, n_frames)).astype(np.float32),
        indices=np.arange(n_cells, dtype=np.uint32),
        units="dF/F",
        dt=1.0 / fps,
    )
    spike_indices = rng.integers(0, n_cells, 40).astype(np.uint32)
    spike_times = np.sort(rng.uniform(0.0, n_frames / fps, 40)).astype(np.float32)
    spikes = SpikeData(
        name="deconvolved", spike_indices=spike_indices, spike_times=spike_times
    )
    duration = n_frames / fps
    project.add_experiment(
        Experiment("Slice 1 recording", duration, [0.0, duration], [traces, spikes])
    )
    biological_network_ops.add_calcium_video(
        project, [pathlib.Path("recording_00001.tif")], fps
    )
    syscon2_settings.set_power_lut(
        project,
        1040,
        PowerLut("reference LUT", ((0.0, 0.0), (50.0, 20.0), (100.0, 40.0))),
    )
    syscon2_settings.set_export_settings(
        project,
        SysconExportSettings(
            config_text=DEFAULT_SYSCON2_CONFIG_TEXT,
            laser_wavelength_nm=1040,
            target_power_mw=23.0,
        ),
    )
    biological_network_ops.set_segmentation(
        project, _getting_started_cellpose_data(n_cells)
    )
    return project


def external_model() -> Project:
    project = sinus_offset_project()
    assert project.external_simulate_function is not None
    stims = {
        name: {"array": stim.values, "dt": stim.dt}
        for name, stim in project.stim_arrays.items()
    }
    experiment = project.external_simulate_function(
        stims, simulation_time=0.2, params=project.external_simulate_params_flat()
    )
    project.add_experiment(experiment)
    return project


ARCHIVES = {
    "v2_brian2_simulated.nseq": (brian2_simulated, ALL),
    "v2_brian2_model_only.nseq": (brian2_model_only, NO_SIMULATION),
    "v2_bio_only.nseq": (bio_only, ALL),
    "v2_external_model.nseq": (external_model, ALL),
}


def main() -> None:
    b2.prefs.codegen.target = "numpy"
    expected = {}
    for filename, (build, options) in ARCHIVES.items():
        path = HERE / filename
        build().save(path, options)
        # Fingerprint what LOADING gives, which is what the test compares.
        expected[filename] = fingerprint(Project(path))
        print(f"{filename}: {path.stat().st_size / 1024:.0f} KiB")
    (HERE / "v2_expected.json").write_text(json.dumps(expected, indent=1) + "\n")


if __name__ == "__main__":
    main()
