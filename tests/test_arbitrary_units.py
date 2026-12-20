"""Portable arrays in arbitrary units (a.u.) and per-network calibration
(refactor phase 06)."""

from __future__ import annotations

import pathlib
import shutil
import zipfile

import numpy as np

from neuroseq.core.calibration import ARBITRARY_UNIT
from neuroseq.core.capabilities import InputModality
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.python_model.adapter import add_python_model_network

ARCHIVES = pathlib.Path(__file__).resolve().parent / "data" / "archives"
ALL = SaveLoadOptions(True, True, True, True)
EXC = InputModality.EXCITATORY


def _load_archive(name: str, tmp_path: pathlib.Path) -> Project:
    path = tmp_path / name
    shutil.copyfile(ARCHIVES / name, path)
    return Project(path)


def _resave_as_v2(project: Project, path: pathlib.Path) -> None:
    """Save, then drop the networks' folders and migration marker, so loading
    takes the version-2 path again (as a pre-refactor file would)."""
    project.save(path, ALL)
    with zipfile.ZipFile(path) as zf:
        entries = {i.filename: zf.read(i.filename) for i in zf.infolist()}
    import json

    metadata = json.loads(entries["project_metadata.json"])
    metadata.update(schema_version=2, networks=[], links=[])
    metadata.pop("arbitrary_unit_migration", None)
    entries["project_metadata.json"] = json.dumps(metadata).encode()
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in entries.items():
            if not name.startswith("networks/"):
                zf.writestr(name, data)


def test_stim_arrays_know_whether_they_are_portable() -> None:
    assert StimArray(
        "a", StimType.Excitation, np.zeros((2, 1)), ARBITRARY_UNIT, 0.1
    ).portable
    assert not StimArray("b", StimType.Excitation, np.zeros((2, 1)), "pA", 0.1).portable


def test_arrays_above_one_that_no_model_reads_stay_native(
    tmp_path: pathlib.Path,
) -> None:
    project = Project()
    project.add_stim_array(
        StimArray("power", StimType.Excitation, np.full((3, 2), 40.0), "mW", 0.1)
    )
    _resave_as_v2(project, tmp_path / "slice.nseq")
    loaded = Project(tmp_path / "slice.nseq")
    assert loaded.stim_arrays["power"].units == "mW"


def test_python_models_get_uncalibrated_arbitrary_units_unchanged() -> None:
    project = Project()
    project.add_stim_array(
        StimArray(
            "opsin", StimType.Excitation, np.full((5, 1), 0.5), ARBITRARY_UNIT, 0.01
        )
    )
    network = add_python_model_network(project, "module:tests.python_model_stub")
    block = project.compile_run(network.id, 0.05)
    sent = block.payload.stims_dict["opsin"]["array"]  # type: ignore[attr-defined]
    np.testing.assert_array_equal(sent[-5:], 0.5)  # in network time: the block last
