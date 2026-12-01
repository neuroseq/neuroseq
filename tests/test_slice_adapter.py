"""A slice field of view as a NeuralNetwork (refactor phase 08a)."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

from neuroseq.core.capabilities import InputModality
from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.compile import BlockRequest
from neuroseq.core.network import NeuralNetwork
from neuroseq.export.power_lut import PowerLut
from neuroseq.importers.importer_cellpose import CellposeImportResult
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.slice.adapter import SliceNetwork
from neuroseq.substrates.slice.adapter import slice_network
from neuroseq.substrates.slice.adapter import slice_networks
from neuroseq.substrates.slice.state import SliceState

ARCHIVES = Path(__file__).resolve().parent / "data" / "archives"
ALL = SaveLoadOptions(True, True, True, True)


def _cellpose(mapping: dict[int, int] | None = None) -> CellposeImportResult:
    segmentation = np.zeros((6, 8), dtype=np.int32)
    segmentation[1:3, 1:3] = 1  # centroid (1.5, 1.5)
    segmentation[4, 6] = 2  # centroid (6, 4)
    return CellposeImportResult(
        image_path=Path("fov.png"),
        segmentation_array=segmentation,
        overlay_image=np.zeros((6, 8, 3), dtype=np.uint8),
        trace_data=None,
        spike_data=None,
        original_cellpose_ids=np.array([1, 2], dtype=np.int32),
        stimulus_to_cellpose_mapping=mapping,
        mapping_strategy="Custom" if mapping else None,
    )


def test_an_empty_project_has_no_slice_network() -> None:
    project = Project()
    assert project.calcium_videos == [] and project.cellpose_data is None
    assert project.device_folders == {} and project.power_luts == {}
    assert slice_networks(project) == []


def test_the_first_slice_state_creates_a_slice_network_quietly() -> None:
    project = Project()
    project.add_calcium_video([Path("movie.tif")], 30.0)
    network = slice_network(project)
    assert isinstance(network, SliceNetwork) and isinstance(network, NeuralNetwork)
    assert network.name == "Slice"
    assert network.slice_state.calcium_videos == project.calcium_videos
    # Implicit: not the network Run targets, no undo history touched.
    assert project.active_network() is None
    assert project.active_network_id is None


def test_in_place_changes_reach_a_slice_network() -> None:
    project = Project()
    project.device_folders["syscon_export"] = "/data/seq"
    assert slice_networks(project) == []
    assert project.device_folders == {"syscon_export": "/data/seq"}
    network = slice_network(project)
    assert network is not None
    assert network.slice_state.device_folders == {"syscon_export": "/data/seq"}


def test_neurons_come_from_the_segmentation() -> None:
    network = SliceNetwork(SliceState(cellpose_data=_cellpose()))
    neurons = list(network.neurons())
    assert [n.locator.data["roi"] for n in neurons] == [1, 2]
    assert neurons[0].locator.kind == "cellpose_roi"
    assert (neurons[0].locator.data["x"], neurons[0].locator.data["y"]) == (1.5, 1.5)
    assert (neurons[1].locator.data["x"], neurons[1].locator.data["y"]) == (6.0, 4.0)
    mapped = SliceNetwork(SliceState(cellpose_data=_cellpose({0: 2})))
    assert [n.locator.data["roi"] for n in mapped.neurons()] == [2]


def test_project_limits_count_the_slice_neurons() -> None:
    project = Project()
    project.cellpose_data = _cellpose()
    project.update_limits()
    assert project.max_neurons == 2


def test_capabilities_follow_the_preparation_and_video() -> None:
    state = SliceState()
    network = SliceNetwork(state)
    capabilities = network.capabilities()
    assert [c.modality for c in capabilities.inputs] == [InputModality.EXCITATORY]
    assert capabilities.observable(ObservableKind.DFF) is not None
    assert not capabilities.checkpointable
    state.preparation["opsins"] = ["ChrimsonR", "somBiPOLES"]
    state.calcium_videos.append({"id": "v", "name": "v", "paths": [], "fps": 30.0})
    state.selected_calcium_video_id = "v"
    capabilities = network.capabilities()
    assert InputModality.INHIBITORY in {c.modality for c in capabilities.inputs}
    dff = capabilities.observable(ObservableKind.DFF)
    assert dff is not None and dff.sample_dt_s == 1 / 30.0


def test_blocks_do_not_run_through_a_slice_network_yet() -> None:
    from neuroseq.core.binding import Binding

    network = SliceNetwork(SliceState(cellpose_data=_cellpose()))
    stim = StimArray(
        "s", StimType.Excitation, np.zeros((10, 2), np.float32), "drive", 0.01
    )
    block = network.compile(BlockRequest((stim,), (0.0, 0.1), Binding.identity(2)))
    assert not block.report.ok


def test_slice_networks_round_trip(tmp_path) -> None:
    project = Project()
    project.cellpose_data = _cellpose({0: 2, 1: 1})
    project.add_calcium_video([Path("movie.tif")], 15.0, name="FOV 1")
    project.set_power_lut(1040, PowerLut.from_serializable(_lut_payload()))
    project.set_device_folder("syscon_export", "/data/seq")
    network = slice_network(project)
    assert network is not None
    network.slice_state.preparation.update({"slice_id": "S3", "div": 17})
    project.save(tmp_path / "slice.nseq", ALL)

    with zipfile.ZipFile(tmp_path / "slice.nseq") as zf:
        metadata = json.loads(zf.read("project_metadata.json"))
        manifest = json.loads(zf.read(f"networks/{network.id}/manifest.json"))
    assert [e["kind"] for e in metadata["networks"]] == ["slice"]
    assert manifest["state"]["preparation"] == {"slice_id": "S3", "div": 17}
    # Version-2 keys for older NeuroSeq versions.
    assert metadata["device_folders"] == {"syscon_export": "/data/seq"}

    loaded = Project(tmp_path / "slice.nseq")
    assert len(slice_networks(loaded)) == 1
    again = slice_network(loaded)
    assert again is not None and again.id == network.id
    assert again.slice_state.preparation == {"slice_id": "S3", "div": 17}
    assert loaded.cellpose_data.stimulus_to_cellpose_mapping == {0: 2, 1: 1}
    assert [v["name"] for v in loaded.calcium_videos] == ["FOV 1"]
    assert set(loaded.power_luts) == {1040}
    assert loaded.device_folders == {"syscon_export": "/data/seq"}


def test_slice_networks_are_saved_without_network_definitions(tmp_path) -> None:
    project = Project()
    project.add_calcium_video([Path("movie.tif")], 15.0)
    project.save(tmp_path / "p.nseq", SaveLoadOptions(True, False, True, True))
    loaded = Project(tmp_path / "p.nseq")
    assert len(slice_networks(loaded)) == 1
    assert len(loaded.calcium_videos) == 1


def test_a_second_slice_network_keeps_its_own_state(tmp_path) -> None:
    project = Project()
    project.add_calcium_video([Path("a.tif")], 30.0, name="A")
    first = slice_network(project)
    second = SliceNetwork(name="Slice 2")
    project.add_network(second)
    project.set_active_network(second.id)
    assert project.calcium_videos == []
    project.add_calcium_video([Path("b.tif")], 30.0, name="B")
    project.set_active_network(None)
    assert [v["name"] for v in project.calcium_videos] == ["A"]
    project.save(tmp_path / "two.nseq", ALL)
    loaded = Project(tmp_path / "two.nseq")
    names = {
        n.name: [v["name"] for v in n.slice_state.calcium_videos]
        for n in slice_networks(loaded)
    }
    assert first is not None and names == {"Slice": ["A"], "Slice 2": ["B"]}


def test_v2_bio_archive_loads_into_one_slice_network(tmp_path) -> None:
    path = tmp_path / "bio.nseq"
    shutil.copyfile(ARCHIVES / "v2_bio_only.nseq", path)
    project = Project(path)
    networks = slice_networks(project)
    assert len(networks) == 1
    assert networks[0].slice_state.calcium_videos is project.calcium_videos


def test_flat_slice_state_without_slice_networks_is_migrated(tmp_path) -> None:
    """Version-3 archives written before slice networks."""
    project = Project()
    project.add_calcium_video([Path("movie.tif")], 30.0)
    project.save(tmp_path / "p.nseq", ALL)
    legacy = tmp_path / "legacy.nseq"
    with (
        zipfile.ZipFile(tmp_path / "p.nseq") as source,
        zipfile.ZipFile(legacy, "w") as target,
    ):
        for name in source.namelist():
            if name.startswith("networks/"):
                continue
            data = source.read(name)
            if name == "project_metadata.json":
                metadata = json.loads(data)
                metadata["networks"] = []
                data = json.dumps(metadata).encode()
            target.writestr(name, data)
    loaded = Project(legacy)
    assert len(slice_networks(loaded)) == 1
    assert len(loaded.calcium_videos) == 1


def _lut_payload() -> dict:
    return {"description": "test", "tuples": [[0.0, 0.0], [1.0, 40.0]]}
