"""Project archive schema 3: one folder per network (refactor phase 04b)."""

from __future__ import annotations

import json
import pathlib
import zipfile

import pytest

from neuroseq.core import substrates
from neuroseq.core.network import NetworkState
from neuroseq.core.substrates import ArchivePayload
from neuroseq.core.unavailable import UnavailableNetwork
from neuroseq.example_projects import default_project
from neuroseq.io import load_from_zip
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.substrates.brian2.adapter import require_brian2_network
from neuroseq.substrates.brian2.model import B2Model

ALL = SaveLoadOptions(True, True, True, True)


def _saved(project: Project, tmp_path: pathlib.Path, options=ALL) -> pathlib.Path:
    path = tmp_path / "project.nseq"
    project.save(path, options)
    return path


def test_networks_are_saved_in_their_own_folders(tmp_path: pathlib.Path) -> None:
    project = default_project()
    project.run_network(0.01)
    network = require_brian2_network(project)
    path = _saved(project, tmp_path)
    with zipfile.ZipFile(path) as zf:
        metadata = json.loads(zf.read("project_metadata.json"))
        names = zf.namelist()
        manifest = json.loads(zf.read(f"networks/{network.id}/manifest.json"))
    assert metadata["schema_version"] == 3
    assert metadata["networks"] == [
        {
            "id": network.id,
            "name": network.name,
            "kind": "brian2",
            "dir": f"networks/{network.id}/",
        }
    ]
    assert metadata["links"] == []
    assert manifest["kind"] == "brian2" and manifest["has_state"]
    assert f"networks/{network.id}/model.json" in names
    assert f"networks/{network.id}/stored_state.pkl" in names

    loaded = Project(path)
    restored = require_brian2_network(loaded)
    assert restored.id == network.id
    assert restored.clock_s() == pytest.approx(network.clock_s())
    assert loaded.session_group_name(restored.id) == project.session_group_name(
        network.id
    )


def test_older_versions_still_find_the_brian2_model(tmp_path: pathlib.Path) -> None:
    """For one release a schema-3 file also holds the version-2 entries."""
    project = default_project()
    path = _saved(project, tmp_path)
    with zipfile.ZipFile(path) as zf:
        legacy = load_from_zip("b2_model", zf)
    model = B2Model.from_dict(legacy, {})
    assert (
        model.neurongroups.keys()
        == require_brian2_network(project).model.neurongroups.keys()
    )


def _with_foreign_network(project: Project) -> UnavailableNetwork:
    payload = ArchivePayload(
        {"kind": "chip9000", "adapter_version": "7", "schema": 2, "x": [1, 2]},
        {"state.bin": b"\x00\x01\xfe\xff", "nested/data.json": b'{"a": 1}'},
    )
    network = UnavailableNetwork(
        payload, network_id="foreign1", name="Chip", reason="not installed"
    )
    project.networks[network.id] = network
    return network


def test_a_network_without_adapter_round_trips_byte_for_byte(
    tmp_path: pathlib.Path,
) -> None:
    project = default_project()
    original = _with_foreign_network(project)
    loaded = Project(_saved(project, tmp_path))
    foreign = loaded.networks["foreign1"]
    assert isinstance(foreign, UnavailableNetwork)
    assert foreign.state() == NetworkState.UNAVAILABLE
    assert "chip9000" in foreign.reason
    assert foreign.payload.manifest == original.payload.manifest
    assert foreign.payload.blobs == original.payload.blobs
    assert loaded.unavailable_networks() == [foreign]
    # Saving again keeps the bytes.
    (tmp_path / "again").mkdir()
    again = Project(_saved(loaded, tmp_path / "again"))
    assert again.networks["foreign1"].payload.blobs == original.payload.blobs  # type: ignore[attr-defined]


def test_a_network_that_fails_to_load_is_kept(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = default_project()
    network = require_brian2_network(project)
    path = _saved(project, tmp_path)
    adapter = substrates.substrate("brian2")

    def broken(*args, **kwargs):
        raise RuntimeError("corrupt model")

    monkeypatch.setattr(adapter, "from_archive", broken)
    loaded = Project(path)
    kept = loaded.networks[network.id]
    assert isinstance(kept, UnavailableNetwork)
    assert "corrupt model" in kept.reason


def test_excluded_networks_are_listed_but_not_saved(tmp_path: pathlib.Path) -> None:
    project = default_project()
    path = _saved(project, tmp_path, SaveLoadOptions(True, False, False, True))
    with zipfile.ZipFile(path) as zf:
        metadata = json.loads(zf.read("project_metadata.json"))
        assert not any(name.startswith("networks/") for name in zf.namelist())
    assert metadata["networks"][0]["excluded"] is True
    assert Project(path).networks == {}


def test_opening_a_project_warns_about_unavailable_networks(
    tmp_path: pathlib.Path, qtbot, qmessagebox_calls: list[dict[str, str]]
) -> None:
    from neuroseq.project_workspace import ProjectWorkspace
    from tests.wait_timeout import WAIT_TIMEOUT_MS

    project = default_project()
    _with_foreign_network(project)
    path = _saved(project, tmp_path)
    workspace = ProjectWorkspace()
    qtbot.addWidget(workspace)
    workspace.load_project(path, new_tab=False)
    qtbot.waitUntil(
        lambda: any(c["title"] == "Networks unavailable" for c in qmessagebox_calls),
        timeout=WAIT_TIMEOUT_MS,
    )
    warning = next(c for c in qmessagebox_calls if c["title"] == "Networks unavailable")
    assert "Chip" in warning["text"]
