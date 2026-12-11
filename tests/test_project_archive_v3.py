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
from neuroseq.data import Experiment
from neuroseq.example_projects import default_project
from neuroseq.io import load_from_zip
from neuroseq.project import ImportedComponents
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.substrates.brian2.adapter import require_brian2_network
from tests.fake_network import FakeAdapter
from tests.fake_network import FakeNetwork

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
    assert restored.clock_head_s() == pytest.approx(network.clock_head_s())
    assert loaded.session_group_name(restored.id) == project.session_group_name(
        network.id
    )


def test_new_files_hold_no_copies_for_older_versions(tmp_path: pathlib.Path) -> None:
    """New files keep the model in its network folder only."""
    path = _saved(default_project(), tmp_path)
    with zipfile.ZipFile(path) as zf:
        assert load_from_zip("b2_model", zf) == {}
        assert "b2_stored_state.pkl" not in zf.namelist()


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


def test_an_unavailable_network_names_only_its_own_substrate(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = default_project()
    _with_foreign_network(project)
    path = _saved(project, tmp_path)
    monkeypatch.setattr(
        "neuroseq.project.unavailable_substrates",
        lambda: {"chip9000": "driver missing", "other": "unrelated"},
    )
    foreign = Project(path).networks["foreign1"]
    assert "driver missing" in foreign.reason  # type: ignore[attr-defined]
    assert "unrelated" not in foreign.reason  # type: ignore[attr-defined]


class _OnePerProject(FakeAdapter):
    max_per_project: int | None = 1


def test_imported_networks_get_fresh_ids_and_respect_the_limit() -> None:
    substrates._reset_registry_for_tests()
    try:
        substrates.register_substrate(_OnePerProject())
        project = Project()
        project.add_network(FakeNetwork(n_neurons=2, name="ours", network_id="n1"))
        same_id = FakeNetwork(n_neurons=2, name="copy", network_id="n1")
        skipped = project.apply_import(ImportedComponents(networks=[same_id]))
        # The kind allows one per project: the import is left out, ours kept.
        assert project.networks["n1"].name == "ours"
        assert len(skipped) == 1 and "copy" in skipped[0]
    finally:
        substrates._reset_registry_for_tests()

    project = Project()
    project.add_network(FakeNetwork(n_neurons=2, name="ours", network_id="n1"))
    imported = Experiment("imported run", 1.0, [0.0], [], network_id="n1")
    project.apply_import(
        ImportedComponents(
            networks=[FakeNetwork(n_neurons=2, name="ours", network_id="n1")],
            experiments={"imported run": imported},
        )
    )
    copy = next(n for n in project.networks.values() if n.id != "n1")
    # Same name as ours: made unique; its data groups follow it.
    assert copy.name != "ours" and project.networks["n1"].name == "ours"
    assert project.experiments["imported run"].network_id == copy.id


class _AdoptingFake(FakeNetwork):
    def adopt(self, other: FakeNetwork) -> None:
        self.adopted = other


def test_imported_data_follows_the_network_that_takes_the_model() -> None:
    project = Project()
    ours = _AdoptingFake(n_neurons=2, name="ours", network_id="b")
    project.add_network(ours)
    run = Experiment("run", 1.0, [0.0], [], network_id="a", runs=[{"network_id": "a"}])
    project.apply_import(
        ImportedComponents(
            networks=[FakeNetwork(n_neurons=2, name="theirs", network_id="a")],
            experiments={"run": run},
        )
    )
    assert list(project.networks) == ["b"]
    assert project.experiments["run"].network_id == "b"
    assert project.experiments["run"].runs[0]["network_id"] == "b"
