"""Project archive schema 3: one folder per network (refactor phase 04b)."""

from __future__ import annotations

import pathlib

from neuroseq.core import substrates
from neuroseq.core.substrates import ArchivePayload
from neuroseq.core.unavailable import UnavailableNetwork
from neuroseq.data import Experiment
from neuroseq.project import ImportedComponents
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from tests.fake_network import FakeAdapter
from tests.fake_network import FakeNetwork

ALL = SaveLoadOptions(True, True, True, True)


def _saved(project: Project, tmp_path: pathlib.Path, options=ALL) -> pathlib.Path:
    path = tmp_path / "project.nseq"
    project.save(path, options)
    return path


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
