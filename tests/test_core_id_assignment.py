from __future__ import annotations

import json

from neuroseq.core.id_assignment import IdAssignment
from neuroseq.core.neurons import NeuronEntry
from neuroseq.core.neurons import NeuronId
from neuroseq.core.neurons import NeuronLocator
from neuroseq.core.neurons import NeuronRegistry


def test_identity() -> None:
    id_assignment = IdAssignment.identity(3)
    assert id_assignment.n_channels == 3
    assert id_assignment.neuron_for(2) == 2
    assert id_assignment.neuron_for(3) is None
    assert id_assignment.neuron_for(-1) is None


def test_from_registry_follows_registry_order() -> None:
    registry = NeuronRegistry(
        NeuronEntry(NeuronId(i), str(i), NeuronLocator("cellpose_roi"))
        for i in (17, 4, 9)
    )
    id_assignment = IdAssignment.from_registry(registry)
    assert id_assignment.neuron_for(0) == 17 and id_assignment.neuron_for(2) == 9


def test_channels_for_and_unbound() -> None:
    id_assignment = IdAssignment((NeuronId(5), None, NeuronId(5)))
    assert id_assignment.channels_for(NeuronId(5)) == (0, 2)
    assert id_assignment.neuron_for(1) is None


def test_round_trip_through_json() -> None:
    id_assignment = IdAssignment((NeuronId(5), None, NeuronId(2)))
    assert (
        IdAssignment.from_dict(json.loads(json.dumps(id_assignment.to_dict())))
        == id_assignment
    )
