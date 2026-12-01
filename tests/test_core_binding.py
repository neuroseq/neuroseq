from __future__ import annotations

import json

from neuroseq.core.binding import Binding
from neuroseq.core.neurons import NeuronEntry
from neuroseq.core.neurons import NeuronId
from neuroseq.core.neurons import NeuronLocator
from neuroseq.core.neurons import NeuronRegistry


def test_identity() -> None:
    binding = Binding.identity(3)
    assert binding.n_channels == 3
    assert binding.neuron_for(2) == 2
    assert binding.neuron_for(3) is None
    assert binding.neuron_for(-1) is None


def test_from_registry_follows_registry_order() -> None:
    registry = NeuronRegistry(
        NeuronEntry(NeuronId(i), str(i), NeuronLocator("cellpose_roi"))
        for i in (17, 4, 9)
    )
    binding = Binding.from_registry(registry)
    assert binding.neuron_for(0) == 17 and binding.neuron_for(2) == 9


def test_channels_for_and_unbound() -> None:
    binding = Binding((NeuronId(5), None, NeuronId(5)))
    assert binding.channels_for(NeuronId(5)) == (0, 2)
    assert binding.neuron_for(1) is None


def test_round_trip_through_json() -> None:
    binding = Binding((NeuronId(5), None, NeuronId(2)))
    assert Binding.from_dict(json.loads(json.dumps(binding.to_dict()))) == binding
