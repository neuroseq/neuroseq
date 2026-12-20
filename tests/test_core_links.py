from __future__ import annotations

import json

import pytest

from neuroseq.core.links import LinkKind
from neuroseq.core.links import NetworkLink
from neuroseq.core.links import NeuronMap
from neuroseq.core.neurons import NeuronId


def test_neuron_map_lookups() -> None:
    neuron_map = NeuronMap(((NeuronId(1), NeuronId(10)), (NeuronId(2), NeuronId(20))))
    assert neuron_map.target_for(NeuronId(2)) == 20
    assert neuron_map.source_for(NeuronId(10)) == 1
    assert neuron_map.target_for(NeuronId(3)) is None
    assert neuron_map.inverted().target_for(NeuronId(20)) == 2


@pytest.mark.parametrize("pairs", [((1, 10), (1, 11)), ((1, 10), (2, 10))])
def test_neuron_map_refuses_duplicates(pairs) -> None:
    with pytest.raises(ValueError):
        NeuronMap(tuple((NeuronId(a), NeuronId(b)) for a, b in pairs))


def test_link_round_trip() -> None:
    link = NetworkLink(
        "l1",
        LinkKind.SAME_TISSUE,
        "a",
        "b",
        NeuronMap(((NeuronId(1), NeuronId(2)),)),
        "FOV 1 to FOV 2",
    )
    assert NetworkLink.from_dict(json.loads(json.dumps(link.to_dict()))) == link
