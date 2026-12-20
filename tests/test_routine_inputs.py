import numpy as np
import pytest

from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import InputCapability
from neuroseq.core.capabilities import InputModality
from neuroseq.data import InputData
from neuroseq.project import Project
from neuroseq.stimulation.dynamic_input.routine_session import RoutineSession
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from tests.fake_network import FakePortNetwork


def test_coordinated_routine_inputs_keep_sampling_and_zero_omitted_ports():
    project = Project()
    designs = [
        StimArray("a", StimType.Excitation, np.ones((10, 4)), "1", 0.001),
        StimArray("b", StimType.Inhibition, np.ones((5, 4)), "1", 0.002),
        StimArray("gate", StimType.External, np.ones((10, 4)), "1", 0.001),
    ]
    for array in designs:
        project.add_stim_array(array)
    network = FakePortNetwork(
        ports=("a", "b", "gate"),
        auto_complete=True,
        capabilities=Capabilities(
            inputs=tuple(
                InputCapability(kind, "1", port=name)
                for name, kind in (
                    ("a", InputModality.EXCITATORY),
                    ("b", InputModality.INHIBITORY),
                    ("gate", InputModality.CURRENT),
                )
            )
        ),
    )
    project.add_network(network, activate=True)
    session = RoutineSession(project, network.id, group="coordinated")
    for _ in range(2):
        handle = session.submit_inputs(
            [
                StimArray("a", StimType.Excitation, np.full((10, 4), 2), "1", 0.001),
                StimArray("b", StimType.Inhibition, np.full((5, 4), 3), "1", 0.002),
            ]
        )
        assert handle.finished and not handle.error
    inputs = {
        d.name: d
        for d in project.experiments["coordinated"].data
        if isinstance(d, InputData)
    }
    assert inputs["b"].dt == 0.002
    assert inputs["b"].segments[0].values.shape == (5, 4)
    assert [s.t0_s for s in inputs["a"].segments] == pytest.approx([0, 0.01])
    assert np.all(inputs["a"].dense() == 2)
    assert np.all(inputs["b"].dense() == 3)
    assert np.all(inputs["gate"].dense() == 0)
    assert all(np.all(array.values == 1) for array in designs)
    with pytest.raises(ValueError, match="same duration"):
        session.submit_inputs(
            [
                designs[0],
                StimArray("b", StimType.Inhibition, np.ones((4, 4)), "1", 0.002),
            ]
        )
    assert len(network.submitted) == 2
