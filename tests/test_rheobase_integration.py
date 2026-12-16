"""End-to-end closed-loop test of the rheobase routine on a real Brian2 model.

The dialog's unit tests fake the network and the editor, so the risky
new behaviour — appending probe blocks, having Brian2 rebuild its ``TimedArray``
from the grown stim array on every run, and detecting spikes in the real
recorded trace — is never exercised there. This drives the whole chain against
the ``test_project`` HH model with deterministic initial conditions.
"""

from __future__ import annotations

import brian2 as b2
import numpy as np
from qtpy import QtWidgets

from neuroseq.data import InputData
from neuroseq.stimulation.dynamic_input.rheobase_dialog import RheobaseDialog
from neuroseq.stimulation.stim_editor import StimEditor
from neuroseq.substrates.brian2.adapter import require_brian2_network
from neuroseq.visualization_support.constrained_pan_zoom_controller import (
    ConstrainedPanZoomController,
)


def test_rheobase_closed_loop_finds_threshold_on_real_model(
    qtbot, test_project, monkeypatch
) -> None:
    project = test_project
    b2_model = require_brian2_network(project).model
    # Deterministic rest state: sit at El with no synaptic drive, so the only
    # depolarisation is the probe pulse. Removes the fixture's RNG initial
    # conditions (and their spontaneous spikes), making the threshold stable.
    b2_model.define_init("P", "v", "El")
    b2_model.define_init("P", "ge", "0*nS")
    b2_model.define_init("P", "gi", "0*nS")
    # At El = -60 mV this HH neuron fires by itself; at -65 mV it rests, so
    # every spike is the probe's.
    b2_model.define_parameter("El", -65 * b2.mV)
    # The fixture's stim feeds an excitatory conductance; relabel it to
    # nanosiemens so the (sub-nS to few-nS) rheobase is representable in the
    # amplitude spin box's three decimals.
    project.stim_arrays["stimulus"].units = "nS"

    controller = ConstrainedPanZoomController()
    editor = StimEditor(controller, None, QtWidgets.QToolBar())
    qtbot.addWidget(editor)
    editor.set_project(project)

    dialog = RheobaseDialog(editor)
    qtbot.addWidget(dialog)
    kept = project.stim_arrays["stimulus"].values.copy()

    dialog.cmb_sweeping_strategy.setCurrentText(
        dialog.FIXED_DURATION_VARYING_AMPLITUDE_STRATEGY
    )
    dialog.spn_neuron.setValue(0)
    dialog.spn_recovery_ms.setValue(40.0)
    dialog.spn_pulse_ms.setValue(40.0)
    dialog.spn_response_ms.setValue(15.0)
    dialog.spn_threshold_mv.setValue(-20.0)
    dialog.spn_min_amplitude.setValue(0.1)
    # The threshold is below a few nS: this range and bracket need only a few
    # (slow) probe simulations.
    dialog.spn_max_amplitude.setValue(20.0)  # nS
    dialog.spn_tolerance.setValue(0.2)  # nS bracket
    dialog.spn_max_iterations.setValue(30)

    # Each probe runs as a block on the active (Brian2) network; without a
    # workspace its runs complete synchronously, so start() drives the search.
    dialog.start()

    assert not dialog._running
    assert dialog._rheobase is not None, dialog.log.toPlainText()
    # A genuine interior threshold, not pinned to either amplitude bound.
    assert 0.1 < dialog._rheobase < 20.0, dialog.log.toPlainText()
    # The readouts really came from the model: one data group for the run,
    # with a run (provenance) per probe.
    network = require_brian2_network(project)
    (group,) = [
        g
        for name, g in project.experiments.items()
        if name.startswith(f"{network.name} rheobase ")
    ]
    assert group.network_id == network.id
    assert len(group.runs) == len(dialog._samples)
    # Spike detection was monotone in amplitude: everything at/above the
    # reported rheobase spiked, and something below it did not.
    spiking = [amp for _dur, amp, count in dialog._samples if count > 0]
    silent = [amp for _dur, amp, count in dialog._samples if count == 0]
    assert spiking and silent
    assert min(spiking) >= max(silent) - dialog.spn_tolerance.value()
    # Probes are blocks of their own: the input array is unchanged, and the
    # data group records what each probe delivered.
    np.testing.assert_array_equal(project.stim_arrays["stimulus"].values, kept)
    # (Other inputs the model reads get zeros during a probe.)
    delivered = {d.name: d for d in group.data if isinstance(d, InputData)}
    assert set(delivered) == {"stimulus", "stimulus_inh"}
    assert not any(np.any(s.values) for s in delivered["stimulus_inh"].segments)
    assert len(delivered["stimulus"].segments) == len(group.runs)
    # The clock advanced through every probe.
    assert b2_model.get_sim_time_secs() > 0.0
