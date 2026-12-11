"""Qt contributions of the recorded-data substrate (see network_gui_registry).

Recorded networks come from data imports, so "Add network" does not offer
them."""

from __future__ import annotations

from neuroseq.network_gui_registry import SubstrateGui


def _setup(network, project, context):
    from neuroseq.substrates.recorded.gui.setup_panel import RecordedSetupPanel

    return RecordedSetupPanel(network, project, context)


SUBSTRATE_GUI = SubstrateGui(
    "recorded",
    "Recorded data",
    None,
    icon="mdi6.database-outline",
    setup_panel=_setup,
)
