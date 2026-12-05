"""Tell what public NeuroSeq contributes from what installed private
substrate packages add (lists in the window grow when they are present)."""

from __future__ import annotations

from collections.abc import Iterable

from neuroseq.core.substrates import substrate
from neuroseq.network_gui_registry import SubstrateGui
from neuroseq.network_gui_registry import substrate_guis


def is_public_module(module: str) -> bool:
    return module == "neuroseq" or module.startswith("neuroseq.")


def private_substrate_guis() -> list[SubstrateGui]:
    """GUIs of substrates implemented by packages outside public NeuroSeq."""
    return [
        gui
        for kind, gui in substrate_guis().items()
        if not is_public_module(type(substrate(kind)).__module__)
    ]


def without_private(labels: Iterable[str]) -> list[str]:
    """``labels`` minus those naming a private substrate (its menu label or
    "…" + start label)."""
    private = {gui.label for gui in private_substrate_guis()} | {
        f"…{gui.start_label}" for gui in private_substrate_guis() if gui.start_label
    }
    return [label for label in labels if label not in private]
