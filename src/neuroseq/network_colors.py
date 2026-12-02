"""A stable colour per network (Qt-free).

Each network keeps the palette slot it got when first coloured (stored in
``Project.network_colors`` and saved), so reordering or removing networks
never recolours the others. Data of removed or no network is grey.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neuroseq.project import Project

#: Readable on light backgrounds (tableau-like).
PALETTE_LIGHT = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
)
#: The same hues, lighter for dark backgrounds.
PALETTE_DARK = (
    "#6baed6",
    "#fdae6b",
    "#74c476",
    "#fb6a4a",
    "#bcbddc",
    "#c49c94",
    "#f7b6d2",
    "#9edae5",
)
NO_NETWORK = "#8c8c8c"


def assign_colors(project: Project) -> dict[str, int]:
    """Give every network without one the lowest free palette slot (in
    project order); returns the slots."""
    slots = project.network_colors
    for network_id in project.networks:
        if network_id in slots:
            continue
        used = {slots[i] for i in project.networks if i in slots}
        slots[network_id] = next(i for i in range(len(slots) + 1) if i not in used)
    return slots


def network_color(
    project: Project, network_id: str | None, theme: str = "light"
) -> str:
    """Hex colour of ``network_id`` (grey for None or a removed network)."""
    if network_id is None or network_id not in project.networks:
        return NO_NETWORK
    slot = assign_colors(project)[network_id]
    palette = PALETTE_DARK if theme == "dark" else PALETTE_LIGHT
    return palette[slot % len(palette)]
