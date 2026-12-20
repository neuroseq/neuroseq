"""Discover dynamic input designers supplied by installed or local plugins.

Substrates may provide ``dynamic_input_plugin_dirs`` whose Python modules
export ``DESIGNERS``. Independent packages can use the
``neuroseq.dynamic_input_designers`` entry point group (one descriptor, or
a sequence of descriptors, per entry point). Dialogs implement the same
lifecycle as built-in routines: refresh, apply_theme, dispose, and the
running_changed / change_network_requested Qt signals.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from neuroseq.analysis_plugins import _load_plugin_module
from neuroseq.core.plugin_discovery import private_entry_points
from neuroseq.core.substrates import substrates
from neuroseq.stimulation.dynamic_input.routine_overview_dialog import RoutineOverview

logger = logging.getLogger(__name__)
ENTRY_POINT_GROUP = "neuroseq.dynamic_input_designers"


@dataclass(frozen=True)
class DynamicInputDesigner:
    id: str
    label: str
    create_dialog: Callable[[Any, Any], Any]
    overview: RoutineOverview


def discover_dynamic_input_designers() -> list[DynamicInputDesigner]:
    """Discover designers; a broken provider does not prevent app startup.

    Duplicate ids or labels are rejected deterministically (first wins).
    Factories remain lazy: discovering a designer never creates its dialog.
    """
    found: list[DynamicInputDesigner] = []
    ids: set[str] = set()
    labels: set[str] = set()

    def add(provided: Any) -> None:
        entries = (
            (provided,) if isinstance(provided, DynamicInputDesigner) else provided
        )
        for designer in entries:
            if not isinstance(designer, DynamicInputDesigner):
                raise TypeError("Expected DynamicInputDesigner descriptors.")
            if (
                not designer.id
                or not designer.label
                or not callable(designer.create_dialog)
            ):
                raise ValueError("A designer needs an id, label and callable factory.")
            if not isinstance(designer.overview, RoutineOverview):
                raise TypeError("A designer needs a RoutineOverview preview.")
            if designer.id in ids or designer.label in labels:
                logger.warning(
                    "Skipping duplicate dynamic input designer %s", designer.id
                )
                continue
            ids.add(designer.id)
            labels.add(designer.label)
            found.append(designer)

    for adapter in substrates():
        for directory in adapter.dynamic_input_plugin_dirs:
            for path in sorted(Path(directory).glob("*.py")):
                if path.stem.startswith("_"):
                    continue
                try:
                    module = _load_plugin_module(
                        path, f"neuroseq.dynamic_input_plugin.{adapter.kind}"
                    )
                    if module is not None:
                        add(getattr(module, "DESIGNERS", ()))
                except Exception:
                    logger.exception(
                        "Could not load dynamic input designers from %s", path
                    )

    local = private_entry_points(ENTRY_POINT_GROUP)
    try:
        installed = tuple(metadata.entry_points(group=ENTRY_POINT_GROUP))
    except Exception:
        logger.exception("Could not read dynamic input designer entry points")
        installed = ()
    local_names = {entry.name for entry in local}
    for entry in (*local, *(e for e in installed if e.name not in local_names)):
        try:
            add(entry.load())
        except Exception:
            logger.exception("Could not load dynamic input designer %s", entry.name)
    return found
