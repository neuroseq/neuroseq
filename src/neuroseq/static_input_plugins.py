"""Static input generators and their discovery contract.

Substrates contribute folders via ``static_input_plugin_dirs``; independent
packages use ``neuroseq.static_input_designers`` entry points. Providers
export one StaticInputDesigner or a sequence named DESIGNERS. Generators
are Qt-free and use the static editor's shared timing and scope controls.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from neuroseq.analysis_plugins import _load_plugin_module
from neuroseq.core.plugin_discovery import private_entry_points
from neuroseq.core.substrates import substrates

logger = logging.getLogger(__name__)
ENTRY_POINT_GROUP = "neuroseq.static_input_designers"


@dataclass(frozen=True)
class StaticInputContext:
    stim_name: str
    units: str
    dt_seconds: float
    n_neurons: int


@dataclass(frozen=True)
class StaticInputParameters:
    pulse_ms: float
    ipi_ms: float
    magnitude: float
    repeats: int
    neuron_indices: tuple[int, ...] | None = None
    pulse_repetitions: int = 1
    value1: float = 1.0
    value2: float = 2.0
    end_pulse_ms: float | None = None


@dataclass(frozen=True)
class StaticInputDesigner:
    id: str
    label: str
    generate: Callable[[StaticInputContext, StaticInputParameters], np.ndarray]
    tooltip: str = ""
    supports_specific_neurons: bool = True
    uses_value_pair: bool = False
    uses_pulse_repetitions: bool = False
    supports_duration_gradient: bool = False
    hide_for_single_neuron: bool = False
    single_neuron_label: str | None = None
    pulse_label: str = "Pulse duration (ms):"
    ipi_label: str = "Inter-pulse interval (ms):"
    value1_label: str = "First pulse magnitude:"
    value2_label: str = "Last pulse magnitude:"
    repeats_label: str = "Number of pulses:"
    pulse_repetitions_label: str = "Pulses per neuron:"


def discover_static_input_designers() -> list[StaticInputDesigner]:
    """Built-ins followed by non-shadowing plugin designers.

    Discovery does not run generators. Broken providers are logged and
    isolated; duplicate ids and labels use the first registered descriptor.
    A local checkout takes precedence over its installed entry point.
    """
    from neuroseq.stimulation.static_input.builtin_designers import DESIGNERS

    found = list(DESIGNERS)
    ids = {d.id for d in found}
    labels = {d.label for d in found}

    def add(provided: Any) -> None:
        entries = (provided,) if isinstance(provided, StaticInputDesigner) else provided
        for designer in entries:
            if not isinstance(designer, StaticInputDesigner):
                raise TypeError("Expected StaticInputDesigner descriptors.")
            if not designer.id or not designer.label or not callable(designer.generate):
                raise ValueError("A static designer needs an id, label and generator.")
            if designer.id in ids or designer.label in labels:
                logger.warning(
                    "Skipping duplicate static input designer %s", designer.id
                )
                continue
            ids.add(designer.id)
            labels.add(designer.label)
            found.append(designer)

    for adapter in substrates():
        for directory in adapter.static_input_plugin_dirs:
            for path in sorted(Path(directory).glob("*.py")):
                if path.stem.startswith("_"):
                    continue
                try:
                    module = _load_plugin_module(
                        path, f"neuroseq.static_input_plugin.{adapter.kind}"
                    )
                    if module is not None:
                        add(getattr(module, "DESIGNERS", ()))
                except Exception:
                    logger.exception(
                        "Could not load static input designers from %s", path
                    )
    local = private_entry_points(ENTRY_POINT_GROUP)
    try:
        installed = tuple(metadata.entry_points(group=ENTRY_POINT_GROUP))
    except Exception:
        logger.exception("Could not read static input designer entry points")
        installed = ()
    local_names = {entry.name for entry in local}
    for entry in (*local, *(e for e in installed if e.name not in local_names)):
        try:
            add(entry.load())
        except Exception:
            logger.exception("Could not load static input designer %s", entry.name)
    return found
