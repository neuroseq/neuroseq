"""What a dataset measures (an ObservableKind), stored or inferred. Qt-free."""

from __future__ import annotations

from collections.abc import Iterable

from neuroseq.core.capabilities import ObservableKind
from neuroseq.data import SpikeData
from neuroseq.data import SynapseData
from neuroseq.data import TraceData

_VOLTAGE_UNITS = {"mv", "v", "volt", "mvolt", "millivolt"}
_CURRENT_UNITS = {"pa", "na", "a", "amp", "namp", "pamp"}


def infer_kind(datum: object) -> ObservableKind | None:
    """A best guess from the dataset's type, units and name (None: unknown)."""
    if isinstance(datum, SpikeData):
        name = datum.name.lower()
        if "deconvolved" in name or "oasis" in name:
            return ObservableKind.DECONVOLVED_SPIKES
        return ObservableKind.SPIKES
    if isinstance(datum, SynapseData):
        return ObservableKind.SYNAPTIC_WEIGHT
    if isinstance(datum, TraceData):
        units = str(datum.units or "").strip().lower().replace(" ", "")
        if units in _VOLTAGE_UNITS:
            return ObservableKind.MEMBRANE_VOLTAGE
        if units in _CURRENT_UNITS:
            return ObservableKind.CURRENT
        if units in {"df/f", "δf/f", "dff"} or "f/f" in units:
            return ObservableKind.DFF
        if "fluorescence" in units or units in {"f", "a.u."}:
            return ObservableKind.FLUORESCENCE
    return None


def dataset_kinds(datasets: Iterable[object]) -> dict[str, str]:
    """Inferred kinds by dataset name (only those that could be inferred)."""
    kinds: dict[str, str] = {}
    for datum in datasets:
        kind = infer_kind(datum)
        if kind is not None:
            kinds[str(getattr(datum, "name", ""))] = str(kind)
    return kinds
