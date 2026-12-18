"""What the workspace shows: the selected input, data sets and network (Qt-free).

One :class:`WorkspaceSelection` per workspace replaces the toolbar data
combos as the single source of truth. The project tree writes to it; the
input editor and the data views follow it.

Data fields hold ``"group :: data set"`` names; ``any_data`` (the All data
view) also carries the kind as a suffix, ``"group :: data set [trace]"``.
``network_id`` is the network the Network panel and structure view show —
not the active network, which belongs to the project.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING
from typing import Any

from neuroseq.data import CurveData
from neuroseq.data import InputData
from neuroseq.data import SpikeData
from neuroseq.data import SynapseData
from neuroseq.data import TraceData
from neuroseq.data_names import NAME_SEPARATOR

if TYPE_CHECKING:
    from neuroseq.project import Project

FIELDS = ("input", "trace", "spike", "synapse", "any_data", "network_id")
#: The fields the data views (Traces, Spikes, Heatmap, All data) show.
DATA_FIELDS = ("trace", "spike", "synapse", "any_data")

#: Suffix of ``any_data`` per data class.
ANY_DATA_SUFFIXES: dict[type, str] = {
    TraceData: " [trace]",
    SpikeData: " [spike]",
    SynapseData: " [synapse]",
    CurveData: " [curve]",
    InputData: " [input]",
}

Callback = Callable[[str, "str | None"], None]


def any_data_names(project: Project) -> list[str]:
    """Every data set as ``any_data`` names: traces, then spikes, then synapses."""
    return [
        f"{name}{suffix}"
        for data_type, suffix in ANY_DATA_SUFFIXES.items()
        for name in project.get_data_names(data_type)
    ]


def any_data_name(name: str, data_type: type) -> str:
    return f"{name}{ANY_DATA_SUFFIXES[data_type]}"


def split_any_data(any_data: str | None) -> tuple[str, type | None]:
    """``"g :: d [spike]"`` -> ``("g :: d", SpikeData)``; no suffix: None."""
    for data_type, suffix in ANY_DATA_SUFFIXES.items():
        if any_data and any_data.endswith(suffix):
            return any_data[: -len(suffix)], data_type
    return any_data or "", None


#: The data class each data field shows.
FIELD_TYPES: dict[str, type] = {
    "trace": TraceData,
    "spike": SpikeData,
    "synapse": SynapseData,
}


class WorkspaceSelection:
    def __init__(self) -> None:
        #: (data group, data set) objects each data field last showed, to
        #: follow renames (reconcile).
        self._shown_objects: dict[str, tuple[Any, Any]] = {}
        #: The workspace's current project (to note what a selection shows).
        self.project_source: Callable[[], Project | None] | None = None
        self.input: str | None = None
        self.trace: str | None = None
        self.spike: str | None = None
        self.synapse: str | None = None
        self.any_data: str | None = None
        self.network_id: str | None = None
        #: The network whose data the data views show (the active network;
        #: None: any data). Other networks' data is shown only when picked
        #: in the Project tree. See follow_network.
        self.data_network_id: str | None = None
        self._subscribers: list[Callback] = []
        self._locks: dict[str, str] = {}

    # ----------------------------------------------------------- observers
    def subscribe(self, callback: Callback) -> Callable[[], None]:
        """Call ``callback(field, value)`` on every change; returns unsubscribe."""
        self._subscribers.append(callback)

        def unsubscribe() -> None:
            if callback in self._subscribers:
                self._subscribers.remove(callback)

        return unsubscribe

    def subscribe_weak(self, method: Callback) -> Callable[[], None]:
        """Like :meth:`subscribe` for a bound method of a widget, without
        keeping the widget alive (a deleted widget is dropped)."""
        ref = weakref.WeakMethod(method)  # type: ignore[arg-type]

        def callback(field: str, value: str | None) -> None:
            target = ref()
            if target is None:
                unsubscribe()
                return
            try:
                target(field, value)
            except RuntimeError as error:
                if "deleted" not in str(error):
                    raise
                unsubscribe()  # its Qt object is gone

        unsubscribe = self.subscribe(callback)
        return unsubscribe

    def set(self, field: str, value: str | None) -> bool:
        """Set ``field``; notify and return True only when it changed."""
        if field not in FIELDS:
            raise KeyError(field)
        value = value or None
        if getattr(self, field) == value:
            return False
        setattr(self, field, value)
        if field in DATA_FIELDS:
            self._shown_objects.pop(field, None)
            project = self.project_source() if self.project_source else None
            if project is not None:
                self._remember(project, field)
        for callback in list(self._subscribers):
            callback(field, value)
        return True

    def set_input(self, value: str | None) -> bool:
        return self.set("input", value)

    def set_trace(self, value: str | None) -> bool:
        return self.set("trace", value)

    def set_spike(self, value: str | None) -> bool:
        return self.set("spike", value)

    def set_synapse(self, value: str | None) -> bool:
        return self.set("synapse", value)

    def set_any_data(self, value: str | None) -> bool:
        return self.set("any_data", value)

    def set_network_id(self, value: str | None) -> bool:
        return self.set("network_id", value)

    # ---------------------------------------------------------------- locks
    def set_lock(self, field: str, reason: str | None) -> None:
        """Refuse user changes of ``field`` (see :meth:`request`) while locked."""
        if reason:
            self._locks[field] = reason
        else:
            self._locks.pop(field, None)

    def lock_reason(self, field: str) -> str | None:
        return self._locks.get(field)

    def request(self, field: str, value: str | None) -> str | None:
        """A user asks to change ``field``: set it, or return why not."""
        reason = self._locks.get(field)
        if reason is not None and (value or None) != getattr(self, field):
            return reason
        self.set(field, value)
        return None

    # ------------------------------------------------------------ reconcile
    def options(self, project: Project, field: str) -> list[str]:
        """The names ``field`` can take in ``project``."""
        if field == "input":
            return list(project.stim_arrays)
        if field == "trace":
            return project.get_data_names(TraceData)
        if field == "spike":
            return project.get_data_names(SpikeData)
        if field == "synapse":
            return project.get_data_names(SynapseData)
        if field == "any_data":
            return any_data_names(project)
        if field == "network_id":
            return list(project.networks)
        raise KeyError(field)

    def existing(self, project: Project, field: str) -> str:
        """The selected name of ``field`` if ``project`` has it, else "".

        While a project is replaced the selection can still name the
        previous project's data (issue #595)."""
        name = getattr(self, field) or ""
        return name if name in self.options(project, field) else ""

    def data(self, project: Project, field: str):
        """The data object ``field`` selects in ``project`` (None if gone)."""
        if field == "any_data":
            name, data_type = split_any_data(self.any_data)
            return project.get_data(name, data_type) if data_type else None
        return project.get_data(getattr(self, field) or "", FIELD_TYPES[field])

    def select_group(self, project: Project, group: str) -> None:
        """Show the first data set of ``group`` in every data view (after an
        import, for example)."""
        prefix = f"{group}{NAME_SEPARATOR}"
        for field in DATA_FIELDS:
            name = next(
                (n for n in self.options(project, field) if n.startswith(prefix)),
                None,
            )
            if name is not None:
                self.set(field, name)

    # ------------------------------------------------- the shown network
    def _network_of(self, project: Project, field: str, name: str | None) -> Any:
        """The network id of the data group ``name`` (a name of ``field``) is
        in; None: data of no network; ``False``: no such data."""
        if not name:
            return False
        if field == "any_data":
            name = split_any_data(name)[0]
        experiment = project.experiments.get(name.partition(NAME_SEPARATOR)[0])
        return False if experiment is None else experiment.network_id

    def belongs(self, project: Project, field: str, name: str | None) -> bool:
        """Whether ``name`` is data of the network the data views show
        (always, when none is set)."""
        if self.data_network_id is None:
            return bool(name)
        return self._network_of(project, field, name) == self.data_network_id

    def _network_choice(self, project: Project, field: str) -> str | None:
        """What ``field`` shows: the shown network's data (the first data set
        of its run group, where its plain runs go, else of its other groups),
        else data of no network (imported, not attached), never another
        network's; None if there is neither."""
        options = self.options(project, field)
        if self.data_network_id is None:
            return options[0] if options else None
        own = [n for n in options if self.belongs(project, field, n)]
        if own:
            prefix = project.session_group_name(self.data_network_id) + NAME_SEPARATOR
            return next((n for n in own if n.startswith(prefix)), own[0])
        return next(
            (n for n in options if self._network_of(project, field, n) is None), None
        )

    def follow_network(self, project: Project, network_id: str | None) -> None:
        """Show ``network_id``'s data: each data view keeps its data set if it
        is that network's, else shows the network's own (see
        _network_choice)."""
        self.data_network_id = network_id
        if network_id is None:
            return
        for field in DATA_FIELDS:
            if not self.belongs(project, field, getattr(self, field)):
                self._shown_objects.pop(field, None)
                self.set(field, self._network_choice(project, field))

    def _data_objects(self, project: Project, field: str) -> tuple[Any, Any] | None:
        """(data group, data set) objects the name of ``field`` points to."""
        if field not in DATA_FIELDS:
            return None
        name = getattr(self, field) or ""
        data_type: type | None = FIELD_TYPES.get(field)
        if field == "any_data":
            name, data_type = split_any_data(name)
        if NAME_SEPARATOR not in name or data_type is None:
            return None
        group, data_name = name.split(NAME_SEPARATOR, 1)
        experiment = project.experiments.get(group)
        if experiment is None:
            return None
        datum = next(
            (
                d
                for d in experiment.data
                if d.name == data_name and isinstance(d, data_type)
            ),
            None,
        )
        return (experiment, datum) if datum is not None else None

    def _remember(self, project: Project, field: str) -> None:
        found = self._data_objects(project, field)
        if found is not None:
            self._shown_objects[field] = found

    def _renamed(self, project: Project, field: str, options: list[str]) -> str | None:
        """The current name of the data set ``field`` showed, if it is still
        in ``project`` (found by identity after a rename)."""
        shown = self._shown_objects.get(field)
        if shown is None:
            return None
        experiment, datum = shown
        for group, candidate in project.experiments.items():
            if candidate is experiment and any(d is datum for d in candidate.data):
                name = f"{group}{NAME_SEPARATOR}{datum.name}"
                if field == "any_data":
                    name = any_data_name(name, type(datum))
                return name if name in options else None
        return None

    def reconcile(self, project: Project, fields: tuple[str, ...] = FIELDS) -> None:
        """Replace names ``project`` no longer has by its first one (or None).

        The first name is what the toolbar combos showed after a refill, so
        views keep showing data after a project is loaded or a group removed.
        The input field is reconciled by the input editor, which owns it.
        """
        for field in fields:
            options = self.options(project, field)
            current = getattr(self, field)
            if current in options:
                self._remember(project, field)
                continue
            renamed = self._renamed(project, field, options)
            self._shown_objects.pop(field, None)
            if renamed is not None:
                # The group or data set was renamed (or the rename undone):
                # keep showing it under its new name.
                self.set(field, renamed)
                self._remember(project, field)
                continue
            if field == "network_id":
                # The active network, else the first one.
                active = project.active_network()
                self.set(
                    field,
                    active.id if active is not None else next(iter(options), None),
                )
            elif field in DATA_FIELDS and self.data_network_id is not None:
                # Only the shown network's data (see follow_network).
                self.set(field, self._network_choice(project, field))
            else:
                self.set(field, options[0] if options else None)
