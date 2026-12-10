"""Optional features a network opts into, and the whole adapter contract.

A feature whose *absence* has a sensible default is a member of
``BaseAdapter`` (core.substrates) or ``BaseNetwork`` (core.network) with
that default. A feature whose *presence* changes what the app offers (a
menu entry, a mode switch, an editor) is one of the protocols below: the
app tests ``isinstance(network, <Protocol>)``. Networks whose inputs are
named ports subclass ``core.calibration.PortCalibrations``.

``CONTRACT`` lists every member of the contract in one place, with its
level, how it is provided and what it means; the conformance kit and the
template substrate read it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from typing import Protocol
from typing import runtime_checkable


@runtime_checkable
class SwitchesExecutionMode(Protocol):
    """Runs blocks directly or hands them off, as the user chooses."""

    @property
    def execution_mode(self) -> str: ...

    def set_execution_mode(self, mode: str) -> None: ...


@runtime_checkable
class HasPluginRoles(Protocol):
    """Its devices and processing steps are plugins chosen per role."""

    def plugin_key(self, role: str) -> str: ...

    def set_plugin(self, role: str, key: str) -> None: ...


@runtime_checkable
class AwaitsImports(Protocol):
    """Hands blocks off to another program; each run finishes when the user
    imports its recording (``pending_runs()`` lists them)."""

    def pending_run(self, run_id: str) -> dict | None: ...

    def complete_pending(self, run_id: str, readout: Any = None) -> dict: ...


@runtime_checkable
class Inspectable(Protocol):
    """Its definition and runtime state can be browsed (LLM read access)."""

    def inspection_tree(self) -> dict[str, Any]: ...

    def inspection_value(self, value: Any) -> Any: ...

    def inspection_units(self, value: Any) -> str | None: ...


@runtime_checkable
class AdoptsImports(Protocol):
    """Takes over the model of an imported network of its kind instead of
    the project gaining a second network."""

    def adopt(self, other: Any) -> None: ...


@runtime_checkable
class KeepsImagingState(Protocol):
    """Holds the project's imaging state (segmentation, videos, delivery
    settings); the imaging views follow it."""

    biological_network_state: Any


@dataclass(frozen=True)
class ContractEntry:
    name: str
    #: "adapter" or "network".
    level: str
    #: "required", "default" (optional, with a default on the base class),
    #: "final" (shared, never overridden) or the protocol/mixin to implement.
    kind: str
    meaning: str


def _entries(level: str, kind: str, rows: str) -> tuple[ContractEntry, ...]:
    entries = []
    for line in rows.strip().splitlines():
        name, _, meaning = line.partition(":")
        entries.append(ContractEntry(name.strip(), level, kind, meaning.strip()))
    return tuple(entries)


CONTRACT: tuple[ContractEntry, ...] = (
    *_entries(
        "adapter",
        "required",
        """
        kind: the substrate's id, saved with its networks
        display_name: its name in menus
        version: the adapter version saved with its networks
        default_config: the config of a new network
        create: a network from a config
        to_archive: a network as manifest and blobs
        from_archive: a network from manifest and blobs
        """,
    ),
    *_entries(
        "adapter",
        "default",
        """
        max_per_project: networks of this kind one project may hold
        legacy_kinds: kinds it was saved as before a rename
        default_network_name: the name of a new network
        in_new_projects: created in every new project
        gui_module: the module holding its SUBSTRATE_GUI
        holds_imaging_state: its networks keep the project's imaging state
        ops: project operations of the imaging substrate
        holds_imported_data: its networks stand for imported recordings
        always_saved: saved even when network definitions are left out
        analysis_plugin_dirs: folders of analysis plugins it brings
        developer_only: offered in menus only in developer mode
        on_app_start: called once when the application starts
        load_settings: its app-level settings, cleaned
        apply_settings: use changed app-level settings
        adopt: replace a network of another kind with one of this kind
        read_v2_archive: its networks in a version-2 archive
        begin_project_load: read what it keeps outside networks
        finish_project_load: after a project's networks loaded
        save_project_state: store what it keeps outside networks
        read_import_state: what it keeps with imported data
        apply_import_state: use what read_import_state returned
        neurons_trimmed: the project dropped neurons
        neuron_count_hint: neurons the project implies through it
        """,
    ),
    *_entries(
        "network",
        "required",
        """
        neurons: its neuron registry
        capabilities: what it accepts, records and how it runs
        calibration: what 1 a.u. of each input is in native units
        """,
    ),
    *_entries(
        "network",
        "final",
        """
        state: its lifecycle state
        on_state_changed: register a state listener
        prepare: get ready to run
        compile: check a block request and build the native plan
        submit: run a compiled block
        """,
    ),
    *_entries(
        "network",
        "default",
        """
        default_id_assignment: which neuron each stimulus channel drives
        clock_s: its clock
        checkpoints: names of saved states
        checkpoint: save a named state
        restore: restore a named state
        structure: positions, groups and connectivity
        describe: an inspectable summary
        fault_message: why it is faulted or unavailable
        set_executor: the app's executor for background work
        job_texts: texts of the background job running its blocks
        title_hint: a window title it suggests
        clock_resolution_s: the step its clock moves in
        attach_host: the workspace's delivery host
        set_stim_arrays: the project's stim arrays before a run
        input_extension: how input arrays are extended for a run
        pending_runs: handed-off runs awaiting their recording
        history_readout: everything it recorded so far
        groups_driven_by: its neuron groups an input drives
        include_data: imported data was attached to it
        migrate: adjust a just-loaded project
        console_namespace: names it adds to the Python console
        _execution_mode: the mode a compiled block runs in
        _prepare_native: substrate-specific preparation
        _compile_native: substrate-specific compile step
        _submit_native: substrate-specific run
        """,
    ),
    *_entries(
        "network",
        "PortCalibrations",
        """
        port_calibration: a.u. to native units per named input
        set_port_calibration: change one input's calibration
        consumes: whether it reads the input array of a name
        """,
    ),
    *_entries(
        "network",
        "SwitchesExecutionMode",
        """
        execution_mode: direct or hand-off
        set_execution_mode: switch it
        """,
    ),
    *_entries(
        "network",
        "HasPluginRoles",
        """
        plugin_key: the plugin chosen for a role
        set_plugin: choose a role's plugin
        """,
    ),
    *_entries(
        "network",
        "Inspectable",
        """
        inspection_tree: its definition as a tree
        inspection_value: a value made plain for display
        inspection_units: the units of a value
        """,
    ),
    *_entries(
        "network",
        "AwaitsImports",
        """
        pending_run: one handed-off run awaiting its recording
        complete_pending: attach an imported recording and finish the run
        """,
    ),
    *_entries("network", "AdoptsImports", "adopt: take over an imported model"),
    *_entries(
        "network", "KeepsImagingState", "biological_network_state: imaging state"
    ),
)
