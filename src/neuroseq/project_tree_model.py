"""What the Project tree shows (Qt-free): inputs, networks, data, links.

:func:`build_tree` turns a project into :class:`TreeNode` s; the Qt tree
(``project_tree.py``) only renders them and runs their actions. Nothing here
knows a substrate: networks are described through :class:`NeuralNetwork`
and data through :class:`Experiment`.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from enum import StrEnum
from typing import TYPE_CHECKING
from typing import Any

from neuroseq.core.capabilities import ExecutionMode
from neuroseq.data import SpikeData
from neuroseq.data import SynapseData
from neuroseq.data import TraceData
from neuroseq.data_names import NAME_SEPARATOR

if TYPE_CHECKING:
    from neuroseq.core.network import NeuralNetwork
    from neuroseq.data import Data
    from neuroseq.data import Experiment
    from neuroseq.project import Project
    from neuroseq.workspace_selection import WorkspaceSelection


class NodeKind(StrEnum):
    SECTION = "section"
    INPUT = "input"
    NETWORK = "network"
    DATA_FOLDER = "data_folder"
    GROUP = "group"
    DATASET = "dataset"
    LINK = "link"


class Action(StrEnum):
    RENAME = "rename"
    DESCRIBE = "describe"
    DELETE = "delete"
    MAKE_ACTIVE = "make_active"
    ATTACH_TO = "attach_to"
    REMOVE_NETWORK = "remove_network"
    EDIT_NETWORK = "edit_network"
    ADD_NETWORK = "add_network"
    INPUT_OPERATIONS = "input_operations"


SECTION_INPUTS = "section:inputs"
SECTION_NETWORKS = "section:networks"
SECTION_DATA = "section:data"
SECTION_LINKS = "section:links"
UNATTACHED_FOLDER = "data_folder:unattached"

#: Data class -> (kind word, selection field).
_DATASET_KINDS: dict[type, tuple[str, str]] = {
    TraceData: ("trace", "trace"),
    SpikeData: ("spike", "spike"),
    SynapseData: ("synapse", "synapse"),
}


@dataclass
class TreeNode:
    id: str
    kind: NodeKind
    label: str
    icon: str = ""
    tooltip: str = ""
    bold: bool = False
    #: Short status shown after the label (network state, "3 runs", ...).
    state: str = ""
    actions: tuple[Action, ...] = ()
    children: list[TreeNode] = field(default_factory=list)
    #: What the node points at: {"stim": name}, {"network_id": id},
    #: {"group": key}, {"group", "datum", "data_kind", "name"}, {"link_id"}.
    payload: dict[str, Any] = field(default_factory=dict)

    def walk(self):
        yield self
        for child in self.children:
            yield from child.walk()


def find_node(nodes: list[TreeNode], node_id: str) -> TreeNode | None:
    for root in nodes:
        for node in root.walk():
            if node.id == node_id:
                return node
    return None


def runnable(network: NeuralNetwork) -> bool:
    return bool(network.capabilities().execution_modes - {ExecutionMode.NONE})


def network_fault(network: NeuralNetwork) -> str | None:
    return getattr(network, "fault_message", None) or getattr(network, "reason", None)


def network_summary(network: NeuralNetwork) -> str:
    """One line: name, substrate and state (with the reason when faulted)."""
    text = f"{network.name}  —  {network.substrate}, {network.state()}"
    reason = network_fault(network)
    if reason:
        text += f" ({reason})"
    return text


def dataset_node_id(group: str, datum: Data) -> str:
    kind = _DATASET_KINDS.get(type(datum), ("data", ""))[0]
    return f"dataset:{group}{NAME_SEPARATOR}{datum.name}:{kind}"


def _dataset_details(datum: Data) -> str:
    if isinstance(datum, TraceData):
        return f"{datum.traces.shape[0]} neurons, {datum.units}"
    if isinstance(datum, SpikeData):
        return f"{len(datum.spike_indices)} spikes"
    if isinstance(datum, SynapseData):
        return f"{datum.values.shape[0]}x{datum.values.shape[1]} matrix"
    return ""


def _input_nodes(project: Project) -> list[TreeNode]:
    nodes = []
    for name, stim in project.stim_arrays.items():
        n_t, n_neurons = stim.values.shape
        nodes.append(
            TreeNode(
                f"input:{name}",
                NodeKind.INPUT,
                name,
                icon="mdi6.sine-wave",
                tooltip=(
                    f"Input array '{name}': {n_neurons} neurons, {n_t * stim.dt:g} s"
                ),
                actions=(Action.INPUT_OPERATIONS,),
                payload={"stim": name},
            )
        )
    return nodes


def _network_node(network: NeuralNetwork, active: NeuralNetwork | None) -> TreeNode:
    state = str(network.state())
    reason = network_fault(network)
    if reason:
        state += f": {reason}"
    is_runnable = runnable(network)
    tooltip = [
        f"{network.name}: {network.substrate} network, "
        f"{len(network.neurons())} neurons, clock {network.clock_s():g} s",
    ]
    if network is active:
        tooltip.append("Active: Run acts on this network.")
    elif not is_runnable:
        tooltip.append("Blocks cannot run on this network (data only).")
    actions = [Action.RENAME, Action.EDIT_NETWORK, Action.REMOVE_NETWORK]
    if is_runnable and network is not active:
        actions.insert(0, Action.MAKE_ACTIVE)
    return TreeNode(
        f"network:{network.id}",
        NodeKind.NETWORK,
        network.name,
        icon=f"substrate:{network.substrate}",
        tooltip="\n".join(tooltip),
        bold=network is active,
        state=state,
        actions=tuple(actions),
        payload={"network_id": network.id, "substrate": network.substrate},
    )


def _group_node(key: str, experiment: Experiment, attachable: bool) -> TreeNode:
    runs = len(experiment.runs)
    state = f"{runs} run{'s' if runs != 1 else ''}" if runs else ""
    tooltip = [f"Data group '{key}', {experiment.duration:.3f} s"]
    if experiment.description:
        tooltip.append(experiment.description)
    actions = [Action.RENAME, Action.DESCRIBE, Action.DELETE]
    if attachable:
        actions.append(Action.ATTACH_TO)
    node = TreeNode(
        f"group:{key}",
        NodeKind.GROUP,
        key,
        icon="mdi6.folder-outline",
        tooltip="\n".join(tooltip),
        state=state,
        actions=tuple(actions),
        payload={"group": key},
    )
    for datum in experiment.data:
        kind, selection_field = _DATASET_KINDS.get(type(datum), ("data", ""))
        node.children.append(
            TreeNode(
                dataset_node_id(key, datum),
                NodeKind.DATASET,
                datum.name,
                icon={
                    "trace": "mdi6.chart-line",
                    "spike": "mdi6.chart-scatter-plot",
                    "synapse": "mdi6.grid",
                }.get(kind, ""),
                tooltip=f"{kind}: {_dataset_details(datum)}",
                state=kind,
                actions=(Action.RENAME, Action.DELETE),
                payload={
                    "group": key,
                    "datum": datum,
                    "data_kind": kind,
                    "data_type": type(datum),
                    "field": selection_field,
                    "name": f"{experiment.name}{NAME_SEPARATOR}{datum.name}",
                },
            )
        )
    return node


def _removed_network_name(experiment: Experiment) -> str:
    for run in reversed(experiment.runs):
        name = run.get("network_name")
        if name:
            return str(name)
    return experiment.network_id or "?"


def _data_nodes(project: Project) -> list[TreeNode]:
    folders: dict[str, TreeNode] = {}
    for network in project.networks.values():
        folders[network.id] = TreeNode(
            f"data_folder:{network.id}",
            NodeKind.DATA_FOLDER,
            network.name,
            icon=f"substrate:{network.substrate}",
            tooltip=f"Data groups produced by or recorded from '{network.name}'.",
            payload={"network_id": network.id},
        )
    removed: dict[str, TreeNode] = {}
    unattached = TreeNode(
        UNATTACHED_FOLDER,
        NodeKind.DATA_FOLDER,
        "Unattached",
        icon="mdi6.folder-question-outline",
        tooltip=(
            "Data groups no network claims (imported data). Attach one to the "
            "network it was recorded from."
        ),
    )
    for key, experiment in project.experiments.items():
        network_id = experiment.network_id
        if network_id in folders:
            folders[network_id].children.append(_group_node(key, experiment, False))  # type: ignore[index]
        elif network_id is not None:
            folder = removed.get(network_id)
            if folder is None:
                name = _removed_network_name(experiment)
                folder = TreeNode(
                    f"data_folder:removed:{network_id}",
                    NodeKind.DATA_FOLDER,
                    f"(removed network {name})",
                    icon="mdi6.folder-remove-outline",
                    tooltip=f"Data groups of the removed network '{name}'.",
                    payload={"removed_network_id": network_id},
                )
                removed[network_id] = folder
            folder.children.append(_group_node(key, experiment, True))
        else:
            unattached.children.append(_group_node(key, experiment, True))
    nodes = [f for f in folders.values() if f.children]
    nodes += list(removed.values())
    if unattached.children:
        nodes.append(unattached)
    return nodes


def _link_nodes(project: Project) -> list[TreeNode]:
    nodes = []
    for link in project.links:
        source = project.networks.get(link.source_id)
        target = project.networks.get(link.target_id)
        if source is None or target is None:
            continue
        kind = str(link.kind).replace("_", " ")
        pairs = len(link.neuron_map.pairs)
        tooltip = f"{source.name} ⇄ {target.name}: {kind}, {pairs} neuron pair(s)"
        if link.note:
            tooltip += f"\n{link.note}"
        nodes.append(
            TreeNode(
                f"link:{link.id}",
                NodeKind.LINK,
                f"{source.name} ⇄ {target.name} · {kind}",
                icon="mdi6.link-variant",
                tooltip=tooltip,
                payload={"link_id": link.id},
            )
        )
    return nodes


def build_tree(
    project: Project, selection: WorkspaceSelection | None = None
) -> list[TreeNode]:
    """The four top-level sections: Inputs, Networks, Data and Links."""
    active = project.active_network()
    inputs = TreeNode(
        SECTION_INPUTS,
        NodeKind.SECTION,
        "Inputs",
        tooltip="Input arrays (drive 0–1 per neuron and time).",
        children=_input_nodes(project),
    )
    networks = TreeNode(
        SECTION_NETWORKS,
        NodeKind.SECTION,
        "Networks",
        tooltip="The project's networks. The active one (bold) is what Run acts on.",
        actions=(Action.ADD_NETWORK,),
        children=[_network_node(n, active) for n in project.networks.values()],
    )
    data = TreeNode(
        SECTION_DATA,
        NodeKind.SECTION,
        "Data",
        tooltip="Data groups, under the network they came from.",
        children=_data_nodes(project),
    )
    sections = [inputs, networks, data]
    links = _link_nodes(project)
    if links:
        sections.append(
            TreeNode(
                SECTION_LINKS,
                NodeKind.SECTION,
                "Links",
                tooltip="Which neurons of two networks are the same cells.",
                children=links,
            )
        )
    return sections
