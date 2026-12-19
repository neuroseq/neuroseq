"""Rename, describe, delete and attach data from the Project tree (Qt-free).

Every change goes through a :class:`Project` method, so it is undoable and
saved with the project. Formerly the Manage Data dialog's logic.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from neuroseq.project_tree_model import NodeKind
from neuroseq.project_tree_model import TreeNode

if TYPE_CHECKING:
    from neuroseq.data import DataType
    from neuroseq.project import Project


def rename(project: Project, node: TreeNode, new_name: str) -> None:
    """Rename a data group or a data set. Raises KeyError/ValueError."""
    if node.kind == NodeKind.GROUP:
        project.rename_experiment(node.payload["group"], new_name)
    elif node.kind == NodeKind.DATASET:
        project.rename_experiment_data(
            node.payload["group"], node.payload["datum"], new_name
        )
    elif node.kind == NodeKind.NETWORK:
        project.rename_network(node.payload["network_id"], new_name)
    else:
        raise ValueError(f"A {node.kind} cannot be renamed here.")


def describe(project: Project, node: TreeNode, description: str) -> None:
    project.set_experiment_description(node.payload["group"], description)


def description(project: Project, node: TreeNode) -> str:
    return project.experiments[node.payload["group"]].description


@dataclass(frozen=True)
class Deletion:
    groups: tuple[str, ...]
    datasets: dict[str, list[DataType]]
    #: One line per deleted item, for the confirmation question.
    labels: tuple[str, ...]

    def question(self) -> str:
        message = "Are you sure you want to delete:\n\n" + "\n".join(self.labels)
        if self.groups:
            message += "\n\nDeleting a data group deletes all of its data sets."
        return message

    def __bool__(self) -> bool:
        return bool(self.groups or self.datasets)


def plan_deletion(nodes: Iterable[TreeNode]) -> Deletion:
    """Which groups and data sets deleting ``nodes`` removes (data sets of a
    group deleted as a whole are not listed twice)."""
    nodes = list(nodes)
    groups = [n.payload["group"] for n in nodes if n.kind == NodeKind.GROUP]
    labels = [f"data group '{key}'" for key in groups]
    datasets: dict[str, list[DataType]] = {}
    for node in nodes:
        if node.kind != NodeKind.DATASET or node.payload["group"] in groups:
            continue
        key = node.payload["group"]
        datasets.setdefault(key, []).append(node.payload["datum"])
        labels.append(f"{node.payload['data_kind']} '{key} :: {node.label}'")
    return Deletion(tuple(groups), datasets, tuple(labels))


def delete(project: Project, deletion: Deletion) -> None:
    project.remove_data(deletion.groups, deletion.datasets)


def attach(project: Project, node: TreeNode, network_id: str | None) -> None:
    """Say that the group of ``node`` came from ``network_id`` (None: detach)."""
    project.attach_group(node.payload["group"], network_id)
