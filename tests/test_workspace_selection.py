from __future__ import annotations

import numpy as np

from neuroseq.data import Experiment
from neuroseq.project import Project
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.workspace_selection import WorkspaceSelection
from neuroseq.workspace_selection import any_data_names


def _project(test_experiments: list[Experiment]) -> Project:
    project = Project()
    for experiment in test_experiments:
        project.add_experiment(experiment)
    project.add_stim_array(
        StimArray("stim", StimType.Excitation, np.ones((10, 3)), "mW", 0.01)
    )
    return project


def test_set_notifies_only_on_change() -> None:
    selection = WorkspaceSelection()
    events: list[tuple[str, str | None]] = []
    unsubscribe = selection.subscribe(lambda f, v: events.append((f, v)))
    assert selection.set_trace("a :: b")
    assert not selection.set_trace("a :: b")
    assert selection.set_trace("")  # "" means nothing selected
    assert selection.trace is None
    unsubscribe()
    selection.set_spike("x")
    assert events == [("trace", "a :: b"), ("trace", None)]


def test_reconcile_falls_back_to_the_first_name_like_the_old_combos(
    test_experiments: list[Experiment],
) -> None:
    project = _project(test_experiments)
    selection = WorkspaceSelection()
    selection.reconcile(project)
    trace_names = selection.options(project, "trace")
    assert selection.trace == trace_names[0]
    assert selection.any_data == any_data_names(project)[0]
    assert selection.any_data.endswith(" [trace]")
    selection.set_trace(trace_names[-1])
    selection.reconcile(project)
    assert selection.trace == trace_names[-1]  # still there: kept

    project.remove_data(list(project.experiments))
    selection.reconcile(project)
    assert selection.trace is None and selection.any_data is None


def test_reconcile_picks_the_active_network(
    test_experiments: list[Experiment],
) -> None:
    from tests.fake_network import FakeNetwork

    project = _project(test_experiments)
    network = FakeNetwork(n_neurons=2, name="Chip")
    project.add_network(network)
    selection = WorkspaceSelection()
    selection.set_network_id("gone")
    selection.reconcile(project, ("network_id",))
    assert selection.network_id == network.id


def test_locked_fields_refuse_user_requests_but_not_programmatic_sets() -> None:
    selection = WorkspaceSelection()
    selection.set_input("a")
    selection.set_lock("input", "A routine is writing into 'a'.")
    assert selection.request("input", "b") == "A routine is writing into 'a'."
    assert selection.input == "a"
    assert selection.request("input", "a") is None  # no change: fine
    selection.set_input("b")  # the editor itself may still switch
    assert selection.input == "b"
    selection.set_lock("input", None)
    assert selection.request("input", "c") is None
    assert selection.input == "c"


def test_the_selection_follows_a_renamed_group_and_data_set() -> None:
    from neuroseq.data import TraceData

    project = Project()
    for group in ("A", "B"):
        trace = TraceData(f"t{group}", np.zeros((1, 4)), np.array([0]), "mV", 0.001)
        project.add_experiment(Experiment(group, 1.0, [0.0, 1.0], [trace]))
    selection = WorkspaceSelection()
    selection.set("trace", "B :: tB")
    selection.set("any_data", "B :: tB [trace]")
    selection.reconcile(project)

    project.rename_experiment("B", "B2")
    selection.reconcile(project)
    assert selection.trace == "B2 :: tB"
    assert selection.any_data == "B2 :: tB [trace]"

    datum = project.experiments["B2"].data[0]
    project.rename_experiment_data("B2", datum, "soma")
    selection.reconcile(project)
    assert selection.trace == "B2 :: soma"

    project.history.undo()
    project.history.undo()
    selection.reconcile(project)
    assert selection.trace == "B :: tB"


def test_a_clicked_selection_is_followed_through_a_rename() -> None:
    from neuroseq.data import TraceData

    project = Project()
    for group in ("A", "B"):
        trace = TraceData("v", np.zeros((1, 4)), np.array([0]), "mV", 0.001)
        project.add_experiment(Experiment(group, 1.0, [0.0, 1.0], [trace]))
    selection = WorkspaceSelection()
    selection.project_source = lambda: project
    selection.set("trace", "A :: v")
    selection.reconcile(project)
    selection.set("trace", "B :: v")  # clicked; no reconcile in between
    project.rename_experiment("B", "C")
    selection.reconcile(project)
    assert selection.trace == "C :: v"
