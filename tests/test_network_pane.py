"""The Networks tab and "Run on…" (refactor phase 10)."""

from __future__ import annotations

import numpy as np
import pytest
from pytestqt.qtbot import QtBot
from qtpy import QtWidgets

from neuroseq.network_pane import add_unavailable_reason
from neuroseq.project import Project
from neuroseq.project_workspace import ProjectWorkspace
from neuroseq.substrates.brian2.adapter import require_brian2_network
from neuroseq.substrates.slice.adapter import SliceNetwork
from tests.fake_network import FakeNetwork
from tests.fake_network import spiking_capabilities
from tests.fake_network import threshold_readout
from tests.test_gui_python_model_runs import _experiment
from tests.test_gui_python_model_runs import _wait_idle
from tests.test_gui_python_model_runs import _wire
from tests.wait_timeout import WAIT_TIMEOUT_MS


@pytest.fixture
def gui(qtbot: QtBot):
    widget = ProjectWorkspace()
    qtbot.addWidget(widget)
    yield widget
    widget.close()


def _select(gui: ProjectWorkspace, name: str) -> None:
    pane = gui.networks_pane
    for row in range(pane.list.count()):
        if pane.list.item(row).text().startswith(name):
            pane.list.setCurrentRow(row)
            return
    raise AssertionError(f"{name} is not listed")


def test_networks_are_added_renamed_activated_and_removed(gui, mocker) -> None:
    gui.update_project(Project())
    pane = gui.networks_pane
    assert pane.list.count() == 0
    gui.show_networks()
    brian2 = pane.add("brian2")
    assert brian2 is not None and pane.list.count() == 1
    # One Brian2 network per project (D6): the menu entry is greyed out.
    assert add_unavailable_reason(gui.project, "brian2") is not None
    pane._fill_add_menu()
    labels = {a.text(): a.isEnabled() for a in pane.add_menu.actions()}
    assert labels["Brian2 model"] is False and labels["BrainScaleS-2 chip"] is True
    assert pane.add("brian2") is None

    mocker.patch.object(
        QtWidgets.QInputDialog, "getText", return_value=("Slice A", True)
    )
    slice_network = pane.add("slice")
    assert isinstance(slice_network, SliceNetwork) and slice_network.name == "Slice A"
    chip = pane.add("bss2")
    assert chip is not None and chip.substrate == "bss2"

    _select(gui, "Slice A")
    mocker.patch.object(
        QtWidgets.QInputDialog, "getText", return_value=("Slice B", True)
    )
    pane.rename()
    assert slice_network.name == "Slice B"
    pane.make_active()
    assert gui.project.active_network_id == slice_network.id
    assert pane.list.currentItem().font().bold()

    _select(gui, "BrainScaleS-2")
    mocker.patch.object(
        QtWidgets.QMessageBox,
        "question",
        return_value=QtWidgets.QMessageBox.StandardButton.Yes,
    )
    pane.remove()
    assert chip.id not in gui.project.networks
    assert pane.list.count() == 2


def test_slice_preparation_is_edited_in_the_pane(gui, mocker) -> None:
    from neuroseq.network_gui_registry import SlicePreparationDialog

    gui.update_project(Project())
    pane = gui.networks_pane
    network = SliceNetwork()
    gui.project.add_network(network)
    pane.refresh()
    _select(gui, "Slice")
    assert pane.btn_edit.isEnabled()

    def accept(dialog: SlicePreparationDialog) -> int:
        dialog.edits["div"].setText("17")
        dialog.edits["opsins"].setText("ChrimsonR, somBiPOLES")
        return 1

    mocker.patch.object(SlicePreparationDialog, "exec", accept)
    pane.edit()
    assert network.slice_state.preparation == {
        "div": 17,
        "opsins": ["ChrimsonR", "somBiPOLES"],
    }


def test_the_same_input_runs_on_every_network(
    qtbot: QtBot, gui: ProjectWorkspace, test_project: Project, monkeypatch
) -> None:
    """Manuscript Fig. 3 as a test: one portable input array, three networks
    of different substrates, three session groups naming their network."""
    gui.update_project(test_project)
    brian2 = require_brian2_network(gui.project)
    python = _wire(gui, lambda stims, seconds, params=None: _experiment("p", seconds))
    fake = FakeNetwork(
        n_neurons=2,
        name="Chip",
        capabilities=spiking_capabilities(),
        auto_complete=True,
        readout_factory=threshold_readout(0.5),
    )
    gui.project.add_network(fake)
    gui.networks_pane.refresh()
    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getText", lambda *a, **k: ("0.05", True)
    )
    gui._fill_run_on_menu()
    entries = [a.text() for a in gui.menu_run_on.actions()]
    assert "Chip (fake)" in entries and f"{brian2.name} (brian2)" in entries
    for network in (brian2, python, fake):
        gui.run_on_network_clicked(network.id)
        _wait_idle(qtbot, gui)
        qtbot.waitUntil(
            lambda n=network: (
                gui.project.session_group_name(n.id) in gui.project.experiments
                or n is fake
            ),
            timeout=WAIT_TIMEOUT_MS,
        )
    for network in (brian2, python):
        group = gui.project.experiments[gui.project.session_group_name(network.id)]
        assert group.network_id == network.id
        assert group.runs[-1]["network_name"] == network.name
    assert len(fake.submitted) == 1
    assert np.isclose(fake.submitted[0].request.window_s[1], 0.05)


def test_broadcast_runs_one_network_after_another(
    qtbot: QtBot, gui: ProjectWorkspace, test_project: Project, mocker
) -> None:
    from neuroseq.network_pane import BroadcastDialog

    gui.update_project(test_project)
    brian2 = require_brian2_network(gui.project)
    fake = FakeNetwork(
        n_neurons=2,
        name="Chip",
        capabilities=spiking_capabilities(),
        auto_complete=True,
        readout_factory=threshold_readout(0.5),
    )
    gui.project.add_network(fake)
    dialog = BroadcastDialog(gui.project, gui)
    assert dialog.network_ids() == [brian2.id, fake.id]

    def accept(self: BroadcastDialog) -> int:
        self.spn_seconds.setValue(0.05)
        return 1

    mocker.patch.object(BroadcastDialog, "exec", accept)
    gui.run_on_several_networks_clicked()
    qtbot.waitUntil(lambda: len(fake.submitted) == 1, timeout=WAIT_TIMEOUT_MS)
    _wait_idle(qtbot, gui)
    group = gui.project.experiments[gui.project.session_group_name(brian2.id)]
    fake_group = gui.project.experiments[gui.project.session_group_name(fake.id)]
    broadcast_id = group.runs[-1]["broadcast_id"]
    assert broadcast_id and fake_group.runs[-1]["broadcast_id"] == broadcast_id
