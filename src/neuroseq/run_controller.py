"""Running blocks on the project's networks, for the workspace.

Run, Run for…, Run selection, Stop, Run on ▸, Run on several networks…,
checkpoints and hand-off runs. Each run delivers (a span of) the protocol
from the network's clock (Project.delivery_request), asks about compile
warnings, attaches the executor and keeps the broadcast order.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING
from typing import Any

from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq.core.extensions import DeliversThroughHost
from neuroseq.core.runs import RunHandle
from neuroseq.core.runs import RunStatus
from neuroseq.network_gui_registry import substrate_gui_of
from neuroseq.run_dialogs import BroadcastDialog
from neuroseq.run_dialogs import ask_run_duration
from neuroseq.workspace_execution import WorkspaceTaskExecutor

if TYPE_CHECKING:
    from neuroseq.core.network import NeuralNetwork
    from neuroseq.project import CheckpointNetwork
    from neuroseq.project_workspace import ProjectWorkspace


class RunController(QtCore.QObject):
    #: The active network, its mode or its runs changed (the run bar refreshes).
    changed = QtCore.Signal()

    def __init__(self, workspace: ProjectWorkspace) -> None:
        super().__init__(workspace)
        self.ws = workspace
        #: (network id, compile warning code) the user chose to run with.
        self._accepted_warnings: set[tuple[str, str]] = set()
        #: Handle of the last run run_on_network started (broadcasts chain on it).
        self.last_run_handle: RunHandle | None = None

    def store_checkpoint(self) -> None:
        checkpoint, ok = QtWidgets.QInputDialog.getItem(
            self.ws,
            "Store checkpoint",
            "Store the active network's state as a named checkpoint.\nEnter a new name, or select an existing checkpoint to overwrite:",
            [f"Checkpoint {len(self.checkpoints()) + 1}"] + self.checkpoints(),
            current=0,
            editable=True,
        )
        if not ok:
            return
        network = self.checkpoint_network()
        self.ws.project.store_checkpoint(
            checkpoint, network.id if network is not None else None
        )

    def restore_checkpoint(self) -> None:
        if len(self.checkpoints()) == 0:
            QtWidgets.QMessageBox.information(
                self.ws,
                "No checkpoints",
                "No checkpoints available to restore - store one after a run first.",
            )
            return
        checkpoint, ok = QtWidgets.QInputDialog.getItem(
            self.ws,
            "Restore checkpoint",
            "Restore checkpoint",
            self.checkpoints(),
            current=0,
            editable=False,
        )
        if not ok:
            return
        keep_copy = False
        network = self.checkpoint_network()
        group = (
            self.ws.project._network_sessions.get(network.id)
            if network is not None
            else None
        )
        if group is not None and group in self.ws.project.experiments:
            reply = QtWidgets.QMessageBox.question(
                self.ws,
                "Restore checkpoint",
                f"Runs after the restore overwrite the results in '{group}' from "
                "the checkpoint's time on.\n\nKeep a copy of the current results?",
                QtWidgets.QMessageBox.StandardButton.Yes
                | QtWidgets.QMessageBox.StandardButton.No
                | QtWidgets.QMessageBox.StandardButton.Cancel,
                QtWidgets.QMessageBox.StandardButton.Yes,
            )
            if reply == QtWidgets.QMessageBox.StandardButton.Cancel:
                return
            keep_copy = reply == QtWidgets.QMessageBox.StandardButton.Yes
        try:
            self.ws.project.restore_checkpoint(
                checkpoint,
                network.id if network is not None else None,
                keep_copy=keep_copy,
            )
            self.ws._update_data(keep_undo_history=False)
        except ValueError as error:
            QtWidgets.QMessageBox.critical(self.ws, "Error", f"{error}")
            return

    def checkpoint_network(self) -> CheckpointNetwork | None:
        """The network checkpoints act on: the active one if it supports
        them, else the first that does."""
        try:
            return self.ws.project._checkpoint_network(None)
        except ValueError:
            return None

    def checkpoints(self) -> list[str]:
        network = self.checkpoint_network()
        return list(network.checkpoints()) if network is not None else []

    def fill_run_on_menu(self) -> None:
        """One entry per network blocks can run on; the others disabled."""
        menu = self.ws.menu_run_on
        menu.clear()
        for network in self.ws.project.networks.values():
            action = menu.addAction(f"{network.name} ({network.substrate})")
            assert action is not None
            action.setEnabled(network.capabilities().runnable)
            action.triggered.connect(
                lambda _checked=False, n=network.id: self.run_for(n)
            )
        if menu.isEmpty():
            action = menu.addAction("No networks - add one in the Project tree")
            assert action is not None
            action.setEnabled(False)

    def run_on_several_networks(self) -> None:
        """Run the input on several networks, one after another, tied together
        by one broadcast id (each readout in its network's session group)."""
        dialog = BroadcastDialog(self.ws.project, self.ws)
        if not dialog.exec():
            return
        self.broadcast(dialog.network_ids(), dialog.seconds())

    def broadcast(self, network_ids: list[str], seconds: float) -> str | None:
        if not network_ids:
            return None
        blocks = self.ws.project.compile_broadcast(network_ids, seconds)
        errors = [b for b in blocks if not b.report.ok]
        if errors:
            QtWidgets.QMessageBox.critical(
                self.ws,
                "Cannot run",
                "\n\n".join(
                    f"{self.ws.project.network(b.network_id).name}:\n{b.report.summary()}"
                    for b in errors
                ),
            )
            return None
        broadcast_id = uuid.uuid4().hex[:12]
        queue = list(network_ids)
        cancels = getattr(self.ws, "cancel_count", 0)

        def next_run() -> None:
            if getattr(self.ws, "cancel_count", 0) != cancels:
                # Stopped: some networks finish a cancelled block as done
                # (with what they simulated), so the stop is counted here.
                queue.clear()
            # Networks removed since the broadcast started are skipped.
            while queue and queue[0] not in self.ws.project.networks:
                queue.pop(0)
            if not queue:
                return
            if self.ws._background_job.busy:
                QtCore.QTimer.singleShot(50, next_run)
                return
            network_id = queue.pop(0)
            self.last_run_handle = None
            self.run_on_network(seconds, network_id, broadcast_id=broadcast_id)
            handle = self.last_run_handle
            if handle is None:
                queue.clear()  # refused or cancelled: stop the broadcast
                return
            for subscribe in (handle.on_done, handle.on_failed):
                subscribe(lambda *_args: QtCore.QTimer.singleShot(0, next_run))

        next_run()
        return broadcast_id

    def run(self) -> None:
        """Run: the whole protocol once on the active network, without asking
        (without any input arrays: one second with no input)."""
        protocol = self.ws.project.protocol_duration_seconds()
        self.run_on_network(None if protocol > 0 else 1.0)

    def run_for(self, network_id: str | None = None) -> None:
        """Run for…: ask the duration (and whether to repeat the protocol),
        then run (default: the active network)."""
        project = self.ws.project
        target = project.networks.get(network_id or "") or project.active_network()
        repeats = target is not None and target.capabilities().input_extension == "tile"
        answer = ask_run_duration(
            self.ws, project.protocol_duration_seconds(), repeat=repeats
        )
        if answer is None:
            return
        seconds, repeat = answer
        self.run_on_network(seconds, network_id, repeat=repeat)

    def run_selection(self, span_s: tuple[float, float]) -> None:
        """Run the time span ``span_s`` of the protocol on the active network."""
        start, stop = span_s
        if stop <= start:
            QtWidgets.QMessageBox.information(
                self.ws, "Run selection", "Select a time range of the input first."
            )
            return
        self.run_on_network(None, span_s=(start, stop))

    def stop(self) -> None:
        """Stop: cancel the running block (as the progress bar's Cancel)."""
        self.ws._cancel_background_job()

    def set_active_network(self, network_id: str) -> None:
        if network_id == self.ws.project.active_network_id:
            return
        locked = self.ws.active_network_lock()
        if locked is not None:
            self.ws._show_status_message(locked)
            self.changed.emit()  # the picker goes back to the active network
            return
        self.ws.project.set_active_network(network_id)
        self.changed.emit()

    def set_execution_mode(self, mode: str) -> None:
        network = self.ws.project.active_network()
        if network is None:
            return
        self.ws.project.set_execution_mode(network.id, mode)
        self.changed.emit()

    def attach_pending_run(self, network_id: str, run_id: str) -> None:
        """Say which data group holds the recording of a handed-off block."""
        groups = list(self.ws.project.experiments)
        if not groups:
            QtWidgets.QMessageBox.information(
                self.ws,
                "Attach a recording",
                "Import the recording of the block first (Data ▸ Import).",
            )
            return
        group, ok = QtWidgets.QInputDialog.getItem(
            self.ws,
            "Attach a recording",
            "Data group with the recording:",
            groups,
            0,
            False,
        )
        if not ok:
            return
        self.ws.project.attach_import_to_pending_run(network_id, run_id, group)
        self.ws.update_project(self.ws.project, preserve_dynamic_input=True)

    def executor_for(self, network: Any) -> WorkspaceTaskExecutor:
        """The background job a network runs its work on, worded the way the
        network asks (``job_texts``), else after its name."""
        gui = substrate_gui_of(network)
        texts = {
            "preparing": f"Preparing {network.name}…",
            "running": f"Running {network.name}…",
            **(dict(gui.job_texts) if gui is not None else {}),
        }
        return WorkspaceTaskExecutor(
            self.ws,
            texts["preparing"],
            texts["running"],
            texts.get("failure_title", "Simulation error"),
            texts.get("failure_prefix", "Could not run simulation:"),
        )

    def attach_executors(self) -> None:
        """Networks run their work on this workspace's background job, and
        networks that deliver through a device host (direct runs of biological networks) use
        this tab's."""
        host = self.ws.stimulator_host()
        for network in self.ws.project.networks.values():
            network.set_executor(self.executor_for(network))
            if isinstance(network, DeliversThroughHost):
                network.attach_host(host)

    def run_on_network(
        self,
        simulation_time: float | None,
        network_id: str | None = None,
        *,
        broadcast_id: str | None = None,
        span_s: tuple[float, float] | None = None,
        repeat: bool | None = None,
    ) -> None:
        """Deliver the protocol (``span_s``, default all of it) for
        ``simulation_time`` seconds (default: its length) on a network
        (default: the active one), from the network's clock."""
        project = self.ws.project
        network: NeuralNetwork | None
        if network_id is not None:
            network = project.network(network_id)
        else:
            network = project.active_network()
        if network is None:
            message = "The project has no network to run; add a model first."
            QtWidgets.QMessageBox.information(self.ws, "Nothing to run", message)
            return
        if self.ws._background_job.busy:
            QtWidgets.QMessageBox.information(
                self.ws, "Busy", "Another operation is already in progress."
            )
            return
        try:
            # Biological networks deliver direct runs through this tab's host.
            if isinstance(network, DeliversThroughHost):
                network.attach_host(self.ws.stimulator_host())
            block = project.compile_run(
                network.id, simulation_time, span_s=span_s, repeat=repeat
            )
        except Exception as exc:
            self.ws.logger.exception("Could not prepare the run")
            QtWidgets.QMessageBox.critical(
                self.ws, "Run error", f"Could not run: {exc}"
            )
            return
        for issue in block.report.infos:
            self.ws.logger.info(f"{network.name}: {issue.message}")
        if not block.report.ok:
            QtWidgets.QMessageBox.critical(
                self.ws, "Cannot run", block.report.summary()
            )
            return
        accepted = self._accept_compile_warnings(network.id, block.report)
        if accepted is None:
            return
        network.set_executor(self.executor_for(network))
        try:
            handle = project.submit_block(
                block, accepted_issue_codes=accepted, broadcast_id=broadcast_id
            )
        except Exception as exc:
            self.ws.logger.exception("Could not start the run")
            QtWidgets.QMessageBox.critical(
                self.ws, "Run error", f"Could not run: {exc}"
            )
            return
        handle.on_done(lambda _readout: self._on_run_finished())
        handle.on_cancelled(self._on_run_cancelled)
        self.last_run_handle = handle
        if handle.status == RunStatus.AWAITING_IMPORT:
            # What to do with the handed-off block is the network's (its
            # device's) to say; it reports it as the run's progress.
            QtWidgets.QMessageBox.information(
                self.ws,
                "Block handed off",
                handle.progress_message
                or "The block was handed off. Import its recording: NeuroSeq "
                "offers to attach it to this run.",
            )

    def _accept_compile_warnings(
        self, network_id: str, report: Any
    ) -> list[str] | None:
        """Warning codes accepted for this run, or None if the user cancelled.

        Each (network, warning) is asked about once per session."""
        codes = [issue.code for issue in report.warnings]
        new = [
            i
            for i in report.warnings
            if (network_id, i.code) not in self._accepted_warnings
        ]
        if new:
            box = QtWidgets.QMessageBox(
                QtWidgets.QMessageBox.Icon.Warning,
                "Run with warnings?",
                "\n".join(f"• {issue.message}" for issue in new),
                QtWidgets.QMessageBox.StandardButton.Ok
                | QtWidgets.QMessageBox.StandardButton.Cancel,
                self.ws,
            )
            box.setDefaultButton(QtWidgets.QMessageBox.StandardButton.Ok)
            if box.exec() == QtWidgets.QMessageBox.StandardButton.Cancel:
                return None
            self._accepted_warnings.update((network_id, i.code) for i in new)
        return codes

    def _on_run_cancelled(self) -> None:
        self.ws.logger.info("Run cancelled by user.")
        QtWidgets.QMessageBox.information(
            self.ws,
            "Run cancelled",
            "Run cancelled - no data was added to the project.",
        )

    def _on_run_finished(self) -> None:
        self.ws.logger.info("Run finished.")
        visible_time_range = self.ws.data_controller.current_time_range()
        self.ws._update_data(keep_undo_history=True)
        if visible_time_range is not None:
            self.ws.data_controller.focus_time_range(*visible_time_range)
            self.ws.trace_controller.focus_time_range(*visible_time_range)
            self.ws.spike_controller.focus_time_range(*visible_time_range)
