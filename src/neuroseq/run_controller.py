"""Running blocks on the project's networks, for the workspace.

Run, Run for…, Stop, Run on ▸, Run on several networks…, checkpoints and
hand-off runs. What ``ProjectWorkspace._run_on_network`` did before UI phase
02, unchanged in behaviour: padding, the compile-warning question, the
executor and the broadcast order.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING
from typing import Any

from qtpy import QtCore
from qtpy import QtWidgets

from neuroseq.core.capabilities import ExecutionMode
from neuroseq.core.runs import RunHandle
from neuroseq.core.runs import RunStatus
from neuroseq.run_dialogs import BroadcastDialog
from neuroseq.utils import getSimulationTime
from neuroseq.workspace_execution import WorkspaceTaskExecutor

if TYPE_CHECKING:
    from neuroseq.core.network import NeuralNetwork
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

    def checkpoint_network(self) -> NeuralNetwork | None:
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
            runnable = bool(
                network.capabilities().execution_modes - {ExecutionMode.NONE}
            )
            action.setEnabled(runnable)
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
        blocks = self.ws.project.compile_broadcast(
            network_ids, seconds, self.ws.settings.stim_padding_secs
        )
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

        def next_run() -> None:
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
        """Run: the active network for the suggested duration (the longest
        input array), without asking."""
        self.run_on_network(self.ws.project.suggested_simulation_time_seconds())

    def run_for(self, network_id: str | None = None) -> None:
        """Run for…: ask the duration, then run (default: the active network)."""
        simulation_time = getSimulationTime(
            self.ws,
            default_seconds=self.ws.project.suggested_simulation_time_seconds(),
        )
        if simulation_time is None:
            return
        self.run_on_network(simulation_time, network_id)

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
        texts = {
            "preparing": f"Preparing {network.name}…",
            "running": f"Running {network.name}…",
            **dict(getattr(network, "job_texts", None) or {}),
        }
        return WorkspaceTaskExecutor(
            self.ws,
            texts["preparing"],
            texts["running"],
            texts.get("failure_title", "Simulation error"),
            texts.get("failure_prefix", "Could not run simulation:"),
        )

    def attach_executors(self) -> None:
        """Networks run their work on this workspace's background job."""
        for network in self.ws.project.networks.values():
            network.set_executor(self.executor_for(network))  # type: ignore[attr-defined]

    def run_routine_block(self, simulation_time: float) -> None:
        """Design dynamic input asks for its next block (on the active
        network, which the routine checked it can run on)."""
        self.run_on_network(simulation_time, routine=True)

    def run_on_network(
        self,
        simulation_time: float,
        network_id: str | None = None,
        *,
        routine: bool = False,
        broadcast_id: str | None = None,
    ) -> None:
        """Run ``simulation_time`` seconds of the stim arrays on a network
        (default: the active one).

        A routine's warnings go to the log instead of a dialog, since it
        submits many blocks unattended; its failures stop the routine.
        """
        project = self.ws.project
        dynamic = self.ws.dynamic_input_controller
        network: NeuralNetwork | None
        if network_id is not None:
            network = project.network(network_id)
        else:
            # A routine runs on the active network too (it cannot change
            # while the routine runs: RunController.set_active_network).
            network = project.active_network()
        if network is None:
            message = "The project has no network to run; add a model first."
            if not routine:
                QtWidgets.QMessageBox.information(self.ws, "Nothing to run", message)
            dynamic.dynamic_input_simulation_failed(message)
            return
        if self.ws._background_job.busy:
            QtWidgets.QMessageBox.information(
                self.ws, "Busy", "Another operation is already in progress."
            )
            # If Design dynamic input requested this run, tell it the request
            # was dropped so its closed loop stops instead of stalling forever.
            dynamic.dynamic_input_simulation_failed(
                "another operation is already in progress"
            )
            return
        try:
            # On this thread: padding may clear the undo history, which
            # notifies widgets.
            attach_host = getattr(network, "attach_host", None)
            if attach_host is not None:
                # Slice networks deliver direct runs through this tab's host.
                attach_host(self.ws.syscon2_panel.stimulation_host)
            window = project.prepare_run(
                network.id, simulation_time, self.ws.settings.stim_padding_secs
            )
            block = project.compile_block(network.id, window)
        except Exception as exc:
            self.ws.logger.exception("Could not prepare the run")
            QtWidgets.QMessageBox.critical(
                self.ws, "Run error", f"Could not run: {exc}"
            )
            dynamic.dynamic_input_simulation_failed(str(exc))
            return
        for issue in block.report.infos:
            self.ws.logger.info(f"{network.name}: {issue.message}")
        if not block.report.ok:
            summary = block.report.summary()
            if not routine:
                QtWidgets.QMessageBox.critical(self.ws, "Cannot run", summary)
            dynamic.dynamic_input_simulation_failed(summary)
            return
        accepted = self._accept_compile_warnings(network.id, block.report, routine)
        if accepted is None:
            dynamic.dynamic_input_simulation_failed("cancelled")
            return
        network.set_executor(self.executor_for(network))  # type: ignore[attr-defined]
        try:
            handle = project.submit_block(
                block, accepted_issue_codes=accepted, broadcast_id=broadcast_id
            )
        except Exception as exc:
            self.ws.logger.exception("Could not start the run")
            QtWidgets.QMessageBox.critical(
                self.ws, "Run error", f"Could not run: {exc}"
            )
            dynamic.dynamic_input_simulation_failed(str(exc))
            return
        handle.on_done(lambda _readout: self._on_run_finished())
        handle.on_failed(dynamic.dynamic_input_simulation_failed)
        handle.on_cancelled(self._on_run_cancelled)
        self.last_run_handle = handle
        if handle.status == RunStatus.AWAITING_IMPORT:
            run = getattr(network, "pending_run", lambda _id: None)(handle.run_id)
            where = f"\n\n{run['seq_path']}" if run else ""
            QtWidgets.QMessageBox.information(
                self.ws,
                "Block handed off",
                "The block was written for SysCon2. Run it there, record it, then "
                "import the recording: NeuroSeq offers to attach it to this run."
                + where,
            )

    def _accept_compile_warnings(
        self, network_id: str, report: Any, routine: bool
    ) -> list[str] | None:
        """Warning codes accepted for this run, or None if the user cancelled.

        Each (network, warning) is asked about once per session."""
        codes = [issue.code for issue in report.warnings]
        if routine:
            for issue in report.warnings:
                self.ws.logger.warning(f"Routine block: {issue.message}")
            return codes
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
        self.ws.dynamic_input_controller.dynamic_input_simulation_failed("cancelled")

    def _on_run_finished(self) -> None:
        self.ws.logger.info("Run finished.")
        visible_time_range = self.ws.controller.current_time_range()
        self.ws._update_data(keep_undo_history=True)
        if visible_time_range is not None:
            self.ws.controller.focus_time_range(*visible_time_range)
            self.ws.trace_controller.focus_time_range(*visible_time_range)
        # Let Qt paint the newly refreshed trace before Design dynamic input
        # appends and focuses the next stimulation block.
        QtCore.QTimer.singleShot(
            0, self.ws.dynamic_input_controller.dynamic_input_simulation_finished
        )
