from unittest.mock import Mock

import pytest
from qtpy import QtWidgets

from neuroseq.export import stimulus_export_dialog
from neuroseq.project import Project


@pytest.mark.parametrize("mode", ["patch-clamp", "light"])
def test_cancelled_format_selection_does_not_start_export(monkeypatch, mode):
    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getItem", Mock(return_value=("", False))
    )
    exporters = [Mock(), Mock(), Mock()]
    for name, exporter in zip(
        ("_export_single_wave", "_export_pxp"), exporters[:2], strict=True
    ):
        monkeypatch.setattr(stimulus_export_dialog, name, exporter)

    stimulus_export_dialog.show_stimulus_export_dialog(
        Project(), mode, open_stimulator_export=exporters[2]
    )

    for exporter in exporters:
        exporter.assert_not_called()


def test_stimulator_export_requires_the_stimulator_tool():
    with pytest.raises(ValueError, match="stimulator"):
        stimulus_export_dialog.show_stimulus_export_dialog(Project(), "stimulator")


def test_cancelled_pxp_dialog_does_not_choose_file_or_export(monkeypatch):
    project = Mock()
    project.stim_arrays = {"stim": object()}
    dialog = Mock()
    dialog.exec.return_value = QtWidgets.QDialog.DialogCode.Rejected
    monkeypatch.setattr(
        stimulus_export_dialog, "Igor2PxpStimExportDialog", Mock(return_value=dialog)
    )
    choose_file = Mock()
    export = Mock()
    monkeypatch.setattr(stimulus_export_dialog, "getsavefilename", choose_file)
    monkeypatch.setattr(stimulus_export_dialog, "export_igor2_pxp", export)

    stimulus_export_dialog.show_stimulus_export_dialog(project, "igor-pxp")

    choose_file.assert_not_called()
    export.assert_not_called()
