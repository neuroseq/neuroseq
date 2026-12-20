from types import SimpleNamespace

import numpy as np
import pytest

from neuroseq import static_input_plugins as discovery
from neuroseq.static_input_plugins import StaticInputDesigner
from neuroseq.static_input_plugins import discover_static_input_designers
from tests.test_stim_pattern_dialog import _make_editor
from tests.test_stim_pattern_dialog import _open_dialog

PROVIDER = """import numpy as np
from neuroseq.static_input_plugins import StaticInputDesigner

def generate(context, params):
    return np.full((2, context.n_neurons), params.magnitude)

DESIGNERS = (StaticInputDesigner("custom", "Custom pattern", generate),)
"""


def test_static_discovery_protects_builtins_and_isolates_bad_providers(
    tmp_path, monkeypatch, caplog
):
    (tmp_path / "a.py").write_text(PROVIDER)
    (tmp_path / "duplicate.py").write_text(PROVIDER)
    (tmp_path / "shadow.py").write_text(PROVIDER.replace('"custom"', '"sequential"'))
    (tmp_path / "broken.py").write_text("raise RuntimeError('broken static provider')")
    (tmp_path / "_ignored.py").write_text(PROVIDER.replace('"custom"', '"ignored"'))
    monkeypatch.setattr(
        discovery,
        "substrates",
        lambda: [SimpleNamespace(kind="test", static_input_plugin_dirs=(tmp_path,))],
    )
    monkeypatch.setattr(discovery, "private_entry_points", lambda group: ())
    monkeypatch.setattr(discovery.metadata, "entry_points", lambda **kw: ())
    designers = discover_static_input_designers()
    assert [d.id for d in designers] == [
        "sequential",
        "simultaneous",
        "linear",
        "ramp",
        "custom",
    ]
    assert "duplicate" in caplog.text
    assert "broken static provider" in caplog.text
    assert next(d for d in designers if d.id == "sequential").label == "Sequential"


def test_static_entry_points_support_single_and_multiple_descriptors_and_prefer_local(
    monkeypatch,
):
    first = StaticInputDesigner("first", "First", lambda c, p: None)
    second = StaticInputDesigner("second", "Second", lambda c, p: None)
    requested = []

    def local(group):
        requested.append(group)
        return (SimpleNamespace(name="first", load=lambda: first),)

    def shadow():
        pytest.fail("Installed copy should not shadow the checkout")

    installed = (
        SimpleNamespace(name="first", load=shadow),
        SimpleNamespace(name="second", load=lambda: (second,)),
    )
    monkeypatch.setattr(discovery, "substrates", lambda: ())
    monkeypatch.setattr(discovery, "private_entry_points", local)
    monkeypatch.setattr(discovery.metadata, "entry_points", lambda **kw: installed)
    assert discover_static_input_designers()[-2:] == [first, second]
    assert requested == ["neuroseq.static_input_designers"]


def test_core_score_is_plugin_owned():
    from neuroseq.stimulation.static_input import stim_patterns

    assert not hasattr(stim_patterns, "FUER_ELISE_INTRO")
    assert not hasattr(stim_patterns, "generate_fuer_elise")
    assert {d.id for d in discover_static_input_designers()} == {
        "sequential",
        "simultaneous",
        "linear",
        "ramp",
    }


def _install_designer(monkeypatch, designer):
    from neuroseq.stimulation.static_input import stim_pattern_dialog

    builtins = discover_static_input_designers()
    monkeypatch.setattr(
        stim_pattern_dialog,
        "discover_static_input_designers",
        lambda: [*builtins, designer],
    )


def test_plugin_pattern_keeps_scope_history_cursor_and_per_array_state(
    qtbot, monkeypatch
):
    calls = []

    def generate(context, params):
        calls.append((context, params))
        return np.full((3, context.n_neurons), params.magnitude)

    _install_designer(monkeypatch, StaticInputDesigner("custom", "Custom", generate))
    editor, project, controller = _make_editor(qtbot, include_second_stim=True)
    dialog = _open_dialog(controller)
    # Keep nonselected neurons unchanged even if the generator fills them.
    project.stim_arrays["a"].values[:] = 5
    dialog.radio_scope_specific.setChecked(True)
    dialog.edit_neuron_indices.setText("2, 5")
    dialog._buttons_by_pattern["custom"].setChecked(True)
    dialog.spin_magnitude.setValue(7)
    dialog.apply_pattern()
    assert calls[0][1].neuron_indices == (2, 5)
    assert calls[0][0].dt_seconds == 0.001
    values = project.stim_arrays["a"].values
    np.testing.assert_array_equal(values[:3, [2, 5]], 7)
    np.testing.assert_array_equal(values[:3, [0, 1, 3, 4]], 5)
    assert dialog.spin_start_time_ms.value() == 3
    editor.undo()
    assert np.all(project.stim_arrays["a"].values == 5)
    editor.redo()
    assert np.all(project.stim_arrays["a"].values[:3, 2] == 7)
    editor.set_project(project, stim_to_select="b")
    editor.set_project(project, stim_to_select="a")
    assert dialog.selected_pattern() == "custom"
    assert dialog.spin_start_time_ms.value() == 3


@pytest.mark.parametrize(
    "result",
    [np.ones((2, 1)), np.full((2, 10), np.nan), RuntimeError("generator failed")],
)
def test_invalid_plugin_output_leaves_array_and_cursor_unchanged(
    qtbot, monkeypatch, qmessagebox_calls, result
):
    def generate(context, params):
        if isinstance(result, Exception):
            raise result
        return result

    _install_designer(monkeypatch, StaticInputDesigner("invalid", "Invalid", generate))
    editor, project, controller = _make_editor(qtbot)
    dialog = _open_dialog(controller)
    dialog._buttons_by_pattern["invalid"].setChecked(True)
    before = project.stim_arrays["a"].values.copy()
    dialog.apply_pattern()
    np.testing.assert_array_equal(project.stim_arrays["a"].values, before)
    assert dialog.spin_start_time_ms.value() == 0
    assert qmessagebox_calls[-1]["title"] == "Invalid pattern"
