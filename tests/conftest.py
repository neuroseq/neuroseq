from __future__ import annotations

import os
import pathlib
import sys
from collections.abc import Callable
from collections.abc import Generator
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

# Public tests exercise the bundled interfaces independently of local plugins.
os.environ.setdefault("NEUROSEQ_PRIVATE_SUBSTRATES", "0")

if sys.platform.startswith("linux"):
    os.environ.setdefault("NEUROSEQ_HEADLESS_TEST", "1")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pathlib.Path("/tmp/mpl").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

# Select the requested Qt binding before fastplotlib chooses a GUI backend.
# Otherwise installations containing both bindings can load PySide6 here even
# when QT_API and pytest-qt request PyQt6, mixing incompatible Qt libraries.
from qtpy import QtCore
from qtpy import QtWidgets

if os.environ.get("NEUROSEQ_HEADLESS_TEST", "").lower() in {"1", "true", "yes"}:
    from fastplotlib.layouts._figure import Figure

    def _disable_fastplotlib_auto_render(self) -> None:
        return None

    Figure._start_render = _disable_fastplotlib_auto_render

import numpy as np
import pytest
from numpy.typing import NDArray

if TYPE_CHECKING:
    pass

from neuroseq.background_jobs import SimulationGuard
from neuroseq.data import Experiment
from neuroseq.data import SpikeData
from neuroseq.data import SynapseData
from neuroseq.data import TraceData
from neuroseq.devices.syscon2.gui.export_dialog import StimulationGeneratorDialog
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from tests import wait_timeout

try:
    import pytest_mock as _pytest_mock  # noqa: F401
except ModuleNotFoundError:

    @pytest.fixture()
    def mocker() -> Generator[SimpleNamespace, None, None]:
        active_patchers: list[Any] = []

        def _patch(*args: Any, **kwargs: Any) -> Any:
            patcher = patch(*args, **kwargs)
            active_patchers.append(patcher)
            return patcher.start()

        yield SimpleNamespace(patch=_patch)

        while active_patchers:
            active_patchers.pop().stop()


def pytest_addoption(parser):
    parser.addoption(
        "--update-screenshot",
        action="store_true",
        default=False,
        help="Update screenshot reference images",
    )
    parser.addoption(
        "--wait-timeout",
        type=float,
        default=wait_timeout.WAIT_TIMEOUT_MS / 1000,
        help="Timeout in seconds of qtbot waits (default: %(default)s)",
    )


def pytest_configure(config):
    wait_timeout.WAIT_TIMEOUT_MS = round(1000 * config.getoption("--wait-timeout"))


def pytest_terminal_summary(terminalreporter):
    # Show rerun tests as warnings on the GitHub Actions run page
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    for report in terminalreporter.stats.get("rerun", []):
        crash = getattr(report.longrepr, "reprcrash", None)
        reason = (crash.message if crash else str(report.longrepr)).splitlines()
        message = f"{report.nodeid} failed and was rerun: {reason[0] if reason else ''}"
        terminalreporter.write_line(
            f"::warning title=Rerun test::{message.replace('%', '%25')}"
        )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--update-screenshot"):
        for item in items:
            if "screenshot" not in item.keywords:
                item.add_marker(pytest.mark.skip(reason="Updating screenshot"))
    else:
        for item in items:
            if "screenshot" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="Screenshot tests are opt-in"))


@pytest.fixture(autouse=True)
def suppress_message_boxes(monkeypatch):
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "information",
        lambda *args, **kwargs: QtWidgets.QMessageBox.Ok,
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "warning",
        lambda *args, **kwargs: QtWidgets.QMessageBox.Ok,
    )
    monkeypatch.setattr(
        QtWidgets.QMessageBox,
        "critical",
        lambda *args, **kwargs: QtWidgets.QMessageBox.Ok,
    )


# replace all .exec() calls with .show() to avoid blocking the tests
@pytest.fixture(autouse=True)
def patch_b2w_exec_show(monkeypatch: pytest.MonkeyPatch) -> None:
    for widget in [
        QtWidgets.QDialog,
        QtWidgets.QMessageBox,
    ]:
        monkeypatch.setattr(widget, "exec", lambda self: self.show())


# keep tests away from the real per-user analysis plugin folder
@pytest.fixture(autouse=True)
def isolate_user_plugin_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> pathlib.Path:
    directory = tmp_path_factory.mktemp("user_plugins") / "analysis_plugins"
    monkeypatch.setenv("NEUROSEQ_USER_PLUGIN_DIR", str(directory))
    return directory


@pytest.fixture()
def qmessagebox_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, str]]:
    # create a list to store any QMessageBox calls that are made
    calls = []

    def _make_callback(name: str) -> Callable:
        # this function has the same calling interface as the qmessagebox static methods like information()
        def _mock(parent: Any, title: str, text: str, *args: Any, **kwargs: Any) -> Any:
            # but instead of displaying the message box it just appends the supplied arguments to the calls list.
            # *args/**kwargs absorb the optional `buttons`/`defaultButton` arguments
            # some call sites pass (e.g. _prompt_save_before_close's Save/Discard/
            # Cancel prompt) - without them, that call raised a TypeError here,
            # and since it can fire from closeEvent() during Qt's own widget
            # teardown (e.g. qtbot's end-of-test auto-close), an exception
            # escaping a Qt virtual method override there risks aborting the
            # whole process rather than just failing the test.
            calls.append({"name": name, "title": title, "text": text})
            return QtWidgets.QMessageBox.StandardButton.Ok

        return _mock

    for method_name in ["information", "warning", "critical"]:
        # mock QMessageBox static method `name` with our callback
        monkeypatch.setattr(
            QtWidgets.QMessageBox, method_name, _make_callback(method_name)
        )

    # Also intercept _show_scrollable_message, which the sanity-check dialog uses
    # instead of the static QMessageBox methods.  Map the QMessageBox.Icon to a
    # string name so tests can assert on it the same way.
    _icon_to_name = {
        QtWidgets.QMessageBox.Icon.Information: "information",
        QtWidgets.QMessageBox.Icon.Warning: "warning",
        QtWidgets.QMessageBox.Icon.Critical: "critical",
    }

    def _mock_scrollable(
        self: Any,
        title: str,
        text: str,
        icon: QtWidgets.QMessageBox.Icon = QtWidgets.QMessageBox.Icon.Information,
        extra_button_text: str | None = None,
    ) -> bool:
        name = _icon_to_name.get(icon, "information")
        calls.append({"name": name, "title": title, "text": text})
        return False  # extra button not clicked

    monkeypatch.setattr(
        StimulationGeneratorDialog, "_show_scrollable_message", _mock_scrollable
    )

    return calls


# Captured here: some tests replace QtWidgets.QApplication with a fake.
_QApplication = QtWidgets.QApplication


def _close_top_level_windows() -> None:
    """Close every top-level window, keeping each one referenced until then."""
    app = _QApplication.instance()
    if app is None:
        return
    # Holding these references stops the garbage collector from deleting a
    # window that is only reachable through reference cycles, which could
    # happen inside a paint of that very window (from any Python code called
    # while painting it) and crash Qt.
    windows = _QApplication.topLevelWidgets()
    # Let anything already scheduled during the test - notably a matplotlib
    # Qt backend's draw_idle(), queued via QTimer.singleShot(0, ...) from a
    # .draw() call - run while every widget is still alive, before closing
    # them below.
    app.processEvents()
    for window in windows:
        try:
            window.close()
        except RuntimeError:
            continue


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, object, object]:
    # Runs before pytest-qt processes events after the test: the windows a
    # test leaves open must be closed before they can be painted again.
    try:
        return (yield)
    finally:
        _close_top_level_windows()


@pytest.fixture(autouse=True)
def flush_qt_deferred_deletes():
    yield
    # Also covers windows opened during fixture teardown.
    _close_top_level_windows()
    QtCore.QCoreApplication.sendPostedEvents(
        None,
        QtCore.QEvent.Type.DeferredDelete,
    )
    app = _QApplication.instance()
    if app is not None:
        app.processEvents()


# every test uses a temporary path for storing user settings, so tests don't
# read or change the user's real settings (e.g. a slow simulator backend)
@pytest.fixture(autouse=True)
def tmp_config_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    monkeypatch.setattr(
        "neuroseq.gui_settings.user_config_dir", lambda *args, **kwargs: str(tmp_path)
    )
    yield tmp_path


def _generate_suite2p_trace_arrays(
    n_neurons: int = 5,
    n_timepoints: int = 900,
    seed: int = 12345,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate simple Suite2p-style arrays with fixed means/stds."""
    rng = np.random.default_rng(seed)

    f_data = rng.normal(
        loc=146.0,
        scale=14.401437,
        size=(n_neurons, n_timepoints),
    ).astype(np.float32)

    fneu_data = rng.normal(
        loc=133.0,
        scale=12.630169,
        size=(n_neurons, n_timepoints),
    ).astype(np.float32)

    spike_data = np.zeros((n_neurons, n_timepoints), dtype=np.float32)
    total_points = n_neurons * n_timepoints
    n_active = int(total_points * 0.04)  # make 4% of points have a spike
    active_indices = rng.choice(total_points, size=n_active, replace=False)
    spike_values = rng.uniform(0.0, 0.05, size=n_active).astype(np.float32)
    spike_data.ravel()[active_indices] = spike_values

    return f_data, fneu_data, spike_data


@pytest.fixture(scope="session")
def suite2p_import_data_dir(
    tmp_path_factory: pytest.TempPathFactory,
) -> pathlib.Path:
    """Provide a temp directory with generated Suite2p-style .npy files for tests."""
    data_dir = pathlib.Path(tmp_path_factory.mktemp("suite2p_import"))
    f_data, fneu_data, spike_data = _generate_suite2p_trace_arrays()

    np.save(data_dir / "F.npy", f_data)
    np.save(data_dir / "Fneu.npy", fneu_data)
    np.save(data_dir / "spks.npy", spike_data)
    # optional metadata file
    stat_data = np.zeros(5, dtype=object)
    np.save(data_dir / "stat.npy", stat_data)

    # CSV fallbacks for less advanced users
    np.savetxt(data_dir / "F.csv", f_data, delimiter=",")
    np.savetxt(data_dir / "Fneu.csv", fneu_data, delimiter=",")
    np.savetxt(data_dir / "spks.csv", spike_data, delimiter=",")

    return data_dir


@pytest.fixture(scope="session")
def test_stim_arrays() -> dict[str, StimArray]:
    tfinal_ms = 2000
    data = np.array(
        [1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1], dtype="int"
    )
    data_inv = np.array(~np.array(data, dtype="bool"), dtype="int")
    stim = np.zeros((tfinal_ms, 30), dtype="float")
    stim[:, :] = 0
    stim_constant = 300
    stimulus = StimArray("stimulus", StimType.Excitation, stim, "siemens", 0.001)
    stim_inh = np.zeros((tfinal_ms, 30), dtype="float")
    stim_inh[:, :] = 0
    stimulus_inh = StimArray(
        "stimulus_inh", StimType.Inhibition, stim_inh, "siemens", 0.001
    )

    for length in range(3):
        for k in range(20):
            stim[200 * length + 120 : 200 * length + 121, k + 4] = (
                stim_constant * data[k]
            )
            stim[200 * length + 118 : 200 * length + 119, k + 4] = (
                stim_constant * data_inv[k]
            )
        stim[200 * length + 119 : 200 * length + 120, 0] = stim_constant

    return {
        "stimulus": stimulus,
        "stimulus_inh": stimulus_inh,
    }


@pytest.fixture
def make_spike_data():
    def f(
        name="test_spikes", n_neurons=20, n_spikes=100, max_time_secs=1.0
    ) -> SpikeData:
        spike_indices = np.random.randint(
            low=0, high=n_neurons, size=n_spikes, dtype=np.uint32
        )
        spike_times = (
            max_time_secs
            * (np.arange(n_spikes) / (n_spikes + 1) + 0.2 * np.random.rand(n_spikes))
        ).astype(np.float32)
        return SpikeData(
            name=name, spike_indices=spike_indices, spike_times=spike_times
        )

    return f


@pytest.fixture
def make_trace_data():
    def f(
        name="test_traces",
        n_neurons=20,
        n_timestamps=1000,
        indices: NDArray[np.integer] | None = None,
        dt=0.001,
        units="mV",
    ) -> TraceData:
        if indices is None:
            indices = np.arange(n_neurons, dtype=np.uint32)
        return TraceData(
            name=name,
            traces=np.random.random_sample((n_neurons, n_timestamps)).astype(
                np.float32
            ),
            indices=indices,
            dt=dt,
            units=units,
        )

    return f


@pytest.fixture
def make_synapse_data():
    def f(
        name="test_synapses", n_i=12, n_j=12, n_timestamps=2, max_time_secs=1.0
    ) -> SynapseData:
        return SynapseData(
            name=name,
            values=np.random.random_sample((n_i, n_j, n_timestamps)).astype(np.float32),
            timestamps=np.linspace(0, max_time_secs, n_timestamps).astype(np.float32),
        )

    return f


@pytest.fixture
def test_experiment(make_trace_data, make_spike_data) -> Experiment:
    return Experiment(
        "test_exp",
        1.0,
        [0.0, 0.5, 1.0],
        [
            make_trace_data(n_neurons=5, n_timestamps=1000, dt=0.001),
            make_spike_data(n_neurons=5, max_time_secs=1.0),
        ],
    )


@pytest.fixture
def test_experiments(make_trace_data, make_spike_data) -> list[Experiment]:
    return [
        Experiment(
            "e1",
            0.2,
            [0.0, 0.2],
            [
                make_trace_data(n_neurons=3, n_timestamps=200, dt=0.001),
                make_spike_data(n_neurons=3, max_time_secs=0.2),
            ],
        ),
        Experiment(
            "e2",
            0.5,
            [0.0, 0.15, 0.35, 0.5],
            [
                make_trace_data(n_neurons=5, n_timestamps=500, dt=0.001),
                make_spike_data(n_neurons=5, max_time_secs=0.5),
            ],
        ),
    ]


@pytest.fixture(autouse=True)
def reset_simulation_guard():
    yield
    SimulationGuard._owner = None
