"""The template substrate: a runnable network to copy (adapter template,
phase 4). It runs on every backend, keeps its state, saves and loads, and
menus offer it only in developer mode."""

from __future__ import annotations

import numpy as np
import pytest

from neuroseq.core.network import NetworkState
from neuroseq.core.runs import RunStatus
from neuroseq.core.substrates import set_developer_mode
from neuroseq.data import SpikeData
from neuroseq.data import TraceData
from neuroseq.project import Project
from neuroseq.save_load_options import SaveLoadOptions
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrates.template.network import TemplateNetwork
from neuroseq.substrates.template.testing import assert_conforms
from neuroseq.substrates.template.testing import canned_backend
from neuroseq.substrates.template.testing import use_backend
from tests.wait_timeout import WAIT_TIMEOUT_MS

DT = 0.001


def _project(
    backend: str = "inline", level: float = 1.5, units: str = "a.u."
) -> tuple[Project, TemplateNetwork]:
    project = Project()
    network = project.new_network("template", {"n_neurons": 3, "backend": backend})
    assert isinstance(network, TemplateNetwork)
    values = np.zeros((200, 3), np.float32)
    values[:, 0] = level  # neuron 0 driven, the others at rest
    project.add_stim_array(StimArray("drive", StimType.Excitation, values, units, DT))
    return project, network


def _run(project: Project, network: TemplateNetwork, seconds: float = 0.1):
    window = project.prepare_run(network.id, seconds)
    block = project.compile_block(network.id, window)
    assert block.report.ok, block.report.summary()
    return project.submit_block(block)


def _spikes(handle) -> SpikeData:
    assert handle.readout is not None
    return next(d for d in handle.readout.datasets if isinstance(d, SpikeData))


def test_the_template_passes_the_kit() -> None:
    assert_conforms()


def test_a_driven_neuron_spikes_and_the_others_rest() -> None:
    project, network = _project()
    handle = _run(project, network)
    assert handle.status == RunStatus.DONE
    spikes = _spikes(handle)
    assert len(spikes.spike_indices) > 0 and set(spikes.spike_indices) == {0}
    voltage = next(d for d in handle.readout.datasets if isinstance(d, TraceData))
    assert voltage.traces.shape == (3, 1000) and voltage.units == "mV"
    np.testing.assert_allclose(voltage.traces[1:], -65.0)
    assert network.clock_head_s() == pytest.approx(0.1)


def test_runs_continue_from_the_networks_state() -> None:
    project, network = _project()
    first = _spikes(_run(project, network, 0.05))
    second = _spikes(_run(project, network, 0.05))
    project_once, once = _project()
    whole = _spikes(_run(project_once, once, 0.1))
    # Two halves give the spikes of one run of the whole (times per block).
    joined = np.concatenate([first.spike_times, second.spike_times + 0.05])
    np.testing.assert_allclose(joined, whole.spike_times, atol=1e-9)


def test_every_backend_gives_the_same_spikes(qtbot) -> None:
    results = {}
    for kind in ("inline", "executor", "helper"):
        project, network = _project(kind)
        if kind == "helper":
            handle = network.prepare()
            qtbot.waitUntil(
                lambda network=network: network.state() == NetworkState.READY,
                timeout=WAIT_TIMEOUT_MS,
            )
            assert handle.status == RunStatus.DONE
        run = _run(project, network)
        qtbot.waitUntil(lambda run=run: run.finished, timeout=WAIT_TIMEOUT_MS)
        assert run.status == RunStatus.DONE, run.error
        results[kind] = _spikes(run).spike_times
        network._runner.stop()
    np.testing.assert_allclose(results["executor"], results["inline"])
    np.testing.assert_allclose(results["helper"], results["inline"])


def test_inputs_in_other_units_are_refused() -> None:
    project, network = _project(units="nA")
    window = project.prepare_run(network.id, 0.1)
    block = project.compile_block(network.id, window)
    assert "template_units" in {i.code for i in block.report.errors}


def test_native_millivolts_are_used_as_they_are() -> None:
    project, network = _project(level=30.0, units="mV")
    au_project, au_network = _project(level=1.5)  # 1.5 a.u. x 20 mV
    np.testing.assert_allclose(
        _spikes(_run(project, network)).spike_times,
        _spikes(_run(au_project, au_network)).spike_times,
    )


def test_checkpoints_restore_the_state() -> None:
    project, network = _project()
    network.checkpoint("start")
    _run(project, network)
    assert network.clock_head_s() > 0
    network.restore("start")
    assert network.clock_head_s() == 0.0
    np.testing.assert_allclose(network.state_arrays()["v"], -65.0)


def test_state_and_checkpoints_survive_saving(tmp_path) -> None:
    project, network = _project()
    _run(project, network, 0.05)
    network.checkpoint("half")
    path = tmp_path / "template.nseq"
    project.save(path, SaveLoadOptions(True, True, True, True))
    loaded = Project(path).networks[network.id]
    assert isinstance(loaded, TemplateNetwork)
    assert loaded.clock_head_s() == pytest.approx(0.05)
    assert loaded.checkpoints() == ("half",)
    np.testing.assert_allclose(loaded.state_arrays()["v"], network.state_arrays()["v"])


def test_a_canned_backend_replaces_the_engine() -> None:
    project, network = _project()
    use_backend(network, canned_backend([(2, 10)]))
    spikes = _spikes(_run(project, network))
    assert list(spikes.spike_indices) == [2]
    assert spikes.spike_times[0] == pytest.approx(10 * 1e-4)


def test_an_invalid_config_faults_the_network() -> None:
    network = TemplateNetwork(network_id=None)
    assert network.state() == NetworkState.DEFINED
    bad = Project().new_network("template", {"n_neurons": 0})
    assert bad.state() == NetworkState.FAULTED
    assert "n_neurons" in (bad.fault_message or "")


def test_menus_offer_it_only_in_developer_mode(qapp) -> None:
    from neuroseq.network_gui_registry import addable_substrate_guis
    from neuroseq.startup_dialog import start_with

    try:
        set_developer_mode(False)
        assert "template" not in addable_substrate_guis()
        assert "template" not in {kind for kind, _label in start_with()}
        set_developer_mode(True)
        assert "template" in addable_substrate_guis()
        assert "template" in {kind for kind, _label in start_with()}
    finally:
        set_developer_mode(False)


def test_a_cancelled_helper_run_leaves_the_network_to_prepare_again(qtbot) -> None:
    project, network = _project("helper")
    network.prepare()
    qtbot.waitUntil(
        lambda: network.state() == NetworkState.READY, timeout=WAIT_TIMEOUT_MS
    )
    window = project.prepare_run(network.id, 5.0)  # long enough to cancel
    run = project.submit_block(project.compile_block(network.id, window))
    run.cancel()
    qtbot.waitUntil(
        lambda: network.state() == NetworkState.DEFINED, timeout=WAIT_TIMEOUT_MS
    )
    assert run.status == RunStatus.CANCELLED
    # compile_block prepares it again: the helper is started anew.
    project.compile_block(network.id, (0.0, 0.0))
    qtbot.waitUntil(
        lambda: network.state() == NetworkState.READY, timeout=WAIT_TIMEOUT_MS
    )
    network._runner.stop()


def test_a_crashed_helper_faults_the_network_and_prepare_restarts_it(qtbot) -> None:
    project, network = _project("helper")
    network.prepare()
    qtbot.waitUntil(
        lambda: network.state() == NetworkState.READY, timeout=WAIT_TIMEOUT_MS
    )
    from neuroseq.substrate_support.helper_process import HelperProcessBackend

    helper = network._runner.backend
    assert isinstance(helper, HelperProcessBackend)
    helper._abort("The helper exited unexpectedly (exit code 9).")
    assert network.state() == NetworkState.FAULTED
    assert "exit code 9" in (network.fault_message or "")
    network.prepare()
    qtbot.waitUntil(
        lambda: network.state() == NetworkState.READY, timeout=WAIT_TIMEOUT_MS
    )
    network._runner.stop()


def test_prepare_keeps_an_invalid_config_faulted() -> None:
    bad = Project().new_network("template", {"dt_s": 0.0})
    assert bad.state() == NetworkState.FAULTED
    handle = bad.prepare()
    assert handle.status == RunStatus.FAILED
    assert bad.state() == NetworkState.FAULTED and "dt_s" in (bad.fault_message or "")


def test_an_unknown_backend_is_an_error() -> None:
    from neuroseq.substrates.template.backend import TemplateRunner

    with pytest.raises(ValueError, match="Unknown backend"):
        TemplateRunner("helpr").backend  # noqa: B018
    bad = Project().new_network("template", {"backend": "helpr"})
    assert "backend must be one of" in (bad.fault_message or "")


def test_inputs_are_known_before_the_first_run() -> None:
    """Calibration and port lists see a new network's inputs at once, not
    only after its first run."""
    project, network = _project()
    assert network.consumes("drive")
    assert [i.port for i in network.capabilities().inputs] == ["drive"]
    project.add_stim_array(
        StimArray("native", StimType.Excitation, np.ones((10, 3), np.float32), "mV", DT)
    )
    project.convert_stim_to_arbitrary("native", 5.0)
    calibration = network.port_calibration["native"]
    assert (calibration.native_unit, calibration.gain) == ("mV", 5.0)


def test_a_schema_1_template_network_still_loads() -> None:
    """Schema 2 renamed the saved clock "clock_s" to "clock_head_s"."""
    import io

    from neuroseq.core.substrates import ArchivePayload
    from neuroseq.substrates.template import archive
    from neuroseq.substrates.template.adapter import ADAPTER

    network = TemplateNetwork()
    network._clock = 0.25
    network.checkpoint("start")
    payload = ADAPTER.to_archive(network)
    assert payload.manifest["schema"] == 2 and payload.manifest["clock_head_s"] == 0.25

    def renamed(blob: bytes) -> bytes:
        with np.load(io.BytesIO(blob)) as loaded:
            arrays = {
                key.replace("clock_head_s", "clock_s"): loaded[key]
                for key in loaded.files
            }
        buffer = io.BytesIO()
        np.savez(buffer, **arrays)  # type: ignore[arg-type]
        return buffer.getvalue()

    manifest = dict(payload.manifest, schema=1, clock_s=0.25)
    del manifest["clock_head_s"]
    old = ArchivePayload(
        manifest, {path: renamed(blob) for path, blob in payload.blobs.items()}
    )
    loaded = ADAPTER.from_archive(old, network_id=network.id, name=network.name)
    assert loaded.clock_head_s() == 0.25
    loaded._clock = 1.0
    loaded.restore("start")
    assert loaded.clock_head_s() == 0.25
    assert archive.migrate({"schema": 1, "clock_s": 0.5})["clock_head_s"] == 0.5
