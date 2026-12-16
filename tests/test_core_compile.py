from __future__ import annotations

import numpy as np
import pytest

from neuroseq.core.calibration import ARBITRARY_UNIT
from neuroseq.core.calibration import Calibration
from neuroseq.core.calibration import ChannelCalibration
from neuroseq.core.capabilities import Capabilities
from neuroseq.core.capabilities import InputCapability
from neuroseq.core.capabilities import InputModality
from neuroseq.core.capabilities import ObservableCapability
from neuroseq.core.capabilities import ObservableKind
from neuroseq.core.compile import BlockRequest
from neuroseq.core.compile import CompileIssue
from neuroseq.core.compile import CompileReport
from neuroseq.core.compile import Severity
from neuroseq.core.compile import block_content_hash
from neuroseq.core.compile import block_rows
from neuroseq.core.compile import generic_checks
from neuroseq.core.compile import seconds_to_samples
from neuroseq.core.id_assignment import IdAssignment
from neuroseq.core.neurons import NeuronId
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.stimulation.stim_timing import seconds_to_samples_nearest

EXC = InputModality.EXCITATORY
CAPS = Capabilities(
    inputs=(InputCapability(EXC, "mW"),),
    observables=(ObservableCapability(ObservableKind.DFF, "dF/F"),),
)


def _stim(
    name="s", values=None, units=ARBITRARY_UNIT, dt=0.01, stim_type=StimType.Excitation
):
    if values is None:
        values = np.zeros((100, 3))
    return StimArray(name, stim_type, np.asarray(values), units, dt)


def _codes(report: CompileReport) -> set[str]:
    return {issue.code for issue in report.issues}


@pytest.mark.parametrize(
    "seconds, dt",
    [
        (0.0, 0.001),
        (0.0025, 0.001),
        (0.0015, 0.001),
        (11e-3, 1e-4),
        (2.5, 1.0),
        (3.5, 1.0),
        (1234.5678, 1e-4),
        (0.30000000000000004, 0.1),
        (1e6, 0.001),
        (-1.0, 0.01),
    ],
)
def test_seconds_to_samples_matches_stim_timing(seconds: float, dt: float) -> None:
    assert seconds_to_samples(seconds, dt) == seconds_to_samples_nearest(seconds, dt)


def test_seconds_to_samples_rounds_ties_up() -> None:
    assert seconds_to_samples(2.5, 1.0) == 3  # round() would give 2


def test_clean_request_is_ok() -> None:
    values = np.zeros((100, 3))
    values[10:20, 1] = 0.5
    report = generic_checks(
        BlockRequest((_stim(values=values),), (0.0, 1.0), IdAssignment.identity(3)),
        CAPS,
        Calibration(),
    )
    assert report.ok and not report.issues


def test_empty_request_is_valid() -> None:
    report = generic_checks(BlockRequest((), (0.0, 5.0)), CAPS, Calibration())
    assert report.ok and not report.issues


def test_an_array_shorter_than_the_block_is_an_error() -> None:
    # Block-local arrays cover the block: 1 s of input, a 1.5 s block.
    report = generic_checks(
        BlockRequest((_stim(),), (0.5, 2.0), IdAssignment.identity(3)),
        CAPS,
        Calibration(),
    )
    assert "input_shorter_than_block" in _codes(report) and not report.ok


def test_a_block_can_start_anywhere_on_the_clock() -> None:
    report = generic_checks(
        BlockRequest((_stim(),), (5.0, 6.0), IdAssignment.identity(3)),
        CAPS,
        Calibration(),
    )
    assert report.ok


def test_window_ending_before_start() -> None:
    report = generic_checks(
        BlockRequest((_stim(),), (0.5, 0.2), IdAssignment.identity(3)),
        CAPS,
        Calibration(),
    )
    assert "window_outside_protocol" in _codes(report)


def test_mixed_dt_is_only_a_note() -> None:
    request = BlockRequest(
        (_stim("a"), _stim("b", dt=0.005, values=np.zeros((200, 3)))),
        (0.0, 1.0),
        IdAssignment.identity(3),
    )
    report = generic_checks(request, CAPS, Calibration())
    assert report.ok and _codes(report) == {"dt_mixed"}


def test_block_rows_start_at_row_0_and_use_each_arrays_dt() -> None:
    request = BlockRequest((), (3.1, 3.2))
    assert block_rows(_stim(dt=0.01), request) == slice(0, 10)
    assert block_rows(_stim(dt=0.005), request) == slice(0, 20)


def test_unused_modality_is_ignored_but_not_an_error() -> None:
    request = BlockRequest(
        (_stim("e"), _stim("i", stim_type=StimType.Inhibition)),
        (0.0, 1.0),
        IdAssignment.identity(3),
    )
    report = generic_checks(request, CAPS, Calibration())
    assert report.ok
    assert [i.stim_array for i in report.infos if i.code == "stim_array_ignored"] == [
        "i"
    ]


def test_all_arrays_ignored_is_a_warning() -> None:
    request = BlockRequest(
        (_stim("i", stim_type=StimType.Inhibition),),
        (0.0, 1.0),
        IdAssignment.identity(3),
    )
    report = generic_checks(request, CAPS, Calibration())
    assert report.ok
    assert "no_usable_input" in {issue.code for issue in report.warnings}


def test_arbitrary_units_have_no_fixed_range() -> None:
    """a.u. may exceed 1 or be negative (e.g. a hyperpolarising current)."""
    values = np.zeros((100, 3))
    values[5, 0] = 1.5
    values[6, 1] = -2.0
    report = generic_checks(
        BlockRequest((_stim(values=values),), (0.0, 1.0), IdAssignment.identity(3)),
        CAPS,
        Calibration(),
    )
    assert report.ok


def test_native_unit_mismatch_uses_port_lookup() -> None:
    cal = Calibration().with_default(
        (EXC, "Exc_opto"), ChannelCalibration(EXC, "opto", 1.0)
    )
    caps = Capabilities(
        inputs=(
            InputCapability(EXC, "opto", port="Exc_opto"),
            InputCapability(EXC, "mV", port="Exc_mV"),
        ),
        observables=CAPS.observables,
    )
    ok = generic_checks(
        BlockRequest(
            (_stim("Exc_opto", units="opto"),), (0.0, 1.0), IdAssignment.identity(3)
        ),
        caps,
        cal,
        lambda s: s.name,
    )
    assert ok.ok
    cal = cal.with_default((EXC, "Exc_mV"), ChannelCalibration(EXC, "mV", 1.0))
    bad = generic_checks(
        BlockRequest(
            (_stim("Exc_mV", units="opto"),), (0.0, 1.0), IdAssignment.identity(3)
        ),
        caps,
        cal,
        lambda s: s.name,
    )
    assert "native_unit_mismatch" in _codes(bad)


def test_active_unbound_channels_are_warned() -> None:
    values = np.zeros((100, 3))
    values[:, 2] = 0.2
    values[:, 0] = 0.2
    id_assignment = IdAssignment((NeuronId(0), NeuronId(1)))  # channel 2 unbound
    report = generic_checks(
        BlockRequest((_stim(values=values),), (0.0, 1.0), id_assignment),
        CAPS,
        Calibration(),
    )
    warning = next(i for i in report.warnings if i.code == "channel_unbound")
    assert warning.channels == (2,)


def test_nothing_observable() -> None:
    caps = Capabilities(inputs=CAPS.inputs)
    report = generic_checks(
        BlockRequest((_stim(),), (0.0, 1.0), IdAssignment.identity(3)),
        caps,
        Calibration(),
    )
    assert "nothing_observable" in _codes(report) and report.ok


def test_report_summary_and_merge() -> None:
    a = CompileReport((CompileIssue(Severity.ERROR, "x", "Bad thing."),))
    b = CompileReport((CompileIssue(Severity.INFO, "y", "Note."),))
    merged = a.merged(b)
    assert not merged.ok and len(merged.issues) == 2
    assert "Errors:" in merged.summary() and "Notes:" in merged.summary()
    assert CompileReport().summary() == "No issues."


def test_content_hash_is_stable_and_sensitive() -> None:
    values = np.random.default_rng(0).uniform(0, 1, (100, 3))
    request = BlockRequest(
        (_stim(values=values),), (0.0, 0.5), IdAssignment.identity(3)
    )
    assert block_content_hash(request) == block_content_hash(
        BlockRequest(
            (_stim(values=values.copy()),), (0.0, 0.5), IdAssignment.identity(3)
        )
    )
    changed = values.copy()
    changed[10, 1] += 0.01
    assert block_content_hash(request) != block_content_hash(
        BlockRequest((_stim(values=changed),), (0.0, 0.5), IdAssignment.identity(3))
    )
    outside = values.copy()
    outside[90, 1] += 0.01  # past the block: same hash
    assert block_content_hash(request) == block_content_hash(
        BlockRequest((_stim(values=outside),), (0.0, 0.5), IdAssignment.identity(3))
    )
    # The same input delivered later (another clock) hashes the same.
    assert block_content_hash(request) == block_content_hash(
        BlockRequest((_stim(values=values),), (7.0, 7.5), IdAssignment.identity(3))
    )
    assert block_content_hash(request) != block_content_hash(
        BlockRequest((_stim(values=values),), (0.0, 0.6), IdAssignment.identity(3))
    )
    assert block_content_hash(request) != block_content_hash(
        BlockRequest(
            (_stim(values=values, dt=0.02),), (0.0, 0.5), IdAssignment.identity(3)
        )
    )
    assert block_content_hash(request) != block_content_hash(
        BlockRequest(
            (_stim(values=values),),
            (0.0, 0.5),
            IdAssignment((NeuronId(0), NeuronId(2), NeuronId(1))),
        )
    )


def test_networks_that_check_units_themselves_skip_the_unit_check() -> None:
    from dataclasses import replace

    cal = Calibration().with_default((EXC, None), ChannelCalibration(EXC, "mV", 1.0))
    caps = Capabilities(
        inputs=(InputCapability(EXC, "mV"),), observables=CAPS.observables
    )
    request = BlockRequest(
        (_stim("in", units="opto"),), (0.0, 1.0), IdAssignment.identity(3)
    )
    assert "native_unit_mismatch" in _codes(generic_checks(request, caps, cal))
    own = replace(caps, checks_units_itself=True)
    assert "native_unit_mismatch" not in _codes(generic_checks(request, own, cal))
