"""Projects saved before the substrate-agnostic refactor must keep loading.

The archives in tests/data/archives/ were written by NeuroSeq before the
refactor (see make_v2_archives.py there); v2_expected.json holds what
loading them gave at that time. Every refactor phase must keep this test
green. A phase may change an expectation only where its handoff lists an
intended behaviour change, and must say so in its pull request.
"""

from __future__ import annotations

import json
import pathlib
import shutil

import pytest

from neuroseq.project import Project
from tests.archive_fingerprint import fingerprint

ARCHIVES = pathlib.Path(__file__).resolve().parent / "data" / "archives"
EXPECTED = json.loads((ARCHIVES / "v2_expected.json").read_text())


def test_every_reference_archive_has_expectations() -> None:
    archives = sorted(path.name for path in ARCHIVES.glob("*.nseq"))
    assert archives == sorted(EXPECTED)


@pytest.mark.parametrize("filename", sorted(EXPECTED))
def test_reference_archive_loads_unchanged(
    filename: str, tmp_path: pathlib.Path
) -> None:
    # Load a copy, so nothing a load might write can touch the frozen files.
    path = tmp_path / filename
    shutil.copyfile(ARCHIVES / filename, path)
    assert fingerprint(Project(path)) == EXPECTED[filename]
