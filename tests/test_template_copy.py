"""Phase 5 (D5): a new substrate starts as a copy of the template, made the
way its README says. The copy passes the kit and runs without other edits."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

from neuroseq.core import substrates
from neuroseq.core.runs import RunStatus
from neuroseq.project import Project
from neuroseq.stimulation.stim import StimArray
from neuroseq.stimulation.stim import StimType
from neuroseq.substrate_testing import assert_substrate_conforms

TEMPLATE = Path(substrates.__file__).parents[1] / "substrates" / "template"


def _copy_as(tmp_path: Path, package: str, kind: str) -> Path:
    """README steps 1-2: copy the folder, rename the kind and the imports,
    and drop developer_only."""
    target = tmp_path / package
    shutil.copytree(TEMPLATE, target, ignore=shutil.ignore_patterns("__pycache__"))
    for path in target.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        text = text.replace("neuroseq.substrates.template", package)
        text = text.replace('KIND = "template"', f'KIND = "{kind}"')
        text = text.replace("    developer_only = True\n", "")
        path.write_text(text, encoding="utf-8")
    return target


def test_a_copy_of_the_template_is_a_working_substrate(tmp_path, monkeypatch) -> None:
    _copy_as(tmp_path, "my_lif", "my_lif")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        from my_lif.adapter import ADAPTER  # type: ignore[import-not-found]

        assert ADAPTER.kind == "my_lif" and not ADAPTER.developer_only
        assert substrates.substrate("my_lif") is ADAPTER
        assert_substrate_conforms(ADAPTER)

        project = Project()
        network = project.new_network("my_lif", {"n_neurons": 2, "backend": "inline"})
        values = np.zeros((100, 2), np.float32)
        values[:, 0] = 1.5
        project.add_stim_array(
            StimArray("drive", StimType.Excitation, values, "a.u.", 0.001)
        )
        window = project.prepare_run(network.id, 0.1)
        handle = project.submit_block(project.compile_block(network.id, window))
        assert handle.status == RunStatus.DONE and handle.readout is not None
    finally:
        substrates._registry.pop("my_lif", None)
        for name in [
            m for m in sys.modules if m == "my_lif" or m.startswith("my_lif.")
        ]:
            del sys.modules[name]
