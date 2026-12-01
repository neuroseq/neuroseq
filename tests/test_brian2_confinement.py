"""Brian2 is one substrate among others: only its own package imports it.

Rule R3 of the substrate-agnostic refactor
(.ai_dev/handoffs/substrate_agnostic_00_overview.txt): brian2 may be
imported at runtime only under ``substrates/brian2/``, ``example_projects/``
and ``example_models/``. Modules that still need it until a later phase
moves or cleans them are listed in ``ALLOWLIST``; the list may only shrink,
and ``test_allowlist_is_not_stale`` makes a phase that removes a module's
brian2 import also remove its entry.
"""

from __future__ import annotations

import pytest

from tests.import_scan import SRC
from tests.import_scan import module_runtime_imports

EXEMPT_PREFIXES = ("substrates/brian2/", "example_projects/", "example_models/")

# Emptied by phases 03 (package move) and 04 (Brian2 network, archive v3).
ALLOWLIST = {
    "b2_model.py",
    "b2_units.py",
    "console_widget.py",
    "gui_settings.py",
    "io.py",
    "llm/read_access.py",
    "model_editor.py",
    "project_workspace.py",
    "utils.py",
}


def _is_brian2(module: str) -> bool:
    return module == "brian2" or module.startswith("brian2.")


def _brian2_imports(relative: str) -> list[str]:
    path = SRC / relative
    return [
        f"{relative}:{line} imports {module}"
        for line, module in module_runtime_imports(path)
        if _is_brian2(module)
    ]


def _modules() -> list[str]:
    return [path.relative_to(SRC).as_posix() for path in sorted(SRC.rglob("*.py"))]


def test_only_brian2_code_imports_brian2() -> None:
    violations: list[str] = []
    for relative in _modules():
        if relative.startswith(EXEMPT_PREFIXES) or relative in ALLOWLIST:
            continue
        violations.extend(_brian2_imports(relative))
    assert not violations, (
        "brian2 may only be imported under "
        + ", ".join(EXEMPT_PREFIXES)
        + ":\n"
        + "\n".join(violations)
    )


@pytest.mark.parametrize("relative", sorted(ALLOWLIST))
def test_allowlist_is_not_stale(relative: str) -> None:
    assert (SRC / relative).exists(), (
        f"{relative} no longer exists; remove it from ALLOWLIST"
    )
    assert _brian2_imports(relative), (
        f"{relative} no longer imports brian2; remove it from ALLOWLIST"
    )
