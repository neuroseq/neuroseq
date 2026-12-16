"""Brian2 is one substrate among others: only its own package imports it.

Rule R3 of the substrate-agnostic refactor
(.ai_dev/handoffs/substrate_agnostic_00_overview.txt): brian2 may be
imported at runtime only under ``substrates/brian2/``, ``example_projects/``
and ``python_models/``. Phases 01-04 emptied the allowlist this test started with.
"""

from __future__ import annotations

from tests.import_scan import SRC
from tests.import_scan import module_runtime_imports
from tests.import_scan import public_python_files

EXEMPT_PREFIXES = ("substrates/brian2/", "example_projects/", "python_models/")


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
    return [
        path.relative_to(SRC).as_posix() for path in sorted(public_python_files(SRC))
    ]


def test_only_brian2_code_imports_brian2() -> None:
    violations: list[str] = []
    for relative in _modules():
        if relative.startswith(EXEMPT_PREFIXES):
            continue
        violations.extend(_brian2_imports(relative))
    assert not violations, (
        "brian2 may only be imported under "
        + ", ".join(EXEMPT_PREFIXES)
        + ":\n"
        + "\n".join(violations)
    )
