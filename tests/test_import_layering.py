"""Keep lower layers from importing the visualization widgets.

``visualization_support`` (shared state and helpers) and ``stimulation``
(stimulus logic) must not depend on ``neuroseq.visualization`` at runtime.
Imports inside ``if TYPE_CHECKING:`` blocks are allowed.
"""

from __future__ import annotations

import pytest

from tests.import_scan import SRC
from tests.import_scan import module_runtime_imports

FORBIDDEN = "neuroseq.visualization"
# Widgets that compose a visualization widget themselves.
ALLOWED = {
    # The stimulation editor embeds the StimWidget it edits.
    "stimulation/stim_editor.py",
}


def _is_forbidden(module: str) -> bool:
    return module == FORBIDDEN or module.startswith(FORBIDDEN + ".")


@pytest.mark.parametrize("package", ["visualization_support", "stimulation"])
def test_package_does_not_import_visualization(package: str) -> None:
    violations: list[str] = []
    for path in sorted((SRC / package).rglob("*.py")):
        relative = path.relative_to(SRC).as_posix()
        if relative in ALLOWED:
            continue
        violations.extend(
            f"{relative}:{line} imports {module}"
            for line, module in module_runtime_imports(path)
            if _is_forbidden(module)
        )
    assert not violations, "\n".join(violations)


def test_core_does_not_import_analysis_plugins() -> None:
    """Plugins are thin, auto-discovered add-ons; core code never imports them."""
    plugins = SRC / "resources" / "analysis_plugins"
    violations: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        if path.is_relative_to(plugins):
            continue
        violations.extend(
            f"{path.relative_to(SRC).as_posix()}:{line} imports {module}"
            for line, module in module_runtime_imports(path)
            if module.startswith("neuroseq.resources.analysis_plugins")
        )
    assert not violations, "\n".join(violations)
