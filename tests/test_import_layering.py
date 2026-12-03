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


CORE_ALLOWED_THIRD_PARTY = ("numpy",)


def test_core_imports_no_qt_brian2_or_substrates() -> None:
    """Rule R1: core/ stays free of Qt, Brian2 and every other neuroseq package."""
    violations: list[str] = []
    for path in sorted((SRC / "core").rglob("*.py")):
        relative = path.relative_to(SRC).as_posix()
        for line, module in module_runtime_imports(path):
            top = module.split(".")[0]
            if top == "neuroseq":
                if not (
                    module == "neuroseq.core" or module.startswith("neuroseq.core.")
                ):
                    violations.append(f"{relative}:{line} imports {module}")
            elif top in ("qtpy", "PyQt5", "PyQt6", "PySide2", "PySide6", "brian2"):
                violations.append(f"{relative}:{line} imports {module}")
    assert not violations, "\n".join(violations)


def test_substrate_packages_do_not_import_each_other() -> None:
    """Rule R2: substrates/<a>/ never imports substrates/<b>/."""
    root = SRC / "substrates"
    violations: list[str] = []
    for package in sorted(
        p for p in root.iterdir() if p.is_dir() and p.name != "__pycache__"
    ):
        own = f"neuroseq.substrates.{package.name}"
        for path in sorted(package.rglob("*.py")):
            for line, module in module_runtime_imports(path):
                if module.startswith("neuroseq.substrates.") and not (
                    module == own or module.startswith(own + ".")
                ):
                    violations.append(
                        f"{path.relative_to(SRC).as_posix()}:{line} imports {module}"
                    )
    assert not violations, "\n".join(violations)


#: Feature packages reach substrates only through neuroseq.core (rule R4).
FEATURE_PACKAGES = (
    "stimulation",
    "visualization",
    "visualization_support",
    "importers",
    "export",
)
#: Files that still need a substrate import until a later phase removes it.
R4_ALLOWLIST: set[str] = set()


@pytest.mark.parametrize("package", FEATURE_PACKAGES)
def test_feature_packages_do_not_import_substrates(package: str) -> None:
    violations: list[str] = []
    for path in sorted((SRC / package).rglob("*.py")):
        relative = path.relative_to(SRC).as_posix()
        if relative in R4_ALLOWLIST:
            continue
        violations.extend(
            f"{relative}:{line} imports {module}"
            for line, module in module_runtime_imports(path)
            if module == "neuroseq.substrates"
            or module.startswith("neuroseq.substrates.")
        )
    assert not violations, "\n".join(violations)


#: The workspace shell's network-facing modules (UI rework): substrate UI comes
#: from network_gui_registry, never from importing a substrate here.
SHELL_MODULES = (
    "workspace_selection.py",
    "project_tree_model.py",
    "project_tree.py",
    "data_actions.py",
    "run_dialogs.py",
    "run_bar_state.py",
    "run_bar.py",
    "run_controller.py",
    "workspace_menus.py",
    "network_panel.py",
    "network_overview.py",
    "project_workspace.py",
    "device_control/device_status.py",
    "slice_views_controller.py",
    "importers/slice_target.py",
    "data_views_controller.py",
    "data_badges.py",
    "network_colors.py",
    "detached_panels.py",
)


@pytest.mark.parametrize("module_file", SHELL_MODULES)
def test_shell_modules_do_not_import_substrates(module_file: str) -> None:
    path = SRC / module_file
    violations = [
        f"{module_file}:{line} imports {module}"
        for line, module in module_runtime_imports(path)
        if module == "neuroseq.substrates" or module.startswith("neuroseq.substrates.")
    ]
    assert not violations, "\n".join(violations)


#: Code that may name a substrate: the substrate packages themselves and
#: content written for one substrate (example projects and models, the
#: BrainScaleS-2 helper that runs inside its container).
SUBSTRATE_SPECIFIC = (
    "substrates/",
    "example_projects/",
    "example_models/",
    "resources/",
)
#: Shared modules that still name a substrate (rule R5). Entries only ever
#: leave this set: a listed file that no longer names one fails the test too.
R5_ALLOWLIST: set[str] = {
    "__main__.py",
    "data_badges.py",
    "device_control/bss2_panel.py",
    "device_control/bss2_protocol.py",
    "device_control/workspace_devices.py",
    "elise_support/workflows.py",
    "gui_settings.py",
    "project.py",
    "project_workspace.py",
    "run_controller.py",
    "slice_views_controller.py",
    "stimulation/dynamic_input/active_network.py",
    "stimulation/dynamic_input/dynamic_input_blocks.py",
    "stimulation/dynamic_input/rheobase_dialog.py",
    "stimulation/dynamic_input/stdp_synaptic_tuning_dialog.py",
    "stimulation/dynamic_input/stdp_window_dialog.py",
    "workspace_menus.py",
}


def _substrate_mentions(path) -> list[str]:
    """Imports of a substrate package and substrate kinds written as strings
    ("brian2", ...) in the Python file at ``path``."""
    import ast

    from neuroseq.substrates import BUILTIN

    found = [
        f"{line} imports {module}"
        for line, module in module_runtime_imports(path)
        if module == "neuroseq.substrates" or module.startswith("neuroseq.substrates.")
    ]
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found.extend(
        f"{node.lineno} names {node.value!r}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and node.value in BUILTIN
    )
    return found


def test_shared_modules_name_no_substrate() -> None:
    """Rule R5: only substrate packages know substrates. Shared code finds
    them through the registries and asks networks what they can do."""
    violations: list[str] = []
    stale: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        relative = path.relative_to(SRC).as_posix()
        if relative.startswith(SUBSTRATE_SPECIFIC):
            continue
        mentions = _substrate_mentions(path)
        if relative in R5_ALLOWLIST:
            if not mentions:
                stale.append(relative)
            continue
        violations.extend(f"{relative}:{mention}" for mention in mentions)
    assert not violations, "\n".join(violations)
    assert not stale, "Remove from R5_ALLOWLIST: " + ", ".join(stale)
