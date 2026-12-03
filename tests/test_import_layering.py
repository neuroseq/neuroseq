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
    "network_panel.py",
    "network_overview.py",
    "importers/slice_target.py",
    "data_views_controller.py",
    "network_colors.py",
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
#: content written for one substrate (example projects and models, bundled
#: resources).
SUBSTRATE_SPECIFIC = (
    "substrates/",
    "example_projects/",
    "example_models/",
    "resources/",
)
#: Shared modules that still name a substrate (rule R5). Entries only ever
#: leave this set: a listed file that no longer names one fails the test too.
R5_ALLOWLIST: set[str] = {
    "stimulation/dynamic_input/active_network.py",
    "stimulation/dynamic_input/rheobase_dialog.py",
    "stimulation/dynamic_input/stdp_synaptic_tuning_dialog.py",
    "stimulation/dynamic_input/stdp_window_dialog.py",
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


#: Code that may name a lab software: the plugin packages and content
#: written for one substrate or plugin (rule R6).
PLUGIN_SPECIFIC = (*SUBSTRATE_SPECIFIC, "devices/", "processing/")
#: Lab software NeuroSeq has plugins for; shared code names none of them.
SOFTWARE_NAMES = ("syscon", "scanimage", "cellpose", "suite2p", "holo4d")
#: Shared modules that still name a lab software (rule R6). Entries only ever
#: leave this set: a listed file that no longer names one fails the test too.
R6_ALLOWLIST: set[str] = {
    # The routines' SysCon2 fallback path (UI phase 07): kept until direct
    # delivery through the slice network is verified on the rig.
    "stimulation/dynamic_input/hardware_settings_widget.py",
    "stimulation/dynamic_input/rheobase_dialog.py",
    "stimulation/dynamic_input/stdp_window_dialog.py",
}


def _software_mentions(path) -> list[str]:
    """Imports of a device/processing plugin, plugin keys written as strings
    and identifiers naming a lab software in the Python file at ``path``."""
    import ast

    found = [
        f"{line} imports {module}"
        for line, module in module_runtime_imports(path)
        if module.split(".")[:2]
        in (["neuroseq", "devices"], ["neuroseq", "processing"])
    ]
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    # Historical archive entry names (e.g. the "cellpose" blob of a slice)
    # are file-format data, kept for compatibility: not a software choice.
    archive_names = {
        id(argument)
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and getattr(call.func, "id", getattr(call.func, "attr", ""))
        in ("load_from_zip", "append_to_zip")
        for argument in call.args
    }
    for node in ast.walk(tree):
        names: list[str] = []
        if id(node) in archive_names:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.lower() in ("syscon2", "scanimage", "cellpose", "suite2p"):
                found.append(f"{node.lineno} names {node.value!r}")
            continue
        if isinstance(node, ast.Name):
            names = [node.id]
        elif isinstance(node, ast.Attribute):
            names = [node.attr]
        elif isinstance(node, ast.arg):
            names = [node.arg]
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names = [node.name]
        elif isinstance(node, ast.alias):
            names = [node.asname or node.name.split(".")[-1]]
        for name in names:
            if any(software in name.lower() for software in SOFTWARE_NAMES):
                found.append(f"{getattr(node, 'lineno', 0)} uses {name}")
    return found


def test_shared_modules_name_no_lab_software() -> None:
    """Rule R6: lab software (SysCon2, ScanImage, Cellpose, Suite2p) lives in
    device and processing plugins; shared code reaches it through their
    adapters and registries."""
    violations: list[str] = []
    stale: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        relative = path.relative_to(SRC).as_posix()
        # The slice substrate is generic too: it points at device adapters.
        if relative.startswith(PLUGIN_SPECIFIC) and not relative.startswith(
            "substrates/slice/"
        ):
            continue
        mentions = _software_mentions(path)
        if relative in R6_ALLOWLIST:
            if not mentions:
                stale.append(relative)
            continue
        violations.extend(f"{relative}:{mention}" for mention in mentions)
    stale += sorted(f for f in R6_ALLOWLIST if not (SRC / f).exists())
    assert not violations, "\n".join(violations)
    assert not stale, "Remove from R6_ALLOWLIST: " + ", ".join(stale)


def test_plugins_do_not_import_each_other() -> None:
    """Rule R7: a substrate, device or processing plugin never imports another
    plugin (a slice reaches its stimulator and imager, and the TIFF pipeline
    its segmenter, through the registries)."""
    families = ("substrates", "devices", "processing")
    violations: list[str] = []
    for family in families:
        for package in sorted(
            p
            for p in (SRC / family).iterdir()
            if p.is_dir() and p.name != "__pycache__"
        ):
            own = f"neuroseq.{family}.{package.name}"
            for path in sorted(package.rglob("*.py")):
                for line, module in module_runtime_imports(path):
                    parts = module.split(".")
                    if (
                        len(parts) >= 3
                        and parts[0] == "neuroseq"
                        and parts[1] in families
                        and not (module == own or module.startswith(own + "."))
                    ):
                        violations.append(
                            f"{path.relative_to(SRC).as_posix()}:{line} imports {module}"
                        )
    assert not violations, "\n".join(violations)


#: Substrates whose implementation is private (given on request): public
#: NeuroSeq holds only their adapter, which loads the package by name.
PRIVATE_SUBSTRATES = {"bss2": "neuroseq_bss2", "elise": "neuroseq_elise"}
#: Private packages public code must never import (``elise``: the ELiSe
#: model package the private ELiSe substrate builds on).
PRIVATE_PACKAGES = (*PRIVATE_SUBSTRATES.values(), "elise")


def test_private_substrates_have_only_their_adapter_in_public() -> None:
    """Rule R8: ELiSe and BrainScaleS-2 code is private. Their public
    packages hold just ``adapter.py`` (a private_adapter call), and no public
    module imports a private package (a missing one would break NeuroSeq)."""
    violations: list[str] = []
    for kind, package in PRIVATE_SUBSTRATES.items():
        folder = SRC / "substrates" / kind
        files = sorted(
            p.relative_to(folder).as_posix()
            for p in folder.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        )
        if files != ["__init__.py", "adapter.py"]:
            violations.append(
                f"substrates/{kind}/ holds more than its adapter: {files}"
            )
        source = (folder / "adapter.py").read_text()
        if f'"{package}.adapter"' not in source or len(source.splitlines()) > 20:
            violations.append(f"substrates/{kind}/adapter.py is not a thin adapter")
    for root in (SRC, SRC.parents[1] / "tests"):
        for path in sorted(root.rglob("*.py")):
            for line, module in module_runtime_imports(path):
                if module.split(".")[0] in PRIVATE_PACKAGES:
                    violations.append(f"{path.as_posix()}:{line} imports {module}")
    assert not violations, "\n".join(violations)
