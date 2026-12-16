"""The substrate contract is explicit (adapter template, phase 1).

Every optional hook is a member of BaseAdapter/BaseNetwork with a default,
or a protocol in core.extensions; core.extensions.CONTRACT lists them all.
These tests keep it that way: no code probes a contract member by name, and
CONTRACT matches the classes.
"""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path

import pytest

from neuroseq.core import extensions
from neuroseq.core.calibration import PortCalibrations
from neuroseq.core.extensions import CONTRACT
from neuroseq.core.network import BaseNetwork
from neuroseq.core.network import NeuralNetwork
from neuroseq.core.substrates import BaseAdapter
from tests.import_scan import public_python_files

SRC = Path(__file__).resolve().parents[1] / "src" / "neuroseq"

#: (file, member) probes that stay for now, with the reason.
ALLOWED_PROBES: dict[tuple[str, str], str] = {}
#: The author kits: they inspect adapters and plugins that may be broken.
KITS = ("substrate_testing.py", "plugin_testing.py")
#: Expressions that hold a network or an adapter (other objects, e.g. a
#: device plugin or a user's simulator module, keep their own contracts).
NETWORK_OR_ADAPTER = re.compile(
    r"(^|\.)(network|net|n|existing|target|active|adapter|a|loaded)$"
)


def _probes() -> list[tuple[str, int, str]]:
    names = {entry.name for entry in CONTRACT}
    found = []
    for path in sorted(public_python_files(SRC)):
        relative = path.relative_to(SRC).as_posix()
        if relative in KITS:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in ("getattr", "hasattr")
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value in names
                and NETWORK_OR_ADAPTER.search(ast.unparse(node.args[0]))
            ):
                found.append((relative, node.lineno, str(node.args[1].value)))
    return found


def test_no_code_probes_a_contract_member_by_name() -> None:
    found = _probes()
    violations = [
        f"{file}:{line} probes {name!r}: call it (BaseAdapter/BaseNetwork "
        "default) or test isinstance with a core.extensions protocol"
        for file, line, name in found
        if (file, name) not in ALLOWED_PROBES
    ]
    assert not violations, "\n".join(violations)
    used = {(file, name) for file, _line, name in found}
    stale = sorted(set(ALLOWED_PROBES) - used)
    assert not stale, f"Remove from ALLOWED_PROBES: {stale}"


def _owner(entry) -> type:
    if entry.level == "adapter" and entry.kind in ("required", "default"):
        return BaseAdapter
    if entry.kind in ("required", "final", "default"):
        return BaseNetwork
    if entry.kind == "PortCalibrations":
        return PortCalibrations
    return getattr(extensions, entry.kind)


@pytest.mark.parametrize("entry", CONTRACT, ids=lambda e: f"{e.level}.{e.name}")
def test_contract_entries_exist(entry) -> None:
    owner = _owner(entry)
    declared = set(dir(owner)) | set(inspect.get_annotations(owner))
    assert entry.name in declared, f"{owner.__name__} has no {entry.name}"


def test_every_base_member_is_in_the_contract() -> None:
    def public(cls: type, base: type) -> set[str]:
        own = set(vars(cls)) | set(inspect.get_annotations(cls))
        inherited = set(vars(base)) if base is not object else set()
        return {n for n in own - inherited if not n.startswith("__")}

    listed = {(e.level, e.name) for e in CONTRACT}
    adapter = {n for n in public(BaseAdapter, object) if not n.startswith("_")}
    network = {
        n
        for n in public(BaseNetwork, object)
        if not n.startswith("_") or n.endswith("_native") or n == "_execution_mode"
    }
    network |= {n for n in public(NeuralNetwork, object) if not n.startswith("_")}
    missing = sorted(
        [("adapter", n) for n in adapter if ("adapter", n) not in listed]
        + [("network", n) for n in network if ("network", n) not in listed]
    )
    # Identity attributes of a network are plain data, not hooks.
    missing = [m for m in missing if m[1] not in ("id", "name", "substrate")]
    assert not missing, f"Add to core.extensions.CONTRACT: {missing}"


#: Objects that hold a device or processing plugin.
PLUGIN = re.compile(
    r"(^|[._])(plugin|registered|device|tool|stimulator|imager|segmenter|extractor)"
    r"(\(\))?$|_of\(|default_(device|tool)\("
)


def _plugin_members() -> set[str]:
    from neuroseq.core import roles
    from neuroseq.core.devices import BaseDeviceAdapter
    from neuroseq.core.processing import BaseProcessingPlugin

    names = set(roles.COMMON)
    for base in (BaseDeviceAdapter, BaseProcessingPlugin):
        names |= {n for n in dir(base) if not n.startswith("_")}
        names |= set(inspect.get_annotations(base))
    for members in (*roles.REQUIRED.values(), *roles.OPTIONAL.values()):
        names |= set(members)
    return names


def test_no_code_probes_a_plugin_member_by_name() -> None:
    """Device and processing plugins subclass BaseDeviceAdapter /
    BaseProcessingPlugin: optional members have defaults there, and direct
    delivery / spike estimates are core.roles protocols. Only the plugin
    kit (plugin_testing) inspects plugins that may be broken."""
    names = _plugin_members()
    violations = []
    for path in sorted(public_python_files(SRC)):
        relative = path.relative_to(SRC).as_posix()
        if relative in KITS:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in ("getattr", "hasattr")
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value in names
                and PLUGIN.search(ast.unparse(node.args[0]))
            ):
                violations.append(
                    f"{relative}:{node.lineno} probes {node.args[1].value!r}"
                )
    assert not violations, "\n".join(violations)
