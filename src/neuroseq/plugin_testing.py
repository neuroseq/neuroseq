"""Checks a plugin package runs in its own tests (plugin author kit).

A plugin fills one or more roles of a biological network (core.roles:
stimulator, imager, segmenter, trace extractor) and subclasses
core.devices.BaseDeviceAdapter (stimulator, imager) or
core.processing.BaseProcessingPlugin (segmenter, trace extractor), or both.
In the plugin's tests::

    from neuroseq.plugin_testing import assert_conforms
    from my_plugin.adapter import ADAPTER

    def test_my_plugin_fills_its_roles():
        assert_conforms(ADAPTER)

``plugin_problems`` lists everything that is wrong instead of raising;
``plugin_gui_problems`` checks the window side (needs Qt): a device's
``DEVICE_GUI`` and a processing tool's ``PROCESSING_GUI``;
``check_segmenter`` / ``check_state_round_trip`` exercise a segmenter and a
plugin's saved settings; ``registered_plugin`` finds the plugin the way
NeuroSeq does once the package is installed (its entry point).
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import numpy as np

from neuroseq.core import roles as core_roles

#: The entry-point group of each role (pyproject ``[project.entry-points]``).
ENTRY_POINT_GROUPS = {
    core_roles.STIMULATOR: "neuroseq.devices",
    core_roles.IMAGER: "neuroseq.devices",
    core_roles.SEGMENTER: "neuroseq.processing",
    core_roles.TRACE_EXTRACTOR: "neuroseq.processing",
}

#: Members that must be methods (not plain attributes) when present, with
#: the positional parameters they take after ``self``.
_METHOD_ARITY = {
    "check_block": 3,
    "write_block": 4,
    "unit_calibration": 1,
    "summary": 1,
    "handoff_file": 1,
    "handoff_instructions": 1,
    "deliver": 4,  # (host, block, result, options) + owner, see below
    "delivery_unavailable": 2,
    "state_from_metadata": 1,
    "state_to_metadata": 1,
    "state_metadata_keys": 0,
    "compact_index": 1,
    "read_segmentation": 1,
    "segmentation_from_masks": 3,
    "load_image": 1,
    "segmentation_background": 1,
    "extract_block": 3,
    "deconvolve": 1,
}


def plugin_problems(plugin: Any) -> list[str]:
    """Everything that keeps ``plugin`` from filling the roles it declares."""
    problems: list[str] = []
    for name in core_roles.COMMON:
        if not hasattr(plugin, name):
            problems.append(f"missing {name}")
    key = getattr(plugin, "kind", "")
    if not isinstance(key, str) or not key:
        problems.append("kind must be a non-empty string")
    if not isinstance(getattr(plugin, "display_name", ""), str):
        problems.append("display_name must be a string")
    declared = {str(r) for r in getattr(plugin, "roles", ())}
    if not declared:
        problems.append("roles is empty: the plugin fills no role")
    for group in sorted(entry_point_groups(plugin)):
        base = _family_base(group)
        if not isinstance(plugin, base):
            problems.append(
                f"must subclass {base.__module__}.{base.__name__} "
                f"(it fills a role of {group})"
            )
    for role in sorted(declared - set(core_roles.ROLES)):
        problems.append(f"unknown role {role!r} (known: {', '.join(core_roles.ROLES)})")
    for role in sorted(declared & set(core_roles.ROLES)):
        problems.extend(
            f"{role}: missing {name}" for name in core_roles.conformance(plugin, role)
        )
        for name in (*core_roles.REQUIRED[role], *core_roles.OPTIONAL[role]):
            if name in _METHOD_ARITY and hasattr(plugin, name):
                problems.extend(_method_problems(plugin, role, name))
    return sorted(set(problems))


def _family_base(group: str) -> type:
    """The class a plugin registered under entry-point ``group`` subclasses."""
    from neuroseq.core.devices import BaseDeviceAdapter
    from neuroseq.core.processing import BaseProcessingPlugin

    return BaseDeviceAdapter if group == "neuroseq.devices" else BaseProcessingPlugin


def _method_problems(plugin: Any, role: str, name: str) -> list[str]:
    member = getattr(plugin, name)
    if not callable(member):
        return [f"{role}: {name} must be a method"]
    try:
        signature = inspect.signature(member)
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return []
    params = list(signature.parameters.values())
    if any(p.kind == p.VAR_POSITIONAL for p in params):
        return []
    positional = [
        p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    needed = _METHOD_ARITY[name]
    problems = []
    if name == "deliver":
        # Called as deliver(host, block, result, options, owner=handle).
        names = {p.name for p in params}
        if "owner" not in names and not any(p.kind == p.VAR_KEYWORD for p in params):
            problems.append(f"{role}: deliver needs an 'owner' parameter")
        positional = [p for p in positional if p.name != "owner"]
    required = [p for p in positional if p.default is p.empty]
    if len(positional) < needed or len(required) > needed:
        problems.append(
            f"{role}: {name} takes {needed} positional argument(s), "
            f"not {len(required)}–{len(positional)}"
        )
    return problems


def entry_point_groups(plugin: Any) -> set[str]:
    """The entry-point groups ``plugin`` must be registered under: one per
    family of its roles (a plugin that both images and segments needs an
    entry point in "neuroseq.devices" and one in "neuroseq.processing")."""
    return {
        ENTRY_POINT_GROUPS[str(role)]
        for role in getattr(plugin, "roles", ())
        if str(role) in ENTRY_POINT_GROUPS
    }


def assert_conforms(plugin: Any) -> None:
    """Raise AssertionError naming every problem of ``plugin``."""
    problems = plugin_problems(plugin)
    if problems:
        name = getattr(plugin, "kind", repr(plugin))
        raise AssertionError(f"Plugin {name}:\n  " + "\n  ".join(problems))


def plugin_gui_problems(plugin: Any) -> list[str]:
    """What is wrong with the plugin's window side (needs Qt). Its ``gui``
    package (or ``gui_module``) is optional; when present it holds a
    ``DEVICE_GUI`` (devices) and/or a ``PROCESSING_GUI`` (processing tools),
    and nothing NeuroSeq would have to look up by name."""
    import importlib

    from neuroseq.core.devices import BaseDeviceAdapter
    from neuroseq.core.processing import BaseProcessingPlugin
    from neuroseq.network_gui_registry import ExternalConnection
    from neuroseq.network_gui_registry import ProcessingGui
    from neuroseq.network_gui_registry import gui_module_name

    name = gui_module_name(plugin)
    try:
        module = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name == name:
            return []  # no window side: allowed
        return [f"{name} cannot be imported: {type(exc).__name__}: {exc}"]
    except Exception as exc:
        return [f"{name} cannot be imported: {type(exc).__name__}: {exc}"]
    problems = []
    expected: list[tuple[str, type]] = []
    if isinstance(plugin, BaseDeviceAdapter):
        expected.append(("DEVICE_GUI", ExternalConnection))
    if isinstance(plugin, BaseProcessingPlugin):
        expected.append(("PROCESSING_GUI", ProcessingGui))
    for attribute, kind in expected:
        gui = getattr(module, attribute, None)
        if gui is None:
            problems.append(f"{name} has no {attribute}")
        elif not isinstance(gui, kind):
            problems.append(f"{name}.{attribute} is not a {kind.__name__}")
    for loose in ("ACTIONS", "import_segmentation", "raw_movie_dialog", "launch_tool"):
        if loose in vars(module) and not any(
            getattr(getattr(module, attribute, None), loose.lower(), None)
            is getattr(module, loose)
            for attribute, _kind in expected
        ):
            problems.append(
                f"{name}.{loose} is not read: give it to its "
                + " / ".join(attribute for attribute, _kind in expected)
            )
    return problems


def check_state_round_trip(plugin: Any, settings: Any) -> dict:
    """``settings`` -> saved keys -> settings -> the same saved keys, as plain
    JSON, and only under the keys the plugin declares (state_metadata_keys).
    Returns the saved keys."""
    saved = plugin.state_to_metadata(settings)
    assert isinstance(saved, dict), "state_to_metadata must return a dict"
    as_json = json.loads(json.dumps(saved))
    keys = getattr(plugin, "state_metadata_keys", None)
    if callable(keys):
        extra = set(saved) - set(keys())
        assert not extra, f"saved keys not in state_metadata_keys: {sorted(extra)}"
    again = plugin.state_to_metadata(plugin.state_from_metadata(as_json))
    assert json.loads(json.dumps(again)) == as_json, "settings change on a round trip"
    return as_json


def check_segmenter(plugin: Any, *, size: int = 32) -> Any:
    """Run ``segmentation_from_masks`` on two synthetic cells and check the
    Segmentation it returns. Returns it."""
    from neuroseq.segmentation import Segmentation

    masks = np.zeros((size, size), np.int32)
    masks[2:8, 2:8] = 1
    masks[size // 2 : size // 2 + 6, size // 2 : size // 2 + 6] = 2
    image = np.linspace(0.0, 1.0, size * size, dtype=np.float32).reshape(size, size)
    result = plugin.segmentation_from_masks(masks, image, Path("synthetic.png"))
    assert isinstance(result, Segmentation), (
        "segmentation_from_masks must return a Segmentation"
    )
    assert result.label_image.shape == masks.shape
    assert result.overlay_image.shape[:2] == masks.shape
    assert result.roi_ids is not None and len(result.roi_ids) == 2, "two cells expected"
    return result


def registered_plugin(key: str, role: str) -> Any:
    """The installed plugin ``key`` as NeuroSeq finds it for ``role`` (None:
    not registered, or it does not fill the role)."""
    from neuroseq.core.devices import devices_with_role
    from neuroseq.core.processing import tools_with_role

    found = (
        devices_with_role(role)  # type: ignore[arg-type]
        if ENTRY_POINT_GROUPS[role] == "neuroseq.devices"
        else tools_with_role(role)  # type: ignore[arg-type]
    )
    return next((p for p in found if p.kind == key), None)
