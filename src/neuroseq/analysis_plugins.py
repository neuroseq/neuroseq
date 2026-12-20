from __future__ import annotations

import importlib.util
import logging
import os
import sys
from collections.abc import Callable
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from qtpy import QtCore

from neuroseq.core.capabilities import ObservableKind
from neuroseq.data import SpikeData
from neuroseq.data import SynapseData
from neuroseq.data import TraceData


@dataclass(frozen=True)
class AnalysisPlugin:
    id: str
    label: str
    icon: str
    render: Callable[
        [object, TraceData | SpikeData | SynapseData, slice | None, slice | None], None
    ]
    open_dialog: (
        Callable[
            [
                object,
                object,
                TraceData | SpikeData | SynapseData,
                slice | None,
                slice | None,
            ],
            None,
        ]
        | None
    ) = None
    #: Kinds of data it can analyse (any of); empty: not declared.
    requires: frozenset[ObservableKind] = frozenset()
    #: Optional computation API for routines; independent of plotting widgets.
    compute: Callable[[object, Mapping[str, Any]], Mapping[str, Any]] | None = None

    def __str__(self) -> str:
        return self.label


def evaluate_analysis(
    plugin: AnalysisPlugin,
    data: object,
    context: Mapping[str, Any] | None = None,
    *,
    kind: ObservableKind | None = None,
) -> Mapping[str, Any]:
    """Compute a discovered analysis for a routine, without creating a plot.

    Plugins opt in with ``compute_analysis(data, context) -> Mapping``.
    Context carries plugin-specific settings (e.g. a reference pattern).
    Exceptions propagate so the routine can stop and report a failed analysis.
    """
    problem = kind_problem(plugin, kind)
    if problem:
        raise ValueError(problem)
    if plugin.compute is None:
        raise ValueError(f"'{plugin.label}' does not provide compute_analysis.")
    result = plugin.compute(data, {} if context is None else context)
    if not isinstance(result, Mapping):
        raise TypeError(f"'{plugin.label}' compute_analysis must return a mapping.")
    return result


def kind_problem(plugin: AnalysisPlugin, kind: ObservableKind | None) -> str | None:
    """Why ``plugin`` refuses data of ``kind``, or None. Unknown kinds (legacy
    data) and plugins without REQUIRES are allowed."""
    if not plugin.requires or kind is None or kind in plugin.requires:
        return None
    wanted = " or ".join(sorted(str(k).replace("_", " ") for k in plugin.requires))
    return (
        f"'{plugin.label}' analyses {wanted} data; this dataset holds "
        f"{str(kind).replace('_', ' ')}."
    )


def _requires(module: object, plugin_file: Path) -> frozenset[ObservableKind]:
    declared = getattr(module, "REQUIRES", None)
    if not declared:
        return frozenset()
    kinds = set()
    for item in declared:
        try:
            kinds.add(ObservableKind(str(item)))
        except ValueError:
            logging.getLogger(__name__).warning(
                f"Analysis plugin {plugin_file}: unknown kind {item!r} in REQUIRES"
            )
    return frozenset(kinds)


#: Environment variable overriding the per-user plugin folder (used by tests).
USER_PLUGIN_DIR_ENV = "NEUROSEQ_USER_PLUGIN_DIR"


def _plugins_directory() -> Path:
    """Built-in plugins shipped inside the package."""
    return Path(__file__).resolve().parent / "resources" / "analysis_plugins"


def user_plugins_directory(create: bool = False) -> Path:
    """Per-user plugin folder (outside the package), e.g. for chat-authored plugins.

    ``NEUROSEQ_USER_PLUGIN_DIR`` overrides the location. Otherwise the folder
    lives under the platform's user data location (``.../neuroseq/analysis_plugins``).
    """
    override = os.environ.get(USER_PLUGIN_DIR_ENV)
    if override:
        directory = Path(override).expanduser()
    else:
        base = QtCore.QStandardPaths.writableLocation(
            QtCore.QStandardPaths.StandardLocation.GenericDataLocation
        )
        root = Path(base) / "neuroseq" if base else Path.home() / ".neuroseq"
        directory = root / "analysis_plugins"
    if create:
        directory.mkdir(parents=True, exist_ok=True)
    return directory


def builtin_plugin_names() -> set[str]:
    """Module stems in the built-in plugin folder, including helper modules."""
    plugins_dir = _plugins_directory()
    if not plugins_dir.is_dir():
        return set()
    return {path.stem for path in plugins_dir.glob("*.py")}


def _load_plugin_module(
    plugin_file: Path, namespace: str = "neuroseq.analysis_plugin"
) -> ModuleType | None:
    logger = logging.getLogger(__name__)
    spec = importlib.util.spec_from_file_location(
        f"{namespace}.{plugin_file.stem}",
        plugin_file,
    )
    if spec is None or spec.loader is None:
        logger.warning(
            f"Could not create module spec for analysis plugin: {plugin_file}"
        )
        return None
    module = importlib.util.module_from_spec(spec)
    # Match normal import semantics. Decorators such as ``@dataclass`` resolve
    # annotations through ``sys.modules`` while the module is executing.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(spec.name, None)
        logger.exception(f"Failed to load analysis plugin {plugin_file}: {exc}")
        return None
    return module


def _substrate_plugin_directories() -> list[Path]:
    """Folders of analysis plugins the available substrates bring."""
    from neuroseq.core.substrates import substrates

    directories = []
    for adapter in substrates():
        for directory in adapter.analysis_plugin_dirs:
            path = Path(directory)
            if path.is_dir():
                directories.append(path)
    return directories


def _plugin_files() -> list[tuple[Path, str]]:
    """Built-in plugin files followed by non-shadowing user plugin files."""
    logger = logging.getLogger(__name__)
    files: list[tuple[Path, str]] = []
    plugins_dir = _plugins_directory()
    if plugins_dir.is_dir():
        files.extend(
            (path, "neuroseq.analysis_plugin")
            for path in sorted(plugins_dir.glob("*.py"))
            if not path.stem.startswith("_")
        )
    builtin_names = builtin_plugin_names()
    # Plugins that substrate packages bring (``analysis_plugin_dirs`` of
    # their adapters), e.g. analyses of one model's experiments.
    # They share one module namespace: the first of a name wins.
    substrate_names: set[str] = set()
    for directory in _substrate_plugin_directories():
        for path in sorted(directory.glob("*.py")):
            if path.stem.startswith("_") or path.stem in builtin_names:
                continue
            if path.stem in substrate_names:
                logger.warning(
                    f"Skipping substrate analysis plugin {path}: another substrate "
                    "brings a plugin of the same name"
                )
                continue
            substrate_names.add(path.stem)
            files.append((path, "neuroseq.substrate_analysis_plugin"))
    user_dir = user_plugins_directory()
    if user_dir.is_dir() and user_dir.resolve() != plugins_dir.resolve():
        for path in sorted(user_dir.glob("*.py")):
            if path.stem.startswith("_"):
                continue
            if path.stem in builtin_names:
                logger.warning(
                    f"Skipping user analysis plugin {path}: name collides with a "
                    f"built-in plugin"
                )
                continue
            files.append((path, "neuroseq.user_analysis_plugin"))
    return files


_PluginFilesKey = tuple[tuple[str, str, int | None, int | None], ...]

#: Last discovery result, keyed on the plugin files and their mtimes/sizes.
_discovery_cache: tuple[_PluginFilesKey, list[AnalysisPlugin]] | None = None


def _plugin_files_key(files: list[tuple[Path, str]]) -> _PluginFilesKey:
    key: list[tuple[str, str, int | None, int | None]] = []
    for path, namespace in files:
        try:
            stat = path.stat()
        except OSError:
            key.append((str(path), namespace, None, None))
        else:
            key.append((str(path), namespace, stat.st_mtime_ns, stat.st_size))
    return tuple(key)


def discover_analysis_plugins() -> list[AnalysisPlugin]:
    """Load every analysis plugin.

    Plugin files are only re-executed when the set of files or one of their
    modification times/sizes changed since the last call (the trace context
    menu calls this every time it opens).
    """
    global _discovery_cache
    files = _plugin_files()
    key = _plugin_files_key(files)
    if _discovery_cache is not None and _discovery_cache[0] == key:
        return list(_discovery_cache[1])
    plugins = _discover_analysis_plugins(files)
    _discovery_cache = (key, plugins)
    return list(plugins)


def _discover_analysis_plugins(files: list[tuple[Path, str]]) -> list[AnalysisPlugin]:
    logger = logging.getLogger(__name__)
    plugins: list[AnalysisPlugin] = []
    builtin_ids: set[str] = set()

    for plugin_file, namespace in files:
        # Plugins substrates bring are part of the installation: checked
        # against the built-in ids like user plugins, and then reserving
        # their own ids against user plugins like built-in ones.
        is_builtin = namespace == "neuroseq.analysis_plugin"
        is_user = namespace == "neuroseq.user_analysis_plugin"
        module = _load_plugin_module(plugin_file, namespace)
        if module is None:
            continue

        render = getattr(module, "render_analysis", None)
        if not callable(render):
            logger.warning(
                f"Skipping analysis plugin {plugin_file}: missing callable render_analysis"
            )
            continue

        plugin_id = str(getattr(module, "PLUGIN_ID", plugin_file.stem))
        if not is_builtin and plugin_id in builtin_ids:
            kind = "user" if is_user else "substrate"
            logger.warning(
                f"Skipping {kind} analysis plugin {plugin_file}: PLUGIN_ID "
                f"{plugin_id!r} collides with an installed plugin"
            )
            continue
        if not is_user:
            builtin_ids.add(plugin_id)
        plugin_label = getattr(module, "PLUGIN_NAME", plugin_file.stem)
        plugin_icon = getattr(module, "PLUGIN_ICON", "mdi6.puzzle")
        open_dialog = getattr(module, "open_analysis_dialog", None)
        if open_dialog is not None and not callable(open_dialog):
            logger.warning(
                f"Ignoring non-callable open_analysis_dialog in analysis plugin "
                f"{plugin_file}"
            )
            open_dialog = None

        plugins.append(
            AnalysisPlugin(
                id=plugin_id,
                label=str(plugin_label),
                icon=str(plugin_icon),
                render=render,
                open_dialog=open_dialog,
                requires=_requires(module, plugin_file),
                compute=(
                    module.compute_analysis
                    if callable(getattr(module, "compute_analysis", None))
                    else None
                ),
            )
        )

    return plugins
