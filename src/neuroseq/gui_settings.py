from __future__ import annotations

import json
import logging
import pathlib
import shutil
from dataclasses import dataclass
from dataclasses import field
from typing import Any

from platformdirs import user_config_dir

from neuroseq import theme as theme_module
from neuroseq.core.substrates import set_developer_mode
from neuroseq.core.substrates import substrates

_FIJI_AUTODETECT_PATHS = (
    # New (2025+) Fiji layout: ~/Fiji/fiji shell-script launcher.
    "/opt/Fiji/fiji",
    "/opt/fiji/fiji",
    "/usr/local/Fiji/fiji",
    # Legacy Fiji.app layout with ImageJ-linux64 binary.
    "/opt/Fiji.app/ImageJ-linux64",
    "/opt/fiji/ImageJ-linux64",
    "/usr/local/Fiji.app/ImageJ-linux64",
    "/usr/bin/fiji",
    # macOS bundle.
    "/Applications/Fiji.app/Contents/MacOS/ImageJ-macosx",
)

_FIJI_HOME_CANDIDATES = (
    pathlib.Path("Fiji") / "fiji",
    pathlib.Path("Fiji.app") / "ImageJ-linux64",
)

MAX_RECENT_PROJECTS = 8


def _autodetect_fiji() -> str:
    home = pathlib.Path.home()
    for rel in _FIJI_HOME_CANDIDATES:
        home_candidate = home / rel
        if home_candidate.exists():
            return str(home_candidate)
    for path_str in _FIJI_AUTODETECT_PATHS:
        if pathlib.Path(path_str).exists():
            return path_str
    found = shutil.which("fiji") or shutil.which("ImageJ")
    return found or ""


def _without_secrets(values: dict) -> dict:
    """Drop anything token-like: credentials are never persisted."""
    return {
        key: value
        for key, value in values.items()
        if isinstance(key, str) and "token" not in key.lower()
    }


def _read_config_file() -> dict:
    config_file = pathlib.Path(user_config_dir("neuroseq", "ssciwr")) / "config.json"
    try:
        with open(config_file, encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, ValueError):
        return {}
    return config if isinstance(config, dict) else {}


def _plugins() -> list:
    """Every plugin adapter that may keep app-level settings: substrates and
    devices, as (key, adapter)."""
    from neuroseq.core.devices import devices

    return [(a.kind, a) for a in substrates()] + [(a.kind, a) for a in devices()]


def _load_plugin_settings(config: dict) -> dict:
    """The stored settings of each plugin (substrate or device), cleaned by
    its adapter's ``load_settings(stored, config)`` (which may also migrate
    keys of an older config file); keys without an adapter keep what was
    stored."""
    stored = config.get("plugin_settings")
    stored = stored if isinstance(stored, dict) else {}
    result = {k: v for k, v in stored.items() if isinstance(v, dict)}
    for key, adapter in _plugins():
        raw = stored.get(key)
        # A renamed substrate's settings stored under its former kind.
        for legacy in adapter.legacy_kinds:
            if raw is None:
                raw = stored.get(legacy)
            result.pop(legacy, None)
        values = adapter.load_settings(raw, config)
        if isinstance(values, dict) and values:
            result[key] = _without_secrets(values)
        else:
            result.pop(key, None)
    return result


@dataclass
class GuiSettings:
    max_ram_synapse_plot_matrix: int = 256
    max_ram_trace_plot_matrix: int = 256
    stim_padding_secs: int = 0
    theme: str = theme_module.DEFAULT
    llm_provider: str = "ollama"
    llm_model: str = "qwen2.5:7b"
    llm_ollama_base_url: str = "http://localhost:11434"
    llm_openai_base_url: str = ""
    llm_codex_executable: str = ""
    llm_claude_executable: str = ""
    #: Per provider: True keeps experimental data from the LLM assistant.
    #: Missing providers use ``llm_project_data_private``'s default.
    llm_private_project_data: dict = field(default_factory=dict)
    fiji_executable_path: str = ""
    #: Folder of the file picked last in any project's data import dialogs;
    #: the start folder for a project that has none of its own (#646).
    import_directory: str = ""
    #: "Grab FOV for segmentation" applies Fiji's Auto brightness before Cellpose.
    fov_auto_brightness: bool = True
    #: Settings of each substrate, by kind (JSON). Each adapter reads,
    #: cleans and applies its own (``load_settings``/``apply_settings``).
    #: Never contains tokens.
    plugin_settings: dict = field(default_factory=dict)
    recent_projects: list[str] = field(default_factory=list)
    #: The Project tree (left of the input editor) is shown, and its width.
    project_tree_visible: bool = True
    project_tree_width: int = 260
    #: The Network panel (right of the plots) is shown.
    network_panel_visible: bool = True
    #: Menus also offer developer-only substrates (the template substrate).
    developer_mode: bool = False

    def __init__(self) -> None:
        self.logger: logging.Logger
        self.__dict__["logger"] = logging.getLogger(__name__)
        self.logger.info("loading GUI settings")
        self.__dict__["fiji_executable_path"] = _autodetect_fiji()
        self.__dict__["recent_projects"] = []
        self.__dict__["plugin_settings"] = {}
        self.__dict__["llm_private_project_data"] = {}
        self.load_config_settings()
        if not self.plugin_settings:  # no config file: the defaults
            self.__dict__["plugin_settings"] = _load_plugin_settings({})
        for key, adapter in _plugins():
            self._apply_plugin_settings(key, adapter)
        set_developer_mode(self.developer_mode)

    def plugin_settings_of(self, kind: str) -> dict:
        """A copy of the settings of the plugin ``kind`` (substrate or device)."""
        return dict(self.plugin_settings.get(kind, {}))

    def set_plugin_settings(self, kind: str, values: dict) -> None:
        """Store (and apply) the settings of the plugin ``kind``, keeping
        what other GuiSettings instances stored for other plugins."""
        stored = _read_config_file().get("plugin_settings")
        current = stored if isinstance(stored, dict) else {}
        self.plugin_settings = {
            **self.plugin_settings,
            **{k: v for k, v in current.items() if isinstance(v, dict)},
            kind: _without_secrets(dict(values)),
        }
        for key, adapter in _plugins():
            if key == kind:
                self._apply_plugin_settings(key, adapter)

    def plugin_setting(self, kind: str, name: str, default: Any = None) -> Any:
        """One setting of the plugin ``kind``."""
        return self.plugin_settings_of(kind).get(name, default)

    def set_plugin_setting(self, kind: str, name: str, value: Any) -> None:
        """Change one setting of the plugin ``kind`` (keeping the others)."""
        if self.plugin_setting(kind, name) != value:
            self.set_plugin_settings(
                kind, {**self.plugin_settings_of(kind), name: value}
            )

    def _apply_plugin_settings(self, key: str, adapter) -> None:
        adapter.apply_settings(self.plugin_settings_of(key))

    def add_recent_project(self, path: str) -> None:
        """Record ``path`` as the most recently opened/saved project file,
        for the startup screen's Recent Projects list."""
        normalized = str(pathlib.Path(path).resolve())
        updated = [normalized] + [p for p in self.recent_projects if p != normalized]
        self.recent_projects = updated[:MAX_RECENT_PROJECTS]

    def llm_project_data_private(self, provider: str) -> bool:
        """Whether the assistant hides experimental data from ``provider``.
        Defaults to hidden for every provider except local Ollama."""
        return bool(self.llm_private_project_data.get(provider, provider != "ollama"))

    def set_llm_project_data_private(self, provider: str, private: bool) -> None:
        stored = _read_config_file().get("llm_private_project_data")
        current = stored if isinstance(stored, dict) else {}
        self.llm_private_project_data = {
            **self.llm_private_project_data,
            **{k: v for k, v in current.items() if isinstance(v, bool)},
            provider: bool(private),
        }

    def __setattr__(self, prop, val):
        super().__setattr__(prop, val)
        if prop == "developer_mode":
            set_developer_mode(bool(val))
        # Write only this key: other GuiSettings instances (e.g. a settings
        # dialog) may have changed other keys since this one was loaded.
        self.save_config_settings(only=prop)

    def _config_values(self) -> dict:
        return {
            "max_ram_synapse_plot_matrix": self.max_ram_synapse_plot_matrix,
            "max_ram_trace_plot_matrix": self.max_ram_trace_plot_matrix,
            "stim_padding_secs": self.stim_padding_secs,
            "theme": self.theme,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "llm_ollama_base_url": self.llm_ollama_base_url,
            "llm_openai_base_url": self.llm_openai_base_url,
            "llm_codex_executable": self.llm_codex_executable,
            "llm_claude_executable": self.llm_claude_executable,
            "llm_private_project_data": self.llm_private_project_data,
            "fiji_executable_path": self.fiji_executable_path,
            "import_directory": self.import_directory,
            "fov_auto_brightness": self.fov_auto_brightness,
            "plugin_settings": {
                kind: _without_secrets(values)
                for kind, values in self.plugin_settings.items()
            },
            "recent_projects": self.recent_projects,
            "project_tree_visible": self.project_tree_visible,
            "project_tree_width": self.project_tree_width,
            "network_panel_visible": self.network_panel_visible,
            "developer_mode": self.developer_mode,
        }

    def save_config_settings(self, only: str | None = None) -> None:
        """Write the settings; with ``only``, merge just that key into the file."""
        values = self._config_values()
        if only is not None:
            if only not in values:
                return
            values = {**_read_config_file(), only: values[only]}
        try:
            config_dir = pathlib.Path(user_config_dir("neuroseq", "ssciwr"))
            config_dir.mkdir(parents=True, exist_ok=True)
            config_file = config_dir / "config.json"
            with open(config_file, "w", encoding="utf-8") as f:
                json.dump(values, f)
            self.logger.info(f"Saved config settings to {config_file}")
        except Exception as e:
            self.logger.warning(f"Could not save config file: {e}")
            self.logger.exception(e)

    def load_config_settings(self) -> None:
        # check if config file exists. If not, do nothing and run on default values
        config_dir = pathlib.Path(user_config_dir("neuroseq", "ssciwr"))
        config_file = config_dir / "config.json"
        if not config_file.exists():
            self.logger.info(
                f"No config file found at {config_file}, using default settings"
            )
            return
        # config file exists, reading...
        try:
            # open file
            config_dir = pathlib.Path(user_config_dir("neuroseq", "ssciwr"))
            config_file = config_dir / "config.json"
            with open(config_file, encoding="utf-8") as f:
                config = json.load(f)

            # retrieving values
            max_ram_synapse_plot_matrix = config.get(
                "max_ram_synapse_plot_matrix", self.max_ram_synapse_plot_matrix
            )
            max_ram_trace_plot_matrix = config.get(
                "max_ram_trace_plot_matrix", self.max_ram_trace_plot_matrix
            )
            stim_padding_secs = config.get("stim_padding_secs", self.stim_padding_secs)
            theme = config.get("theme", self.theme)
            llm_provider = config.get("llm_provider", self.llm_provider)
            llm_model = config.get("llm_model", self.llm_model)
            llm_ollama_base_url = config.get(
                "llm_ollama_base_url", self.llm_ollama_base_url
            )
            llm_openai_base_url = config.get(
                "llm_openai_base_url", self.llm_openai_base_url
            )
            fiji_executable_path = config.get("fiji_executable_path", None)
            import_directory = config.get("import_directory", "")
            fov_auto_brightness = config.get("fov_auto_brightness", True)
            recent_projects = config.get("recent_projects", [])
            # Settings files from before the Project tree lack these keys:
            # such users get the default layout.
            tree_visible = config.get("project_tree_visible", True)
            if isinstance(tree_visible, bool):
                self.__dict__["project_tree_visible"] = tree_visible
            developer = config.get("developer_mode", False)
            if isinstance(developer, bool):
                self.__dict__["developer_mode"] = developer
            panel_visible = config.get("network_panel_visible", True)
            if isinstance(panel_visible, bool):
                self.__dict__["network_panel_visible"] = panel_visible
            tree_width = config.get("project_tree_width", 260)
            if isinstance(tree_width, int) and 120 <= tree_width <= 2000:
                self.__dict__["project_tree_width"] = tree_width

            # setting values
            self.__dict__["plugin_settings"] = _load_plugin_settings(config)
            try:
                self.__dict__["max_ram_synapse_plot_matrix"] = max(
                    0, int(max_ram_synapse_plot_matrix)
                )
                self.logger.info(
                    f"Loaded max RAM for synapse plot matrix from config file {config_file}: {max_ram_synapse_plot_matrix}"
                )
            except ValueError:
                self.logger.warning(
                    f"Invalid max RAM synapse plot matrix in config file {config_file}: {max_ram_synapse_plot_matrix}. Restoring default of 256MB"
                )
                self.__dict__["max_ram_synapse_plot_matrix"] = 256
            try:
                self.__dict__["max_ram_trace_plot_matrix"] = max(
                    0, int(max_ram_trace_plot_matrix)
                )
                self.logger.info(
                    f"Loaded max RAM for trace plot matrix from config file {config_file}: {max_ram_trace_plot_matrix}"
                )
            except ValueError:
                self.logger.warning(
                    f"Invalid max RAM trace plot matrix in config file {config_file}: {max_ram_trace_plot_matrix}. Restoring default of 256MB"
                )
                self.__dict__["max_ram_trace_plot_matrix"] = 256
            try:
                self.__dict__["stim_padding_secs"] = max(0, int(stim_padding_secs))
                self.logger.info(
                    f"Loaded input padding from config file {config_file}: {stim_padding_secs}"
                )
            except ValueError:
                self.logger.warning(
                    f"Invalid input padding in config file {config_file}: {stim_padding_secs}. Restoring default of 0 s"
                )
                self.__dict__["stim_padding_secs"] = 0
            if theme in theme_module.THEMES:
                self.__dict__["theme"] = theme
                self.logger.info(
                    f"Loaded theme from config file {config_file}: {theme}"
                )
            else:
                self.logger.warning(
                    f"Invalid theme in config file {config_file}: {theme}. "
                    f"Restoring default of {theme_module.DEFAULT}"
                )
                self.__dict__["theme"] = theme_module.DEFAULT
            valid_providers = {
                "ollama",
                "openai",
                "anthropic",
                "codex",
                "claude_code",
            }
            if llm_provider in valid_providers:
                self.__dict__["llm_provider"] = llm_provider
            else:
                self.logger.warning(
                    "Invalid LLM provider in config file %s: %s. Restoring "
                    "default of ollama",
                    config_file,
                    llm_provider,
                )
                self.__dict__["llm_provider"] = "ollama"
            llm_model = str(llm_model).strip()
            self.__dict__["llm_model"] = llm_model or "qwen2.5:7b"
            self.__dict__["llm_codex_executable"] = str(
                config.get("llm_codex_executable", "")
            ).strip()
            self.__dict__["llm_claude_executable"] = str(
                config.get("llm_claude_executable", "")
            ).strip()
            self.__dict__["llm_ollama_base_url"] = (
                str(llm_ollama_base_url).rstrip("/") or "http://localhost:11434"
            )
            self.__dict__["llm_openai_base_url"] = str(llm_openai_base_url).rstrip("/")
            private_data = config.get("llm_private_project_data", {})
            self.__dict__["llm_private_project_data"] = (
                {str(k): v for k, v in private_data.items() if isinstance(v, bool)}
                if isinstance(private_data, dict)
                else {}
            )
            if fiji_executable_path is None or not str(fiji_executable_path).strip():
                self.__dict__["fiji_executable_path"] = _autodetect_fiji()
            else:
                self.__dict__["fiji_executable_path"] = str(fiji_executable_path)
            self.__dict__["import_directory"] = str(import_directory or "")
            self.__dict__["fov_auto_brightness"] = fov_auto_brightness is True
            if isinstance(recent_projects, list) and all(
                isinstance(p, str) for p in recent_projects
            ):
                self.__dict__["recent_projects"] = recent_projects[:MAX_RECENT_PROJECTS]
            else:
                self.logger.warning(
                    f"Invalid recent_projects in config file {config_file}: "
                    f"{recent_projects!r}. Restoring empty list"
                )
                self.__dict__["recent_projects"] = []
        except Exception as e:
            self.logger.warning(f"Could not load config file: {e}")
            self.logger.exception(e)
