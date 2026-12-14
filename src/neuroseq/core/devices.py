"""Lab devices as plugins (Qt-free interface; see neuroseq.devices).

A device adapter says what the device does (``roles``) and does it for the
substrates that point at it: a biological network names its stimulator and its
imager by device key and never imports them. What each role must provide:
core.roles (Stimulator, Imager). Device GUIs (connection
controls, settings pages) are contributed separately, from the plugin's
``gui`` package (``DEVICE_GUI``), like substrate GUIs.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any

from neuroseq.core.plugins import PluginRegistry


class DeviceRole(StrEnum):
    #: Delivers stimulation blocks (e.g. holographic optogenetics).
    STIMULATOR = "stimulator"
    #: Records the field of view (e.g. two-photon calcium imaging).
    IMAGER = "imager"


class BaseDeviceAdapter:
    """What a device plugin is: every device adapter subclasses this.

    ``key``, ``display_name`` and ``roles`` are required, plus what its
    roles require (core.roles.REQUIRED, e.g. a stimulator's check_block and
    write_block). Every optional member has a default here meaning "this
    device has nothing to add". Direct delivery is opted into by providing
    ``deliver`` (core.roles.DeliversDirectly).
    """

    key: str
    display_name: str
    #: DeviceRole values (a plugin of both families also has ProcessingRole ones).
    roles: frozenset[str] = frozenset()
    version: str = "1"
    #: Keys its app-level settings were stored under before a rename.
    legacy_kinds: tuple[str, ...] = ()
    #: Module holding its DEVICE_GUI (None: the ``gui`` package next to
    #: the adapter's module).
    gui_module: str | None = None
    #: Input arrays it delivers must use this sample timestep (None: any).
    sample_dt_s: float | None = None
    #: The shortest pulse it can deliver (None: no limit).
    min_pulse_s: float | None = None

    @property
    def short_name(self) -> str:
        """Its name in compact places (default: display_name)."""
        return self.display_name

    # App-level settings ------------------------------------------------------
    def load_settings(
        self, stored: Mapping[str, Any] | None, config: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Its app-level settings, cleaned (``config``: the whole config file,
        for keys an older version kept elsewhere)."""
        return dict(stored) if isinstance(stored, Mapping) else {}

    def apply_settings(self, values: Mapping[str, Any]) -> None:
        """Use changed app-level settings."""
        return None

    # Its settings in a network's state ------------------------------------------
    def state_from_metadata(self, metadata: dict) -> Any:
        """Its settings for one network, read from saved network state
        (None: it has none there)."""
        return None

    def state_to_metadata(self, settings: Any) -> dict:
        """``settings`` as saved network-state keys."""
        return {}

    def state_metadata_keys(self) -> tuple[str, ...]:
        """The saved keys it owns (kept while the plugin is missing)."""
        return ()

    # Stimulator -------------------------------------------------------------------
    def unit_calibration(self, state: Any) -> tuple[str, float]:
        """(unit, gain): what 1 a.u. of input is on this device."""
        return "a.u.", 1.0

    def summary(self, state: Any) -> list[tuple[str, str]]:
        """(title, text) rows a network's Setup section shows."""
        return []

    def handoff_file(self, result: Any) -> Path | None:
        """The file a person runs for a handed-off block (None: none)."""
        return None

    def handoff_instructions(self, result: Any) -> str | None:
        """What to do with a handed-off block (None: generic text)."""
        return None

    def delivery_unavailable(self, host: Any, options: dict) -> str | None:
        """Why a direct run cannot be delivered through ``host`` now (the
        rig is not connected, or the recording ``options`` ask for is not
        possible); None: it can. Only stimulators that deliver directly
        (``deliver``) are asked; a network prepares by asking."""
        return None

    # Imager ----------------------------------------------------------------------------
    def compact_index(self, index: Any) -> Any:
        """A recording index as kept in a project (default: unchanged)."""
        return index


REGISTRY: PluginRegistry[BaseDeviceAdapter] = PluginRegistry(
    "neuroseq.devices", "neuroseq.devices", BaseDeviceAdapter
)


def devices() -> tuple[BaseDeviceAdapter, ...]:
    return REGISTRY.all()


def device(key: str | None) -> BaseDeviceAdapter | None:
    """The device adapter ``key`` (None: unknown or unavailable)."""
    return REGISTRY.get(key) if key else None


def devices_with_role(role: DeviceRole) -> tuple[BaseDeviceAdapter, ...]:
    return REGISTRY.with_role(role)


def default_device(role: DeviceRole) -> BaseDeviceAdapter | None:
    """The first available device of ``role`` (None: there is none)."""
    found = devices_with_role(role)
    return found[0] if found else None
