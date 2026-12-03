"""What SysCon2 keeps per slice network: its export settings, the laser
power look-up tables and the imported HOLO4D template (Qt-free).

Stored in the slice state's ``device_settings["syscon2"]``; the slice
substrate never looks inside. Archives keep the historical top-level keys
(power_luts, syscon_export_settings, syscon2_export_template_text).
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from typing import Any

from neuroseq.devices.syscon2.power_lut import PowerLut

KEY = "syscon2"


@dataclass
class SysCon2SliceSettings:
    export_settings: Any = None  # SysconExportSettings | None
    #: Wavelength (nm) -> power look-up table.
    power_luts: dict[int, PowerLut] = field(default_factory=dict)
    template_text: str | None = None

    def is_empty(self) -> bool:
        return (
            self.export_settings is None
            and not self.power_luts
            and self.template_text is None
        )

    def to_metadata(self) -> dict[str, Any]:
        from neuroseq.devices.syscon2.export_service import export_settings_to_dict

        metadata: dict[str, Any] = {}
        if self.power_luts:
            metadata["power_luts"] = {
                str(wavelength_nm): lut.to_serializable()
                for wavelength_nm, lut in self.power_luts.items()
            }
        if self.export_settings is not None:
            metadata["syscon_export_settings"] = export_settings_to_dict(
                self.export_settings
            )
        if self.template_text is not None:
            metadata["syscon2_export_template_text"] = self.template_text
        return metadata

    @classmethod
    def from_metadata(cls, metadata: dict[str, Any]) -> SysCon2SliceSettings:
        from neuroseq.devices.syscon2.export_service import export_settings_from_dict

        settings = cls()
        settings.power_luts = {
            int(wavelength): PowerLut.from_serializable(payload)
            for wavelength, payload in metadata.get("power_luts", {}).items()
        }
        if "syscon_export_settings" in metadata:
            settings.export_settings = export_settings_from_dict(
                metadata["syscon_export_settings"]
            )
        settings.template_text = metadata.get("syscon2_export_template_text")
        return settings


def settings_of(state: Any) -> SysCon2SliceSettings:
    """SysCon2's settings in a slice state (``state`` may also be a project:
    its current slice network's state), created on first use."""
    if hasattr(state, "slice_state"):
        state = state.slice_state()
    found = state.device_settings.get(KEY)
    if found is None:
        found = state.device_settings[KEY] = SysCon2SliceSettings()
    return found
