"""What SysCon2 keeps per biological network: its export settings, the laser
power look-up tables and the imported HOLO4D template (Qt-free).

Stored in the network state's ``plugin_settings["syscon2"]``; the biological
network substrate never looks inside. Archives keep the historical top-level keys
(power_luts, syscon_export_settings, syscon2_export_template_text).
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from typing import Any

from neuroseq.core.substrates import imaging_ops
from neuroseq.devices.syscon2.power_lut import PowerLut

KIND = "syscon2"


@dataclass
class SysCon2BiologicalNetworkSettings:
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
    def from_metadata(
        cls, metadata: dict[str, Any]
    ) -> SysCon2BiologicalNetworkSettings:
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


def settings_of(state: Any) -> SysCon2BiologicalNetworkSettings:
    """SysCon2's settings in a network state (``state`` may also be a project:
    its current biological network's state), created on first use."""
    if not hasattr(state, "plugin_settings"):  # a project
        state = imaging_ops().biological_network_state(state)
    found = state.plugin_settings.get(KIND)
    if found is None:
        found = state.plugin_settings[KIND] = SysCon2BiologicalNetworkSettings()
    return found


def set_export_settings(project: Any, settings: Any) -> None:
    """Store the holographic export options the SysCon2 panel and routines
    use (on the project's current biological network)."""
    if settings == settings_of(project).export_settings:
        return
    settings_of(project).export_settings = settings
    project.mark_dirty()


def set_power_lut(project: Any, wavelength_nm: int, lut: PowerLut) -> None:
    """Store the power LUT used for ``wavelength_nm`` exports."""
    settings_of(project).power_luts[int(wavelength_nm)] = lut
    project.mark_dirty()


def set_template_text(project: Any, text: str | None) -> None:
    """Store the .seq header template SysCon2 exports start from."""
    if text == settings_of(project).template_text:
        return
    settings_of(project).template_text = text
    project.mark_dirty()
