"""SysCon2/HOLO4D as a device plugin: the STIMULATOR of biological networks.

Turns stimulation blocks into SysCon2 holographic sequences (exporter.py,
export_service.py, power_lut.py), delivers them through the SysCon2
client (client.py, protocol.py, connection_manager.py,
stimulation_host.py) and reads SysCon2 sequences back (importer.py).
Qt-free here; the panel and dialogs are in gui/.
"""

from __future__ import annotations

from typing import Any

from neuroseq.core.devices import BaseDeviceAdapter
from neuroseq.core.devices import DeviceRole

KEY = "syscon2"


class SysCon2Adapter(BaseDeviceAdapter):
    key = KEY
    display_name = "SysCon2 (HOLO4D)"
    short_name = "SysCon2"
    version = "1"
    roles = frozenset({DeviceRole.STIMULATOR})
    #: Input arrays it delivers must use this sample timestep (its TTL quantum).
    sample_dt_s = 0.0005208125
    #: Pulses are at least one spiral period (holographic spiral scan).
    min_pulse_s = 0.0166

    def load_settings(self, stored: Any, config: Any) -> dict:
        """``export_directory``: the default folder of exported sequences;
        older config files kept it as "syscon_export_directory"."""
        values = dict(stored) if isinstance(stored, dict) else {}
        if "export_directory" not in values and config.get("syscon_export_directory"):
            values["export_directory"] = str(config["syscon_export_directory"])
        return values

    # What SysCon2 keeps in a network state (plugin_settings["syscon2"]) ------
    def state_from_metadata(self, metadata: dict) -> Any:
        from neuroseq.devices.syscon2.biological_network_settings import (
            SysCon2BiologicalNetworkSettings,
        )

        settings = SysCon2BiologicalNetworkSettings.from_metadata(metadata)
        return None if settings.is_empty() else settings

    def state_metadata_keys(self) -> tuple[str, ...]:
        """The network-state keys this device owns (kept for it while it is
        missing, see BiologicalNetworkState.unclaimed_metadata)."""
        return ("power_luts", "syscon_export_settings", "syscon2_export_template_text")

    def state_to_metadata(self, settings: Any) -> dict:
        return settings.to_metadata() if settings is not None else {}

    # STIMULATOR ------------------------------------------------------------
    def check_block(self, state: Any, request: Any, stim: Any) -> tuple[Any, Any]:
        """(block or None, CompileReport) of one input array's window."""
        from neuroseq.devices.syscon2.stimulator import check_block

        return check_block(state, request, stim)

    def write_block(self, state: Any, block: Any, network_name: str, name: str) -> Any:
        """Write a checked block for ``network_name``; returns what deliver()
        and handoff_file() take."""
        from neuroseq.devices.syscon2.stimulator import run_folder
        from neuroseq.devices.syscon2.stimulator import write_block

        return write_block(state, block, run_folder(state, network_name), name)

    def unit_calibration(self, state: Any) -> tuple[str, float]:
        """(unit, gain): 1 a.u. = the export settings' target power."""
        from neuroseq.devices.syscon2.biological_network_settings import settings_of
        from neuroseq.devices.syscon2.stimulator import POWER_UNIT
        from neuroseq.devices.syscon2.stimulator import target_power_mw

        return POWER_UNIT, target_power_mw(settings_of(state).export_settings)

    def summary(self, state: Any) -> list[tuple[str, str]]:
        """(title, text) rows a network's Setup section shows about SysCon2."""
        from neuroseq.devices.syscon2.biological_network_settings import settings_of
        from neuroseq.devices.syscon2.stimulator import EXPORT_FOLDER

        settings = settings_of(state)
        export = settings.export_settings
        luts = [
            f"{wavelength} nm" + (f" ({lut.description})" if lut.description else "")
            for wavelength, lut in sorted(settings.power_luts.items())
        ]
        return [
            (
                "Target power",
                f"{export.target_power_mw:g} mW" if export is not None else "defaults",
            ),
            ("Power LUTs", ", ".join(luts) or "none"),
            ("Template", "imported" if settings.template_text else "default"),
            (
                "Export folder",
                state.device_folders.get(EXPORT_FOLDER, "") or "not chosen yet",
            ),
        ]

    def handoff_file(self, result: Any) -> Any:
        """The file a person runs for a handed-off block."""
        return result.seq_path

    def handoff_instructions(self, result: Any) -> str:
        return (
            f"{result.seq_path.name} written to {result.seq_path.parent}. Run it "
            "in SysCon2, record it, then import the recording and attach it to "
            "this run."
        )

    def delivery_unavailable(self, host: Any, options: dict) -> str | None:
        """The rig for direct runs: SysCon2 connected and, when the block is
        recorded, the acquisition (ScanImage) ready."""
        return host.delivery_unavailable(recording=bool(options.get("record")))

    def deliver(
        self, host: Any, block: Any, result: Any, options: dict, owner: object
    ) -> bool:
        """Deliver a written block through the workspace's SysCon2 host,
        recording it as ``options`` ask; False when SysCon2 refused it."""
        from neuroseq.block_recording import BlockRecording

        recording = (
            BlockRecording(
                label=block.label,
                stim_block=block.stim,
                tail_s=float(options["tail_s"]),
                spike_threshold=float(options["spike_threshold"]),
                remove_artefact=bool(options["remove_artefact"]),
                extraction=str(options["extraction"]),
                store_data=False,
            )
            if options["record"]
            else None
        )
        return bool(
            host.deliver_exported(
                result,
                block.duration_s,
                owner=owner,
                recording=recording,
                settings=block.settings,
            )
        )


ADAPTER = SysCon2Adapter()
