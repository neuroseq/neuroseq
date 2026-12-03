"""ScanImage as a device plugin: the IMAGER of slice networks.

Records the field of view (two-photon calcium imaging) through a MATLAB
engine worker (connection.py, engine_worker.py), names and indexes its
recordings (files.py, recordings.py) and extracts ΔF/F traces from them
(traces.py). Qt-free here; the controls are in gui/.
"""

from __future__ import annotations

from typing import Any

from neuroseq.core.devices import DeviceRole

KEY = "scanimage"


class ScanImageAdapter:
    key = KEY
    display_name = "ScanImage (imaging)"
    short_name = "ScanImage"
    version = "1"
    roles = frozenset({DeviceRole.IMAGER})

    def load_settings(self, stored: Any, config: Any) -> dict:
        """``python_path`` (the MATLAB engine's Python) and
        ``recording_directory``; config files written before the settings
        moved per plugin kept them as top-level keys."""
        values = dict(stored) if isinstance(stored, dict) else {}
        for name, legacy in (
            ("python_path", "scanimage_python_path"),
            ("recording_directory", "scanimage_recording_directory"),
        ):
            if name not in values and config.get(legacy):
                values[name] = str(config[legacy])
        return values

    def create_connection(self, parent: Any) -> Any:
        """The app-level connection to the ScanImage engine (Qt)."""
        from neuroseq.devices.scanimage.connection import ScanImageConnection

        return ScanImageConnection(parent)

    def compact_index(self, index: Any) -> Any:
        """A recording index as stored in a project (see recordings.py)."""
        from neuroseq.devices.scanimage.recordings import compact_index

        return compact_index(index)


ADAPTER = ScanImageAdapter()
