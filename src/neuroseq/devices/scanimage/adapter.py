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

    def create_connection(self, parent: Any) -> Any:
        """The app-level connection to the ScanImage engine (Qt)."""
        from neuroseq.devices.scanimage.connection import ScanImageConnection

        return ScanImageConnection(parent)

    def compact_index(self, index: Any) -> Any:
        """A recording index as stored in a project (see recordings.py)."""
        from neuroseq.devices.scanimage.recordings import compact_index

        return compact_index(index)


ADAPTER = ScanImageAdapter()
