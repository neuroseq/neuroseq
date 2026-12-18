"""One package per lab device (SysCon2/HOLO4D stimulation, ScanImage
imaging). Each has ``adapter.py`` with an ``ADAPTER`` (neuroseq.core.devices)
and may have ``gui/`` with a ``DEVICE_GUI``. Nothing outside these packages
names a device; device packages do not import each other."""

#: Bundled devices (subpackage names), in status-bar order.
BUILTIN: tuple[str, ...] = ("syscon2", "scanimage")
