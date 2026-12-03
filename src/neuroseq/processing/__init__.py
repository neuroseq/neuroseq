"""One package per data processing tool (Cellpose segmentation, Suite2p
trace extraction). Each has ``adapter.py`` with an ``ADAPTER``
(neuroseq.core.processing) and may have ``gui/`` with a ``PROCESSING_GUI``.
Nothing outside these packages names a tool."""

#: Bundled tools (subpackage names), in menu order.
BUILTIN: tuple[str, ...] = ("cellpose", "suite2p")
