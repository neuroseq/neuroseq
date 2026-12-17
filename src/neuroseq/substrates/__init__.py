"""One package per network substrate (simulator, Python models, external devices,
biological networks, recordings). Each implements the interface in
``neuroseq.core``. Substrate packages never import each other.

Adding a substrate means adding a package here (``adapter.py`` with an
``ADAPTER``, optionally ``gui/`` with a ``SUBSTRATE_GUI``) and listing it in
``BUILTIN``. External repositories declare adapters in the
``neuroseq.substrates`` entry-point group. Local checkouts under ``private/``
use that same contract without needing an editable install."""

#: Bundled substrates (subpackage names), in menu order.
BUILTIN: tuple[str, ...] = (
    "python_model",
    "bss2",
    "biological_network",
    "recorded",
    "template",
)
