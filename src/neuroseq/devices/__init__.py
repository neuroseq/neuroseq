"""Device adapters are supplied by optional plugin packages.

Each exports an adapter through the ``neuroseq.devices`` entry-point group
and may provide ``gui/`` with a ``DEVICE_GUI``. Local repositories under
``substrates/private`` use the same discovery contract as installed packages.
"""

#: Bundled devices (subpackage names), in status-bar order.
BUILTIN: tuple[str, ...] = ()
