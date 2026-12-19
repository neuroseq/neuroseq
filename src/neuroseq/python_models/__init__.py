"""Simulators bundled with the Python-model substrate.

A Python-model network names its simulator by a source string: a path to a
``.py`` file (a project's own model) or ``neuroseq:<module>``, one of the
modules here (see ``neuroseq.substrates.python_model.loading``). A module
provides ``get_simulator()`` returning an ordinary object with a
``simulate()`` method, or just a ``simulate()`` function. No simulator base
class is required. Saved projects keep these names, so a module here
is only renamed or removed with a migration.

They are examples to read and copy, used by the example projects (Sinus
offset, PyNN demo, simulator as a Python model); like those, they may use a
substrate's own library (e.g. simulator).
"""
