"""Shared type aliases for Python simulators.

Simulators are ordinary objects exposing ``simulate()`` or standalone
functions; PythonModelNetwork adapts them to the common network lifecycle.
"""

from __future__ import annotations

from collections.abc import Callable

ParamValue = int | float | bool | str
FlatParams = dict[str, ParamValue]
SchemaValue = ParamValue | str
Schema = dict[str, dict[str, SchemaValue]]
ProgressCallback = Callable[[float], None]
"""Called periodically by `simulate` with the completion fraction in [0, 1]."""
