import logging
import re
from typing import Any

import brian2 as b2
import brian2.numpy_ as np

# these import * statements are needed so that we can do eval("<brian2 Quantity expression as python code>"):
from brian2 import *  # noqa: F403
from brian2.units.allunits import *  # noqa: F403

_UNIT_SYMBOL_ALIASES = {
    "A": "amp",
    "C": "coulomb",
    "F": "farad",
    "H": "henry",
    "J": "joule",
    "N": "newton",
    "Pa": "pascal",
    "S": "siemens",
    "T": "tesla",
    "V": "volt",
    "W": "watt",
    "s": "second",
}
_UNIT_ALIAS_PATTERNS = [
    (
        re.compile(rf"(?<![A-Za-z_]){re.escape(alias)}(?![A-Za-z_])"),
        replacement,
    )
    for alias, replacement in sorted(
        _UNIT_SYMBOL_ALIASES.items(), key=lambda item: len(item[0]), reverse=True
    )
]


def _normalize_unit_str(unit_str: str) -> str:
    normalized_unit_str = unit_str.strip()
    for pattern, replacement in _UNIT_ALIAS_PATTERNS:
        normalized_unit_str = pattern.sub(replacement, normalized_unit_str)
    return normalized_unit_str


def quantity_to_value_unit_str(
    quantity: b2.Quantity,
) -> tuple[int | float | np.ndarray, str]:
    # note: there is no way to get the exact original units back from a Quantity, since
    # e.g., 1000*Hz and 1*kHz are equivalent and both will be converted to 1 kilohertz internally,
    # but we can guarantee that the returned string can be eval'ed back to the same Quantity

    # get values without units
    value = b2.asarray(quantity)
    if value.shape == ():
        value = value.item()

    # get units as a string that can be eval'ed back to a Quantity
    units = b2.Quantity(1, dim=quantity.dim).in_best_unit(python_code=True)

    return value, units


def value_unit_str_to_quantity(
    value: int | float | np.ndarray, unit_str: str
) -> b2.Quantity:
    return eval(_normalize_unit_str(unit_str)) * value


def str_to_quantity(string: str) -> b2.Quantity | int | float | str:
    try:
        quantity = eval(string)
    except Exception:
        logging.warning(
            f"Could not parse '{string}' as b2.Quantity, returning original string"
        )
        return string

    if isinstance(quantity, b2.Quantity):
        return quantity
    # Plain numeric literals (e.g. a neuron count or a connection probability)
    # eval to int/float. Preserve them as numbers rather than falling back to
    # the raw string, so integer-valued fields such as ``neuronnumber`` keep
    # their type when edited through the model editor. ``bool`` is excluded
    # (it is an ``int`` subclass) so "True"/"False" dropdown values stay strings.
    if isinstance(quantity, (int, float)) and not isinstance(quantity, bool):
        return quantity

    logging.warning(
        f"'{string}' parsed to type {type(quantity)}, not b2.Quantity, returning original string"
    )
    return string


def display_units(quantity: b2.Quantity) -> str:
    # Handle the case where quantity might not be a proper Brian2 Quantity
    if not isinstance(quantity, b2.Quantity):
        # If it's a plain number or array (dimensionless), return empty string
        return ""

    try:
        unit_str = b2.Quantity(1, dim=quantity.dim).in_best_unit(python_code=False)
        if unit_str[0:3] == "1. ":
            unit_str = unit_str[3:]  # remove leading "1. " for dimensionless units
        return unit_str
    except (AttributeError, TypeError):
        # If we can't get dimensions, assume dimensionless
        return ""


def _encode_quantity(quantity: b2.Quantity, save_array: Any) -> dict:
    value, unit = quantity_to_value_unit_str(quantity)
    if isinstance(value, np.ndarray):
        value = save_array("quantity_array", value)
    return {"value": value, "unit": unit}


def _decode_quantity(dct: dict, load_array: Any) -> Any:
    value = dct["value"]
    if isinstance(value, str):
        value = load_array(value)
    return value_unit_str_to_quantity(value, dct["unit"])


def _register_archive_codec() -> None:
    from neuroseq.io import register_json_codec

    register_json_codec("!Quantity", b2.Quantity, _encode_quantity, _decode_quantity)


_register_archive_codec()
