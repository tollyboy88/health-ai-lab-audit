"""
Utility: map raw lab names to canonical names and apply unit conversions.
"""
from app.utils.constants import LAB_NAME_MAP, UNIT_CONVERSIONS


def map_lab_name(raw_name: str) -> str | None:
    """
    Map a raw lab description to a canonical name.
    Returns None if the lab is not in our target set.
    """
    return LAB_NAME_MAP.get(raw_name)


def convert_units(canonical_name: str, value: float, unit: str) -> float:
    """
    Convert a lab value to standard units.
    Returns the value unchanged if no conversion is defined.
    """
    conversions = UNIT_CONVERSIONS.get(canonical_name, {})
    factor = conversions.get(unit, conversions.get(unit.strip(), None))
    if factor is not None:
        return value * factor
    return value
