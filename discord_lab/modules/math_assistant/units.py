"""Deterministic unit conversions across scientific and everyday dimensions."""

from __future__ import annotations

from dataclasses import dataclass

from discord_lab.modules.math_assistant.parser import MathInputError


@dataclass(frozen=True, slots=True)
class UnitConversionResult:
    """Result of a deterministic unit conversion."""

    input_value: float
    from_unit: str
    to_unit: str
    output_value: float
    category: str
    formula: str


# Maps (category, canonical_unit) -> multiplier to the category's base unit.
_LINEAR_UNITS: dict[str, dict[str, float]] = {
    "length": {
        "mm": 1e-3,
        "cm": 1e-2,
        "m": 1.0,
        "km": 1_000.0,
        "in": 0.0254,
        "ft": 0.3048,
        "yd": 0.9144,
        "mi": 1609.344,
        "nmi": 1852.0,
    },
    "mass": {
        "mg": 1e-6,
        "g": 1e-3,
        "kg": 1.0,
        "t": 1_000.0,
        "oz": 0.028349523125,
        "lb": 0.45359237,
    },
    "time": {
        "ms": 1e-3,
        "s": 1.0,
        "min": 60.0,
        "h": 3600.0,
        "day": 86400.0,
        "week": 604800.0,
    },
    "speed": {
        "m/s": 1.0,
        "km/h": 1.0 / 3.6,
        "mph": 0.44704,
        "knot": 1852.0 / 3600.0,
    },
    "area": {
        "m2": 1.0,
        "cm2": 1e-4,
        "km2": 1e6,
        "ft2": 0.09290304,
        "acre": 4046.8564224,
        "hectare": 10_000.0,
    },
    "volume": {
        "ml": 1e-3,
        "l": 1.0,
        "m3": 1_000.0,
        "cup": 0.2365882365,
        "gal": 3.785411784,
    },
    "data": {
        "b": 1.0,
        "kb": 1_000.0,
        "mb": 1_000_000.0,
        "gb": 1_000_000_000.0,
        "tb": 1_000_000_000_000.0,
        "kib": 1024.0,
        "mib": 1024.0**2,
        "gib": 1024.0**3,
        "tib": 1024.0**4,
    },
    "angle": {
        "rad": 1.0,
        "deg": 3.141592653589793 / 180.0,
    },
    "energy": {
        "j": 1.0,
        "kj": 1_000.0,
        "cal": 4.184,
        "kcal": 4184.0,
        "wh": 3600.0,
        "kwh": 3_600_000.0,
    },
}

_ALIASES: dict[str, str] = {
    "millimeter": "mm", "millimeters": "mm", "centimeter": "cm", "centimeters": "cm",
    "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "kilometer": "km", "kilometers": "km", "inch": "in", "inches": "in",
    "foot": "ft", "feet": "ft", "yard": "yd", "yards": "yd",
    "mile": "mi", "miles": "mi", "nautical_mile": "nmi",
    "milligram": "mg", "gram": "g", "grams": "g", "kilogram": "kg", "kilograms": "kg",
    "tonne": "t", "tonnes": "t", "ounce": "oz", "ounces": "oz", "pound": "lb", "pounds": "lb", "lbs": "lb",
    "millisecond": "ms", "second": "s", "seconds": "s", "sec": "s",
    "minute": "min", "minutes": "min", "hr": "h", "hour": "h", "hours": "h",
    "days": "day", "weeks": "week",
    "mps": "m/s", "kph": "km/h", "kmh": "km/h", "knots": "knot",
    "m^2": "m2", "sqm": "m2", "km^2": "km2", "ft^2": "ft2", "sqft": "ft2", "acres": "acre", "hectares": "hectare",
    "liter": "l", "liters": "l", "litre": "l", "litres": "l", "milliliter": "ml", "m^3": "m3",
    "gallon": "gal", "gallons": "gal", "cups": "cup",
    "byte": "b", "bytes": "b",
    "degree": "deg", "degrees": "deg", "radian": "rad", "radians": "rad",
    "joule": "j", "joules": "j", "kilojoule": "kj", "calorie": "cal", "kilocalorie": "kcal",
    "celsius": "c", "degc": "c", "fahrenheit": "f", "degf": "f", "kelvin": "k",
}

_TEMPERATURE_UNITS = {"c", "f", "k"}


def _canonicalize(unit: str) -> str:
    cleaned = unit.strip().lower().replace("°", "")
    return _ALIASES.get(cleaned, cleaned)


def _find_category(unit: str) -> str | None:
    if unit in _TEMPERATURE_UNITS:
        return "temperature"
    for category, mapping in _LINEAR_UNITS.items():
        if unit in mapping:
            return category
    return None


def convert_units(value: float, from_unit: str, to_unit: str) -> UnitConversionResult:
    """Convert a numeric value deterministically between compatible units."""
    src = _canonicalize(from_unit)
    dst = _canonicalize(to_unit)
    src_cat = _find_category(src)
    dst_cat = _find_category(dst)

    if src_cat is None:
        raise MathInputError(f"Unsupported unit: {from_unit!r}.")
    if dst_cat is None:
        raise MathInputError(f"Unsupported unit: {to_unit!r}.")
    if src_cat != dst_cat:
        raise MathInputError(
            f"Cannot convert between incompatible categories: '{src}' ({src_cat}) and '{dst}' ({dst_cat})."
        )

    if src_cat == "temperature":
        out, formula = _convert_temperature(value, src, dst)
        return UnitConversionResult(value, src, dst, out, "temperature", formula)

    table = _LINEAR_UNITS[src_cat]
    factor = table[src] / table[dst]
    out = value * factor
    formula = f"{value:g} {src} × ({table[src]:g} / {table[dst]:g}) = {out:.8g} {dst}"
    return UnitConversionResult(value, src, dst, out, src_cat, formula)


def _convert_temperature(value: float, src: str, dst: str) -> tuple[float, str]:
    if src == dst:
        return value, f"{value:g} °{src.upper()} = {value:g} °{dst.upper()}"

    if src == "c":
        celsius = value
    elif src == "f":
        celsius = (value - 32.0) * 5.0 / 9.0
    else:
        celsius = value - 273.15

    if dst == "c":
        out = celsius
    elif dst == "f":
        out = celsius * 9.0 / 5.0 + 32.0
    else:
        out = celsius + 273.15

    formula = f"Converted {value:g} {src.upper()} -> {celsius:.6g} C -> {out:.6g} {dst.upper()}"
    return out, formula
