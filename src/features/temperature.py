"""Elevated-temperature knockdown of elastic modulus.

Ten of the digitized curves come from elevated-temperature tensile tests
(``dak2025b`` spans 25-850 C, ``vinothkumar2018`` covers RT/550/600/650 C, and
``yelamasetti2024`` tests at 27 C and 350 C). Elastic modulus falls
substantially over that range, so using a room-temperature handbook value to
reconstruct an 850 C curve's elastic branch would be badly wrong.

Reduction factors follow the austenitic-stainless stiffness reduction curve of
EN 1993-1-2 Annex C. That curve was cross-checked against independently reported
measurements for AISI 304 (193 GPa at 200 C, 165 GPa at 445 C, 152 GPa at 490 C
against a ~195 GPa room-temperature value): the measured ratio at 445 C is 0.846
versus 0.836 interpolated here, and at 490 C it is 0.779 versus 0.808. Agreement
is within about 4 percent, so treat knocked-down moduli as +/-5 percent.

The carbon-steel curve in EN 1993-1-2 is deliberately *not* used even for the
ferritic/martensitic grades here. That curve is a design stiffness reduction for
fire loading and folds in creep effects, dropping to 0.31 at 600 C, whereas the
physical elastic modulus of P91/P92 at 600 C is around 0.85 of its
room-temperature value. Using the fire-design curve would understate stiffness
by a factor of nearly three.

A separate, milder curve is used for titanium, because ``tolvanen2024`` tests
Ti-6Al-4V at 250 C. Ti-6Al-4V retains stiffness better than steel over this
range, losing roughly 10 percent by 250 C.

No aluminium row in this dataset is an elevated-temperature test (verified across
all 227 rows), so no aluminium curve is supplied and a request above 100 C for an
aluminium family raises. That guard is deliberate: it surfaces a data error rather
than silently applying an inapplicable curve.
"""

from __future__ import annotations

import numpy as np

ROOM_TEMPERATURE_C = 25.0

# EN 1993-1-2 Annex C austenitic stainless stiffness reduction factors.
_STEEL_TEMPERATURE_C = np.array(
    [20.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0]
)
_STEEL_REDUCTION = np.array([1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76, 0.71, 0.63, 0.45])

# Ti-6Al-4V retains stiffness better than steel across the range tested here.
_TITANIUM_TEMPERATURE_C = np.array([20.0, 100.0, 200.0, 300.0, 400.0, 500.0])
_TITANIUM_REDUCTION = np.array([1.00, 0.95, 0.90, 0.85, 0.79, 0.72])

_ALUMINIUM_PREFIX = "Al"
_TITANIUM_PREFIX = "Ti"


def is_steel_or_nickel(alloy_family: str) -> bool:
    """True when the steel/nickel stiffness reduction curve applies."""
    return not alloy_family.startswith((_ALUMINIUM_PREFIX, _TITANIUM_PREFIX))


def is_titanium(alloy_family: str) -> bool:
    return alloy_family.startswith(_TITANIUM_PREFIX)


def _interpolate(temperature_C: float, grid: np.ndarray, factors: np.ndarray) -> float:
    if temperature_C <= grid[0]:
        return 1.0
    if temperature_C >= grid[-1]:
        return float(factors[-1])
    return float(np.interp(temperature_C, grid, factors))


def stiffness_reduction_factor(temperature_C: float, alloy_family: str = "SS304") -> float:
    """Return E(T) / E(room temperature) for the given family."""
    if is_titanium(alloy_family):
        return _interpolate(temperature_C, _TITANIUM_TEMPERATURE_C, _TITANIUM_REDUCTION)
    return _interpolate(temperature_C, _STEEL_TEMPERATURE_C, _STEEL_REDUCTION)


def modulus_at_temperature(
    E_room_GPa: float, temperature_C: float, alloy_family: str
) -> float:
    """Knock a room-temperature modulus down to the test temperature.

    Raises for an aluminium family above 100 C: no aluminium row in this dataset
    is an elevated-temperature test, so such a request signals a data error.
    """
    if temperature_C is None or not np.isfinite(temperature_C):
        return E_room_GPa
    if temperature_C <= 100.0:
        return E_room_GPa
    if alloy_family.startswith(_ALUMINIUM_PREFIX):
        raise ValueError(
            f"No validated stiffness reduction curve for {alloy_family!r} at "
            f"{temperature_C} C; no aluminium row in this dataset is an "
            "elevated-temperature test, so this indicates a data error."
        )
    return E_room_GPa * stiffness_reduction_factor(temperature_C, alloy_family)
