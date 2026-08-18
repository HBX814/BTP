"""Where the inverse search is allowed to go, derived from the data.

Bounds are computed per alloy family rather than written down, because the forward
model is a tree ensemble: outside the region it was trained on it does not
extrapolate, it flattens. A recipe found out there is not so much wrong as arbitrary,
so where that region ends has to be a measured fact, not a constant someone typed.

Two ranges per parameter, and the difference matters:

* ``envelope`` -- exactly what that family was observed to use. Leaving it is what
  ``envelope_distance`` charges for, and it is one of the search's three objectives.
* ``bounds``   -- the envelope widened by ``ENVELOPE_WIDENING`` and clipped to
  ``GLOBAL_LIMITS``. This is the box the optimiser samples in.

The search may therefore step outside what any paper did, but never silently: the
excursion shows up as a non-zero objective and as ``in_envelope = False`` on the
recipe.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

"""The parameters the optimiser is free to move.

Five, not the nine in the reference architecture's input block. Heat input is derived
from three of these and so cannot be searched independently; bevel angle and repair
condition moved the forward model by 0.4 and 0.0 MPa respectively and are fixed
context; HAZ width has 16 rows and is not determinable at all. The evidence for each
exclusion is measured in ``src.inverse.identifiability``.
"""
SEARCHED_PARAMETERS = [
    "current_A",
    "voltage_V",
    "travel_speed_mm_min",
    "root_gap_mm",
    "n_passes",
]

"""Quantities that are not searched but are still judged against what was observed.

Heat input is derived from three searched parameters, so it cannot be a decision
variable -- but it very much needs an envelope. The search minimises it as one of its
three objectives, and with nothing holding the floor that objective drives straight to
the lowest-energy corner: every recipe came back at 0.06-0.09 kJ/mm on 6 mm plate,
which is not an efficient weld but a lack-of-fusion defect. Charging for leaving the
range real welds in the corpus used is what keeps the recommendation a weld.
"""
ENVELOPE_ONLY_PARAMETERS = ["heat_input_kJ_mm"]

"""Hard limits, outside which the result would not be a TIG weld regardless of what
the model predicts. The data-derived bounds are clipped to these, so a family whose
observed range sits near an edge cannot be widened through it."""
GLOBAL_LIMITS = {
    "current_A": (20.0, 550.0),
    "voltage_V": (8.0, 40.0),
    "travel_speed_mm_min": (30.0, 700.0),
    "root_gap_mm": (0.0, 12.0),
    "n_passes": (1.0, 8.0),
    "heat_input_kJ_mm": (0.02, 6.0),
}

# How far outside the observed envelope the optimiser may sample, as a fraction of
# the envelope's own span. Enough to interpolate between observed recipes and probe
# just past them; not enough to leave the region the forward model has seen.
ENVELOPE_WIDENING = 0.15

INTEGER_PARAMETERS = {"n_passes"}


@dataclass
class SearchSpace:
    """The box the optimiser samples in, plus the envelope it is judged against."""

    alloy_family: str
    bounds: dict[str, tuple[float, float]]
    envelope: dict[str, tuple[float, float]]
    fillers: list[str]
    n_family_rows: int
    fallbacks: list[str] = field(default_factory=list)
    # Half-width added to each side of the envelope before charging for leaving it.
    # Zero wherever the family was observed at more than one setting.
    tolerance: dict[str, float] = field(default_factory=dict)
    # Parameters the family only ever used one value of, so the envelope is a point.
    single_valued: list[str] = field(default_factory=list)

    def envelope_band(self, name: str) -> tuple[float, float]:
        """The envelope as something a continuous search can actually land inside.

        A family observed at exactly one root gap has a zero-width envelope, and the
        probability of a real-valued optimiser hitting that value is zero -- so every
        recipe was reported as an extrapolation, for a parameter where the corpus
        holds no evidence about acceptable spread at all. One observation says where
        the family was welded; it says nothing about how far from there is still
        reasonable, and charging for that non-evidence marked every recommendation
        untrustworthy on the strength of it.
        """
        low, high = self.envelope[name]
        margin = self.tolerance.get(name, 0.0)
        return low - margin, high + margin


def _observed_range(values: pd.Series) -> tuple[float, float] | None:
    clean = values.dropna()
    if clean.empty:
        return None
    return float(clean.min()), float(clean.max())


def build_search_space(
    frame: pd.DataFrame,
    alloy_family: str,
    widening: float = ENVELOPE_WIDENING,
) -> SearchSpace:
    """Bounds, envelope and filler choices for one alloy family.

    Falls back to the whole dataset's range for any parameter the family never
    reports, and records that in ``fallbacks`` so the caller can say so rather than
    presenting a borrowed range as the family's own.
    """
    family_rows = frame[frame["alloy_family"] == alloy_family]

    bounds: dict[str, tuple[float, float]] = {}
    envelope: dict[str, tuple[float, float]] = {}
    tolerance: dict[str, float] = {}
    fallbacks: list[str] = []
    single_valued: list[str] = []

    for name in SEARCHED_PARAMETERS:
        limit_low, limit_high = GLOBAL_LIMITS[name]
        global_range = _observed_range(frame[name]) or (limit_low, limit_high)

        family_range = _observed_range(family_rows[name]) if len(family_rows) else None
        if family_range is None:
            family_range = global_range
            fallbacks.append(name)

        low, high = family_range
        # A family that used one value everywhere has a zero-span envelope, which
        # would widen to nothing and leave the optimiser a single point to search.
        # The dataset-wide span stands in as the scale in that case, and the same
        # margin becomes the envelope's tolerance -- see ``SearchSpace.envelope_band``
        # for why a point envelope must not be charged for as if it were evidence.
        span = high - low
        if span <= 0:
            span = max(global_range[1] - global_range[0], abs(high), 1.0)
            tolerance[name] = widening * span
            single_valued.append(name)
        else:
            tolerance[name] = 0.0

        widened_low = max(low - widening * span, limit_low)
        widened_high = min(high + widening * span, limit_high)
        if widened_high <= widened_low:
            widened_low, widened_high = limit_low, limit_high

        if name in INTEGER_PARAMETERS:
            widened_low = float(int(round(widened_low)))
            widened_high = float(int(round(widened_high)))
            if widened_high <= widened_low:
                widened_high = widened_low + 1.0

        envelope[name] = (low, high)
        bounds[name] = (widened_low, widened_high)

    # Envelope but no bounds: these are derived quantities, judged against what the
    # corpus did without being decision variables in their own right.
    for name in ENVELOPE_ONLY_PARAMETERS:
        limit_low, limit_high = GLOBAL_LIMITS[name]
        global_range = _observed_range(frame[name]) or (limit_low, limit_high)
        family_range = _observed_range(family_rows[name]) if len(family_rows) else None
        if family_range is None:
            family_range = global_range
            fallbacks.append(name)
        low, high = family_range
        if high - low <= 0:
            span = max(global_range[1] - global_range[0], abs(high), 1.0)
            tolerance[name] = widening * span
            single_valued.append(name)
        else:
            tolerance[name] = 0.0
        envelope[name] = (low, high)

    fillers = sorted(family_rows["filler"].dropna().astype(str).unique().tolist())
    if not fillers:
        fillers = sorted(frame["filler"].dropna().astype(str).unique().tolist())

    return SearchSpace(
        alloy_family=alloy_family,
        bounds=bounds,
        envelope=envelope,
        fillers=fillers,
        n_family_rows=int(len(family_rows)),
        fallbacks=fallbacks,
        tolerance=tolerance,
        single_valued=single_valued,
    )


def envelope_distance(space: SearchSpace, values: dict) -> float:
    """How far outside the observed envelope a candidate sits. Zero inside.

    Each parameter's excursion is divided by that parameter's own envelope span
    before averaging, so a 20 A step out and a 0.5 mm step out are comparable and no
    single parameter dominates by virtue of its units.
    """
    total = 0.0
    scored = 0
    for name in SEARCHED_PARAMETERS + ENVELOPE_ONLY_PARAMETERS:
        value = values.get(name)
        if value is None or name not in space.envelope:
            continue
        scored += 1
        low, high = space.envelope_band(name)
        span = high - low
        if span <= 0:
            limit_low, limit_high = GLOBAL_LIMITS[name]
            span = limit_high - limit_low
        if value < low:
            total += (low - value) / span
        elif value > high:
            total += (value - high) / span
    return float(total / scored) if scored else 0.0
