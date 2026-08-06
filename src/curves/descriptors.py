"""Extract scalar mechanical descriptors from a cleaned stress-strain curve.

Deriving these from the curves is what makes several targets trainable at all:
``fracture_strain_pct`` was missing for 99.1 percent of the dataset and
``fracture_MPa`` for all of it. A value measured from the specimen's own published
curve is a real measurement, not an imputed guess.

Elastic modulus and yield strength are deliberately **not** derived here
----------------------------------------------------------------------

The strain axis of a published weld tensile figure is not specimen strain. Across
every curve in this dataset that carries an ``apparent_E_ratio``, the modulus
implied by the figure's own strain axis sits far below the handbook value for that
alloy -- see `reports/final_report.md`'s limitations section for the current
measured median and maximum, recomputed from `data/curve_descriptors.csv` each
time the report is built rather than restated here as a number that would go
stale again. Three representative rows:

    dak2022_fig23c_vgroove_aw     E_apparent  16.3 GPa vs handbook 192.0  (0.08)
    alzahrani2025_fig11a          E_apparent   6.3 GPa vs handbook  70.0  (0.09)
    dewangan2024_fig10_platea     E_apparent  46.0 GPa vs handbook 113.8  (0.40)

These figures plot crosshead or machine displacement over the grip separation, so
the elastic region is dominated by load-train and fixture compliance rather than by
the specimen. The distortion is confined to that region: total strain remains well
calibrated, with the cleaned fracture strain matching reported elongation to a
median of 11 percent and peak stress matching reported UTS to 0.4 percent.

Consequently the 0.2 percent offset construction is inapplicable to this data.
Applied with handbook moduli it returned yield stresses of 1.6-25 MPa against
reported values of 159-360 MPa -- a median error of 45 percent -- not because the
implementation was wrong but because the input strain axis cannot support it.

Yield strength therefore comes from the source paper, and elastic modulus from the
paper or the temperature-corrected materials reference. ``apparent_E_GPa`` is
recorded as a diagnostic so the discrepancy stays visible in the outputs instead of
being quietly absorbed.

Hollomon K and n are fitted in the figure's own coordinates. They describe the
plastic *shape* of that curve, which is the use they are put to, and the plastic
region is where the compliance distortion is negligible.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import numpy as np

# Offset strain defining the yield point, in percent (ASTM E8). Retained for the
# apparent-modulus diagnostic below, not used to produce a reported yield.
YIELD_OFFSET_PCT = 0.2


@dataclass
class CurveDescriptors:
    """Scalar descriptors of one stress-strain curve.

    Fields carry a suffix-free name when measured from the curve. ``E_GPa`` is the
    reference value passed in, echoed for traceability, not a measurement.
    """

    name: str
    E_GPa: float
    uts_MPa: Optional[float] = None
    uniform_strain_pct: Optional[float] = None
    fracture_MPa: Optional[float] = None
    fracture_strain_pct: Optional[float] = None
    hollomon_K: Optional[float] = None
    hollomon_n: Optional[float] = None
    toughness_MJ_m3: Optional[float] = None
    post_uts_drop_ratio: Optional[float] = None
    apparent_E_GPa: Optional[float] = None
    apparent_E_ratio: Optional[float] = None

    def as_row(self) -> dict:
        return asdict(self)


def elastic_slope_per_pct(E_GPa: float) -> float:
    """Stress rise per 1 percent strain. E in GPa is 10 MPa per percent."""
    return 10.0 * E_GPa


def ultimate_point(strain_pct: np.ndarray, stress_MPa: np.ndarray) -> Tuple[float, float]:
    """Return ``(uts_MPa, uniform_strain_pct)`` at the curve's peak stress."""
    index = int(np.argmax(stress_MPa))
    return float(stress_MPa[index]), float(strain_pct[index])


def fracture_point(strain_pct: np.ndarray, stress_MPa: np.ndarray) -> Tuple[float, float]:
    """Return ``(fracture_MPa, fracture_strain_pct)`` at the curve's last point.

    The cleaning step already cut the post-rupture load drop, so the final retained
    point is the stress carried immediately before separation.
    """
    return float(stress_MPa[-1]), float(strain_pct[-1])


def apparent_modulus(
    strain_pct: np.ndarray,
    stress_MPa: np.ndarray,
    reference_E_GPa: float,
    reference_yield_MPa: Optional[float] = None,
) -> Tuple[Optional[float], Optional[float]]:
    """Modulus implied by the figure's own strain axis, and its ratio to reference.

    Measured as the secant to the point where the curve first reaches the reported
    yield stress -- the same construction used to quantify the compliance
    distortion documented in this module's docstring. Falls back to the secant at
    40 percent of peak stress when no yield value is available.

    Purely diagnostic. It is never substituted for the reference modulus: a slope
    read off a compliance-distorted figure describes the test rig, not the material.
    """
    if strain_pct.size < 3:
        return None, None

    target = (
        float(reference_yield_MPa)
        if reference_yield_MPa is not None and np.isfinite(reference_yield_MPa)
        else 0.4 * float(np.max(stress_MPa))
    )
    reached = np.flatnonzero(stress_MPa >= target)
    if reached.size == 0:
        return None, None

    strain_at_target = float(strain_pct[reached[0]])
    if strain_at_target <= 0:
        return None, None

    apparent = target / (10.0 * strain_at_target)
    ratio = apparent / reference_E_GPa if reference_E_GPa else None
    return float(apparent), (float(ratio) if ratio is not None else None)


def fit_hollomon(
    strain_pct: np.ndarray,
    stress_MPa: np.ndarray,
    E_GPa: float,
) -> Tuple[Optional[float], Optional[float]]:
    """Fit ``sigma = K eps_p**n`` over the rising branch, in log-log space.

    The window stops at the peak: past it the specimen is necking, engineering
    stress falls while plastic strain still rises, and including that region drives
    the exponent negative, which is not strain hardening.

    Plastic strain is taken as total strain minus the elastic part implied by the
    *reference* modulus. Because the figure's elastic strain is compliance-inflated
    this slightly understates the elastic correction, but the correction itself is
    small over the plastic range -- at 30 percent strain an elastic term of 0.15
    percent is a 0.5 percent effect -- so the fitted shape is unaffected in
    practice.
    """
    peak_index = int(np.argmax(stress_MPa))
    if peak_index < 4:
        return None, None

    strain_window = strain_pct[: peak_index + 1]
    stress_window = stress_MPa[: peak_index + 1]
    plastic_strain = strain_window - stress_window / elastic_slope_per_pct(E_GPa)

    usable = plastic_strain > 1e-6
    if usable.sum() < 5:
        return None, None

    log_strain = np.log(plastic_strain[usable] / 100.0)
    log_stress = np.log(np.maximum(stress_window[usable], 1e-9))
    slope, intercept = np.polyfit(log_strain, log_stress, 1)
    if not np.isfinite(slope) or not np.isfinite(intercept):
        return None, None
    return float(np.exp(intercept)), float(slope)


def toughness(strain_pct: np.ndarray, stress_MPa: np.ndarray) -> float:
    """Area under the curve in MJ/m3.

    Stress in MPa integrated over strain as a fraction gives MJ/m3 directly, so the
    percent strain axis is divided by 100.
    """
    return float(np.trapezoid(stress_MPa, strain_pct / 100.0))


def post_uts_drop_ratio(stress_MPa: np.ndarray) -> float:
    """Fracture stress as a fraction of ultimate stress.

    A compact shape descriptor: 1.0 means the trace ends at its peak with no
    softening branch recorded, and lower values mean a longer necking descent.
    """
    peak = float(np.max(stress_MPa))
    if peak <= 0:
        return 0.0
    return float(stress_MPa[-1] / peak)


def describe_curve(
    name: str,
    strain_pct: np.ndarray,
    stress_MPa: np.ndarray,
    E_GPa: float,
    reported_yield_MPa: Optional[float] = None,
) -> CurveDescriptors:
    """Extract every curve-supported scalar descriptor from one cleaned curve."""
    uts, uniform_strain = ultimate_point(strain_pct, stress_MPa)
    fracture_stress, fracture_strain = fracture_point(strain_pct, stress_MPa)
    K, n = fit_hollomon(strain_pct, stress_MPa, E_GPa)
    apparent, ratio = apparent_modulus(strain_pct, stress_MPa, E_GPa, reported_yield_MPa)

    return CurveDescriptors(
        name=name,
        E_GPa=float(E_GPa),
        uts_MPa=uts,
        uniform_strain_pct=uniform_strain,
        fracture_MPa=fracture_stress,
        fracture_strain_pct=fracture_strain,
        hollomon_K=K,
        hollomon_n=n,
        toughness_MJ_m3=toughness(strain_pct, stress_MPa),
        post_uts_drop_ratio=post_uts_drop_ratio(stress_MPa),
        apparent_E_GPa=apparent,
        apparent_E_ratio=ratio,
    )
