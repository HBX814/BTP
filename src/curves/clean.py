"""Condition raw digitized stress-strain curves into a modelable form.

Each raw curve in ``data/digitized_curves/`` is the output of colour-segmentation
tracing of a published figure. Tracing introduces defects that make the raw
points unusable for modeling: mixed unit conventions, pixel noise, the trace
running along an axis after specimen rupture, and -- most consequentially --
curves whose elastic branch was never captured because the near-vertical initial
region occupies too few pixel columns.

This module repairs those defects in a fixed order, recording every action taken
on every curve so that reconstructed regions are never mistaken for measured
data.

Pipeline order matters:

1. unify conventions           -- everything becomes engineering strain % / MPa
2. repair domain               -- drop negative strain, sort, dedupe, anchor origin
3. strip axis tail             -- remove the flat run the tracer leaves on an axis
4. truncate rupture plunge     -- cut the final near-vertical load drop
5. despike                     -- remove pixel outliers against a robust local fit
6. rebuild elastic branch      -- only when the trace begins inside the plastic region
7. resample                    -- smooth, uniform, fixed-length output grid

Step 4 must precede step 6 because the rupture plunge would otherwise corrupt the
hardening fit used to back-extrapolate the elastic branch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import median_filter
from scipy.signal import savgol_filter
from statsmodels.nonparametric.smoothers_lowess import lowess

from src.curves.conventions import to_engineering_pct

# Number of points in every cleaned curve. Fixed so that curves can be stacked
# into a matrix for functional PCA.
GRID_POINTS = 200

# Fraction of the output grid reserved for the elastic region and yield knee.
#
# A uniform grid cannot represent these curves. Strain to fracture ranges from
# 3.5 to 49 percent while the elastic branch ends between 0.05 and 0.32 percent
# strain, so a uniform 200-point grid over 0-36 percent has 0.18 percent spacing
# and squeezes the entire elastic leg into roughly one interval. Elastic modulus
# and 0.2 percent offset yield cannot be recovered from that.
#
# The grid is therefore built in normalized strain xi = eps / eps_f, with points
# concentrated near the origin. The elastic segment covers xi <= 0.06; the
# largest observed knee sits at xi = 0.025 (dewangan2024_fig10_platea and
# ji2023_fig11c), so 0.06 leaves better than 2x headroom for predicted curves of
# lower ductility.
ELASTIC_GRID_FRACTION = 0.06
ELASTIC_GRID_POINTS = 60

# Grid points at each boundary restored from an unbiased reference rather than
# from LOWESS, which is biased wherever its window becomes one-sided.
ENDPOINT_BLEND_POINTS = 12


def normalized_grid(
    n_points: int = GRID_POINTS,
    elastic_fraction: float = ELASTIC_GRID_FRACTION,
    elastic_points: int = ELASTIC_GRID_POINTS,
) -> np.ndarray:
    """Return the common normalized-strain grid, dense near the origin.

    Two uniform segments rather than a power law, so the resolution in each
    region is explicit and checkable instead of implied by an exponent.
    """
    elastic_points = min(elastic_points, n_points - 2)
    elastic = np.linspace(0.0, elastic_fraction, elastic_points, endpoint=False)
    plastic = np.linspace(elastic_fraction, 1.0, n_points - elastic_points)
    return np.concatenate([elastic, plastic])


NORMALIZED_GRID = normalized_grid()

# A trace beginning above this fraction of the curve's peak stress cannot
# contain a usable elastic branch.
ELASTIC_MISSING_STRESS_FRACTION = 0.30

# Post-peak descent steeper than this multiple of the median post-peak descent
# rate is the specimen rupturing, not part of the constitutive response.
RUPTURE_PLUNGE_SLOPE_FACTOR = 8.0

# Residuals beyond this many robust deviations from a local median are pixel
# noise rather than curve shape.
DESPIKE_MAD_THRESHOLD = 4.0

# Candidate LOWESS bandwidths, tried smallest first so the least smoothing that
# meets the target is the one applied.
LOWESS_FRACTIONS = (0.04, 0.06, 0.09, 0.13, 0.18, 0.25)

# Normalized RMS second difference considered smooth enough to stop widening the
# bandwidth. Raw traces sit near 0.010; this is roughly an order of magnitude
# below that.
ROUGHNESS_TARGET = 0.0015

# A smoothed curve may not move its peak stress by more than this fraction.
# Set at 2.5 percent rather than tighter for two reasons: on a noisy near-flat
# trace such as dak2025b_fig3_850c (peak only 49 MPa) the traced maximum is
# itself a noise excursion rather than a true ultimate strength, and every
# predicted curve is later warped to pass exactly through its predicted
# (eps_u, sigma_u) anchor, so peak fidelity at this stage is not what determines
# the final result. A tighter bound simply blocked the bandwidth those two
# curves needed and left them visibly stepped.
MAX_PEAK_DISTORTION = 0.025


@dataclass
class CurveCleaningLog:
    """Record of every transformation applied to one curve."""

    name: str
    convention: str = ""
    n_raw: int = 0
    n_clean: int = 0
    n_negative_strain_dropped: int = 0
    n_duplicate_strain_dropped: int = 0
    n_axis_tail_dropped: int = 0
    n_rupture_plunge_dropped: int = 0
    n_override_tail_dropped: int = 0
    n_spikes_dropped: int = 0
    origin_prepended: bool = False
    elastic_reconstructed: bool = False
    elastic_fit_K: Optional[float] = None
    elastic_fit_n: Optional[float] = None
    post_uts_missing: bool = False
    lowess_fraction: Optional[float] = None
    roughness: Optional[float] = None
    raw_strain_start_pct: Optional[float] = None
    raw_stress_start_MPa: Optional[float] = None
    peak_stress_MPa: Optional[float] = None
    peak_strain_pct: Optional[float] = None
    final_strain_pct: Optional[float] = None
    final_stress_MPa: Optional[float] = None
    warnings: list = field(default_factory=list)

    def as_row(self) -> dict:
        row = dict(self.__dict__)
        row["warnings"] = "; ".join(self.warnings)
        return row


@dataclass
class CleanedCurve:
    name: str
    strain_pct: np.ndarray
    stress_MPa: np.ndarray
    log: CurveCleaningLog


def repair_domain(
    strain_pct: np.ndarray, stress_MPa: np.ndarray, log: CurveCleaningLog
) -> Tuple[np.ndarray, np.ndarray]:
    """Drop negative strain, sort by strain, and collapse duplicate strains."""
    keep = strain_pct >= 0.0
    # Accumulated, not assigned: the pipeline runs this step twice (once on the
    # raw trace and once after the elastic branch is spliced in), and an
    # assignment would erase what the first pass recorded.
    log.n_negative_strain_dropped += int((~keep).sum())
    strain_pct, stress_MPa = strain_pct[keep], stress_MPa[keep]

    order = np.argsort(strain_pct, kind="stable")
    strain_pct, stress_MPa = strain_pct[order], stress_MPa[order]

    # Average stress across exactly-repeated strain values so the curve stays a
    # function of strain, which every downstream interpolator requires.
    unique_strain, inverse = np.unique(strain_pct, return_inverse=True)
    if unique_strain.size != strain_pct.size:
        summed = np.zeros(unique_strain.size)
        counts = np.zeros(unique_strain.size)
        np.add.at(summed, inverse, stress_MPa)
        np.add.at(counts, inverse, 1.0)
        log.n_duplicate_strain_dropped += int(strain_pct.size - unique_strain.size)
        strain_pct, stress_MPa = unique_strain, summed / counts

    return strain_pct, stress_MPa


def strip_axis_tail(
    strain_pct: np.ndarray, stress_MPa: np.ndarray, log: CurveCleaningLog
) -> Tuple[np.ndarray, np.ndarray]:
    """Remove a trailing run of near-constant stress at the bottom of the curve.

    After the specimen ruptures the tracer often follows the figure's x-axis,
    producing several identical low-stress points (``mani2021_fig6_ut`` ends in
    five points at 0.54 MPa). Those points are the axis, not the material.
    """
    if strain_pct.size < 4:
        return strain_pct, stress_MPa

    span = float(stress_MPa.max() - stress_MPa.min())
    if span <= 0:
        return strain_pct, stress_MPa

    low_stress_cut = stress_MPa.min() + 0.02 * span
    flat_tolerance = 0.005 * span

    end = strain_pct.size
    while end > 2:
        if (
            stress_MPa[end - 1] <= low_stress_cut
            and abs(stress_MPa[end - 1] - stress_MPa[end - 2]) <= flat_tolerance
        ):
            end -= 1
            continue
        break

    log.n_axis_tail_dropped = int(strain_pct.size - end)
    return strain_pct[:end], stress_MPa[:end]


def truncate_rupture_plunge(
    strain_pct: np.ndarray, stress_MPa: np.ndarray, log: CurveCleaningLog
) -> Tuple[np.ndarray, np.ndarray]:
    """Cut the final near-vertical load drop that follows specimen rupture.

    The fracture stress of interest is the stress carried immediately before
    rupture, not zero. Everything after the onset of the plunge is discarded so
    that the last retained point is a meaningful ``(eps_f, sigma_f)``.
    """
    peak_index = int(np.argmax(stress_MPa))
    log.peak_stress_MPa = float(stress_MPa[peak_index])
    log.peak_strain_pct = float(strain_pct[peak_index])

    if peak_index >= strain_pct.size - 3:
        # The trace ends at or just after the peak: there is no post-UTS branch
        # to analyse, so there is also no plunge to cut.
        log.post_uts_missing = True
        return strain_pct, stress_MPa

    post_strain = strain_pct[peak_index:]
    post_stress = stress_MPa[peak_index:]
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.diff(post_stress) / np.diff(post_strain)
    slope = slope[np.isfinite(slope)]
    if slope.size < 3:
        return strain_pct, stress_MPa

    descent = -slope  # positive where stress falls
    typical_descent = float(np.median(descent[descent > 0])) if (descent > 0).any() else 0.0
    if typical_descent <= 0:
        return strain_pct, stress_MPa

    threshold = RUPTURE_PLUNGE_SLOPE_FACTOR * typical_descent
    plunge = np.flatnonzero(descent > threshold)
    if plunge.size == 0:
        return strain_pct, stress_MPa

    # Only a plunge in the last quarter of the post-peak branch is rupture; an
    # early steep segment is genuine softening.
    late = plunge[plunge > 0.5 * descent.size]
    if late.size == 0:
        return strain_pct, stress_MPa

    end = peak_index + int(late[0]) + 1
    log.n_rupture_plunge_dropped = int(strain_pct.size - end)
    return strain_pct[:end], stress_MPa[:end]


def despike(
    strain_pct: np.ndarray, stress_MPa: np.ndarray, log: CurveCleaningLog
) -> Tuple[np.ndarray, np.ndarray]:
    """Drop points whose stress departs from a local median by > 4 robust MADs."""
    if strain_pct.size < 9:
        return strain_pct, stress_MPa

    window = max(5, min(21, (strain_pct.size // 20) * 2 + 1))
    baseline = median_filter(stress_MPa, size=window, mode="nearest")
    residual = stress_MPa - baseline
    mad = float(np.median(np.abs(residual - np.median(residual))))

    # A near-noise-free trace makes the MAD collapse to zero -- the median
    # residual and its deviation are both 0 when only one or two points are
    # spikes -- which would let those very spikes through. Floor the scale at a
    # small fraction of the stress span so isolated outliers stay detectable.
    stress_span = float(stress_MPa.max() - stress_MPa.min())
    if stress_span <= 0:
        return strain_pct, stress_MPa
    robust_sigma = max(1.4826 * mad, 1e-3 * stress_span)

    keep = np.abs(residual) <= DESPIKE_MAD_THRESHOLD * robust_sigma
    keep[0] = keep[-1] = True  # endpoints define the curve's extent
    log.n_spikes_dropped = int((~keep).sum())
    return strain_pct[keep], stress_MPa[keep]


def _fit_hollomon(
    plastic_strain: np.ndarray, stress_MPa: np.ndarray
) -> Optional[Tuple[float, float]]:
    """Least-squares fit of ``sigma = K * eps_p**n`` in log-log space."""
    valid = (plastic_strain > 1e-9) & (stress_MPa > 1e-9)
    if valid.sum() < 5:
        return None
    log_strain = np.log(plastic_strain[valid])
    log_stress = np.log(stress_MPa[valid])
    slope, intercept = np.polyfit(log_strain, log_stress, 1)
    if not np.isfinite(slope) or not np.isfinite(intercept):
        return None
    return float(np.exp(intercept)), float(slope)


def _bilinear_elastic_fallback(
    strain_pct: np.ndarray,
    stress_MPa: np.ndarray,
    elastic_slope: float,
    log: CurveCleaningLog,
) -> Tuple[np.ndarray, np.ndarray]:
    """Splice a bilinear elastic-plastic idealization when the power-law fit fails.

    Used for short traces spanning a narrow stress range, where the log-log
    Hollomon fit is ill-conditioned (``dak2025b_fig3_750c`` has 137 points and
    yields n=1.21). The elastic line from the origin is intersected with the
    backward extension of the traced initial tangent, which is the standard
    bilinear idealization: always well defined, monotone by construction, and the
    resulting yield corner is a genuine feature that the PCHIP resampler will not
    ring on.
    """
    start_strain, start_stress = float(strain_pct[0]), float(stress_MPa[0])

    # Local slope over the first few traced points, robust to a single outlier.
    window = min(5, strain_pct.size - 1)
    if window < 1:
        return strain_pct, stress_MPa
    traced_slope = float(
        np.median(np.diff(stress_MPa[: window + 1]) / np.diff(strain_pct[: window + 1]))
    )

    knee_strain = None
    if np.isfinite(traced_slope) and elastic_slope > traced_slope:
        candidate = (start_stress - traced_slope * start_strain) / (
            elastic_slope - traced_slope
        )
        if 0.0 < candidate < start_strain:
            knee_strain = candidate

    if knee_strain is None:
        # Degenerate geometry: a straight line from the origin is still better
        # than leaving the elastic region absent entirely.
        new_strain = np.array([])
        new_stress = np.array([])
    else:
        new_strain = np.array([knee_strain])
        new_stress = np.array([elastic_slope * knee_strain])

    strain_pct = np.concatenate(([0.0], new_strain, strain_pct))
    stress_MPa = np.concatenate(([0.0], new_stress, stress_MPa))

    log.elastic_reconstructed = True
    log.warnings.append("elastic branch rebuilt bilinearly (power-law fit unusable)")
    return strain_pct, stress_MPa


def rebuild_elastic_branch(
    strain_pct: np.ndarray,
    stress_MPa: np.ndarray,
    E_GPa: float,
    log: CurveCleaningLog,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reconstruct a missing elastic branch by back-extrapolating the hardening law.

    Triggered only when the trace begins above 30 % of peak stress, which means
    the elastic region and the yield knee were never captured. Rather than
    splicing a bare straight line -- which would leave a non-physical constant
    stress plateau between the elastic limit and the first traced point -- this
    fits Hollomon hardening to the traced early-plastic data and inverts the
    Ramberg-Osgood total strain relation

        eps(sigma) = sigma / E + (sigma / K) ** (1 / n)

    down to zero stress. The result is C1-continuous with the traced data by
    construction and physically admissible.

    Sets ``elastic_reconstructed``; the flag must be carried into any reported
    result so this region is never presented as measured.
    """
    if strain_pct.size == 0:
        return strain_pct, stress_MPa

    peak_stress = float(stress_MPa.max())
    start_stress = float(stress_MPa[0])
    if start_stress <= ELASTIC_MISSING_STRESS_FRACTION * peak_stress:
        return strain_pct, stress_MPa

    # Stress per 1 % strain: E [GPa] = 1000 MPa per unit strain = 10 MPa per %.
    elastic_slope = 10.0 * E_GPa

    # Fit hardening on the rising branch only. Selecting by stress level alone is
    # not enough: on a curve that peaks early and then declines for most of its
    # length (dewangan2024_fig10_platea peaks at index 205 of 868), the
    # low-stress points all come from the descending tail, and fitting them
    # yields a negative hardening exponent -- stress falling with plastic strain
    # -- which is not hardening at all. Strain hardening exists only before the
    # peak, so the window is capped there.
    peak_index = int(np.argmax(stress_MPa))
    rising = np.zeros_like(stress_MPa, dtype=bool)
    rising[: peak_index + 1] = True

    fit_mask = rising & (stress_MPa <= 0.85 * peak_stress)
    if fit_mask.sum() < 5:
        fit_mask = rising
    if fit_mask.sum() < 5:
        log.warnings.append("elastic rebuild skipped: too few rising-branch points")
        return strain_pct, stress_MPa

    plastic_strain_pct = strain_pct[fit_mask] - stress_MPa[fit_mask] / elastic_slope
    fit = _fit_hollomon(plastic_strain_pct / 100.0, stress_MPa[fit_mask])
    if fit is None:
        return _bilinear_elastic_fallback(strain_pct, stress_MPa, elastic_slope, log)

    K, n = fit
    if not (0.005 < n < 1.0) or K <= 0:
        log.warnings.append(f"power-law fit rejected: K={K:.1f} n={n:.3f}")
        return _bilinear_elastic_fallback(strain_pct, stress_MPa, elastic_slope, log)

    n_new = 40
    new_stress = np.linspace(0.0, start_stress, n_new, endpoint=False)[1:]
    new_strain = 100.0 * (
        new_stress / (1000.0 * E_GPa) + (new_stress / K) ** (1.0 / n)
    )

    keep = (new_strain > 0) & (new_strain < strain_pct[0])
    new_strain, new_stress = new_strain[keep], new_stress[keep]

    strain_pct = np.concatenate(([0.0], new_strain, strain_pct))
    stress_MPa = np.concatenate(([0.0], new_stress, stress_MPa))

    log.elastic_reconstructed = True
    log.elastic_fit_K = K
    log.elastic_fit_n = n
    return strain_pct, stress_MPa


def anchor_origin(
    strain_pct: np.ndarray, stress_MPa: np.ndarray, log: CurveCleaningLog
) -> Tuple[np.ndarray, np.ndarray]:
    """Prepend (0, 0) when the trace starts close to but not at the origin."""
    if strain_pct.size and strain_pct[0] > 1e-9:
        strain_pct = np.concatenate(([0.0], strain_pct))
        stress_MPa = np.concatenate(([0.0], stress_MPa))
        log.origin_prepended = True
    return strain_pct, stress_MPa


def curve_roughness(
    stress_MPa: np.ndarray,
    skip_leading: int = ELASTIC_GRID_POINTS,
    skip_trailing: int = ENDPOINT_BLEND_POINTS,
) -> float:
    """RMS second difference over the interior, normalized by peak stress.

    An objective smoothness measure, so "the curve is smooth" is a number that
    can be asserted in a test rather than a visual impression.

    Both ends are excluded, because both carry legitimately sharp features that a
    curvature measure would misread as noise:

    * the yield knee at the start -- on a grid concentrated near the origin its
      curvature dominates everything else, so including it would score a correct
      curve as rough and push the smoother into flattening the very feature it
      must preserve;
    * the fracture drop at the end -- ``dak2022_fig23c_narrowgroove_pwht`` falls
      from 600 to 226 MPa across its final points, which is real material
      behaviour, not tracing noise.

    What remains is the interior plastic region, which is where the staircase
    quantization artifacts this measure exists to catch actually occur.
    """
    if stress_MPa.size == 0:
        return 0.0
    peak = float(np.max(np.abs(stress_MPa)))
    if peak <= 0:
        return 0.0

    stop = stress_MPa.size - skip_trailing
    interior = (
        stress_MPa[skip_leading:stop]
        if stop - skip_leading >= 3
        else stress_MPa
    )
    if interior.size < 3:
        return 0.0
    return float(np.sqrt(np.mean(np.diff(interior, 2) ** 2)) / peak)


def _splice_elastic(
    unsmoothed: np.ndarray,
    smoothed: np.ndarray,
    elastic_points: int = ELASTIC_GRID_POINTS,
    blend_points: int = 10,
) -> np.ndarray:
    """Keep the unsmoothed elastic branch, take the smoothed plastic region.

    A linear cross-fade across ``blend_points`` at the junction avoids a visible
    kink. The junction sits at xi = 0.06, well inside the plastic plateau where
    both versions nearly coincide, so the fade is cosmetic rather than corrective.
    """
    if smoothed.size <= elastic_points + blend_points:
        return smoothed

    result = smoothed.copy()
    result[:elastic_points] = unsmoothed[:elastic_points]

    start, stop = elastic_points, elastic_points + blend_points
    weight = np.linspace(0.0, 1.0, blend_points)
    result[start:stop] = (
        (1.0 - weight) * unsmoothed[start:stop] + weight * smoothed[start:stop]
    )
    return result


def _splice_endpoint(
    unsmoothed: np.ndarray,
    smoothed: np.ndarray,
    blend_points: int = ENDPOINT_BLEND_POINTS,
) -> np.ndarray:
    """Restore the exact final stress, fading back over the last few points.

    LOWESS is biased at both boundaries, not just at the origin. Where the
    post-peak descent is steep and short it gets smeared badly:
    ``dak2022_fig23c_narrowgroove_pwht`` falls from 430 to 223 MPa across its last
    0.33 percent of strain, and the right-boundary window returned 607 MPa for the
    final point instead of 223.

    That final point is the fracture stress, one of the predicted targets, so it
    is restored exactly rather than smoothed.
    """
    if smoothed.size <= blend_points + 2:
        return smoothed

    result = smoothed.copy()
    weight = np.linspace(0.0, 1.0, blend_points)  # 0 -> smoothed, 1 -> unsmoothed
    result[-blend_points:] = (
        (1.0 - weight) * smoothed[-blend_points:] + weight * unsmoothed[-blend_points:]
    )
    return result


def clip_to_elastic_bound(
    strain_pct: np.ndarray, stress_MPa: np.ndarray, E_GPa: float
) -> np.ndarray:
    """Cap the curve by the elastic line and floor it at zero.

    Below yield the stress-strain relation *is* the straight line sigma = E eps,
    a physical law rather than a fit, so no smoother should be allowed to move it.
    Enforcing ``stress <= E eps`` restores that, and because the elastic line
    passes through the origin it also forces zero stress at zero strain.

    This exists because LOWESS is a *local* regression: at the strain=0 boundary
    its window is one-sided and includes the steep elastic rise, so the fitted
    value gets dragged toward the plastic plateau. Before this clip, 26 of 43
    curves carried non-zero stress at zero strain and
    ``dewangan2024_fig10_platea`` began at 317 MPa, 79 percent of its own peak.

    Taking the elementwise minimum is continuous by construction: the elastic line
    lies below the smoothed curve at small strain and above it after yield, so the
    two meet exactly once, at the yield point.
    """
    elastic_slope = 10.0 * E_GPa  # MPa per 1 % strain
    bounded = np.minimum(elastic_slope * strain_pct, stress_MPa)
    return np.maximum(bounded, 0.0)


def resample_smooth(
    strain_pct: np.ndarray,
    stress_MPa: np.ndarray,
    n_points: int = GRID_POINTS,
    log: Optional[CurveCleaningLog] = None,
    E_GPa: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth the curve and resample onto a uniform strain grid.

    Colour-segmentation tracing quantizes stress to pixel rows, so raw traces
    carry visible staircase steps (pronounced in ``dak2025b_fig3_550c`` and
    ``vinothkumar2018_fig2_550c``). A short median-and-mean pass does not remove
    them, so smoothing here is LOWESS with an *adaptive* bandwidth.

    The bandwidth is not fixed because a single value cannot serve every curve:
    at ``frac=0.10`` the short, sharp ``wan2024_fig7b`` gets worse (roughness
    0.0048 -> 0.0095) while the noisy ``dak2025b_fig3_850c`` needs at least that
    much. Instead the smallest bandwidth that brings roughness under
    ``ROUGHNESS_TARGET`` is chosen, subject to preserving peak stress within
    ``MAX_PEAK_DISTORTION`` -- smooth just enough, and no more.

    LOWESS is applied to the raw points rather than to the output grid on purpose.
    Its bandwidth is a fraction of the *point count*, and traced points are dense
    in the steep elastic region, so the same fraction spans a narrow strain window
    there and a wide one across the sparse plastic plateau. That is exactly the
    behaviour needed to smooth the plateau without rounding off the yield knee.

    PCHIP then carries the result to the grid: unlike a cubic spline it cannot
    overshoot, so the yield knee produces no ringing.
    """
    if strain_pct.size < 4:
        raise ValueError("curve has too few points to resample")

    # Grid is dense near the origin so the elastic branch is actually resolved.
    grid = NORMALIZED_GRID[: n_points] * float(strain_pct[-1])
    if grid.size != n_points:
        grid = normalized_grid(n_points) * float(strain_pct[-1])
    raw_peak = float(np.max(stress_MPa))

    unsmoothed_on_grid = PchipInterpolator(strain_pct, stress_MPa, extrapolate=False)(grid)

    # Reference used at both boundaries, where LOWESS is biased. A short median
    # filter removes pixel noise without the boundary bias of a local regression:
    # a median is unbiased on monotone data, which both the elastic branch and the
    # post-peak descent are.
    boundary_reference = (
        median_filter(unsmoothed_on_grid, size=5, mode="nearest")
        if unsmoothed_on_grid.size >= 5
        else unsmoothed_on_grid
    )

    def to_grid(values: np.ndarray) -> np.ndarray:
        on_grid = PchipInterpolator(strain_pct, values, extrapolate=False)(grid)
        # Never let the smoother touch the elastic branch. It is either an exact
        # line or the analytic Ramberg-Osgood rebuild, so it needs no smoothing --
        # and smoothing it is actively harmful: LOWESS spanning the steep elastic
        # rise and the flat plastic plateau lifted dewangan2024_fig10_platea to a
        # 378 MPa spike followed by a 258 MPa dip, and pushed mani2021_fig6_ut
        # above its own raw points near the origin.
        on_grid = _splice_elastic(boundary_reference, on_grid)
        on_grid = _splice_endpoint(boundary_reference, on_grid)
        if E_GPa is not None:
            on_grid = clip_to_elastic_bound(grid, on_grid, E_GPa)
        return on_grid

    if strain_pct.size < 12 or raw_peak <= 0:
        return grid, to_grid(stress_MPa.astype(float))

    best = None
    for fraction in LOWESS_FRACTIONS:
        smoothed = lowess(
            stress_MPa, strain_pct, frac=fraction, return_sorted=False
        )
        if not np.isfinite(smoothed).all():
            continue

        on_grid = to_grid(smoothed)
        if not np.isfinite(on_grid).all():
            continue

        polished = _polish(on_grid, E_GPa, grid)
        distortion = abs(float(np.max(polished)) - raw_peak) / raw_peak
        roughness = curve_roughness(polished)

        if distortion > MAX_PEAK_DISTORTION:
            continue
        if best is None or roughness < best[1]:
            best = (fraction, roughness, polished)
        if roughness <= ROUGHNESS_TARGET:
            break

    if best is None:
        return grid, _polish(to_grid(stress_MPa.astype(float)), E_GPa, grid)

    if log is not None:
        log.lowess_fraction = best[0]
        log.roughness = best[1]
    return grid, best[2]


def _polish(
    stress_on_grid: np.ndarray,
    E_GPa: Optional[float] = None,
    strain_on_grid: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Light Savitzky-Golay pass over the plastic region only.

    The elastic segment is left untouched: it is an exact straight line and a
    polynomial filter spanning the yield knee would round it off and reintroduce
    the very boundary error ``clip_to_elastic_bound`` exists to remove.
    """
    if stress_on_grid.size < ELASTIC_GRID_POINTS + 11:
        return stress_on_grid

    polished = stress_on_grid.copy()
    plastic = polished[ELASTIC_GRID_POINTS:]
    polished[ELASTIC_GRID_POINTS:] = savgol_filter(plastic, window_length=9, polyorder=3)

    if E_GPa is not None and strain_on_grid is not None:
        polished = clip_to_elastic_bound(strain_on_grid, polished, E_GPa)
    return polished


def truncate_below_stress_fraction(
    strain_pct: np.ndarray,
    stress_MPa: np.ndarray,
    fraction: float,
    log: CurveCleaningLog,
) -> Tuple[np.ndarray, np.ndarray]:
    """Cut the post-peak branch where stress first falls below ``fraction`` of peak.

    An explicit per-curve override for traces whose terminal load drop the generic
    plunge detector cannot distinguish from genuine high-temperature softening.
    See ``CURVE_OVERRIDES`` for the evidence behind each use.
    """
    peak_index = int(np.argmax(stress_MPa))
    threshold = fraction * float(stress_MPa[peak_index])

    below = np.flatnonzero(stress_MPa[peak_index:] < threshold)
    if below.size == 0:
        return strain_pct, stress_MPa

    end = peak_index + int(below[0])
    if end <= peak_index:
        return strain_pct, stress_MPa

    log.n_override_tail_dropped = int(strain_pct.size - end)
    log.warnings.append(
        f"tail truncated by override below {fraction:.2f} of peak stress "
        f"({log.n_override_tail_dropped} points)"
    )
    return strain_pct[:end], stress_MPa[:end]


def clean_curve(
    raw_df,
    name: str,
    E_GPa: float,
    n_points: int = GRID_POINTS,
    min_post_peak_stress_fraction: Optional[float] = None,
) -> CleanedCurve:
    """Run the full conditioning pipeline on one raw digitized curve."""
    log = CurveCleaningLog(name=name, n_raw=len(raw_df))

    strain_pct, stress_MPa, convention = to_engineering_pct(raw_df)
    log.convention = convention
    if strain_pct.size:
        log.raw_strain_start_pct = float(strain_pct[0])
        log.raw_stress_start_MPa = float(stress_MPa[0])

    strain_pct, stress_MPa = repair_domain(strain_pct, stress_MPa, log)
    strain_pct, stress_MPa = strip_axis_tail(strain_pct, stress_MPa, log)
    strain_pct, stress_MPa = truncate_rupture_plunge(strain_pct, stress_MPa, log)
    if min_post_peak_stress_fraction is not None:
        strain_pct, stress_MPa = truncate_below_stress_fraction(
            strain_pct, stress_MPa, min_post_peak_stress_fraction, log
        )
    strain_pct, stress_MPa = despike(strain_pct, stress_MPa, log)
    strain_pct, stress_MPa = rebuild_elastic_branch(strain_pct, stress_MPa, E_GPa, log)
    strain_pct, stress_MPa = anchor_origin(strain_pct, stress_MPa, log)
    strain_pct, stress_MPa = repair_domain(strain_pct, stress_MPa, log)

    grid_strain, grid_stress = resample_smooth(
        strain_pct, stress_MPa, n_points, log, E_GPa=E_GPa
    )

    log.n_clean = int(grid_strain.size)
    log.final_strain_pct = float(grid_strain[-1])
    log.final_stress_MPa = float(grid_stress[-1])

    return CleanedCurve(
        name=name, strain_pct=grid_strain, stress_MPa=grid_stress, log=log
    )
