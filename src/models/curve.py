"""Stage 2: reconstruct a full stress-strain curve from predicted scalars.

Three tracks compete on identical leave-one-paper-out scoring. No architecture is
assumed; the winner ships and all three appear in the comparison table.

Representation
--------------

Every cleaned curve already lives on the shared normalized strain grid
``tau = eps / eps_f`` (see ``src.curves.clean.NORMALIZED_GRID``). Normalizing stress
by the peak gives ``psi = sigma / sigma_u``, so the 43 curves stack into a 43 x 200
matrix of shapes. Absolute curves come back as ``eps = tau * eps_f`` and
``sigma = psi * sigma_u`` from the Stage-1 predictions.

Why the elastic branch is analytic in every track
-------------------------------------------------

The source figures plot crosshead strain, so their elastic regions imply a modulus
a median of 0.11x handbook (see ``src.curves.descriptors``). Learning shape from
them would bake that distortion into every prediction. Instead each track supplies
``0 -> sigma_y`` from ``sigma = E eps`` with predicted E, and the learned or
analytic shape takes over above yield. The delivered curve is therefore physically
correct even though the training figures are not.

Scoring consequence
-------------------

Curve error is measured over ``tau >= PLASTIC_SCORING_START`` only. Scoring the full
range would reward a model for reproducing the compliance artifact and penalise the
analytically correct elastic branch -- the metric would be inverted exactly where the
physics is clearest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from sklearn.decomposition import PCA

from src.curves.clean import NORMALIZED_GRID

# Below this normalized strain the cleaned curves are compliance-distorted and are
# not used for fitting or scoring.
PLASTIC_SCORING_START = 0.10

# Variance retained by the functional PCA basis.
PCA_VARIANCE_TARGET = 0.98
MAX_PCA_COMPONENTS = 6

"""Median of ``eps_u / eps_f`` across the 43 measured curves.

Uniform and fracture strain are *not* predicted independently. Doing so violated the
required ordering ``eps_u < eps_f`` on 20 of 43 rows -- 47 percent -- because two
unconstrained regressions have nothing to tie them together; the curve then had no
necking branch at all, and NSGA-II was left repairing an inconsistency that need not
have existed.

Deriving one from the other through this ratio removes that failure by construction,
and measured under grouped CV it is also *more* accurate, not a trade:

    fracture strain   direct 0.340  ->  derived from eps_u / 0.811   0.387
    uniform strain    direct 0.318  ->  derived from eps_f x 0.811   0.338

The ratio itself is deliberately a constant. Regressing it scored worse than its own
mean under grouped CV (best model R2 = -0.337 against a -0.112 floor), so the median
is the best available estimator, and it is bounded in (0, 1] which is exactly the
constraint needed.
"""
UNIFORM_TO_FRACTURE_STRAIN_RATIO = 0.811

"""Median of ``sigma_f / sigma_u`` across the same 43 curves.

Fracture strength follows the same argument as fracture strain, and the evidence is
stronger. Measured on the 43 curve-bearing rows under GroupKFold by paper, scored on
absolute sigma_f:

    direct regression, RandomForest       R2 +0.119   MAE 102.8 MPa   5/43 rows sigma_f > sigma_u
    regressed ratio x measured UTS, RF    R2 +0.650   MAE  67.7 MPa   0/43
    this constant x measured UTS          R2 +0.708   MAE  57.8 MPa   0/43
    mean-predictor floor                  R2 -0.014   MAE 131.2 MPa

And the ratio is not learnable: against its own -0.088 mean floor, Ridge scored
-0.241, RandomForest -0.290, DecisionTree -0.499, XGBoost -0.615, LightGBM -0.884.
So the median is the best available estimator here too.

What this concedes, deliberately: the measured ratio has sd 0.180 over a 0.211-1.000
range, so a constant discards real variation in how deeply a joint softens after
necking. That variation is discarded because it is not recoverable from these
features, which the table above demonstrates rather than assumes.

One caveat that does *not* apply to the strain ratio. The existing indirect routes
scale by ``base_uts_MPa``, a known input. This one scales by ``uts_MPa``, which at
inference is itself predicted (R2 0.837), so end-to-end sigma_f error compounds UTS
error with ratio spread. The 0.708 above uses measured UTS and is an upper bound, not
an end-to-end result.
"""
POST_UTS_DROP_RATIO = 0.84


@dataclass
class PredictedCurve:
    strain_pct: np.ndarray
    stress_MPa: np.ndarray
    track: str

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"strain_pct": self.strain_pct, "stress_MPa": self.stress_MPa}
        )


@dataclass
class CurveAnchors:
    """The scalars a curve is built from, all supplied by Stage 1."""

    E_GPa: float
    yield_MPa: float
    uts_MPa: float
    uniform_strain_pct: float
    fracture_MPa: float
    fracture_strain_pct: float

    def validate(self) -> "CurveAnchors":
        """Coerce the anchor set into a physically admissible ordering.

        Stage-1 predictions are independent regressions and can occasionally emerge
        out of order -- a predicted yield above the predicted ultimate, say. Silently
        building a curve from those produces a non-monotone shape that is hard to
        trace back, so the ordering is repaired here and explicitly.
        """
        uts = max(self.uts_MPa, 1.0)
        yield_stress = min(max(self.yield_MPa, 1.0), 0.98 * uts)
        fracture = min(max(self.fracture_MPa, 1.0), uts)

        elastic_strain = yield_stress / (10.0 * max(self.E_GPa, 1.0))
        uniform = max(self.uniform_strain_pct, elastic_strain * 1.5)
        fracture_strain = max(self.fracture_strain_pct, uniform * 1.001)

        return CurveAnchors(
            E_GPa=max(self.E_GPa, 1.0),
            yield_MPa=yield_stress,
            uts_MPa=uts,
            uniform_strain_pct=uniform,
            fracture_MPa=fracture,
            fracture_strain_pct=fracture_strain,
        )

    def elastic_limit_strain_pct(self) -> float:
        """Strain at which the elastic line alone reaches ``sigma_y``.

        This -- not the offset yield strain -- is where the elastic branch must stop.
        Extending the line to the offset strain instead makes it climb to
        ``E x (sigma_y/E + 0.002)``, which for a 300 MPa yield at 200 GPa reaches
        700 MPa: the curve then had to fall 350 MPa to rejoin its plastic branch.
        """
        return self.yield_MPa / (10.0 * self.E_GPa)

    def yield_strain_pct(self, offset_pct: float = 0.2) -> float:
        """Total strain at the 0.2 percent offset yield point.

        The reported ``eps_y`` of the reference architecture. It is a point on the
        *curve*, reached along the plastic branch, not a point on the elastic line.
        """
        return self.elastic_limit_strain_pct() + offset_pct


def couple_derived_anchors(
    E_GPa: float, yield_MPa: float, uts_MPa: float, uniform_strain_pct: float
) -> CurveAnchors:
    """Complete the three regressed anchors into a full set, deriving sigma_f and eps_f.

    The single definition of the two couplings, so the predictor, the bake-off and the
    NSGA-II refinement cannot drift apart on what "derived" means -- which they did
    once before, when the bake-off fitted a Ridge model for eps_f that no shipped path
    used.

    Deliberately does *not* validate. ``physics_violation`` has to see a candidate's
    raw yield and uniform strain to score them: ``validate`` clamps sigma_y to
    0.98 sigma_u and raises eps_u above the elastic limit, so validating first would
    report every candidate as consistent and leave the optimiser a flat landscape.
    """
    return CurveAnchors(
        E_GPa=E_GPa,
        yield_MPa=yield_MPa,
        uts_MPa=uts_MPa,
        uniform_strain_pct=uniform_strain_pct,
        fracture_MPa=uts_MPa * POST_UTS_DROP_RATIO,
        fracture_strain_pct=uniform_strain_pct / UNIFORM_TO_FRACTURE_STRAIN_RATIO,
    )


def validate_preserving_couplings(anchors: CurveAnchors) -> CurveAnchors:
    """``validate`` an anchor set, then re-derive sigma_f and eps_f from the result.

    Needed because ``validate`` repairs eps_f against the *ordering* ``eps_f > eps_u``
    and not against the ratio. If it raises eps_u to clear the elastic limit -- which
    happens for a low-modulus alloy with a high yield, e.g. E 70 GPa with sigma_y
    560 MPa puts the limit at 0.8 percent strain -- it then leaves eps_f at
    1.001 x eps_u rather than eps_u / 0.811. The coupling the report calls structural
    would hold everywhere except the one case that exercised it.

    Only for anchor sets whose sigma_f and eps_f are *meant* to be derived. Measured or
    oracle anchor sets carry their own sigma_f and must go through plain ``validate``.
    """
    ordered = anchors.validate()
    return couple_derived_anchors(
        E_GPa=ordered.E_GPa,
        yield_MPa=ordered.yield_MPa,
        uts_MPa=ordered.uts_MPa,
        uniform_strain_pct=ordered.uniform_strain_pct,
    )


def curve_matrix(curves: dict[str, pd.DataFrame]) -> tuple[np.ndarray, list[str]]:
    """Stack cleaned curves into a normalized shape matrix ``psi(tau)``.

    Curves are already on the shared tau grid, so stacking needs no interpolation --
    only division by each curve's own peak stress.
    """
    names, rows = [], []
    for name, frame in curves.items():
        stress = frame["stress_MPa"].to_numpy(dtype=float)
        peak = float(np.max(stress))
        if peak <= 0 or stress.size != NORMALIZED_GRID.size:
            continue
        names.append(name)
        rows.append(stress / peak)
    return np.vstack(rows), names


def _plastic_mask(grid: np.ndarray = NORMALIZED_GRID) -> np.ndarray:
    return grid >= PLASTIC_SCORING_START


def _monotone_to_grid(
    strain: np.ndarray, stress: np.ndarray, grid: np.ndarray
) -> np.ndarray:
    order = np.argsort(strain)
    strain, stress = strain[order], stress[order]
    keep = np.concatenate([[True], np.diff(strain) > 1e-12])
    return PchipInterpolator(strain[keep], stress[keep], extrapolate=True)(grid)


# ---------------------------------------------------------------------------
# Track C -- analytic Ramberg-Osgood / Hollomon
# ---------------------------------------------------------------------------


def raw_hardening_exponent(anchors: CurveAnchors) -> float:
    """The hardening exponent the anchors imply, before any clipping.

    ``hollomon_from_anchors`` clamps n into a usable range so curve construction
    stays well behaved. That clamp must not be applied when *judging* an anchor set:
    a clipped value hides how implausible the anchors are and flattens the objective
    landscape an optimiser needs to descend.
    """
    plastic_yield = 0.002
    plastic_uniform = max(
        anchors.uniform_strain_pct / 100.0 - anchors.uts_MPa / (1000.0 * anchors.E_GPa),
        plastic_yield * 1.5,
    )
    ratio = max(anchors.uts_MPa / max(anchors.yield_MPa, 1e-9), 1e-9)
    return float(np.log(ratio) / np.log(plastic_uniform / plastic_yield))


def hollomon_from_anchors(anchors: CurveAnchors) -> tuple[float, float]:
    """Closed-form K and n through the yield and ultimate points.

    Direct ML prediction of these two failed outright under grouped CV
    (n: R2 = -0.414, K: -0.052), so they are solved for instead. Two points on
    ``sigma = K eps_p**n`` determine both parameters exactly:

        n = ln(sigma_u / sigma_y) / ln(eps_pu / eps_py)
        K = sigma_u / eps_pu**n

    This also guarantees the fitted law passes through the predicted anchors, which
    a regression on K and n would not.
    """
    plastic_yield = 0.002  # the 0.2 percent offset definition, as a fraction
    plastic_uniform = max(
        anchors.uniform_strain_pct / 100.0 - anchors.uts_MPa / (1000.0 * anchors.E_GPa),
        plastic_yield * 1.5,
    )

    n = np.log(anchors.uts_MPa / anchors.yield_MPa) / np.log(
        plastic_uniform / plastic_yield
    )
    n = float(np.clip(n, 0.01, 0.6))
    K = float(anchors.uts_MPa / plastic_uniform**n)
    return K, n


def ramberg_osgood_exponent(anchors: CurveAnchors, offset: float = 0.002) -> float:
    """Exponent m of ``eps = sigma/E + offset (sigma/sigma_y)**m``.

    Solved so the law passes through both anchors exactly: the offset yield point by
    construction, and the ultimate point by choice of m,

        m = ln((eps_u - sigma_u/E) / offset) / ln(sigma_u / sigma_y)

    Using the total-strain form rather than Hollomon is what keeps the curve
    continuous. Hollomon gives stress as a function of *plastic* strain, which is
    zero at the elastic limit, so it predicts zero stress exactly where the elastic
    branch hands over at ``sigma_y``.
    """
    plastic_at_uts = anchors.uniform_strain_pct / 100.0 - anchors.uts_MPa / (
        1000.0 * anchors.E_GPa
    )
    plastic_at_uts = max(plastic_at_uts, offset * 1.5)
    stress_ratio = max(anchors.uts_MPa / max(anchors.yield_MPa, 1e-9), 1.0 + 1e-9)
    m = np.log(plastic_at_uts / offset) / np.log(stress_ratio)
    return float(np.clip(m, 1.5, 60.0))


def analytic_curve(
    anchors: CurveAnchors, grid: np.ndarray = NORMALIZED_GRID
) -> PredictedCurve:
    """Ramberg-Osgood rise to the peak, then a parabolic necking descent.

    Built in ``eps(sigma)`` form and then inverted onto the strain grid, because the
    Ramberg-Osgood law is naturally single-valued that way. Sampling stress uniformly
    also concentrates strain points near the origin, which is exactly where the
    output grid is dense.
    """
    anchors = anchors.validate()
    m = ramberg_osgood_exponent(anchors)
    offset = 0.002

    # Rise: stress from zero to the ultimate, strain from the R-O relation.
    stress_rise = np.linspace(0.0, anchors.uts_MPa, 600)
    strain_rise = 100.0 * (
        stress_rise / (1000.0 * anchors.E_GPa)
        + offset * (stress_rise / anchors.yield_MPa) ** m
    )

    # Necking: parabolic from the peak to fracture, with zero slope at the peak,
    # which is what a smooth maximum requires.
    span = max(anchors.fracture_strain_pct - anchors.uniform_strain_pct, 1e-9)
    strain_fall = np.linspace(anchors.uniform_strain_pct, anchors.fracture_strain_pct, 120)
    progress = (strain_fall - anchors.uniform_strain_pct) / span
    stress_fall = anchors.uts_MPa - (anchors.uts_MPa - anchors.fracture_MPa) * progress**2

    # With m unclipped the rise lands on eps_u exactly, by construction. Rescaling is
    # only a fallback for the rare clipped case, and is applied to the plastic term
    # alone: scaling total strain would change the elastic slope, which must stay at E.
    mismatch = strain_rise[-1] / anchors.uniform_strain_pct if strain_rise[-1] > 0 else 1.0
    if abs(mismatch - 1.0) > 1e-6:
        elastic_part = 100.0 * stress_rise / (1000.0 * anchors.E_GPa)
        plastic_part = strain_rise - elastic_part
        target_plastic = anchors.uniform_strain_pct - elastic_part[-1]
        if plastic_part[-1] > 1e-12 and target_plastic > 0:
            plastic_part = plastic_part * (target_plastic / plastic_part[-1])
        strain_rise = elastic_part + plastic_part

    strain = np.concatenate([strain_rise, strain_fall[1:]])
    stress = np.concatenate([stress_rise, stress_fall[1:]])

    target_strain = grid * anchors.fracture_strain_pct
    resampled = _monotone_to_grid(strain, stress, target_strain)
    resampled = np.minimum(resampled, 10.0 * anchors.E_GPa * target_strain)
    return PredictedCurve(target_strain, np.maximum(resampled, 0.0), "analytic")


# ---------------------------------------------------------------------------
# Shared: impose the analytic elastic branch on a learned shape
# ---------------------------------------------------------------------------


def impose_elastic_branch(
    strain_pct: np.ndarray, stress_MPa: np.ndarray, anchors: CurveAnchors
) -> np.ndarray:
    """Replace the sub-yield region of a learned curve with the elastic line.

    A learned shape inherits the training figures' compliance-distorted toe, which
    sits well below the true elastic line. Replacing rather than clipping is what is
    needed here: an elementwise minimum would keep the distorted, lower values.

    Above yield the learned shape is kept as-is; below, the physical line is used;
    the two are joined at the yield strain, where the analytic branch reaches
    ``sigma_y`` by construction.
    """
    elastic_slope = 10.0 * anchors.E_GPa
    # The elastic limit, not the offset yield strain: the line reaches sigma_y here.
    yield_strain = anchors.elastic_limit_strain_pct()

    result = stress_MPa.copy()
    below = strain_pct <= yield_strain
    result[below] = elastic_slope * strain_pct[below]

    # The learned branch must start at the yield point, not below it.
    above = ~below
    if above.any():
        result[above] = np.maximum(result[above], anchors.yield_MPa)
    return np.maximum(result, 0.0)


def anchor_warp(
    strain_pct: np.ndarray, stress_MPa: np.ndarray, anchors: CurveAnchors
) -> np.ndarray:
    """Scale a learned shape so it passes exactly through the predicted anchors.

    The shape carries relative form; the anchors carry absolute level. Rescaling the
    peak to ``sigma_u`` and the final point to ``sigma_f`` makes the curve consistent
    with the Stage-1 scalars, which is what the dashboard reports alongside it.
    """
    result = stress_MPa.copy()
    peak = float(np.max(result))
    if peak > 0:
        result *= anchors.uts_MPa / peak

    final = result[-1]
    if final > 0 and anchors.fracture_MPa > 0:
        peak_index = int(np.argmax(result))
        if peak_index < result.size - 1:
            tail = slice(peak_index, result.size)
            span = result[tail][0] - final
            if abs(span) > 1e-9:
                progress = (result[tail][0] - result[tail]) / span
                result[tail] = anchors.uts_MPa - (
                    anchors.uts_MPa - anchors.fracture_MPa
                ) * progress
    return np.maximum(result, 0.0)


# ---------------------------------------------------------------------------
# Track A -- functional PCA on the normalized shapes
# ---------------------------------------------------------------------------


class FunctionalPCACurveModel:
    """Learn a low-rank shape basis, then regress its coefficients.

    Chosen as the favoured track at N=43: stress-strain shapes are extremely
    low-rank, so curve prediction collapses to a handful of scalar regressions,
    which 43 samples can support -- unlike a 200-output network. Reconstruction is a
    linear combination of smooth basis curves, so the output cannot be a staircase
    even when a tree model predicts the coefficients.
    """

    def __init__(self, regressor_factory, n_components: Optional[int] = None):
        self.regressor_factory = regressor_factory
        self.n_components = n_components
        self.pca: Optional[PCA] = None
        self.regressors: list = []
        self.mean_shape: Optional[np.ndarray] = None

    def fit(self, features: pd.DataFrame, shapes: np.ndarray) -> "FunctionalPCACurveModel":
        mask = _plastic_mask()
        plastic_shapes = shapes[:, mask]

        max_components = min(MAX_PCA_COMPONENTS, plastic_shapes.shape[0] - 1,
                             plastic_shapes.shape[1])
        n = self.n_components or max_components
        self.pca = PCA(n_components=max(1, min(n, max_components))).fit(plastic_shapes)

        cumulative = np.cumsum(self.pca.explained_variance_ratio_)
        keep = int(np.searchsorted(cumulative, PCA_VARIANCE_TARGET) + 1)
        keep = max(1, min(keep, self.pca.n_components_))
        self.pca = PCA(n_components=keep).fit(plastic_shapes)

        coefficients = self.pca.transform(plastic_shapes)
        self.regressors = []
        for index in range(keep):
            regressor = self.regressor_factory()
            regressor.fit(features, coefficients[:, index])
            self.regressors.append(regressor)
        return self

    def predict_shape(self, features: pd.DataFrame) -> np.ndarray:
        """Predicted normalized shape on the full grid."""
        coefficients = np.column_stack(
            [regressor.predict(features) for regressor in self.regressors]
        )
        plastic = self.pca.inverse_transform(coefficients)

        mask = _plastic_mask()
        full = np.zeros((plastic.shape[0], NORMALIZED_GRID.size))
        full[:, mask] = plastic
        # The elastic segment is overwritten analytically downstream; fill it with a
        # straight ramp so the array is well formed in the meantime.
        for row in range(full.shape[0]):
            first = plastic[row, 0]
            full[row, ~mask] = np.linspace(0.0, first, int((~mask).sum()))
        return full

    @property
    def n_components_used(self) -> int:
        return 0 if self.pca is None else int(self.pca.n_components_)

    @property
    def explained_variance(self) -> float:
        return 0.0 if self.pca is None else float(self.pca.explained_variance_ratio_.sum())


def build_curve_from_shape(
    shape: np.ndarray, anchors: CurveAnchors, track: str
) -> PredictedCurve:
    """Turn a normalized shape plus anchors into an absolute, physical curve."""
    anchors = anchors.validate()
    strain_pct = NORMALIZED_GRID * anchors.fracture_strain_pct
    stress = shape * anchors.uts_MPa
    stress = anchor_warp(strain_pct, stress, anchors)
    stress = impose_elastic_branch(strain_pct, stress, anchors)
    return PredictedCurve(strain_pct, stress, track)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def curve_errors(
    predicted: np.ndarray, actual: np.ndarray, peak_stress: float
) -> dict:
    """Normalized curve errors over the trustworthy plastic region."""
    mask = _plastic_mask()
    p, a = predicted[mask], actual[mask]
    residual = p - a
    return {
        "rmse_pct_of_peak": float(np.sqrt(np.mean(residual**2)) / peak_stress * 100.0),
        "mae_pct_of_peak": float(np.mean(np.abs(residual)) / peak_stress * 100.0),
        "max_err_pct_of_peak": float(np.max(np.abs(residual)) / peak_stress * 100.0),
        "area_err_pct": float(
            abs(np.trapezoid(p) - np.trapezoid(a)) / max(abs(np.trapezoid(a)), 1e-9) * 100.0
        ),
    }
