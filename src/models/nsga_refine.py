"""Stage 3: NSGA-II refinement of a predicted curve.

Why refinement targets the anchors
----------------------------------

The bake-off decomposed curve error into shape error and anchor error by rerunning
every track twice: once with the Stage-1 predicted scalars, once with each curve's
measured scalars substituted for them.

The shape models are already good -- handed the right anchors, analytic Ramberg-Osgood
reproduces a digitized curve to under 5 percent of peak stress, the best of the three
tracks. Handed predicted anchors its error is roughly three times that, and it becomes
the *weakest* of the three, because it consumes every anchor structurally while the
learned shapes partly absorb anchor error. So end-to-end error is dominated by the
Stage-1 anchor predictions, not by the curve construction.

The figures behind those statements are in ``reports/final_report.md`` §3 and are
regenerated from the data on every run. They are described rather than quoted here
because they have already moved once, and a docstring copy went stale silently while
the thesis methodology is written from these docstrings.

That is what this stage addresses. Three of the five anchors -- sigma_y, sigma_u and
eps_u -- come from independent regressions, so nothing forces those three to be
mutually consistent: a predicted yield can exceed a predicted ultimate, a uniform
strain can fall below the strain the elastic line has already reached, and the
hardening exponent those anchors imply can fall outside anything a metal exhibits.
Each such case produces a visibly wrong curve.

The remaining two, sigma_f and eps_f, are not searched over at all. They are derived
from each candidate's own sigma_u and eps_u through the constant ratios in
``src.models.curve``, exactly as ``CurvePredictor`` derives them, so
``sigma_f <= sigma_u`` and ``eps_u < eps_f`` cannot be violated inside this
optimiser's evaluation loop either. Searching them independently is what the earlier
version did, and it left the two orderings breakable in the one place claiming they
held by construction: sigma_f free to +30 percent against sigma_u free to -15 percent
puts 0.84 x 1.30 above 0.85, i.e. a candidate with its fracture stress above its
ultimate.

NSGA-II searches for an anchor set that is simultaneously close to what the models
predicted, physically self-consistent, and smooth. Three objectives, because they
genuinely conflict: the closest anchor set to the predictions is often the least
consistent one, and forcing consistency always means moving away from at least one
prediction.

Objectives (all minimised)
--------------------------

1. ``anchor_deviation``  -- weighted relative distance from the Stage-1 predictions.
   The models are trusted by default; this is what stops the optimiser inventing a
   curve unrelated to its inputs.
2. ``physics_violation`` -- ordering and plausibility penalties: yield below
   ultimate, strains ordered, hardening exponent inside the range metals occupy.
3. ``roughness``         -- curvature of the resulting curve, so consistency is not
   bought with a kinked shape.

Selection is by knee point on the normalised Pareto front, a documented rule rather
than a hand pick, so the result is reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import ElementwiseProblem
from pymoo.optimize import minimize
from pymoo.termination import get_termination

from src.curves.clean import curve_roughness
from src.models.curve import (
    CurveAnchors,
    analytic_curve,
    couple_derived_anchors,
    raw_hardening_exponent,
    validate_preserving_couplings,
)

"""How far each refined anchor may move from its predicted value, as a relative
fraction.

Only the three regressed anchors appear. sigma_f and eps_f are derived from sigma_u and
eps_u inside the problem, so they already move exactly as far as their parents do and a
bound of their own would be a bound on nothing.

Strengths are predicted well (yield R2 0.934, UTS 0.837) so they are held tightly.
Uniform strain is not (R2 0.318, and the fracture strain derived from it reaches only
0.387), so it is given room to move.
"""
SEARCH_BOUNDS = {
    "yield_MPa": 0.25,
    "uts_MPa": 0.15,
    "uniform_strain_pct": 0.60,
}

"""Relative weight on each anchor's deviation term, reflecting how much its Stage-1
prediction is trusted.

sigma_f and eps_f carry no weight of their own: their deviation is a fixed multiple of
sigma_u's and eps_u's, so weighting them separately would only count the same two
movements twice.
"""
ANCHOR_WEIGHTS = {
    "yield_MPa": 1.0,
    "uts_MPa": 1.5,
    "uniform_strain_pct": 0.5,
}

"""The decision variables, in the order the optimiser packs them into ``x``.

Three, not five. Dropping sigma_f and eps_f is what makes the derived couplings hold
inside the search as well as outside it; it also shrinks the search space by two
dimensions and turns two of ``physics_violation``'s terms from usually-zero into
unreachable.
"""
ANCHOR_ORDER = [
    "yield_MPa",
    "uts_MPa",
    "uniform_strain_pct",
]

# Hardening exponents observed in metals. Values outside this are a symptom of
# inconsistent anchors rather than an unusual material.
PLAUSIBLE_N_RANGE = (0.02, 0.55)

POPULATION_SIZE = 60
GENERATIONS = 60


@dataclass
class RefinementResult:
    anchors: CurveAnchors
    objectives: dict
    n_pareto: int
    improved: bool
    reason: str


def physics_violation(anchors: CurveAnchors) -> float:
    """Penalty for an anchor set that is not physically self-consistent.

    Zero when every ordering holds and the implied hardening exponent is plausible.
    Each term is relative, so the penalties are comparable across alloys spanning
    50-2159 MPa.

    The sigma_f and eps_f terms cannot fire on a candidate this module constructs, since
    both are derived from their parents. They are kept because this function is public
    and is also called on the *raw* Stage-1 anchors by ``CurvePredictor.predict`` and on
    hand-built sets by the tests, where nothing guarantees the couplings; a guard that
    costs two comparisons is worth keeping over a silent assumption.
    """
    penalty = 0.0

    # Yield must sit below ultimate, with a margin: a weld whose yield equals its
    # ultimate has no hardening capacity at all.
    if anchors.yield_MPa >= 0.98 * anchors.uts_MPa:
        penalty += (anchors.yield_MPa - 0.98 * anchors.uts_MPa) / anchors.uts_MPa

    # Fracture stress cannot exceed ultimate.
    if anchors.fracture_MPa > anchors.uts_MPa:
        penalty += (anchors.fracture_MPa - anchors.uts_MPa) / anchors.uts_MPa

    # Strains must be ordered: elastic limit < uniform < fracture.
    elastic_strain = anchors.yield_strain_pct()
    if anchors.uniform_strain_pct <= elastic_strain:
        penalty += (elastic_strain - anchors.uniform_strain_pct) / max(elastic_strain, 1e-6)
    if anchors.fracture_strain_pct <= anchors.uniform_strain_pct:
        penalty += (
            anchors.uniform_strain_pct - anchors.fracture_strain_pct
        ) / max(anchors.uniform_strain_pct, 1e-6)

    # The hardening exponent the anchors imply must be one a metal can exhibit.
    # The *unclipped* exponent is used: hollomon_from_anchors clamps n so that curve
    # construction stays stable, and judging plausibility against a clamped value
    # would hide the violation and leave the optimiser a flat landscape to search.
    try:
        n = raw_hardening_exponent(anchors.validate())
    except (ValueError, ZeroDivisionError, FloatingPointError):
        return penalty + 10.0
    if not np.isfinite(n):
        return penalty + 10.0
    low, high = PLAUSIBLE_N_RANGE
    if n < low:
        penalty += (low - n) / low
    elif n > high:
        penalty += (n - high) / high

    return float(penalty)


def anchor_deviation(candidate: CurveAnchors, predicted: CurveAnchors) -> float:
    """Weighted relative distance from the Stage-1 predictions.

    Over ``ANCHOR_ORDER`` only, so sigma_f and eps_f contribute nothing directly. Their
    deviation is a fixed multiple of sigma_u's and eps_u's, so counting them as well
    would weigh the same two movements twice and quietly re-tune the weights.
    """
    total = 0.0
    for name in ANCHOR_ORDER:
        reference = getattr(predicted, name)
        if reference is None or abs(reference) < 1e-9:
            continue
        relative = abs(getattr(candidate, name) - reference) / abs(reference)
        total += ANCHOR_WEIGHTS[name] * relative
    return float(total / sum(ANCHOR_WEIGHTS.values()))


class CurveRefinementProblem(ElementwiseProblem):
    """Three-objective refinement over the three regressed anchors of one specimen.

    Three objectives and, separately, three decision variables: sigma_f and eps_f are
    functions of sigma_u and eps_u rather than free parameters. See ``ANCHOR_ORDER``.
    """

    def __init__(self, predicted: CurveAnchors):
        self.predicted = predicted
        lower, upper = [], []
        for name in ANCHOR_ORDER:
            value = getattr(predicted, name)
            span = SEARCH_BOUNDS[name]
            lower.append(max(value * (1.0 - span), 1e-6))
            upper.append(value * (1.0 + span))
        super().__init__(
            n_var=len(ANCHOR_ORDER),
            n_obj=3,
            xl=np.array(lower),
            xu=np.array(upper),
        )

    def _candidate(self, x: np.ndarray) -> CurveAnchors:
        """The anchor set one decision vector stands for, sigma_f and eps_f derived.

        Unvalidated on purpose: ``_evaluate`` scores this candidate's raw sigma_y and
        eps_u, which ``validate`` would have already repaired.
        """
        values = dict(zip(ANCHOR_ORDER, (float(v) for v in x)))
        return couple_derived_anchors(E_GPa=self.predicted.E_GPa, **values)

    def _evaluate(self, x, out, *args, **kwargs):
        candidate = self._candidate(x)
        curve = analytic_curve(candidate.validate())
        out["F"] = [
            anchor_deviation(candidate, self.predicted),
            physics_violation(candidate),
            curve_roughness(curve.stress_MPa),
        ]


def knee_point(front: np.ndarray) -> int:
    """Index of the knee of a Pareto front, by shortest normalised distance to origin.

    A documented rule rather than a hand pick, so the choice is reproducible. Each
    objective is min-max normalised first, otherwise the objective with the largest
    numerical range would decide alone.
    """
    if front.ndim != 2 or front.shape[0] == 0:
        raise ValueError("empty Pareto front")

    span = front.max(axis=0) - front.min(axis=0)
    span[span <= 0] = 1.0
    normalised = (front - front.min(axis=0)) / span
    return int(np.argmin(np.linalg.norm(normalised, axis=1)))


def refine_anchors(
    predicted: CurveAnchors,
    violation_threshold: float = 1e-6,
    population_size: int = POPULATION_SIZE,
    generations: int = GENERATIONS,
    seed: int = 42,
) -> RefinementResult:
    """Refine an anchor set with NSGA-II, if it needs refining.

    A self-consistent anchor set is returned untouched -- ordering-repaired but with
    its own sigma_f and eps_f, not re-derived. Running the optimiser anyway would move a
    good prediction for no benefit, and would make the pipeline's output depend on
    optimiser noise rather than on the models.

    A *refined* set, by contrast, always carries derived sigma_f and eps_f, because the
    optimiser only ever searched the three regressed anchors.
    """
    initial_violation = physics_violation(predicted)
    if initial_violation <= violation_threshold:
        return RefinementResult(
            anchors=predicted.validate(),
            objectives={
                "anchor_deviation": 0.0,
                "physics_violation": initial_violation,
                "roughness": curve_roughness(analytic_curve(predicted.validate()).stress_MPa),
            },
            n_pareto=0,
            improved=False,
            reason="anchors already self-consistent; optimiser not run",
        )

    problem = CurveRefinementProblem(predicted)
    result = minimize(
        problem,
        NSGA2(pop_size=population_size),
        get_termination("n_gen", generations),
        seed=seed,
        verbose=False,
    )

    front = np.atleast_2d(result.F)
    solutions = np.atleast_2d(result.X)
    index = knee_point(front)
    # validate_preserving_couplings, not validate: the ordering repair must not be
    # allowed to knock eps_f off eps_u / UNIFORM_TO_FRACTURE_STRAIN_RATIO on the way out.
    refined = validate_preserving_couplings(problem._candidate(solutions[index]))

    final_violation = float(front[index][1])
    return RefinementResult(
        anchors=refined,
        objectives={
            "anchor_deviation": float(front[index][0]),
            "physics_violation": final_violation,
            "roughness": float(front[index][2]),
        },
        n_pareto=int(front.shape[0]),
        improved=final_violation < initial_violation,
        reason=(
            f"physics violation {initial_violation:.4f} -> {final_violation:.4f} "
            f"over {front.shape[0]} Pareto solutions"
        ),
    )
