"""NSGA-II over the forward model: the inverse map, obtained by searching the forward
one instead of regressing it.

Why search rather than regress is measured in ``src.inverse.baseline`` and
``src.inverse.identifiability``: no direct regression of a welding parameter on
mechanical properties is usable -- the best reaches R2 0.055 -- because welding
parameters are paper-level constants and grouped CV therefore asks for an unseen lab's
recipe. The forward model, by contrast, does respond to those parameters, so the recipe
that produces a requested property set can be found by asking the forward model
repeatedly.

Six decision variables: five numeric process and geometry settings plus an index into
the alloy family's filler set. Heat input is *not* among them -- it is a function of
voltage, current and travel speed, so it is computed from each candidate and cannot
drift out of agreement with the recipe carrying it. This is the same device the
forward pipeline uses for sigma_f and eps_f.

Two objectives, both minimised, and one hard constraint:

1. ``property_error``    -- weighted relative miss against the requested properties.
2. ``heat_input_kJ_mm``  -- within what is proven, less heat means less distortion, a
   narrower HAZ and less grain growth, so the cooler recipe is preferred.
3. constraint: ``envelope_distance <= 0`` -- the recipe stays inside the settings that
   alloy family was actually welded at.

The envelope began as a third objective and had to become a constraint, which is worth
recording because the failure was invisible until the output was read. As an objective
it competes directly with minimising heat input -- less heat *means* leaving the proven
band from below -- so NSGA-II spread its front along exactly that conflict and every
recipe came back outside the envelope. SS304's observed heat input runs 0.53-0.65
kJ/mm; the search recommended 0.065, which on 6 mm plate is not an efficient weld but a
lack-of-fusion defect. Two objectives under a feasibility constraint gives what was
actually wanted: among procedures this alloy is known to survive, the one that hits the
target coolest.

Because the problem is genuinely one-to-many, the whole feasible Pareto front is
returned rather than a single point, and the recipes shown are chosen for spread across
it. Collapsing it would hide the fact that many different recipes reach the same
properties, which is a real property of welding and not noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.termination import get_termination

from src.features.heat_input import compute_heat_input_kj_mm
from src.inverse.forward_batch import build_batch, predict_properties
from src.inverse.space import (
    INTEGER_PARAMETERS,
    SEARCHED_PARAMETERS,
    SearchSpace,
    envelope_distance,
)
from src.models.nsga_refine import knee_point
from src.models.predictor import CurvePredictor

"""Presented name -> the value the dataset and the models use. The schema
(``src.extraction.schema``) calls the unrepaired condition R0; the dataset stores it
as ``none``. Users see R0."""
REPAIR_CONDITIONS = {"R0": "none", "R1": "R1", "R2": "R2"}

"""Fallback weights, used only when no manifest is available. The real weights are
each model's cross-validated R2, read from ``models/manifest.json`` by
``target_weights`` so that retraining updates them and no number here can go stale."""
DEFAULT_TARGET_WEIGHTS = {
    "yield_MPa": 0.934,
    "uts_MPa": 0.837,
    "elongation_pct": 0.318,
}

# Which manifest entry supplies each target's weight. Elongation is the fracture
# strain, derived from uniform strain, so it inherits that model's reliability.
_WEIGHT_SOURCE = {
    "yield_MPa": "yield_MPa",
    "uts_MPa": "uts_MPa",
    "elongation_pct": "uniform_strain_pct",
}

POPULATION_SIZE = 60
GENERATIONS = 60

"""How much worse than the best miss a recipe may be and still be worth showing.

A Pareto front of 60 holds many recipes that reach the target about equally well by
quite different routes, and those are the point of returning a set at all. Ranking the
front by accuracy alone returned eight near-identical clones of the best point --
155.8 A at 21.6 V, then 155.8 A at 21.7 V -- which looks like a family and is not one.
Recipes within this band of the best are treated as equally good and then chosen for
spread instead.
"""
ACCEPTABLE_ERROR_MULTIPLE = 1.5
ACCEPTABLE_ERROR_FLOOR = 0.02

"""Decimal places the objectives are rounded to before the optimiser sees them.

The forward model's prediction is not bit-reproducible: LightGBM backs two of the
three anchors and predicts with ``n_jobs=-1``, so the order floating-point
contributions are accumulated in depends on thread scheduling. The differences are
around 1e-13 relative -- the summed predictions agree to ten decimal places across
processes while the raw bytes do not.

That is far below anything the model means, but NSGA-II does not know it. A pairwise
comparison decided by the fifteenth digit sends the whole search down a different path,
and identical runs returned recipes differing by 3 A of current. Quantising here means
two candidates the forward model cannot actually distinguish are treated as equal,
which is what makes ``seed`` mean what it claims to.
"""
OBJECTIVE_DECIMALS = 9


@dataclass
class DesignTargets:
    """What the user wants the joint to do. Any subset may be given."""

    yield_MPa: Optional[float] = None
    uts_MPa: Optional[float] = None
    elongation_pct: Optional[float] = None

    def specified(self) -> dict[str, float]:
        """Only the targets actually asked for, so an unset one costs nothing.

        Non-positive values count as unset rather than as a request for zero
        strength: the dashboard's sliders reach 0, and that is how a user says
        "I do not care about this one".
        """
        return {
            name: float(value)
            for name, value in (
                ("yield_MPa", self.yield_MPa),
                ("uts_MPa", self.uts_MPa),
                ("elongation_pct", self.elongation_pct),
            )
            if value is not None and float(value) > 0
        }


@dataclass
class FixedContext:
    """What the user has already decided, and the search must not touch.

    ``bevel_angle_deg`` and ``repair_condition`` are here rather than among the
    decision variables because neither is recoverable -- see
    ``src.inverse.identifiability`` -- and because both are things a welding engineer
    specifies from a code rather than discovers from a tensile test.

    ``haz_width_mm`` is deliberately absent rather than defaulted. It is an outcome
    measured on a section after welding, not a setting, so the search leaves it unset
    and lets the model impute it exactly as the forward path does.
    """

    alloy_family: str
    thickness_mm: float = 6.0
    test_temp_C: float = 25.0
    post_weld_condition: str = "as_welded"
    tig_variant: str = "standard"
    gas_flow_L_min: float = 12.0
    bevel_angle_deg: float = 60.0
    repair_condition: str = "R0"

    def to_row_kwargs(self) -> dict:
        """The context as ``CurvePredictor.build_input_row`` expects it."""
        return {
            "alloy_family": self.alloy_family,
            "thickness_mm": float(self.thickness_mm),
            "test_temp_C": float(self.test_temp_C),
            "post_weld_condition": self.post_weld_condition,
            "tig_variant": self.tig_variant,
            "gas_flow_L_min": float(self.gas_flow_L_min),
            "bevel_angle_deg": float(self.bevel_angle_deg),
            "repair_condition": REPAIR_CONDITIONS.get(
                self.repair_condition, self.repair_condition
            ),
        }


@dataclass
class Recipe:
    """One candidate weld procedure, with everything needed to judge it."""

    current_A: float
    voltage_V: float
    travel_speed_mm_min: float
    root_gap_mm: float
    n_passes: float
    filler: str
    heat_input_kJ_mm: float
    achieved: dict
    errors: dict
    property_error: float
    envelope_distance: float
    in_envelope: bool
    is_knee: bool = False

    def as_row(self) -> dict:
        return {
            "Current (A)": round(self.current_A, 1),
            "Voltage (V)": round(self.voltage_V, 2),
            "Travel speed (mm/min)": round(self.travel_speed_mm_min, 1),
            "Heat input (kJ/mm)": round(self.heat_input_kJ_mm, 3),
            "Root size (mm)": round(self.root_gap_mm, 2),
            "Passes": int(self.n_passes),
            "Filler": self.filler,
            "Yield (MPa)": round(self.achieved["yield_MPa"], 1),
            "UTS (MPa)": round(self.achieved["uts_MPa"], 1),
            "Elongation (%)": round(self.achieved["elongation_pct"], 2),
            "Miss (%)": round(100.0 * self.property_error, 1),
            "In envelope": "yes" if self.in_envelope else "no",
        }


@dataclass
class RecipeSet:
    """The family of recipes that reach a target, best first."""

    recipes: list[Recipe]
    n_pareto: int
    space: SearchSpace
    targets: DesignTargets
    context: FixedContext
    weights: dict
    warnings: list = field(default_factory=list)
    # Set by ``InverseDesigner.design``, which owns the reachability judgement; the
    # search itself always returns its best effort and has no opinion on whether that
    # effort was good enough.
    reachable: bool = True
    verdict: str = ""

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame([recipe.as_row() for recipe in self.recipes])


def target_weights(manifest: Optional[dict]) -> dict:
    """Each target's weight is the cross-validated R2 of the model behind it.

    Read from the manifest rather than written down, so retraining moves the weights
    with the scores. The effect is that a ductility target -- backed by a model
    scoring 0.318 -- pulls the optimiser roughly a third as hard as a yield target
    backed by 0.934, which is the honest weighting given how differently those two
    are known.
    """
    if not manifest:
        return dict(DEFAULT_TARGET_WEIGHTS)

    scores = {
        entry.get("target"): entry.get("cv_r2")
        for entry in manifest.get("models", [])
        if entry.get("cv_r2") is not None
    }
    weights = {}
    for name, source in _WEIGHT_SOURCE.items():
        value = scores.get(source)
        weights[name] = (
            float(value)
            if value is not None and float(value) > 0
            else DEFAULT_TARGET_WEIGHTS[name]
        )
    return weights


def property_error(achieved: dict, targets: DesignTargets, weights: dict) -> float:
    """Weighted mean relative miss over the targets the user actually specified.

    Relative rather than absolute, so a 20 MPa miss on a 2000 MPa maraging weld does
    not count the same as a 20 MPa miss on a 200 MPa aluminium one.
    """
    wanted = targets.specified()
    if not wanted:
        raise ValueError("no targets specified: nothing to search for")

    total = 0.0
    total_weight = 0.0
    for name, want in wanted.items():
        weight = weights.get(name, 1.0)
        total += weight * abs(float(achieved[name]) - want) / abs(want)
        total_weight += weight
    return float(total / total_weight) if total_weight else float("inf")


def _decode(x: np.ndarray, space: SearchSpace) -> list[dict]:
    """Turn the optimiser's matrix into candidate dicts.

    ``n_passes`` is rounded and the filler index is floored: pymoo searches a
    continuous box, so the integrality of those two is imposed here, in one place,
    rather than being assumed anywhere downstream.
    """
    candidates = []
    for row in np.atleast_2d(x):
        candidate = {}
        for index, name in enumerate(SEARCHED_PARAMETERS):
            value = float(row[index])
            if name in INTEGER_PARAMETERS:
                low, high = space.bounds[name]
                value = float(min(max(round(value), round(low)), round(high)))
            candidate[name] = value
        filler_index = int(
            np.clip(int(row[len(SEARCHED_PARAMETERS)]), 0, len(space.fillers) - 1)
        )
        candidate["filler"] = space.fillers[filler_index]
        candidates.append(candidate)
    return candidates


def _coordinates(recipe: "Recipe", space: SearchSpace) -> np.ndarray:
    """A recipe as a point in the normalised decision box, for measuring spread.

    Normalised per parameter so that 30 mm/min of travel speed and 0.3 mm of root gap
    are comparable; without it, whichever parameter has the widest numeric range would
    decide what counts as a different recipe.
    """
    values = []
    for name in SEARCHED_PARAMETERS:
        low, high = space.bounds[name]
        span = high - low if high > low else 1.0
        values.append((float(getattr(recipe, name)) - low) / span)
    divisor = max(len(space.fillers) - 1, 1)
    values.append(space.fillers.index(recipe.filler) / divisor)
    return np.asarray(values, dtype=float)


def _deduplicate(recipes: list["Recipe"]) -> list["Recipe"]:
    """Distinct procedures only.

    A converged NSGA-II population holds many copies of the same good solution, and
    once the envelope became a hard constraint the feasible region narrowed enough
    that four of five returned recipes were character-for-character identical. A table
    of the same weld repeated is worse than a shorter table: it reads as five
    independent ways to reach the target when there is one.

    Rounded to the precision the recipe card prints at, so two procedures that differ
    only past the displayed decimal are correctly treated as the same procedure.
    """
    unique: dict[tuple, "Recipe"] = {}
    for recipe in recipes:
        key = (
            round(recipe.current_A, 1),
            round(recipe.voltage_V, 2),
            round(recipe.travel_speed_mm_min, 1),
            round(recipe.root_gap_mm, 2),
            int(recipe.n_passes),
            recipe.filler,
        )
        kept = unique.get(key)
        if kept is None or (recipe.is_knee and not kept.is_knee):
            unique[key] = recipe
    return list(unique.values())


def _select_diverse(
    recipes: list["Recipe"], space: SearchSpace, max_recipes: int
) -> list["Recipe"]:
    """The knee, then the most different recipes that reach the target about as well.

    Farthest-point selection: repeatedly take the candidate whose nearest already-chosen
    neighbour is furthest away. A documented, deterministic rule -- like ``knee_point``
    itself -- so the returned set is reproducible rather than whatever order the front
    happened to come back in.

    This is what makes the returned set a family rather than a ranked list. Selecting
    by accuracy alone filled the table with copies of the single best point, which
    hides exactly the non-uniqueness the set exists to show.
    """
    if not recipes:
        return []

    best_error = min(recipe.property_error for recipe in recipes)
    threshold = max(
        best_error * ACCEPTABLE_ERROR_MULTIPLE, best_error + ACCEPTABLE_ERROR_FLOOR
    )
    acceptable = [
        recipe for recipe in recipes if recipe.property_error <= threshold
    ] or list(recipes)

    knees = [recipe for recipe in acceptable if recipe.is_knee]
    seed = knees[0] if knees else min(
        acceptable, key=lambda recipe: recipe.property_error
    )
    chosen = [seed]
    remaining = [recipe for recipe in acceptable if recipe is not seed]
    points = {id(recipe): _coordinates(recipe, space) for recipe in acceptable}

    while remaining and len(chosen) < max_recipes:
        furthest = max(
            remaining,
            key=lambda recipe: min(
                float(np.linalg.norm(points[id(recipe)] - points[id(picked)]))
                for picked in chosen
            ),
        )
        chosen.append(furthest)
        remaining.remove(furthest)
    return chosen


class InverseDesignProblem(Problem):
    """Vectorised, not elementwise, and that is the difference between a usable tool
    and an unusable one.

    A population of 60 over 60 generations is 3600 forward evaluations. Scored one at
    a time through ``CurvePredictor.predict`` that is tens of seconds; scored a
    generation at a time through ``forward_batch`` it is a fraction of a second, so
    pymoo's ``Problem`` is subclassed rather than ``ElementwiseProblem``.
    """

    def __init__(
        self,
        predictor: CurvePredictor,
        targets: DesignTargets,
        context: FixedContext,
        space: SearchSpace,
        weights: dict,
    ):
        self.predictor = predictor
        self.targets = targets
        self.context = context
        self.space = space
        self.weights = weights
        self.context_kwargs = context.to_row_kwargs()

        bounds = dict(space.bounds)
        # A root opening wider than the plate is not a groove weld, and the corpus-wide
        # root-gap range (up to 12 mm) is otherwise inherited whole by any family that
        # never reported one -- which produced 10.9 mm root gaps on 6 mm plate. The
        # limit is context-dependent, so it belongs here rather than in the space,
        # which knows the alloy family but not the joint.
        # The cap can land below the family's observed low -- a family welded at 2.4 mm
        # root gap, asked for on 0.89 mm plate, which the corpus does contain. Capping
        # the upper bound alone then inverts the range and pymoo asserts, so the lower
        # bound follows it down. A joint thinner than anything the family was welded at
        # is an extrapolation either way, and the envelope constraint is what reports
        # that; the bounds only have to stay a valid box.
        gap_low, gap_high = bounds["root_gap_mm"]
        gap_high = min(gap_high, float(context.thickness_mm))
        gap_low = min(gap_low, gap_high)
        if gap_high <= gap_low:
            gap_low = max(0.0, gap_high - max(0.1 * gap_high, 0.1))
        bounds["root_gap_mm"] = (gap_low, gap_high)

        lower = [bounds[name][0] for name in SEARCHED_PARAMETERS] + [0.0]
        upper = [bounds[name][1] for name in SEARCHED_PARAMETERS] + [
            float(len(space.fillers)) - 1e-6
        ]
        # Not `self.bounds`: pymoo's Problem exposes a bounds() method and shadowing
        # it with a dict breaks its sampling operator.
        self.search_bounds = bounds
        super().__init__(
            n_var=len(SEARCHED_PARAMETERS) + 1,
            n_obj=2,
            n_ieq_constr=1,
            xl=np.array(lower, dtype=float),
            xu=np.array(upper, dtype=float),
        )

    def evaluate_candidates(self, candidates: list[dict]) -> pd.DataFrame:
        """Forward properties plus the three objectives, one row per candidate."""
        batch = build_batch(self.predictor, self.context_kwargs, candidates)
        # Rounded before anything reads them, so the thread-scheduling noise in
        # LightGBM's prediction cannot decide a comparison. See OBJECTIVE_DECIMALS.
        properties = predict_properties(self.predictor, batch).round(OBJECTIVE_DECIMALS)

        errors = [
            property_error(properties.iloc[index].to_dict(), self.targets, self.weights)
            for index in range(len(candidates))
        ]
        # Heat input joins the candidate before the envelope is scored: it is one of
        # the three objectives, and without a floor of its own the optimiser drives it
        # to the lowest-energy corner and recommends a lack-of-fusion weld.
        heat = batch["heat_input_kJ_mm"].to_numpy(dtype=float)
        distances = [
            envelope_distance(
                self.space, dict(candidate, heat_input_kJ_mm=float(heat[index]))
            )
            for index, candidate in enumerate(candidates)
        ]

        result = properties.copy()
        result["property_error"] = np.round(errors, OBJECTIVE_DECIMALS)
        result["envelope_distance"] = np.round(distances, OBJECTIVE_DECIMALS)
        result["heat_input_kJ_mm"] = np.round(
            batch["heat_input_kJ_mm"].to_numpy(dtype=float), OBJECTIVE_DECIMALS
        )
        return result

    def _evaluate(self, x, out, *args, **kwargs):
        scored = self.evaluate_candidates(_decode(x, self.space))
        out["F"] = np.column_stack(
            [
                scored["property_error"].to_numpy(dtype=float),
                scored["heat_input_kJ_mm"].to_numpy(dtype=float),
            ]
        )
        # Feasible at or below zero, so a solution is only offered if it sits inside
        # the settings this alloy family was actually welded at.
        out["G"] = scored["envelope_distance"].to_numpy(dtype=float).reshape(-1, 1)


def search_recipes(
    predictor: CurvePredictor,
    targets: DesignTargets,
    context: FixedContext,
    space: SearchSpace,
    population_size: int = POPULATION_SIZE,
    generations: int = GENERATIONS,
    seed: int = 42,
    max_recipes: int = 8,
) -> RecipeSet:
    """Search for recipes reaching ``targets``, and return the family that does.

    The knee point of the normalised front is placed first -- the same documented,
    reproducible rule ``src.models.nsga_refine`` uses to pick one anchor set from a
    front -- and the remainder follow in order of how closely they hit the targets, so
    a user reading down the table sees the balanced recommendation first and the
    single-mindedly accurate ones after it.
    """
    weights = target_weights(predictor.manifest)
    problem = InverseDesignProblem(predictor, targets, context, space, weights)

    result = minimize(
        problem,
        NSGA2(pop_size=population_size),
        get_termination("n_gen", generations),
        seed=seed,
        verbose=False,
        # Kept because the *converged* population is a poor description of the feasible
        # set. By the last generation every member shares one process recipe and
        # differs only in geometry, so a family drawn from it understates how many
        # genuinely different procedures reach the target. Earlier generations hold
        # feasible candidates at quite different currents and travel speeds, and those
        # are real answers, not failed ones.
        save_history=True,
    )

    # Both are None when the constraint admitted nothing at all -- a target so far
    # outside the alloy's envelope that no sampled candidate was ever feasible. The
    # run still has a history full of near misses, and reporting the closest of those
    # with the verdict that says why is more use than raising.
    front = np.atleast_2d(result.F) if result.F is not None else np.empty((0, 2))
    solutions = (
        np.atleast_2d(result.X)
        if result.X is not None
        else np.empty((0, problem.n_var))
    )

    # The knee is chosen from the non-dominated front, but the recipes offered are
    # drawn from the whole final population as well. NSGA-II converges tightly here --
    # a two-objective problem under a feasibility constraint often ends with a front of
    # two -- and a recipe that is dominated only by carrying fractionally more heat is
    # still a perfectly good procedure that reaches the target. Selecting from the
    # front alone reported a family of two when the population held a dozen distinct
    # ways to weld the joint.
    seen_rows: list[np.ndarray] = [solutions] if solutions.size else []
    for entry in getattr(result, "history", None) or []:
        population = getattr(entry, "pop", None)
        if population is not None and len(population) > 0:
            seen_rows.append(np.atleast_2d(population.get("X")))
    population = getattr(result, "pop", None)
    if population is not None and len(population) > 0:
        seen_rows.append(np.atleast_2d(population.get("X")))
    # Unique rows, in first-seen order so the front stays at the top and the result
    # does not depend on numpy's sort tie-breaking.
    stacked = np.vstack(seen_rows)
    _, first_index = np.unique(stacked.round(6), axis=0, return_index=True)
    solutions = stacked[np.sort(first_index)]

    if not seen_rows:
        raise RuntimeError("the optimiser returned no candidates at all")

    candidates = _decode(solutions, space)
    scored = problem.evaluate_candidates(candidates)
    # knee_point over the front only, then located by index in the combined list -- the
    # front's rows come first, so its index carries over unchanged. With no feasible
    # front there is no knee to take, and the closest candidate stands in so that
    # exactly one recipe is always marked as the recommendation.
    knee = knee_point(front) if front.shape[0] else int(
        scored["property_error"].to_numpy(dtype=float).argmin()
    )

    wanted = targets.specified()
    recipes = []
    for index, candidate in enumerate(candidates):
        row = scored.iloc[index]
        achieved = {
            "yield_MPa": float(row["yield_MPa"]),
            "uts_MPa": float(row["uts_MPa"]),
            "elongation_pct": float(row["elongation_pct"]),
        }
        distance = float(row["envelope_distance"])
        recipes.append(
            Recipe(
                current_A=candidate["current_A"],
                voltage_V=candidate["voltage_V"],
                travel_speed_mm_min=candidate["travel_speed_mm_min"],
                root_gap_mm=candidate["root_gap_mm"],
                n_passes=candidate["n_passes"],
                filler=candidate["filler"],
                heat_input_kJ_mm=compute_heat_input_kj_mm(
                    voltage_V=candidate["voltage_V"],
                    current_A=candidate["current_A"],
                    travel_speed_mm_min=candidate["travel_speed_mm_min"],
                ),
                achieved=achieved,
                errors={
                    name: (achieved[name] - want) / want
                    for name, want in wanted.items()
                },
                property_error=float(row["property_error"]),
                envelope_distance=distance,
                in_envelope=bool(distance <= 0.0),
                is_knee=index == knee,
            )
        )

    # Knee first as the balanced recommendation, then the recipes most unlike it that
    # still reach the target about as well -- so the table shows the range of
    # procedures that work rather than variations on one of them.
    # Only feasible procedures are offered when any exist; an infeasible candidate from
    # the population is an extrapolation, and the constraint exists to keep those out.
    feasible = [recipe for recipe in recipes if recipe.in_envelope]
    ordered = _select_diverse(_deduplicate(feasible or recipes), space, max_recipes)

    warnings: list[str] = []
    if not feasible:
        # pymoo returns the least-infeasible population when nothing satisfies the
        # constraint, so this is reachable and must be said rather than shown as a
        # normal result.
        warnings.append(
            f"No procedure inside the settings {context.alloy_family} was observed at "
            "could be found; the recipes below are the closest available and are "
            "extrapolations."
        )

    return RecipeSet(
        recipes=ordered,
        n_pareto=int(front.shape[0]),
        space=space,
        targets=targets,
        context=context,
        weights=weights,
        warnings=warnings,
    )
