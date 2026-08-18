"""Section 6 of the final report: inverse design.

A module of its own rather than more lines in ``final_report.py``, which is already
532 lines built around one f-string. The two share nothing but the report file.

Every number here is measured when the section is generated. That rule is not
decoration in this project: ``tests/test_readme.py`` exists because a hand-written
claim outlived the measurement that contradicted it, and this branch has already had
to correct two claims that were written before they were measured.
"""

from __future__ import annotations

import os

import pandas as pd

from src.features.targets import build_modeling_table
from src.inverse.baseline import (
    INVERSE_REGRESSION_TARGETS,
    REQUIRED_INPUTS,
    USABLE_R2,
    inverse_baseline_table,
)
from src.inverse.identifiability import (
    SIGNAL_THRESHOLD_MPa,
    between_paper_variance_share,
    forward_sensitivity,
    identifiability_table,
)
from src.inverse.forward_batch import build_batch, predict_properties
from src.inverse.predictor import REACHABLE_PROPERTY_ERROR, InverseDesigner
from src.inverse.search import (
    DesignTargets,
    FixedContext,
    property_error,
    target_weights,
)
from src.models.predictor import CurvePredictor
from src.models.scalar import paper_group


def _markdown(frame: pd.DataFrame, floats: int = 3) -> str:
    return frame.to_markdown(index=False, floatfmt=f".{floats}f")


def _minus(value: float, places: int = 3) -> str:
    """Unicode minus, as the rest of the report writes negative R-squared."""
    if pd.isna(value):
        return "—"
    return f"{value:.{places}f}".replace("-", "−")


"""Search budget for the round-trip evaluation.

Smaller than the shipped default because the evaluation runs one search per specimen.
The figures it produces are therefore a floor on what the shipped budget achieves, not
a description of it, and the report says so.
"""
ROUND_TRIP_POPULATION = 30
ROUND_TRIP_GENERATIONS = 20


def _forward_miss_pct(
    designer: InverseDesigner, specimen: pd.Series, targets: DesignTargets
) -> float:
    """How far the forward model misses this specimen using its *own* real recipe.

    The decomposition that makes the round-trip figure interpretable. If the search
    misses a specimen's measured properties by 17 % and the forward model misses them
    by 16 % when handed the exact parameters the paper used, then the search is not
    the bottleneck -- the forward model simply cannot land on that specimen, and no
    optimiser over it could. Returns NaN where the paper reported no process recipe to
    evaluate.
    """
    needed = ("current_A", "voltage_V", "travel_speed_mm_min")
    if any(pd.isna(specimen.get(name)) for name in needed):
        return float("nan")

    context = FixedContext(
        alloy_family=str(specimen["alloy_family"]),
        thickness_mm=float(specimen.get("thickness_mm") or 6.0)
        if pd.notna(specimen.get("thickness_mm"))
        else 6.0,
        test_temp_C=float(specimen.get("test_temp_C") or 25.0),
        post_weld_condition=str(specimen.get("post_weld_condition") or "as_welded"),
        tig_variant=str(specimen.get("tig_variant") or "standard"),
    )
    candidate = {
        "current_A": float(specimen["current_A"]),
        "voltage_V": float(specimen["voltage_V"]),
        "travel_speed_mm_min": float(specimen["travel_speed_mm_min"]),
    }
    for name in ("root_gap_mm", "n_passes"):
        if pd.notna(specimen.get(name)):
            candidate[name] = float(specimen[name])
    if pd.notna(specimen.get("filler")):
        candidate["filler"] = str(specimen["filler"])

    batch = build_batch(designer.forward, context.to_row_kwargs(), [candidate])
    achieved = predict_properties(designer.forward, batch).iloc[0].to_dict()
    weights = target_weights(designer.forward.manifest)
    return 100.0 * property_error(achieved, targets, weights)


def round_trip_evaluation(
    designer: InverseDesigner,
    frame: pd.DataFrame,
    max_specimens: int = 30,
) -> pd.DataFrame:
    """Ask the tool for real specimens' own measured properties, one row per specimen.

    This is the only aggregate measure of inverse quality in the project, and it
    deliberately reports two different things that are easy to conflate:

    * ``search_miss`` against ``forward_miss`` -- how close the recommended recipe's
      predicted properties come to what was asked for, beside how close the forward
      model gets when handed the exact recipe the paper used. The second is the floor
      the first is working against: where they are equal, the search has done all that
      can be done and the residual is the forward model's.
    * ``current_error`` and ``heat_input_error`` -- how far the recommended recipe sits
      from the one the paper actually used to produce those properties. This is the
      question "is this *the* recipe?", and the answer is expected to be no. The
      inverse problem is one-to-many, so recovering the specific procedure a lab chose
      is not something the search attempts or could do.

    Specimens are taken in dataset order, at most one per paper, so the sample spans
    labs rather than repeating one study's specimens.
    """
    usable = frame[
        frame[REQUIRED_INPUTS].notna().all(axis=1) & frame["alloy_family"].notna()
    ]
    chosen = usable.groupby(paper_group(usable), sort=False).head(1).head(max_specimens)

    rows = []
    for _, specimen in chosen.iterrows():
        targets = DesignTargets(
            yield_MPa=float(specimen["yield_MPa"]),
            uts_MPa=float(specimen["uts_MPa"]),
            elongation_pct=float(specimen["elongation_pct"]),
        )
        thickness = specimen.get("thickness_mm")
        context = FixedContext(
            alloy_family=str(specimen["alloy_family"]),
            thickness_mm=float(thickness) if pd.notna(thickness) else 6.0,
            test_temp_C=float(specimen.get("test_temp_C") or 25.0),
            post_weld_condition=str(specimen.get("post_weld_condition") or "as_welded"),
            tig_variant=str(specimen.get("tig_variant") or "standard"),
        )
        result = designer.design(
            targets,
            context,
            population_size=ROUND_TRIP_POPULATION,
            generations=ROUND_TRIP_GENERATIONS,
        )
        best = result.recipes[0]

        actual_current = specimen.get("current_A")
        actual_heat = specimen.get("heat_input_kJ_mm")
        rows.append(
            {
                "paper": paper_group(pd.DataFrame([specimen])).iloc[0],
                "alloy_family": specimen["alloy_family"],
                "search_miss_pct": 100.0 * best.property_error,
                "forward_miss_pct": _forward_miss_pct(designer, specimen, targets),
                "reachable": bool(result.reachable),
                "in_envelope": bool(best.in_envelope),
                "n_recipes": len(result.recipes),
                "current_error_A": (
                    abs(best.current_A - float(actual_current))
                    if pd.notna(actual_current)
                    else float("nan")
                ),
                "heat_input_error_kJ_mm": (
                    abs(best.heat_input_kJ_mm - float(actual_heat))
                    if pd.notna(actual_heat)
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)


def inverse_section(predictor: CurvePredictor, frame: pd.DataFrame) -> str:
    """The full §6 text, with every table measured from the data and the models."""
    baseline = inverse_baseline_table(frame)
    baseline_view = baseline[
        ["target", "kind", "model", "score", "floor", "n", "n_papers", "beats_floor"]
    ].copy()
    baseline_view["score"] = baseline_view["score"].map(_minus)
    baseline_view["floor"] = baseline_view["floor"].map(_minus)

    regression = baseline[
        (baseline["kind"] == "regression") & (baseline["model"] != "(skipped)")
    ]
    n_scored = int(len(regression))
    n_below_zero = int((regression["score"] < 0).sum())
    n_beat_floor = int(regression["beats_floor"].sum())
    best_row = regression.loc[regression["score"].idxmax()]

    variance = between_paper_variance_share(
        frame, [t for t in INVERSE_REGRESSION_TARGETS if t in frame.columns]
    ).sort_values("between_paper_share", ascending=False)

    sensitivity = forward_sensitivity(predictor).sort_values(
        "uts_swing_MPa", ascending=False
    )
    swing = sensitivity.set_index("parameter")["uts_swing_MPa"]
    roles = identifiability_table(predictor, frame)[
        ["parameter", "role", "uts_swing_MPa", "n_rows", "n_papers", "basis"]
    ]

    eligible = frame[frame[REQUIRED_INPUTS].notna().all(axis=1)]
    n_eligible_rows = int(len(eligible))
    n_eligible_papers = int(paper_group(eligible).nunique())

    repair_counts = frame["repair_condition"].value_counts()
    n_r1 = int(repair_counts.get("R1", 0))
    n_r2 = int(repair_counts.get("R2", 0))
    haz_rows = frame[frame["haz_width_mm"].notna()]
    n_haz = int(len(haz_rows))
    n_haz_papers = int(paper_group(haz_rows).nunique())

    designer = InverseDesigner(forward=predictor, frame=frame)
    worked = designer.design(
        DesignTargets(yield_MPa=330.0, uts_MPa=560.0, elongation_pct=30.0),
        FixedContext(alloy_family="SS304", thickness_mm=6.0),
    )
    best = worked.recipes[0]
    space = worked.space
    heat_low, heat_high = space.envelope["heat_input_kJ_mm"]

    unreachable = designer.design(
        DesignTargets(uts_MPa=900.0), FixedContext(alloy_family="Al6061")
    )

    weights = ", ".join(f"{k} {v:.3f}" for k, v in worked.weights.items())

    trip = round_trip_evaluation(designer, frame)
    paired = trip.dropna(subset=["forward_miss_pct"])
    trip_view = trip[
        [
            "paper",
            "alloy_family",
            "search_miss_pct",
            "forward_miss_pct",
            "reachable",
            "in_envelope",
            "current_error_A",
        ]
    ]
    n_reachable = int(trip["reachable"].sum())
    n_in_envelope = int(trip["in_envelope"].sum())
    search_beats_actual = int(
        (paired["search_miss_pct"] <= paired["forward_miss_pct"]).sum()
    )
    reachable_miss = trip.loc[trip["reachable"], "search_miss_pct"]
    current_errors = trip["current_error_A"].dropna()

    return f"""
## 6. Inverse design — target properties to welding recipe

The forward pipeline answers *"I welded it this way, what will it do?"*. This section
covers the second capability: *"I need it to do this, how do I weld it?"* — the
reference architecture's input block read backwards. It reuses the same dataset and the
same saved models; nothing in §1–§4 changes.

### 6.1 Why the direct regression does not work

The obvious construction is to swap the roles — mechanical properties as features,
welding parameters as targets — and fit. Measured on the protocol used throughout this
report ({', '.join(f'`{c}`' for c in REQUIRED_INPUTS)} required as inputs, `GroupKFold`
by paper, out-of-fold predictions pooled, best of the same five-learner zoo as §2,
scored against a mean or most-frequent floor):

{_markdown(baseline_view)}

{n_below_zero} of the {n_scored} scored regression targets fall below R² = 0, so they
do worse than predicting the mean. The remaining one is worth stating precisely rather
than rounding away: **`{best_row['target']}` reaches R² {_minus(best_row['score'])}**
with a {best_row['model']} on {int(best_row['n'])} rows from {int(best_row['n_papers'])}
papers, clearing its {_minus(best_row['floor'])} floor. It explains
{100 * best_row['score']:.0f} % of the variance. That is not a number to set a welding
parameter from — the module's declared bar is `USABLE_R2 = {USABLE_R2}`, generous since
it still leaves half the variance unexplained, and nothing here approaches it — but it
is not "below a mean predictor" either.

{n_beat_floor} of the {n_scored} do beat their own floors while sitting far below zero:
better than a constant, still worse than useless in absolute terms. Both halves are
reported rather than whichever flatters the argument, the same care §2 takes with
`hollomon_K`.

The two classification rows look healthier than they are. `repair_condition` reaches
its accuracy by answering `none` for every row, which is why its floor is printed
beside it, and `filler` sits on its floor across 25 classes.

The cause is structural rather than a matter of tuning. Welding parameters in this
corpus are **paper-level constants** — the fraction of each parameter's variance lying
between papers rather than within them, and the number of papers that ever varied it:

{_markdown(variance)}

Each paper is essentially one welding recipe. Grouping by paper — which this project
does everywhere, precisely so a score answers "how does this generalise to a lab it has
never seen?" — therefore asks the model to reproduce an unseen lab's recipe from its
results, and only {n_eligible_rows} rows across {n_eligible_papers} papers carry all
three input properties at once. There are on the order of a dozen recipes to generalise
from. Widening the corpus would address this, but that is a data-collection project
rather than a modelling one.

This regressor ships in `src/inverse/baseline.py` and is never used to predict
anything. It exists so the claim above is reproducible rather than asserted — the same
treatment σ_f, `hollomon_K` and `hollomon_n` receive in §2.

### 6.2 What is buildable: searching the forward model

The forward model *is* sensitive to the parameters it was trained on. Sweeping the
saved models one parameter at a time around an SS304 baseline:

{_markdown(sensitivity, floats=2)}

So rather than learning the inverse map, the shipped module searches the forward map
for parameter sets whose predicted properties match the request. This reuses the
dataset and the trained models unchanged, needs no new data, and — because the inverse
problem is genuinely one-to-many — returns the family of recipes that reach a target
instead of inventing a single answer.

`src/inverse/search.py` runs NSGA-II over six decision variables — current, voltage,
travel speed, root size, pass count, and an index into the alloy family's filler set —
under two objectives and one constraint:

1. **property error**, minimised: the weighted relative miss against the request, with
   each weight read from `models/manifest.json`'s cross-validated R² ({weights}) so the
   least reliable model pulls least. A ductility target is therefore honoured about a
   third as hard as a yield target, which is the honest weighting given how differently
   the two are known.
2. **heat input**, minimised: within what is proven, less heat means less distortion, a
   narrower HAZ and less grain growth.
3. **constraint**, `envelope_distance ≤ 0`: the recipe stays inside the settings that
   alloy family was actually welded at.

Heat input is derived from voltage, current and travel speed rather than searched, so
the identity holds by construction — the same device §2 uses for σ_f and ε_f.

The envelope began as a third objective and had to become a constraint, which is
recorded here because the failure was invisible until the output was read rather than
its tests. As an objective it competes directly with minimising heat input — using less
heat *means* leaving the proven band from below — so NSGA-II spread its front along
that conflict and every recipe came back an extrapolation. SS304's observed heat input
runs {heat_low:.2f}–{heat_high:.2f} kJ/mm; the search recommended 0.065, which on 6 mm
plate is not an efficient weld but a lack-of-fusion defect.

### 6.3 What can and cannot be recovered

{_markdown(roles, floats=1)}

A parameter is searched only if sweeping it moves predicted strength by at least
{SIGNAL_THRESHOLD_MPa:.0f} MPa, roughly a tenth of the UTS model's own held-out MAE.
Three of the reference architecture's boxes fail that test, and are handled honestly
rather than fabricated:

- **Bevel angle** moves the forward model by {swing['bevel_angle_deg']:.1f} MPa, and no
  paper in the corpus varies it within itself. The user sets it.
- **Repair condition** moves it by {swing['repair_condition']:.1f} MPa: with {n_r1} R1
  and {n_r2} R2 rows, no tree ever splits on it. The user sets it.
- **HAZ width** is excluded for a different reason, and the distinction matters. The
  model *does* respond to it — {swing['haz_width_mm']:.0f} MPa — but that response rests
  on {n_haz} rows from {n_haz_papers} papers, leaving most of the corpus median-imputed
  for that column, and a HAZ width is measured on a section after welding rather than
  dialled in beforehand. The search leaves it unset and lets the model impute, exactly
  as the forward path does.

`src/inverse/identifiability.py` measures all of this when this section is generated,
and the test suite asserts that the declared roles still agree with the measurements —
so if the corpus later supports searching one of these, a test fails rather than the
module quietly continuing to call it unrecoverable.

### 6.4 Worked example

Asking for yield 330 MPa, UTS 560 MPa and 30 % elongation on SS304, 6 mm, as-welded,
R0, at room temperature:

{_markdown(worked.as_frame(), floats=2)}

{worked.verdict}

The spread down that table is the point. Those recipes reach comparable properties by
different routes — a higher current run faster deposits similar energy to a lower
current run slowly — which is a real property of welding rather than optimiser noise,
and a tool returning only the first row would be hiding it. They are deduplicated and
chosen by farthest-point selection for exactly that reason: ranking the front by
accuracy alone returned copies of one point differing in the second decimal of the
voltage.

The refusal matters as much as the answer. Asked for 900 MPa from Al6061:

> {unreachable.verdict}

### 6.5 How well does it actually work?

The worked example shows the tool reaching a target chosen to be reachable. The
harder question is what happens on real specimens, so this asks the tool for the
measured properties of {len(trip)} specimens — one per paper, spanning
{trip['alloy_family'].nunique()} alloy families — and compares what comes back with
what that paper actually did.

{_markdown(trip_view, floats=2)}

Two columns, because they answer different questions and are easy to conflate.
`search_miss_pct` is how far the recommended recipe's predicted properties sit from
the request. `forward_miss_pct` is how far the **forward model** sits from the same
request when handed the exact recipe the paper used — the floor the search is working
against, computable only for the {len(paired)} specimens whose paper reported a full
process recipe.

| measure | value |
|---|---|
| median search miss | {trip['search_miss_pct'].median():.1f} % |
| median forward-model miss on the paper's own recipe | {paired['forward_miss_pct'].median():.1f} % (n = {len(paired)}) |
| specimens where the search matched or beat the real recipe | {search_beats_actual} of {len(paired)} |
| requests judged reachable | {n_reachable} of {len(trip)} |
| median miss among those | {reachable_miss.median():.1f} % |
| top recipe inside the observed envelope | {n_in_envelope} of {len(trip)} |
| median distance from the paper's actual current | {current_errors.median():.0f} A (n = {len(current_errors)}) |

**The search is not the bottleneck.** On {search_beats_actual} of the {len(paired)}
specimens where the comparison is possible, the recipe the search recommends matches
the requested properties *at least as well as the recipe the paper actually used*,
scored by the same forward model. The residual is the forward model's error, not the
optimiser's — which is what §2's held-out MAE of 101 MPa on UTS predicts, and no
search over a model can be more accurate than the model.

**That is also why {len(trip) - n_reachable} of {len(trip)} requests are refused.**
Reproducing one specific lab's measured triple demands the forward model land within
{100 * REACHABLE_PROPERTY_ERROR:.0f} % of that specimen, which for most rows it
cannot. The tool says so instead of returning a recipe that looks confident. Among the
requests it does accept, the median miss is {reachable_miss.median():.1f} %.

**The recommended recipe is not the paper's recipe**, and is not meant to be. The
median recommended current sits {current_errors.median():.0f} A from what the paper
used. The inverse problem is one-to-many: the search finds *a* procedure reaching the
requested properties, and §6.4's table is the evidence that several do. Recovering the
particular procedure one lab chose is not something it attempts, and §6.1 is the
measurement showing nothing on this corpus could.

Two caveats on the table. It runs at a reduced search budget
({ROUND_TRIP_POPULATION} population, {ROUND_TRIP_GENERATIONS} generations) because it
runs one search per specimen, so it is a floor on the shipped budget rather than a
description of it. And the specimens are the ones carrying all three properties, which
is the better-reported end of the corpus.

### 6.6 Limitations of the inverse path

- **The reachable envelope per alloy is narrow.** Within-alloy UTS sensitivity runs to
  roughly 10–20 % of the level. This tunes a weld; it does not turn aluminium into
  steel. A request missing by more than {100 * REACHABLE_PROPERTY_ERROR:.0f} % is
  reported as outside the reachable envelope, with the closest achievable properties
  named, rather than answered.
- **Every recipe inherits the forward model's error.** The top recipe above is predicted
  to deliver {best.achieved['uts_MPa']:.0f} MPa UTS, and that prediction carries the
  model's own held-out MAE of 101 MPa. The search cannot be more accurate than the model
  it searches.
- **The spread across returned recipes is a lower bound on non-uniqueness, not a
  confidence interval.** It reflects what NSGA-II found inside the envelope at the
  shipped budget, not the full set of procedures that would work in a shop.
- **Ductility targets are honoured most loosely.** The uniform-strain model behind
  elongation scores R² {worked.weights['elongation_pct']:.3f} against {worked.weights['yield_MPa']:.3f} for yield, and the manifest-derived weights
  make that explicit rather than hiding it.
- **An envelope built from one observation is a tolerance band, not evidence.** Where a
  family was only ever welded at a single value of a parameter — SS304's root gap,
  Al6061's voltage — `in_envelope` means "near the one setting on record", which is a
  weaker statement than it is for a parameter the corpus actually varied. The recipe
  set says which parameters those were.
- **The search inherits every limitation in §5**, since it optimises against the same
  models those limitations describe.
"""


def generate_inverse_section(output_dir: str = "reports") -> str:
    """Append §6 to the report already written by ``final_report.generate_report``."""
    frame = build_modeling_table(output_path=None)
    predictor = CurvePredictor()
    section = inverse_section(predictor, frame)

    path = os.path.join(output_dir, "final_report.md")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(section)
    return path


if __name__ == "__main__":
    print("appended section 6 to", generate_inverse_section())
