"""Cells for 05_inverse_design.ipynb."""

_INTRO = """# 5. Inverse design

Target properties in, welding recipe out -- and, first, the measurement showing why
this is a search rather than a regression.
"""

_WHY_NOT_REGRESSION = """\
The obvious construction is to swap the roles: mechanical properties as features,
welding parameters as targets. The cell below fits exactly that, on the protocol used
everywhere else in this project -- `GroupKFold` by paper, out-of-fold predictions
pooled, scored against a mean-predictor floor, best of the same five-learner zoo
notebook 03 uses.

It is run here rather than described because the result is the argument for everything
after it. Read the `score` column against `floor`: a regression target below zero has
not beaten predicting the mean, and a classifier whose accuracy sits on its floor has
learned to name the majority class and nothing else.

Read both columns, not one. Some targets clear their own floor while sitting far below
zero -- better than a constant, still worse than useless -- and at least one scores
*above* zero without being remotely usable. The module's declared bar for "worth acting
on" is `USABLE_R2 = 0.5`, which is generous, since it still leaves half the variance
unexplained.
"""

_BASELINE = """\
import warnings
warnings.filterwarnings("ignore")

import pandas as pd

from src.features.targets import build_modeling_table
from src.inverse.baseline import USABLE_R2, inverse_baseline_table

frame = build_modeling_table(output_path=None)
baseline = inverse_baseline_table(frame)

scored = baseline[(baseline.kind == "regression") & (baseline.model != "(skipped)")]
print(f"scored regression targets : {len(scored)}")
print(f"  below R2 = 0            : {int((scored.score < 0).sum())}")
print(f"  beating their own floor : {int(scored.beats_floor.sum())}")
print(f"  best score              : {scored.score.max():.3f} "
      f"({scored.loc[scored.score.idxmax(), 'target']})")
print(f"  usable (R2 >= {USABLE_R2})     : {int((scored.score >= USABLE_R2).sum())}")

baseline[["target", "kind", "model", "score", "floor", "n", "n_papers", "beats_floor"]]
"""

_WHY_IT_FAILS = """\
The failure is structural, not a tuning problem, and the next cell shows why.

`between_paper_share` is the fraction of a parameter's total variance that lies
*between* papers rather than within them. A value near 1.0 means every study fixed that
parameter and reported one number, so the corpus holds no within-study contrast that
could separate its effect from everything else two labs differ in.
`papers_that_vary_it` counts the studies that moved it at all -- for bevel angle, none
of them.

Grouping by paper -- which this project does everywhere, precisely so a score answers
"how does this generalise to a lab it has never seen?" -- therefore asks an inverse
model to reproduce an unseen lab's recipe from its results. The last line prints how
many rows carry all three input properties at once, which is the real size of the
training set for this problem.
"""

_VARIANCE = """\
from src.inverse.baseline import INVERSE_REGRESSION_TARGETS, REQUIRED_INPUTS
from src.inverse.identifiability import between_paper_variance_share
from src.models.scalar import paper_group

shares = between_paper_variance_share(frame, INVERSE_REGRESSION_TARGETS)

eligible = frame[frame[REQUIRED_INPUTS].notna().all(axis=1)]
print(f"rows carrying yield, UTS and elongation together: {len(eligible)} "
      f"from {paper_group(eligible).nunique()} papers")

shares.sort_values("between_paper_share", ascending=False)
"""

_WHAT_WORKS = """\
The forward model, unlike the inverse one, does respond to these parameters. That is
what makes the problem tractable from the other direction: rather than learning the
inverse map, search the forward map for parameter sets whose predicted properties match
the request.

The sweep below moves one parameter at a time across its range and reports how far the
predicted properties travel. Two rows decide the design of the whole module --
`repair_condition` and `bevel_angle_deg` move the model by essentially nothing, so no
search over them could find anything, and they become inputs the user sets instead of
outputs the tool invents.

`haz_width_mm` is the interesting one. It *does* move the model, by a lot. It is still
excluded, for reasons the next cell makes explicit.
"""

_SENSITIVITY = """\
from src.inverse.identifiability import SIGNAL_THRESHOLD_MPa, forward_sensitivity
from src.models.predictor import CurvePredictor

predictor = CurvePredictor()
print(f"loaded from disk: {predictor.loaded_from_disk}")
print(f"signal threshold: {SIGNAL_THRESHOLD_MPa} MPa\\n")

forward_sensitivity(predictor).sort_values("uts_swing_MPa", ascending=False)
"""

_ROLES = """\
Both lines of evidence beside the decision each one drives. `role` is declared in
`src.inverse.identifiability`; every number beside it is measured when this cell runs,
and the test suite asserts the two still agree -- so a parameter that becomes
recoverable as the corpus grows fails a test rather than staying excluded by inertia.

The three exclusions are not the same exclusion:

- **bevel angle** and **repair condition** are excluded because the model does not
  respond to them. No paper varies bevel angle within itself, and three R1 rows against
  three R2 rows is not enough for any tree to split on.
- **HAZ width** is excluded despite a large response, because that response rests on 16
  rows from 7 papers -- most of the corpus is median-imputed for that column -- and
  because a HAZ width is measured on a section *after* welding rather than dialled in
  before it. The search leaves it unset and lets the model impute, exactly as the
  forward path does.
"""

_ROLE_TABLE = """\
from src.inverse.identifiability import identifiability_table

identifiability_table(predictor, frame)[
    ["parameter", "role", "uts_swing_MPa", "n_rows", "n_papers", "basis"]
]
"""

_DESIGNING = """\
Now the module itself. `InverseDesigner` holds the same `CurvePredictor` used above --
one set of models, both directions -- and searches for recipes reaching a requested
property set.

The request below is deliberately a reachable one: roughly what SS304 delivers at
mid-range settings. What matters in the output is not the first row but the spread down
the table. Those recipes reach comparable properties by different routes, which is a
real property of welding rather than optimiser noise: a higher current run faster
deposits similar energy to a lower current run slowly.

Note `In envelope`. The search treats staying inside the settings the alloy was
actually welded at as a *constraint*, not a preference. It began as a third objective
and every recipe came back an extrapolation, recommending 0.065 kJ/mm on 6 mm plate --
which is a lack-of-fusion defect rather than an efficient weld.
"""

_DESIGN = """\
from src.inverse.predictor import InverseDesigner
from src.inverse.search import DesignTargets, FixedContext

designer = InverseDesigner(forward=predictor, frame=frame)
reachable = designer.design(
    DesignTargets(yield_MPa=330.0, uts_MPa=560.0, elongation_pct=30.0),
    FixedContext(alloy_family="SS304", thickness_mm=6.0),
)
print(reachable.verdict)
for note in reachable.warnings:
    print(f"  - {note}")
print()
print("objective weights (manifest cross-validated R2):", reachable.weights)
reachable.as_frame()
"""

_ENVELOPE = """\
What the constraint is actually made of, for this alloy. `envelope` is what SS304 was
observed at; `bounds` is the box the optimiser samples in.

`single_valued` is worth reading. SS304 was welded at exactly one root gap across all
35 papers, which makes its envelope a zero-width point that a real-valued search can
never land inside -- so every recipe was reported as an extrapolation on the strength
of a parameter the corpus says nothing about the spread of. Single-valued parameters
get a tolerance band instead, and `fallbacks` names the parameters this family never
reported at all, where the corpus-wide range stood in.
"""

_SPACE = """\
space = reachable.space
print(f"alloy family    : {space.alloy_family} ({space.n_family_rows} rows)")
print(f"single-valued   : {space.single_valued}")
print(f"fallbacks       : {space.fallbacks}")
print(f"fillers observed: {space.fillers}\\n")

pd.DataFrame([
    {
        "parameter": name,
        "observed low": space.envelope[name][0],
        "observed high": space.envelope[name][1],
        "tolerance": space.tolerance.get(name, 0.0),
        "search low": space.bounds.get(name, (None, None))[0],
        "search high": space.bounds.get(name, (None, None))[1],
    }
    for name in space.envelope
]).round(3)
"""

_UNREACHABLE = """\
The behaviour that matters most has nothing to do with optimisation quality: refusing
to answer a request the model cannot reach.

Al6061 predicts around 200 MPa UTS across its whole parameter range. Asked for 900, the
optimiser still returns its best effort -- it always will -- and that best effort looks
exactly like a successful one unless something checks it. The verdict below is that
check, and it names what *is* achievable rather than only reporting failure.
"""

_UNREACHABLE_RUN = """\
unreachable = designer.design(
    DesignTargets(uts_MPa=900.0),
    FixedContext(alloy_family="Al6061", thickness_mm=6.0),
)
print(f"reachable: {unreachable.reachable}\\n")
print(unreachable.verdict)
unreachable.as_frame().head(3)
"""

_CLOSING_THE_LOOP = """\
A recipe is only meaningful if it produces the curve it claims to. The cell below pushes
the top recipe back through the *forward* pipeline -- the same path the search optimised
against -- and plots the result against the requested anchors.

Agreement here is a consistency check rather than independent validation: the same
models produced both numbers. What it does catch is a recipe the search scored well
that the full forward path, which includes NSGA-II anchor refinement the search's batch
evaluator skips, turns into a different curve.
"""

_LOOP = """\
import matplotlib.pyplot as plt

best = reachable.recipes[0]
prediction = predictor.predict(
    alloy_family="SS304", thickness_mm=6.0, test_temp_C=25.0,
    current_A=best.current_A, voltage_V=best.voltage_V,
    travel_speed_mm_min=best.travel_speed_mm_min, root_gap_mm=best.root_gap_mm,
    n_passes=best.n_passes, filler=best.filler, gas_flow_L_min=12.0,
    bevel_angle_deg=60.0,
)

figure, axis = plt.subplots(figsize=(7.2, 4.6))
axis.plot(prediction.curve.strain_pct, prediction.curve.stress_MPa,
          lw=2.2, color="#c0392b", label="curve from the recommended recipe")
axis.plot(prediction.scalars["uniform_strain_pct"], 560.0, "*", ms=15,
          color="#1f3a93", label="requested UTS (560 MPa)")
axis.plot(prediction.scalars["yield_strain_pct"], 330.0, "P", ms=11,
          color="#1f3a93", label="requested yield (330 MPa)")
axis.set_xlabel("Engineering strain (%)")
axis.set_ylabel("Engineering stress (MPa)")
axis.set_xlim(left=0)
axis.set_ylim(bottom=0)
axis.grid(alpha=0.25, lw=0.5)
axis.legend(fontsize=9)
axis.set_title("Recommended recipe, pushed back through the forward model")
plt.tight_layout()
plt.show()

pd.DataFrame({
    "property": ["yield_MPa", "uts_MPa", "elongation_pct"],
    "requested": [330.0, 560.0, 30.0],
    "search predicted": [best.achieved[k]
                         for k in ("yield_MPa", "uts_MPa", "elongation_pct")],
    "full forward path": [
        prediction.scalars["yield_MPa"], prediction.scalars["uts_MPa"],
        prediction.scalars["fracture_strain_pct"],
    ],
}).round(2)
"""

_USE_AND_MISUSE = """\
## What this notebook does and does not establish

**Established.** The direct inverse regression is unusable on this corpus, measured on
the same protocol every other score in this project uses, and the reason is visible in
the variance decomposition rather than inferred: welding parameters are paper-level
constants, so grouped CV asks for an unseen lab's recipe from about a dozen recipes.
The forward model responds to five of the requested parameters and to neither bevel
angle nor repair condition. The search returns recipes reaching a reachable target,
inside the settings the alloy was actually welded at, and refuses an unreachable one.

**Not established.** That any recipe here would work in a shop. Every number comes from
a model with a held-out UTS MAE of 101 MPa, trained on 227 specimens from 35 papers,
and the search cannot be more accurate than the model it searches. The spread across
recipes is a lower bound on non-uniqueness, not a confidence interval. The agreement in
the last cell is two views of the same models rather than validation. And where a
family was welded at one setting of a parameter, `in envelope` means "near the single
value on record", which is a much weaker statement than it is for a parameter the
corpus actually varied.

The honest use is narrowing a parameter window before welding trials -- not replacing
them.
"""

CELLS = [
    ("md", _INTRO),
    ("md", _WHY_NOT_REGRESSION),
    ("code", _BASELINE),
    ("md", _WHY_IT_FAILS),
    ("code", _VARIANCE),
    ("md", _WHAT_WORKS),
    ("code", _SENSITIVITY),
    ("md", _ROLES),
    ("code", _ROLE_TABLE),
    ("md", _DESIGNING),
    ("code", _DESIGN),
    ("md", _ENVELOPE),
    ("code", _SPACE),
    ("md", _UNREACHABLE),
    ("code", _UNREACHABLE_RUN),
    ("md", _CLOSING_THE_LOOP),
    ("code", _LOOP),
    ("md", _USE_AND_MISUSE),
]
