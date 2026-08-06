"""Cells for 04_prediction_demo.ipynb."""

_INTRO = """# 4. Prediction demo

The shipped predictor end to end: parameters in, anchors, refinement, curve out.
"""

_THIS_IS_THE_SHIPPED_PATH = """\
Everything below runs through `src.models.predictor.CurvePredictor`, the exact class
the Gradio dashboard imports and calls per interaction -- this notebook does not
reimplement or approximate the prediction path, it exercises it. The constructor
loads the manifest and fitted pipelines that `src.models.train` already wrote to
disk; it only falls back to refitting from the modeling table if no saved manifest
is found. The first cell's `loaded_from_disk` print confirms which branch actually
ran, so that guarantee is checked rather than assumed. This matters beyond
convenience: a dashboard prediction is traceable to one specific saved artifact and
the data it was trained on, not to whatever the modeling table happens to contain
in whatever process imports it.
"""

_SETUP = """\
import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import pandas as pd

from src.models.predictor import CurvePredictor

predictor = CurvePredictor()
print(f"loaded from disk: {predictor.loaded_from_disk}")
print(f"fitted pipelines: {sorted(predictor.pipelines)}")
print(f"{len(predictor.alloy_families())} alloy families available")
"""

_WHY_THESE_FOUR_CASES = """\
The four parameter sets below are chosen to spread across the corpus rather than to
flatter it. `SS304` and `Al6061` are the two best-represented alloy families and sit
squarely inside the training envelope; `duplex_2205` at three passes exercises a
less common multi-pass process condition. The fourth, a P92/SS304L dissimilar joint
tested at 650 C, is deliberately placed near the edge of what the corpus covers --
dissimilar-metal welds and elevated-temperature tests are both thin slices of the 35
papers behind this project. It is included *because* it sits there, not despite it:
a demo that only shows cases the models are comfortable with would hide exactly the
behaviour a user needs to see before trusting an unfamiliar input.

What the cell below actually prints for it is more informative than a warning would
have been: **zero** warnings, while the in-envelope `duplex 2205` case prints one.
Nothing in this predictor checks whether an input is covered by the corpus, so a
corpus-edge case is silent by construction -- see the closing section for exactly
what the `warnings` list does and does not carry.
"""

_CASES = """\
CASES = {
    "SS304, 2-pass, room temperature": dict(
        alloy_family="SS304", current_A=150, voltage_V=14,
        travel_speed_mm_min=150, gas_flow_L_min=12, thickness_mm=6, n_passes=2,
    ),
    "Al6061, single pass, low heat": dict(
        alloy_family="Al6061", current_A=100, voltage_V=12,
        travel_speed_mm_min=200, gas_flow_L_min=14, thickness_mm=4, n_passes=1,
    ),
    "duplex 2205, 3-pass": dict(
        alloy_family="duplex_2205", current_A=180, voltage_V=15,
        travel_speed_mm_min=120, gas_flow_L_min=14, thickness_mm=8, n_passes=3,
    ),
    "P92/SS304L dissimilar at 650 C": dict(
        alloy_family="P92_SS304L_dissimilar", current_A=160, voltage_V=14,
        travel_speed_mm_min=130, gas_flow_L_min=12, thickness_mm=8,
        n_passes=4, test_temp_C=650,
    ),
}

predictions = {name: predictor.predict(**kwargs) for name, kwargs in CASES.items()}
for name, prediction in predictions.items():
    print(f"{name}: {len(prediction.warnings)} warning(s), "
          f"refined={prediction.refinement is not None}")
"""

_PREDICTED_DERIVED_ANALYTIC = """\
The scalar table below reports eleven properties, and they do not all come from the
same place. Three -- `sigma_y`, `sigma_u` and `eps_u` -- are **predicted**: the
output of independently fitted regressions (`FITTED_ANCHORS` in
`src.models.curve_bakeoff`), the only anchors this pipeline actually learns from
welding parameters. Two -- `sigma_f` and `eps_f` -- are **derived**: fixed multiples
of `sigma_u` and `eps_u` (`POST_UTS_DROP_RATIO` and
`UNIFORM_TO_FRACTURE_STRAIN_RATIO` in `src.models.curve`), never regressed
themselves. The remaining six are **analytic**: `E` is looked up from the alloy
family and temperature-corrected rather than predicted from process parameters;
`eps_y`, the Ramberg-Osgood `K` and `n`, toughness and joint efficiency are all
closed-form functions of the five anchors above, computed the same way for every
prediction with no fitted model of their own. Reading the table as eleven
independent predictions would overstate how much of it the regressions are actually
responsible for.
"""

_SCALARS = """\
tables = []
for name, prediction in predictions.items():
    table = prediction.scalar_table().set_index("Property")["Value"].rename(name)
    tables.append(table)
pd.concat(tables, axis=1)
"""

_THE_COUPLINGS_ARE_STRUCTURAL = """\
Both ratio columns in the table below must read **exactly** `0.8400` and `0.8110`
for every case, refined or not: that is not a coincidence of these four inputs, it
is the entire mechanism. `sigma_f` is never predicted independently of `sigma_u` --
it is defined as `sigma_u x POST_UTS_DROP_RATIO`, so `sigma_f < sigma_u` holds by
construction rather than by luck. `eps_f` is defined as `eps_u / UNIFORM_TO_FRACTURE_STRAIN_RATIO`
for the same reason. These constants were adopted on measurement, not convenience:
regressing `sigma_f` directly scored R-squared 0.119 against a -0.014 mean-predictor
floor, while the constant ratio reaches 0.708 on the same 43 curves (see
`src.models.curve` and notebook 03's three-route comparison).

This is worth printing every single time because the guarantee has failed before.
The NSGA-II refinement stage used to search all five anchors independently, which
let a candidate move `sigma_f` and `sigma_u` in opposite directions and break the
ordering the couplings exist to prevent. That was fixed by cutting the optimiser's
decision variables from five to three -- `sigma_f` and `eps_f` are now derived
*inside* the search as well as outside it (`ANCHOR_ORDER` in
`src.models.nsga_refine`) -- and the only way to confirm that fix actually holds is
to keep printing the ratio after refinement, not just before it.
"""

_COUPLINGS = """\
from src.models.curve import POST_UTS_DROP_RATIO, UNIFORM_TO_FRACTURE_STRAIN_RATIO

rows = []
for name, prediction in predictions.items():
    anchors = prediction.anchors
    rows.append({
        "case": name,
        "sigma_f / sigma_u": anchors.fracture_MPa / anchors.uts_MPa,
        "eps_u / eps_f": anchors.uniform_strain_pct / anchors.fracture_strain_pct,
        "sigma_f < sigma_u": anchors.fracture_MPa < anchors.uts_MPa,
        "eps_u < eps_f": anchors.uniform_strain_pct < anchors.fracture_strain_pct,
    })
print(f"expected ratios: {POST_UTS_DROP_RATIO} and {UNIFORM_TO_FRACTURE_STRAIN_RATIO}")
pd.DataFrame(rows).set_index("case").round(4)
"""

_WHAT_THE_CURVES_SHOW = """\
Each panel below marks two points on its predicted curve: the ultimate point, which
sits where the fitted `sigma_u` and `eps_u` regressions put it, and the fracture
point, labelled "fracture (derived)" because it is not predicted at all -- it is
`sigma_u x 0.84` and `eps_u / 0.811`, placed on the curve rather than measured from
it. The rising branch itself is worth the same caution as the anchors: the elastic
segment of every curve here is drawn analytically from `sigma = E * eps` with the
predicted `E`, never learned from a digitized trace. Notebook 02 showed why --
the source figures plot crosshead strain, whose apparent modulus reads a median of
0.11x the handbook value, so learning shape from them would bake that compliance
distortion into every prediction. Nothing in these panels below the yield point is
a measurement; it is physics substituted for a signal the training figures cannot
supply.
"""

_CURVES = """\
figure, axes = plt.subplots(2, 2, figsize=(12, 8.5))
for axis, (name, prediction) in zip(axes.ravel(), predictions.items()):
    curve = prediction.curve
    anchors = prediction.anchors
    axis.plot(curve.strain_pct, curve.stress_MPa, "-", lw=2, color="#2c3e50")
    axis.plot([anchors.uniform_strain_pct], [anchors.uts_MPa], "o",
              color="#c0392b", ms=8, label="ultimate")
    axis.plot([anchors.fracture_strain_pct], [anchors.fracture_MPa], "s",
              color="#16a085", ms=8, label="fracture (derived)")
    axis.set_title(name, fontsize=9)
    axis.set_xlabel("strain (%)")
    axis.set_ylabel("stress (MPa)")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25, lw=0.4)
figure.tight_layout()
"""

_RAW_ANCHORS_EXPLAINED = """\
`predict()` returns anchors *after* refinement has already replaced them, so
nothing shown so far reveals what Stage 1 actually predicted for `duplex 2205`
before NSGA-II touched it -- only that refinement fired. The table below calls
`predict_anchors` directly on each case's built input row, the same method
`predict()` calls internally, before `validate_preserving_couplings` or
`refine_anchors` ever run. What it shows is exactly Stage 1's regression output,
unedited.

That is worth seeing on its own terms: a real, plausible parameter set producing a
predicted yield strength above its predicted ultimate is one of the more
interesting things this notebook can show. It is not a contrived failure -- it is
two independently fitted regressions genuinely disagreeing, which is exactly the
situation the refinement stage exists to resolve.
"""

_RAW_ANCHORS = """\
# Stage-1 anchors before any refinement, for the cases that needed it.
rows = []
for name, kwargs in CASES.items():
    raw = predictor.predict_anchors(predictor.build_input_row(**kwargs))
    rows.append({
        "case": name,
        "sigma_y raw": raw.yield_MPa,
        "sigma_u raw": raw.uts_MPa,
        "sigma_y > sigma_u": raw.yield_MPa > raw.uts_MPa,
        "refined": predictions[name].refinement is not None,
    })
pd.DataFrame(rows).set_index("case").round(3)
"""

_WHY_A_HAND_BUILT_VIOLATION = """\
The table above shows exactly which case already triggered NSGA-II refinement, and
why: `duplex 2205`'s raw Stage-1 prediction has `sigma_y raw` above `sigma_u raw`,
the `sigma_y >= 0.98 sigma_u` check this stage exists to catch -- one of the three
checks that can still fail now that `sigma_f` and `eps_f` are always derived rather
than searched. That is not a contradiction of the couplings being structural -- the
anchor that failed was never `sigma_f` or `eps_f`.

But it is not something this notebook can rely on for a repeatable demonstration.
Whether `sigma_y` happens to land above `sigma_u` depends on which parameter set is
asked for, not on anything a demo controls, and the two tables above show only that
it happened for this one case -- not the violation score before and after, the size
of the Pareto front, or whether the couplings survived the repair. The cell below
instead builds a `CurveAnchors` set by hand with that same failure mode, `sigma_y`
above `sigma_u`, so the mechanism can be shown explicitly and reproducibly --
seeded, with every intermediate number printed -- rather than left to whichever
real case happens to trip it.
"""

_REFINEMENT = """\
# Force an inconsistent anchor set so refinement has something to repair.
from src.models.curve import CurveAnchors
from src.models.nsga_refine import physics_violation, refine_anchors

inconsistent = CurveAnchors(
    E_GPa=200.0, yield_MPa=650.0, uts_MPa=600.0,
    uniform_strain_pct=8.0, fracture_MPa=600.0 * 0.84,
    fracture_strain_pct=8.0 / 0.811,
)
print(f"violation before: {physics_violation(inconsistent):.4f}")

result = refine_anchors(inconsistent)
print(f"violation after:  {physics_violation(result.anchors):.4f}")
print(f"pareto front size: {result.n_pareto}")
print(f"reason: {result.reason}")
print()
print("couplings survive refinement:")
print(f"  sigma_f / sigma_u = {result.anchors.fracture_MPa / result.anchors.uts_MPa:.4f}")
print(f"  eps_u / eps_f     = "
      f"{result.anchors.uniform_strain_pct / result.anchors.fracture_strain_pct:.4f}")
"""

_USE_AND_MISUSE = """\
This predictor is trained on 43 digitized curves and 227 specimen rows from 35
published papers -- a research-scale corpus, not an industrial one. It is reasonable
to rely on it for an order-of-magnitude estimate of a TIG-welded joint's
stress-strain response inside the process envelope those papers cover: the alloy
families, current/voltage/travel-speed ranges and temperatures already seen above.
It extrapolates poorly outside that envelope -- unfamiliar alloy combinations,
dissimilar joints, or elevated test temperatures, exactly where the fourth case
above sits.

**And that case printed no warning.** Worth being blunt about, because it is the
opposite of reassuring: the `warnings` list is not a coverage check. It carries
exactly two kinds of thing -- that no `data/materials_reference.csv` row existed for
the requested alloy family, or that its temperature knockdown could not be applied
(both raised in `build_input_row`); and that Stage-1's anchors came out mutually
inconsistent and NSGA-II repaired them (`predict`). `P92_SS304L_dissimilar` has a
reference row, 650 C sits inside the stiffness-reduction curve, and its Stage-1
anchors happened to be self-consistent, so none of those fired. The only case that
warned is `duplex 2205` -- squarely *inside* the envelope, flagged for an internal
disagreement between two regressions rather than for being unfamiliar. Read silence
as "no internal inconsistency was detected", never as "this input is well covered";
judging coverage is the reader's job, from notebook 01's coverage tables.

Two parts of every curve are not predictions at all: the elastic branch is drawn
analytically from a looked-up modulus, never learned from data, and the post-UTS
descent depth is a fixed ratio measured across 43 curves, not a per-weld estimate.
Do not read either as evidence the model learned that behaviour for a specific
joint.
"""

CELLS = [
    ("md", _INTRO),
    ("md", _THIS_IS_THE_SHIPPED_PATH),
    ("code", _SETUP),
    ("md", _WHY_THESE_FOUR_CASES),
    ("code", _CASES),
    ("md", _PREDICTED_DERIVED_ANALYTIC),
    ("code", _SCALARS),
    ("md", _THE_COUPLINGS_ARE_STRUCTURAL),
    ("code", _COUPLINGS),
    ("md", _WHAT_THE_CURVES_SHOW),
    ("code", _CURVES),
    ("md", _RAW_ANCHORS_EXPLAINED),
    ("code", _RAW_ANCHORS),
    ("md", _WHY_A_HAND_BUILT_VIOLATION),
    ("code", _REFINEMENT),
    ("md", _USE_AND_MISUSE),
]
