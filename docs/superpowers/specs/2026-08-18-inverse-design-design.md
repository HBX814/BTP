# Inverse design: target properties in, welding recipe out

Status: approved 2026-08-18.

A second, parallel capability alongside the existing forward pipeline. The forward
pipeline answers *"I welded it this way, what will it do?"*. This one answers
*"I need it to do this, how do I weld it?"* — the reference architecture's input
block read backwards:

```
target sigma_y, sigma_u, elongation  ->  ?  ->  welding parameters
                                              weld geometry
                                              repair condition
```

Nothing in the forward pipeline changes. This module consumes it.

## 1. Why this is not a regression problem

The obvious construction — train models with the mechanical properties as features
and the welding parameters as targets — was built and measured before designing
anything else. Under the protocol every other model in this project is judged by
(`GroupKFold` by paper, pooled out-of-fold predictions, scored against a
mean-predictor floor, best of the full five-learner zoo) no output is usable:

| target | n / papers | best model | best R² / acc | floor |
|---|---|---|---|---|
| `current_A` | 44 / 9 | RandomForest | −1.302 | −0.448 |
| `voltage_V` | 15 / 6 | RandomForest | −0.482 | −0.953 |
| `travel_speed_mm_min` | 15 / 6 | DecisionTree | **+0.055** | −0.484 |
| `heat_input_kJ_mm` | 39 / 9 | RandomForest | −0.120 | −0.452 |
| `bevel_angle_deg` | 40 / 8 | RandomForest | −0.584 | −0.325 |
| `root_gap_mm` | 31 / 6 | DecisionTree | −0.161 | −0.563 |
| `haz_width_mm` | 8 / 4 | (skipped) | — | only 4 papers |
| `filler` (25 classes) | 52 / 9 | DecisionTree | 0.019 acc | 0.019 |
| `repair_condition` | 60 / 13 | DecisionTree | 1.000 acc | 0.933 |

Five of the six scored regression targets fall below R² = 0 — worse than predicting
the mean. The sixth does not, and the distinction is worth stating precisely rather
than rounding away: travel speed reaches **+0.055** with a decision tree, clearing its
own −0.484 floor, on 15 rows from 6 papers. It explains 5 % of the variance. That is
not a number to set a travel speed from, but it is not "below a mean predictor"
either, and the report says so.

Four of the six beat their own floors while sitting far below zero — better than a
constant, still worse than useless in absolute terms. Both are reported, rather than
whichever half flatters the argument. This is the same care §2 already takes with
`hollomon_K`, which clears its floor by a margin inside the noise band and is still
unusable.

The two classification rows look healthy and are not: `repair_condition` reaches 1.000
by answering `none` every time against a 0.933 floor, and `filler` lands exactly on
its floor across 25 classes.

The bar the module declares is `USABLE_R2 = 0.5` — generous, since it still leaves
half the variance unexplained — and nothing here comes near it.

The cause is structural rather than a tuning failure. Welding parameters in this
dataset are **paper-level constants**: the share of each parameter's total variance
that lies *between* papers rather than within them is

| parameter | between-paper variance share | papers that vary it at all |
|---|---|---|
| `bevel_angle_deg` | 1.000 | 0 of 12 |
| `voltage_V` | 0.995 | 4 of 15 |
| `current_A` | 0.970 | 11 of 23 |
| `heat_input_kJ_mm` | 0.970 | 11 of 17 |
| `root_gap_mm` | 0.953 | 3 of 12 |
| `travel_speed_mm_min` | 0.914 | 7 of 19 |
| `haz_width_mm` | 0.891 | 3 of 4 |

Each paper is essentially one welding recipe. Grouping by paper — which this project
does everywhere, precisely so a score answers "how does this generalise to a lab it
has never seen?" — therefore asks the inverse model to reproduce an unseen lab's
recipe from its results. Only 60 rows across 13 papers carry all three input
properties, so there are on the order of thirteen recipes to learn from. No learner
recovers a recipe from that.

Widening the dataset would address the root cause, but it is a data-collection
project rather than a modelling one and it does not change what is buildable today.

The regressor is **kept**, not discarded. It ships as `src/inverse/baseline.py`
and its table appears in the report, because it is the evidence for every design
decision below. This follows the treatment `sigma_f`, `hollomon_K` and `hollomon_n`
already receive in `reports/final_report.md` §2: the negative result is the argument.

## 2. What is buildable: inverting the forward model by search

The forward model is sensitive to the parameters it was trained on. Sweeping the
saved models one variable at a time around an SS304 baseline (150 A, 14 V,
150 mm/min, 6 mm, 60°, 1.5 mm root, 2 passes, 25 °C):

| parameter | UTS swing | yield swing |
|---|---|---|
| `root_gap_mm` | 119.4 MPa | 0.6 MPa |
| `travel_speed_mm_min` | 71.8 MPa | 23.4 MPa |
| `gas_flow_L_min` | 52.5 MPa | 0.8 MPa |
| `current_A` | 49.1 MPa | 20.7 MPa |
| `voltage_V` | 49.0 MPa | 14.3 MPa |
| `n_passes` | 45.0 MPa | 2.8 MPa |
| `filler` (25 values) | 21.4 MPa | 33.3 MPa |
| `bevel_angle_deg` | **0.4 MPa** | 4.1 MPa |
| `repair_condition` | **0.0 MPa** | **0.0 MPa** |

So rather than learning the inverse map, search the forward map for parameter sets
whose predicted properties match the request. This reuses the dataset and the trained
models unchanged, needs no new data, and — because the inverse problem is genuinely
one-to-many — can return the *family* of recipes that reach a target instead of
inventing a single answer.

## 3. Output taxonomy

The nine quantities in the reference architecture's input block — plus `n_passes`,
which is not in that block but carries a 45 MPa swing and is free to choose — do not
all have the same epistemic status, and the module must not present them as if they
do.

| quantity | status | basis |
|---|---|---|
| `current_A`, `voltage_V`, `travel_speed_mm_min` | **searched** | 49 / 49 / 72 MPa UTS swing |
| `root_gap_mm` ("root size") | **searched** | 119 MPa swing |
| `n_passes` | **searched** | 45 MPa swing |
| `heat_input_kJ_mm` | **derived exactly** | `0.036·V·I/v` from the searched three (0.6 arc efficiency) |
| `filler` ("filler composition") | **constrained lookup** | 21 MPa swing; 13 of 19 alloy families have exactly one observed filler |
| `bevel_angle_deg` | **user-set** | 0.4 MPa swing; no paper varies it |
| `repair_condition` (R0/R1/R2) | **user-set** | 0.0 MPa swing; 3 R1 and 3 R2 rows from 2 papers, of which only 4 carry any property |
| `haz_width_mm` | **not determinable** | 16 rows / 7 papers; against heat input r = +0.54, p = 0.11, and the 10 paired rows are only 4 distinct recipes |

Bevel angle and repair condition become **inputs the user fixes**, which is also how
welding works: an engineer picks a groove geometry from a code and knows whether the
job is a first repair or a second. The search honours them as fixed context. HAZ
width is reported as an outcome this dataset cannot determine, with its evidence
shown rather than a fabricated number.

HAZ width is excluded for a different reason from the other two, and the distinction
matters. Bevel angle and repair condition are excluded because the forward model does
not respond to them at all. HAZ width it *does* respond to — a 65 MPa UTS swing across
a plausible range — but that response rests on 16 rows from 7 papers, leaving 93 % of
the corpus median-imputed for that column, and a HAZ width is something measured on a
section after welding rather than a number anyone dials in beforehand. The search
therefore leaves it unset and lets the model impute, exactly as the forward path does
when a user supplies no value. A test pins this reasoning so the swing column cannot
later be read as grounds for promoting it to a searched output.

All nine of the block's quantities still appear on the recipe card, each labelled with
how it was obtained.
`R0` is the schema's name (`src/extraction/schema.py`) for what the dataset stores as
`none`; the module presents `R0` and maps it to `none` at the model boundary.

Heat input is derived and never searched, so `HI = η·0.06·V·I/v` — 0.036·V·I/v at the
shipped η = 0.6 — holds by construction.
This is the same device the forward pipeline uses for `sigma_f` and `eps_f`: a
quantity that is a function of others is computed, not optimised, so it cannot drift
out of agreement with its parents.

## 4. Architecture

New package `src/inverse/`. Nothing under `src/models/`, `src/features/` or
`src/curves/` is modified.

```
src/inverse/
  __init__.py
  space.py            search space: bounds and choice sets, derived from the data
  identifiability.py  measures which outputs are recoverable, at runtime
  baseline.py         the direct regressor and its below-floor scores
  search.py           NSGA-II over the forward model
  predictor.py        InverseDesigner -- the end-to-end seam
```

Reused without modification:

| from | used as |
|---|---|
| `src/models/predictor.py` `CurvePredictor` | the objective-function evaluator |
| `models/*.joblib`, `models/manifest.json` | the same trained forward models |
| `src/features/heat_input.py` | the exact heat-input identity |
| `src/features/materials_reference.py` | alloy constants and parent strengths |
| `src/models/nsga_refine.py` `knee_point` | the documented Pareto selection rule |
| `src/models/scalar.py` preprocessor, `paper_group`, `MIN_GROUPS_FOR_CV`, `model_zoo` | the baseline's grouped CV |
| `pymoo` | already a dependency |

### 4.1 `space.py` — the search space

Bounds are **derived from the data**, not written down. For a given alloy family the
per-parameter bound is the observed range for that family, widened by a fixed
fraction, intersected with a global physical limit, and falling back to the global
observed range when the family has no data for that parameter. The filler choice set
is the set of fillers observed with that alloy family, falling back to the global set.

The reason bounds are data-derived is that the forward model is a tree ensemble: it
does not extrapolate, it flattens. Searching outside the region it was trained on
does not produce a wrong answer so much as an arbitrary one, so where that region
ends must be a computed fact rather than a constant someone typed.

### 4.2 `search.py` — NSGA-II inverse search

Decision variables: `current_A`, `voltage_V`, `travel_speed_mm_min`, `root_gap_mm`,
`n_passes` (integer-valued, rounded in the evaluator), and `filler` as an index into
the family's choice set. Six, not nine: heat input is derived, and bevel angle and
repair condition are fixed context.

**Two objectives and one hard constraint**, both minimised:

1. **`property_error`** — weighted mean relative distance between the forward model's
   predicted `(sigma_y, sigma_u, eps_f)` and the requested targets. Weights are read
   from `manifest.json`'s `cv_r2` entries (yield 0.934, UTS 0.837, uniform strain
   0.318) rather than hardcoded, so the least reliable model pulls least and
   retraining updates the weights automatically. A target left unspecified drops out
   of the average.
2. **`heat_input_kJ_mm`** — minimised. Within what is proven, lower heat input means
   less distortion, a narrower HAZ and less grain growth, so among recipes that hit
   the target the cooler one is preferred. It is also one of the requested outputs.
3. **Constraint: `envelope_distance <= 0`** — the recipe stays inside the settings that
   alloy family was actually welded at.

The envelope was specified as a third *objective* and had to become a constraint.
Recorded here rather than quietly amended, because the failure was invisible until the
search's output was read rather than its tests. As an objective it competes directly
with minimising heat input — using less heat *means* leaving the proven band from below
— so NSGA-II spread its front along exactly that conflict and **every** recipe came back
outside the envelope. SS304's observed heat input runs 0.53–0.65 kJ/mm; the search
recommended 0.065, which on 6 mm plate is not an efficient weld but a lack-of-fusion
defect. Two objectives under a feasibility constraint give what was actually wanted:
among the procedures this alloy is known to survive, the one that hits the target
coolest.

Two further physical groundings came from the same reading:

* **A point envelope is not evidence.** A family observed at exactly one root gap has a
  zero-width envelope, which a real-valued optimiser can never land inside — so every
  recipe was labelled an extrapolation on the strength of a parameter the corpus holds
  no spread information about at all. Single-valued parameters get a tolerance band
  (`SearchSpace.envelope_band`), and this is the common case rather than the corner
  case: SS304 reports one root gap and Al6061 one voltage across all 35 papers.
* **A root opening cannot exceed the plate.** Families with no root-gap data inherit
  the corpus-wide 0–12 mm range, which produced 10.9 mm root gaps on 6 mm plate. The
  bound is narrowed to the thickness, which is context-dependent and so lives on the
  problem rather than the space.

Recipes are then deduplicated and chosen for spread by farthest-point selection. A
converged population holds many copies of one good solution, and printing them as
separate rows claims several ways to reach the target where there is one.

**Reproducibility needed more than a seed.** `seed=42` is necessary and was not
sufficient: LightGBM backs two of the three anchors and predicts with `n_jobs=-1`, so
floating-point accumulation order follows thread scheduling and the forward model is
not bit-reproducible. Summed predictions agreed to ten decimal places across processes
while the raw bytes did not. NSGA-II has no way to know a difference in the fifteenth
digit is meaningless, and a pairwise comparison decided by one sent the whole search
elsewhere — three identical runs returned recipes 3 A apart. Objectives are quantised
to `OBJECTIVE_DECIMALS = 9` so two candidates the forward model cannot actually
distinguish compare equal, which is what makes the seed mean what it claims.

**Recipes come from the whole search, not the final front.** With comparisons stable
the Pareto front collapsed to two points, because by the last generation every member
shares one process recipe and differs only in geometry. A candidate dominated solely by
carrying fractionally more heat is still a perfectly good procedure that reaches the
target, so selection draws on every candidate evaluated — the front, the final
population and the generation history — filtered to feasible and to within
`ACCEPTABLE_ERROR_MULTIPLE` of the best miss. That is the difference between reporting
a family of two and the eight distinct procedures spanning 152–166 A, one to seven
passes and three fillers that actually reach the target.

Selection reuses `knee_point` from `nsga_refine.py` — the same documented,
reproducible rule already used in the forward pipeline — with `seed=42` to match the
project's reproducibility convention.

### 4.3 `predictor.py` — `InverseDesigner`

Mirrors `CurvePredictor`'s shape. Holds a `CurvePredictor` (so the forward models load
once and are shared with the dashboard's forward tab), and exposes:

```python
InverseDesigner.design(targets: DesignTargets,
                       context: FixedContext) -> RecipeSet
```

Data structures:

* `DesignTargets` — `yield_MPa`, `uts_MPa`, `elongation_pct`, each optional.
* `FixedContext` — `alloy_family`, `thickness_mm`, `test_temp_C`,
  `post_weld_condition`, `tig_variant`, `bevel_angle_deg`, `repair_condition`.
* `Recipe` — the six searched values, the derived heat input, the achieved
  properties, per-property error, `in_envelope`, and the objective values.
* `RecipeSet` — recipes ranked knee-point first, the Pareto size, a reachability
  verdict, and the identifiability notes.

**"Elongation" means fracture strain `eps_f`**, the total elongation a tensile report
quotes, not uniform strain `eps_u`. The forward model predicts `eps_u` and derives
`eps_f = eps_u / 0.811`, so the two targets are equivalent up to that constant;
`eps_f` is chosen because it is the quantity a user would actually specify.

**Reachability verdict.** If the best candidate's `property_error` exceeds a
threshold, the result says the target is outside the reachable envelope for that alloy
and reports the closest achievable properties, rather than returning a
confident-looking recipe for something the model cannot deliver. Asking Al6061 for
900 MPa must fail loudly; this is the failure mode that would otherwise make the whole
tool untrustworthy.

### 4.4 `identifiability.py` — measured, not asserted

Regenerates §2 and §3's evidence from the data and the saved models at call time: the
one-at-a-time forward sensitivity sweep, and the between-paper variance decomposition.
It returns a frame the report, the notebook and the dashboard all render.

Hardcoding today's numbers would be the weak form of a hand-edited result — nothing
would catch them drifting from what the data says. This follows
`train.derived_anchor_entries`, which measures `fracture_MPa`'s score for the same
reason. A practical consequence: if papers that vary bevel angle within a paper are
added later, the table updates itself and bevel angle can move from "user-set" to
"searched" on evidence rather than on opinion.

### 4.5 `baseline.py` — the negative result

The direct property → parameter regressor, reusing `scalar.py`'s preprocessors,
`model_zoo`, `paper_group` and `MIN_GROUPS_FOR_CV` so its scores sit on exactly the
protocol the rest of the report uses. Produces the §1 table. Not exposed in the
dashboard as a predictor — it exists to be measured and reported.

## 5. Surfaces

**Dashboard.** The existing single screen is wrapped in a `Forward: parameters →
curve` tab; a `Inverse: properties → parameters` tab is added beside it. Both share
`get_predictor()`, so the models still load exactly once. The inverse tab shows the
ranked recipe table, the achieved-versus-target comparison, the identifiability panel,
and — reusing `plot_curve` — the predicted curve for the top recipe, which closes the
loop: the user sees the recommended recipe reproduce the curve they asked for.

**Report.** A new section in `reports/final_report.md`, generated with the rest of it,
carrying the negative-result table, the variance decomposition, the sensitivity table
and a worked example.

**Notebook.** `notebooks/05_inverse_design.ipynb`, from a new
`notebooks/content/inverse_design.py` registered in `notebooks/content/__init__.py`.

**Tests.** `tests/inverse/`, written test-first, matching the existing suite's bar.
`README.md` is updated and is itself covered by `tests/test_readme.py`.

## 6. Limits, stated in the tool's own output

1. **The reachable envelope per alloy is narrow.** Within-alloy UTS sensitivity runs
   to roughly 10–20 % of the level. This tunes a weld; it does not turn aluminium into
   steel. The reachability verdict is what enforces this.
2. **Every recipe inherits the forward model's error.** Held-out MAE is 101 MPa on
   UTS and 78 MPa on yield. A recipe that "hits" 550 MPa carries that band, and the
   output says so beside the number.
3. **The spread across returned recipes is a lower bound on non-uniqueness, not a
   confidence interval.** It reflects what the optimiser found within the envelope, not
   the full set of recipes that would work in a real shop.
4. **Ductility targets are the weakest.** The uniform-strain model scores R² 0.318, so
   an elongation target is honoured far more loosely than a strength target. The
   `cv_r2` weighting makes this explicit rather than hiding it.

## 7. Out of scope

* Extending the dataset with new papers.
* Searching over `tig_variant`, `gas_flow_L_min`, `thickness_mm`, `test_temp_C` or
  `post_weld_condition`. Each is a decision the user makes for reasons outside this
  model, so all remain fixed context. `tig_variant` has real signal (146 MPa) and
  could be promoted later without changing the architecture.
* Any change to the forward pipeline's models, curves or reports beyond the added
  section.
