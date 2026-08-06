"""Cells for 03_model_diagnostics.ipynb."""

_INTRO = """# 3. Model diagnostics

Per-target accuracy, residual behaviour, feature attributions, and the three-route
comparison behind the derived fracture-strength anchor.
"""

_WHY_GROUPED_CV = """\
Every score in this notebook comes from `GroupKFold`, grouped by source paper
(`paper_group` in `src.models.scalar`), never a random K-fold split. Rows from one
paper share a base alloy, an operator, a welding machine and a calibration, so a
random split routinely puts near-duplicate rows of the same specimen family on both
sides of a fold. The model then partly memorizes that paper's fingerprint rather than
learning something that transfers, and R-squared is inflated by exactly that leak.
Grouping by paper asks the question a predictive model actually needs to answer: how
well does this generalize to a weld from a lab it has never seen? Every number below
is scored that way, including the mean-predictor floor itself.
"""

_SETUP = """\
import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.features.targets import build_modeling_table
from src.models.curve import POST_UTS_DROP_RATIO, UNIFORM_TO_FRACTURE_STRAIN_RATIO
from src.models.curve_bakeoff import ANCHOR_MODELS, FITTED_ANCHORS

frame = build_modeling_table(output_path=None)
comparison = pd.read_csv("reports/scalar_model_comparison.csv")

print("fitted anchors:", FITTED_ANCHORS)
print(f"derived: fracture_MPa = uts_MPa x {POST_UTS_DROP_RATIO}")
print(f"derived: fracture_strain_pct = uniform_strain_pct / {UNIFORM_TO_FRACTURE_STRAIN_RATIO}")
"""

_THE_FLOOR_IS_THE_TEST = """\
Before any target earns a place in the pipeline it has to clear one bar: does the
best real model beat a `DummyRegressor` that predicts the training fold's mean every
time? An R-squared that looks respectable in isolation -- 0.3, even 0.5 -- means
nothing if the mean predictor scores just as well on the same rows; it says the model
has learned the target's central tendency and nothing about how welding parameters
move it. The comparison below puts every fitted target beside its own floor, model by
model, so that test is visible rather than performed once off-screen and asserted.
"""

_FLOOR = """\
real = comparison[comparison["model"] != "Mean predictor"]
floor = comparison[comparison["model"] == "Mean predictor"][["target", "r2"]]
floor = floor.rename(columns={"r2": "floor_r2"})

best = (real.sort_values("r2", ascending=False)
        .groupby("target", as_index=False).first()
        .merge(floor, on="target"))
best["beats_floor"] = best["r2"] > best["floor_r2"]
best.sort_values("r2", ascending=False)[
    ["target", "model", "route", "r2", "floor_r2", "beats_floor", "n", "n_papers"]
].round(3)
"""

_HOW_TO_READ_THE_FLOOR = """\
Each bar is the best real model's R-squared for that target; the black tick is where
the mean-predictor floor sits for the same target and the same rows. Green means the
model cleared its floor and is a candidate for shipping; red means it did not, and
that target is reported as a negative result rather than dropped from the notebook.
Nothing here is hidden to make the average look better -- `post_uts_drop_ratio` and
`hollomon_n` both fail to clear their own floor and stay in the figure regardless,
exactly where a report tuned to look good would have quietly stopped listing them.
`hollomon_K` and `elongation_pct` render green here -- both technically edge past
their own floor -- but their R-squared is itself negative, worse than a flat line
through the data, so "beats the floor" is not the same claim as "predicts anything
useful"; see the negative-results note below for why they are still failures.
"""

_FLOOR_FIGURE = """\
ordered = best.sort_values("r2")
positions = np.arange(len(ordered))

figure, axis = plt.subplots(figsize=(9, 7))
axis.barh(positions, ordered["r2"], color=[
    "#16a085" if beat else "#c0392b" for beat in ordered["beats_floor"]
])
axis.plot(ordered["floor_r2"], positions, "k|", ms=14, label="mean-predictor floor")
axis.set_yticks(positions)
axis.set_yticklabels(ordered["target"], fontsize=9)
axis.axvline(0, color="#2c3e50", lw=1)
axis.set_xlabel("cross-validated R-squared")
axis.set_title("Every target against its own floor (green = earns inclusion)")
axis.legend()
figure.tight_layout()
"""

_THREE_ROUTES_FOR_SIGMA_F = """\
`fracture_MPa` is not fitted directly; it is derived at inference as a constant
fraction of predicted UTS. Three numbers below justify that choice by comparing what
each route can actually achieve, all scored out-of-fold on the same 43 rows.
**Direct** regresses fracture strength on the welding parameters and scores R-squared
0.119 -- barely above its own floor. **Ratio-regressed** instead fits the ratio
`post_uts_drop_ratio` and multiplies by UTS, reaching 0.650: most of the signal in
fracture strength is "some fraction of this weld's own UTS," not something the raw
parameters expose on their own. **Constant** replaces the regressed ratio with a
single per-fold median and reaches 0.708, higher still, because the ratio itself
carries more noise than signal (see the next section). **The caveat that matters:**
all three numbers are scored against *measured* UTS. At inference the scale is
*predicted* UTS, carrying its own error, so 0.708 is an upper bound on the shipped
route's accuracy, never a stand-in for an end-to-end score.
"""

_FRACTURE_ROUTES = """\
from src.models.scalar import evaluate_absolute_target, evaluate_constant_ratio_route

routes = evaluate_absolute_target(frame, "fracture_MPa")
constant = evaluate_constant_ratio_route(frame, "fracture_MPa")

print("regression routes, best of each:")
for route in ["direct", "indirect"]:
    subset = routes[(routes["route"] == route) & (routes["model"] != "Mean predictor")]
    print(f"  {route:9} R2 {subset['r2'].max():.3f}")
mean_floor = routes[routes["model"] == "Mean predictor"]["r2"].iloc[0]
print(f"  {'floor':9} R2 {mean_floor:.3f}")
print()
print(f"shipped constant ratio: R2 {constant['r2']:.3f}, MAE {constant['mae']:.1f} MPa, "
      f"{constant['n_violations']} rows with sigma_f > sigma_u")
print("NOTE: scored against MEASURED UTS, so an upper bound -- at inference the")
print("      scale is predicted UTS.")
"""

_THE_RATIO_IS_UNLEARNABLE = """\
The table below shows every candidate model scoring at or below the mean-predictor
floor on `post_uts_drop_ratio` itself -- none of the welding parameters explain which
welds retain more of their UTS before fracturing than others, at least not at this
sample size. That is exactly why the shipped route holds the ratio constant at the
training median rather than regressing it: a model that cannot beat its own floor has
no business supplying a per-row prediction. The concession is real and stated plainly
by the histogram that follows: a constant ratio discards the spread the data actually
shows (standard deviation 0.180), and every curve that sits away from that median is
one the constant is, by construction, wrong about.
"""

_RATIO_UNLEARNABLE = """\
ratio_scores = comparison[comparison["target"] == "post_uts_drop_ratio"]
print(ratio_scores[["model", "r2", "rmse", "mae"]].round(3).to_string(index=False))

descriptors = pd.read_csv("data/curve_descriptors.csv")
values = descriptors["post_uts_drop_ratio"].dropna()

figure, axis = plt.subplots(figsize=(7, 4.5))
axis.hist(values, bins=18, color="#2c3e50")
axis.axvline(values.median(), color="#c0392b", ls="--", lw=2,
             label=f"median {values.median():.3f} (shipped)")
axis.set_xlabel("post-UTS drop ratio, sigma_f / sigma_u")
axis.set_ylabel("curves")
axis.set_title(f"sd {values.std():.3f} over {values.min():.3f}-{values.max():.3f}")
axis.legend()
figure.tight_layout()
"""

_WHAT_RESIDUALS_SHOW = """\
Scatter and residual panels for the three targets with the strongest real models.
Two things are worth looking for. First, heteroscedasticity: does the residual
spread widen at one end of the prediction range, which would mean the model's error
is not uniform and a single R-squared understates how unreliable it is at the
extremes. Second, whether the highest-temperature rows in the dataset cluster in the
tails of either panel -- if the worst residuals belong to the same handful of
elevated-temperature specimens, that points at a specific gap in the training data
rather than generic noise.
"""

_RESIDUALS = """\
from src.models.scalar import out_of_fold_predictions

targets = ["joint_efficiency_uts", "joint_efficiency_yield", "uniform_strain_pct"]
models = {"joint_efficiency_uts": "LightGBM",
          "joint_efficiency_yield": "LightGBM",
          "uniform_strain_pct": "RandomForest"}

figure, axes = plt.subplots(2, len(targets), figsize=(5 * len(targets), 8))
for column, target in enumerate(targets):
    actual, predicted = out_of_fold_predictions(frame, target, models[target])
    finite = np.isfinite(predicted)
    actual, predicted = actual[finite], predicted[finite]

    top = axes[0, column]
    top.scatter(actual, predicted, alpha=0.7, color="#2c3e50")
    span = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    top.plot(span, span, "--", color="#c0392b")
    top.set_xlabel("measured")
    top.set_ylabel("out-of-fold prediction")
    top.set_title(f"{target}\\n{models[target]}", fontsize=9)

    bottom = axes[1, column]
    bottom.scatter(predicted, predicted - actual, alpha=0.7, color="#16a085")
    bottom.axhline(0, color="#c0392b", ls="--")
    bottom.set_xlabel("prediction")
    bottom.set_ylabel("residual")

figure.tight_layout()
"""

_SHAP_IS_IN_SAMPLE = """\
The attributions below are **in-sample**: `fit_final_model` fits on every row
carrying the target, and `shap_values_for` then explains those same rows. That is
standard for a global-importance ranking -- SHAP explains what a fitted model used,
not how well it generalizes, which is the R-squared reported above instead.

The loop below also deliberately explains `joint_efficiency_uts` and
`joint_efficiency_yield`, not `uts_MPa` and `yield_MPa`. Those two absolute targets
ship through their indirect ratio routes (see the three-route comparison above), so
the model actually fitted and deployed is the ratio model, not a same-named model
fitted directly on the absolute value. Explaining the absolute target would attribute
importance to a model the pipeline never uses -- these attributions are for the
model that is shipped.
"""

_SHAP = """\
from src.evaluate.shap_analysis import shap_by_alloy_class, shap_values_for

for target, model_name in models.items():
    values, names, rows = shap_values_for(frame, target, model_name)
    importance = pd.Series(np.abs(values).mean(axis=0), index=names)
    print(f"{target} ({model_name}), top 5 by mean |SHAP|:")
    print(importance.nlargest(5).round(4).to_string())
    print()
"""

_THE_E_GPA_CAVEAT = """\
`E_GPa` tops the global ranking above, and it is worth being precise about what that
does and does not mean. `E_GPa` is not measured on the weld; it is looked up from the
alloy family and then temperature-corrected. Its rank therefore measures **alloy
identity at a given test temperature**, not stiffness causing joint strength -- a
model that leans on `E_GPa` has largely learned which alloy family (and how hot) it
is looking at, which is a real and useful signal, but a mechanistic one only in the
sense that alloy choice matters, not in the sense that a stiffer weld is a stronger
one. Within a single alloy class, by construction, `E_GPa` varies only with test
temperature, since alloy family is now held fixed. That is exactly what makes the
class-conditional breakdown below informative where the global ranking is not: inside
one class, whatever `E_GPa` contributes is isolating a temperature effect rather than
standing in for which material is on the bench.
"""

_SHAP_BY_CLASS = """\
breakdown = shap_by_alloy_class(frame, "joint_efficiency_uts", "LightGBM")
top = (breakdown.groupby("feature")["mean_abs_shap"].mean()
       .nlargest(6).index.tolist())
pivot = (breakdown[breakdown["feature"].isin(top)]
         .pivot(index="feature", columns="alloy_class", values="mean_abs_shap"))
rows_per_class = breakdown.groupby("alloy_class")["n_rows"].first()
print(rows_per_class.to_string())
pivot.round(4)
"""

_NEGATIVE_RESULTS = """\
Two negative results are worth restating plainly rather than leaving them as rows
in a table above.

`hollomon_n` (best real model R-squared -0.414 against a -0.073 floor) is decisively
below its own mean-predictor floor. `hollomon_K` (-0.052 against a -0.057 floor)
edges past its floor by less than a hundredth, which is noise rather than signal --
and its R-squared is itself negative, meaning the best model is still worse than a
flat line through the training data. Neither parameter carries any real predictive
relationship to the welding inputs, and neither ships as a regression. Both are
solved in closed form from the *predicted* anchors instead: `hollomon_from_anchors`
in `src.models.curve` puts `sigma = K eps_p**n` through the predicted yield and
ultimate points, so two points fix two parameters, with `n` then clamped to
[0.01, 0.6] to keep the exponent physically plausible. That route also guarantees
the fitted law passes exactly through the anchors the rest of the pipeline predicted,
which a regression on K and n could not.

Two things this is *not*. It is not a claim that K and n can be read off the curve
at inference time -- a new weld has no digitized curve at all, which is precisely
why a closed-form route from the predicted anchors is needed rather than a reason
the regression was unnecessary. And it is not the same operation that produced the
training targets: those came from `fit_hollomon` in `src.curves.descriptors`, a
log-log least-squares fit over each cleaned curve's rising branch (Stage 0b). That
is an earlier, different and approximate step -- a fit, not an exact recovery -- and
conflating it with the closed-form solve above makes both sound like one thing.

`elongation_pct` fails despite the largest row count of any target considered here,
167 rows -- and unlike the two above it does clear its floor by a real margin (-0.071
against -0.120), so it is not simply unlearnable the same way. The more likely
explanation is that the papers behind it do not share a gauge length convention --
elongation is gauge-length-dependent by definition, and pooling rows measured on
different gauge lengths as if they were one target adds a scatter no welding
parameter can explain, capping the R-squared any model can reach well short of
usefulness.
"""

CELLS = [
    ("md", _INTRO),
    ("md", _WHY_GROUPED_CV),
    ("code", _SETUP),
    ("md", _THE_FLOOR_IS_THE_TEST),
    ("code", _FLOOR),
    ("md", _HOW_TO_READ_THE_FLOOR),
    ("code", _FLOOR_FIGURE),
    ("md", _THREE_ROUTES_FOR_SIGMA_F),
    ("code", _FRACTURE_ROUTES),
    ("md", _THE_RATIO_IS_UNLEARNABLE),
    ("code", _RATIO_UNLEARNABLE),
    ("md", _WHAT_RESIDUALS_SHOW),
    ("code", _RESIDUALS),
    ("md", _SHAP_IS_IN_SAMPLE),
    ("code", _SHAP),
    ("md", _THE_E_GPA_CAVEAT),
    ("code", _SHAP_BY_CLASS),
    ("md", _NEGATIVE_RESULTS),
]
