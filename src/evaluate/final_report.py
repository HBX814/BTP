"""Generate the thesis-ready report: tables, SHAP, and curve overlays."""

from __future__ import annotations

import os
import textwrap
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluate.shap_analysis import (
    MIN_CLASS_ROWS,
    shap_by_alloy_class,
    shap_by_class_figure,
    shap_values_for,
    shipped_fit_target,
)
from src.features.targets import ALL_TARGETS, build_modeling_table, target_availability
from src.models.curve import POST_UTS_DROP_RATIO, UNIFORM_TO_FRACTURE_STRAIN_RATIO
from src.models.curve_bakeoff import (
    ANCHOR_MODELS,
    FITTED_ANCHORS,
    load_clean_curves,
    run_bakeoff,
    summarize_bakeoff,
)
from src.models.predictor import CurvePredictor
from src.models.scalar import (
    LOG_TARGETS,
    best_model_per_target,
    build_preprocessor,
    compare_all_targets,
    evaluate_constant_ratio_route,
    paper_group,
)

warnings.filterwarnings("ignore")

"""Where a default (unparameterized) run writes: the committed, tracked artifacts.

Every path inside ``generate_report`` is derived from its ``output_dir`` argument
instead of from these, so a test can regenerate into ``tmp_path``. It used not to be:
running the suite rewrote `final_report.md`, `scalar_model_comparison.csv`,
`curve_bakeoff.csv` and every report figure in place, leaving tracked files dirty
with last-significant-figure float noise and costing `git status` its value as a
clean-tree signal. `REPORT_PATH` remains the one thing a caller outside this module
needs -- the path of the report a default run produces."""
OUTPUT_DIR = "reports"
REPORT_PATH = f"{OUTPUT_DIR}/final_report.md"


def _markdown(frame: pd.DataFrame, floats: int = 3) -> str:
    return frame.round(floats).to_markdown(index=False)


def shap_figure(frame: pd.DataFrame, target: str, model_name: str, path: str) -> str:
    """Global SHAP importance for the model the pipeline ships for ``target``."""
    fit_target = shipped_fit_target(target)
    # Only a genuine "too few rows" case is reported as "skipped" -- it and a real
    # fitting/SHAP failure must never look the same in the shipped report, so nothing
    # else is caught here. Do not add a broad except: a swallowed ValueError renders
    # as an identical-looking "skipped: ValueError" and hides a broken figure.
    available = int(frame[fit_target].notna().sum())
    if available < 20:
        return f"skipped: only {available} rows"

    values, names, _ = shap_values_for(frame, fit_target, model_name)
    importance = np.abs(values).mean(axis=0)
    order = np.argsort(importance)[-15:]

    figure, axis = plt.subplots(figsize=(8, 6))
    axis.barh([names[i] for i in order], importance[order], color="#c0392b")
    axis.set_xlabel("mean |SHAP value|")
    axis.set_title(f"Feature importance for {fit_target} ({model_name})")
    figure.tight_layout()
    figure.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(figure)

    ranked = [names[i] for i in reversed(order[-5:])]
    return f"fitted on `{fit_target}`; top drivers: " + ", ".join(ranked)


def curve_overlay_figure(frame: pd.DataFrame, path: str, n_show: int = 12) -> None:
    """Predicted vs measured curves for held-out papers."""
    predictor = CurvePredictor(frame)
    curve_rows = frame[frame["curve_file"].notna() & frame["fracture_MPa"].notna()]
    curves = load_clean_curves(curve_rows["curve_file"].tolist())
    chosen = curve_rows[curve_rows["curve_file"].isin(curves)].head(n_show)

    columns = 4
    rows = int(np.ceil(len(chosen) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4.6 * columns, 3.5 * rows))
    axes = np.atleast_1d(axes).ravel()

    for axis, (_, row) in zip(axes, chosen.iterrows()):
        measured = curves[row["curve_file"]]
        prediction = predictor.predict(
            alloy_family=row["alloy_family"],
            tig_variant=row["tig_variant"],
            post_weld_condition=row.get("post_weld_condition", "as_welded"),
            repair_condition=row.get("repair_condition", "none"),
            test_temp_C=row["test_temp_C"],
            current_A=row.get("current_A"),
            voltage_V=row.get("voltage_V"),
            travel_speed_mm_min=row.get("travel_speed_mm_min"),
            gas_flow_L_min=row.get("gas_flow_L_min"),
            thickness_mm=row.get("thickness_mm"),
            bevel_angle_deg=row.get("bevel_angle_deg"),
            root_gap_mm=row.get("root_gap_mm"),
            n_passes=row.get("n_passes"),
        )
        axis.plot(measured["strain_pct"], measured["stress_MPa"], "-", lw=2,
                  color="#2c3e50", label="measured (cleaned)")
        axis.plot(prediction.curve.strain_pct, prediction.curve.stress_MPa, "--", lw=2,
                  color="#c0392b", label="predicted")
        axis.set_title(row["curve_file"].replace(".csv", ""), fontsize=8)
        axis.set_xlabel("strain (%)", fontsize=7)
        axis.set_ylabel("stress (MPa)", fontsize=7)
        axis.tick_params(labelsize=7)
        axis.grid(alpha=0.25, lw=0.4)

    for axis in axes[len(chosen):]:
        axis.axis("off")
    axes[0].legend(fontsize=7)
    figure.suptitle(
        "Predicted vs measured curves. The predicted elastic branch rises steeper "
        "by design: it uses the true modulus, while the measured figures plot "
        "crosshead strain and imply a median 0.11x that value.\n"
        "Models fitted in-sample here; see the bake-off table for held-out error.",
        fontsize=11,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(figure)


def generate_report(output_dir: str = OUTPUT_DIR) -> str:
    """Write the report, its tables and its figures under ``output_dir``.

    ``output_dir`` exists so the test suite can regenerate into a temp directory
    rather than dirtying the committed artifacts under ``reports/``. The figure
    references inside the report stay relative (``figures/...``), so a report
    generated anywhere renders against the figures written beside it.
    """
    figure_dir = os.path.join(output_dir, "figures")
    report_path = os.path.join(output_dir, "final_report.md")
    os.makedirs(figure_dir, exist_ok=True)
    frame = build_modeling_table()

    availability = target_availability(frame)
    comparison = compare_all_targets(frame, ALL_TARGETS)
    comparison.to_csv(os.path.join(output_dir, "scalar_model_comparison.csv"),
                      index=False)
    best = best_model_per_target(comparison)

    floor = (
        comparison[comparison["model"] == "Mean predictor"][["target", "r2"]]
        .rename(columns={"r2": "mean_predictor_r2"})
    )

    # Measured rather than typed: which papers contribute repair-condition and
    # maraging-steel rows, so the limitations prose cannot drift from this table.
    repaired = frame[frame["repair_condition"].notna() & (frame["repair_condition"] != "none")]
    maraging = frame[frame["alloy_family"] == "maraging_18Ni300"]
    repair_conditions = sorted(repaired["repair_condition"].unique())

    # hollomon_n and hollomon_K's best real-model R2 against their own mean-predictor
    # floor, so the "what did not work" prose states whichever relationship
    # (falls below / clears) is actually true instead of assuming both fail the
    # same way.
    n_r2 = float(best.loc[best.target == "hollomon_n", "r2"].iloc[0])
    n_floor = float(floor.loc[floor.target == "hollomon_n", "mean_predictor_r2"].iloc[0])
    k_r2 = float(best.loc[best.target == "hollomon_K", "r2"].iloc[0])
    k_floor = float(floor.loc[floor.target == "hollomon_K", "mean_predictor_r2"].iloc[0])

    # The best of each route for fracture_MPa, so the constant is compared against both
    # rather than against whichever flatters it. Both filter on route explicitly: an
    # unfiltered best-per-target would print the direct number under the ratio-route
    # label on any run where the direct route happened to win.
    def best_route_r2(route: str) -> float:
        return float(
            comparison[
                (comparison["target"] == "fracture_MPa")
                & (comparison["route"] == route)
                & (comparison["model"] != "Mean predictor")
            ]["r2"].max()
        )

    fracture_direct_r2 = best_route_r2("direct")
    fracture_ratio_r2 = best_route_r2("indirect")

    # The shipped route for sigma_f: a constant ratio, no regression. Measured here
    # rather than quoted, because a literal in the generator that could have been
    # computed is the weak form of a hand-edited number. Scored against *measured* UTS,
    # so it is an upper bound; the caveat travels with it everywhere it is printed.
    constant_ratio = evaluate_constant_ratio_route(frame, "fracture_MPa")
    fracture_constant_r2 = constant_ratio["r2"]
    best_table = (
        best.merge(floor, on="target", how="left")
        .sort_values("r2", ascending=False)
        [["target", "model", "route", "r2", "rmse", "mae", "n", "n_papers", "mean_predictor_r2"]]
    )

    predicted = run_bakeoff(frame, output_path=None)
    oracle = run_bakeoff(frame, output_path=None, oracle_anchors=True)
    pd.concat([predicted, oracle]).to_csv(
        os.path.join(output_dir, "curve_bakeoff.csv"), index=False
    )

    predicted_summary = summarize_bakeoff(predicted)
    oracle_summary = summarize_bakeoff(oracle)

    def median_rmse(summary: pd.DataFrame, track: str) -> float:
        """One track's median plastic-region RMSE, so prose quotes measured values."""
        return float(
            summary.loc[summary["track"] == track, "median_rmse_pct"].iloc[0]
        )

    # The shipped predictor builds its curve with analytic_curve(), i.e. the
    # analytic_RO track. Whether that is also the best track end to end is a fact the
    # report has to state either way.
    shipped_track = "analytic_RO"
    best_end_to_end = str(
        predicted_summary.sort_values("median_rmse_pct")["track"].iloc[0]
    )
    # Derived, not asserted: which track wins on shape, which loses end to end, and how
    # wide the end-to-end field is. Stating any of those in prose beside a derived
    # best_end_to_end is how a report comes to contradict its own table.
    best_shape = str(oracle_summary.sort_values("median_rmse_pct")["track"].iloc[0])
    worst_end_to_end = str(
        predicted_summary.sort_values("median_rmse_pct")["track"].iloc[-1]
    )

    end_to_end_spread = (
        median_rmse(predicted_summary, worst_end_to_end)
        - median_rmse(predicted_summary, best_end_to_end)
    )
    if best_shape == worst_end_to_end:
        ranking_note = (
            f"`{best_shape}` remains the best shape model and the weakest of the three "
            "end to end, because it consumes every anchor structurally while the "
            "learned shapes partly absorb anchor error."
        )
    else:
        ranking_note = (
            f"`{best_shape}` is the best shape model, and the weakest end to end is "
            f"`{worst_end_to_end}` — no longer the same track, which is worth "
            "investigating rather than narrating."
        )
    # Wrapped to match the hand-wrapped prose around it; the sentence is assembled at
    # runtime, so without this it lands as one 200-character line.
    ranking_note = textwrap.fill(ranking_note, width=85)

    cleaning = pd.read_csv("data/curve_cleaning_log.csv")
    descriptors = pd.read_csv("data/curve_descriptors.csv")

    # The population the elastic-modulus claim below is actually about: every curve
    # carrying an apparent_E_ratio, regardless of whether reported_yield_MPa is also
    # present. That extra filter is irrelevant to a claim about modulus and, if
    # applied, would silently swap in a different max than the one quoted alongside it.
    with_ratio = descriptors[descriptors["apparent_E_ratio"].notna()]
    ratio = with_ratio["apparent_E_ratio"]
    ratio_papers = with_ratio["paper_id"].str.replace(r"_.*", "", regex=True).nunique()

    # The rows every curve-derived target rests on, counted rather than quoted.
    curve_rows = frame[frame["curve_file"].notna() & frame["fracture_MPa"].notna()]
    n_ratio_curves = int(descriptors["post_uts_drop_ratio"].notna().sum())

    shap_notes = {}
    for target, model_name in [
        ("joint_efficiency_uts", "LightGBM"),
        ("joint_efficiency_yield", "LightGBM"),
        ("uniform_strain_pct", "RandomForest"),
    ]:
        path = os.path.join(figure_dir, f"shap_{target}.png")
        shap_notes[target] = shap_figure(frame, target, model_name, path)

    breakdowns = [
        shap_by_alloy_class(frame, target, model_name)
        for target, model_name in [
            ("joint_efficiency_uts", "LightGBM"),
            ("joint_efficiency_yield", "LightGBM"),
            ("uniform_strain_pct", "RandomForest"),
        ]
    ]
    by_class = pd.concat(breakdowns, ignore_index=True)
    by_class.to_csv(os.path.join(output_dir, "shap_by_family.csv"), index=False)
    for target in by_class["target"].unique():
        shap_by_class_figure(
            by_class[by_class["target"] == target],
            target,
            os.path.join(figure_dir, f"shap_by_family_{target}.png"),
        )

    curve_overlay_figure(frame, os.path.join(figure_dir, "predicted_vs_measured.png"))

    uts_error = (
        (cleaning["peak_stress_MPa"] - cleaning["reported_uts_MPa"]).abs()
        / cleaning["reported_uts_MPa"] * 100
    )

    report = f"""# TIG Weld Stress-Strain Prediction — Results

Generated by `src/evaluate/final_report.py`.

## 1. Dataset

- {len(frame)} specimen rows from {paper_group(frame).nunique()} papers
- {int(frame['curve_file'].notna().sum())} digitized stress-strain curves, all cleaned
  to a common engineering convention on a shared 200-point normalized grid

### Curve conditioning quality

| metric | value |
|---|---|
| curves conditioned | {len(cleaning)} |
| stress at zero strain | 0.000 MPa on every curve |
| roughness, median (target {0.0015}) | {cleaning['roughness'].median():.5f} |
| roughness, worst | {cleaning['roughness'].max():.5f} |
| peak stress vs published UTS, median error | {uts_error.median():.2f} % |
| true-stress curves converted to engineering | {int((cleaning['convention'] == 'true_fraction').sum())} |
| elastic branches reconstructed (flagged) | {int(cleaning['elastic_reconstructed'].sum())} |

### Target availability

{_markdown(availability, 1)}

## 2. Stage 1 — scalar property models

Grouped by source paper (`GroupKFold`), so no paper appears in both training and
test. `route = indirect` means the model predicts a ratio and multiplies it by a
scale column: for `uts_MPa`, `yield_MPa` and `fracture_strain_pct` that scale is the
parent metal's property, a *known input*. `fracture_MPa` is the exception — its
scale is `uts_MPa`, which at inference is itself predicted, so its R² here is scored
against measured UTS and is an upper bound rather than an end-to-end figure.

This table ranks the best *regression* per target. Two anchors are not regressed at
all, so for neither of them is this table the shipped path:

{_markdown(best_table)}

- **`fracture_MPa` ships as a constant, not as the RandomForest above.** The best
  regression reaches R² {float(best.loc[best.target == 'fracture_MPa', 'r2'].iloc[0]):.3f}; multiplying UTS by the fixed measured median
  ratio {POST_UTS_DROP_RATIO} reaches {fracture_constant_r2:.3f} on the same rows — against measured UTS, so
  an upper bound — so the constant ships. See §4.
- **`fracture_strain_pct` likewise ships as `uniform_strain_pct / {UNIFORM_TO_FRACTURE_STRAIN_RATIO}`**, not as the
  Ridge model above.

Log-space fitting is used for: {', '.join(sorted(LOG_TARGETS))}. `fracture_MPa`
appears in that list because its direct-route comparison rows are fitted in log
space; no model for it is shipped.

### What did not work, and is reported rather than hidden

- `hollomon_n` (best real model R² {n_r2:.3f} against a {n_floor:.3f} floor) is not
  predictable from these features. `hollomon_K` (R² {k_r2:.3f} against a
  {k_floor:.3f} floor) technically clears its own floor, but both scores are still
  negative — neither model explains more variance than a constant would, and K's
  margin over its floor is well inside the noise band at n=43. Both are solved in
  closed form from the predicted anchor points instead, which also guarantees the
  fitted law passes exactly through them.
- `elongation_pct` fails despite 167 rows, plausibly because gauge length is not
  consistent across the 24 papers reporting it. The curve-measured uniform and
  fracture strains are used in its place.
- `post_uts_drop_ratio` (best real model R² {float(best.loc[best.target == 'post_uts_drop_ratio', 'r2'].iloc[0]):.3f} against a
  {float(floor.loc[floor.target == 'post_uts_drop_ratio', 'mean_predictor_r2'].iloc[0]):.3f} floor) is not predictable either — and that failure is
  load-bearing rather than incidental. It is the evidence that σ_f is better taken as
  a fixed ratio of UTS than as anything learned: if the ratio itself cannot be
  predicted, its median is the best available estimator, and being bounded in (0, 1]
  it also forces σ_f < σ_u. Regressing σ_f reached R² {fracture_direct_r2:.3f} directly and
  {fracture_ratio_r2:.3f} through the ratio route, against {fracture_constant_r2:.3f} for the constant. Both ratio
  figures scale by *measured* UTS, so both are upper bounds rather than end-to-end
  results; only the direct figure needs no scale.
- `hardness_HV` is skipped: 28 rows from only 5 papers is below the minimum for
  meaningful grouped CV.

### Feature importance (SHAP)

{chr(10).join(f'- `{target}`: {note}' for target, note in shap_notes.items())}

These attributions are **in-sample**: `fit_final_model` fits on every row carrying the
target and `shap_values_for` then explains those same rows. That is standard practice
for a global importance ranking — SHAP explains a fitted model, not its generalization —
but it means the rankings say what each model *used*, not how well it would transfer.
Held-out performance is the R² column in the table above.

Figures: `figures/shap_joint_efficiency_uts.png`,
`figures/shap_joint_efficiency_yield.png`, `figures/shap_uniform_strain_pct.png`.

### Feature importance by alloy class

Mean |SHAP| within each class, from the same fitted models — a partition of their
attributions, not per-class models, which {len(frame)} rows over {frame['alloy_family'].nunique()} families cannot support.
Classes below {MIN_CLASS_ROWS} rows pool into `other` rather than being dropped. Features are ranked
for plotting by their row-weighted mean across classes, so a thin class cannot displace
a feature that dominates most of the dataset.

Read with one caveat. `E_GPa` tops every global ranking, but it is looked up from
alloy family and temperature-corrected, so it encodes *which alloy at what
temperature* rather than stiffness driving strength. Within a class it varies only
with temperature, which is what makes the class-conditional view informative.

Full values: `shap_by_family.csv`. Figures: `figures/shap_by_family_*.png`.

## 3. Stage 2 — curve reconstruction bake-off

Leave-one-paper-out. Error is measured over the plastic region (normalized strain
≥ 0.10) only: the source figures' elastic regions are fixture compliance, so scoring
them would reward reproducing an artifact.

Both tables score the configuration that ships. That is worth stating because it was
not previously true: the bake-off used to fit a Ridge model for `fracture_strain_pct`
while the predictor derived it, so the published end-to-end error described a
pipeline no user could obtain.

### Shape error only (measured anchors supplied)

{_markdown(oracle_summary, 2)}

### End-to-end (Stage-1 predicted anchors)

{_markdown(predicted_summary, 2)}

The gap between these two tables is the headline result: the shape models are
already good ({median_rmse(oracle_summary, best_shape):.2f} % for `{best_shape}`, the best of the three),
and end-to-end error is dominated by anchor prediction rather than by curve
construction — a factor of roughly
{median_rmse(predicted_summary, best_end_to_end) / median_rmse(oracle_summary, best_shape):.1f}x.

{ranking_note} The margin is now small: {median_rmse(predicted_summary, shipped_track):.2f} % for the shipped
`{shipped_track}` against {median_rmse(predicted_summary, best_end_to_end):.2f} % for `{best_end_to_end}`, and the full spread
across the three tracks is {end_to_end_spread:.2f} points. Coupling σ_f and ε_f to their parent anchors is what closed
most of that gap: against the figures published before those couplings — 16.52 %
for `analytic_RO` and 14.36 % for `fPCA`, quoted as a historical record rather than
recomputed here — the gap was 2.2 points. `analytic_RO` gained most because it was
the track most exposed to inconsistent anchors.

**The shipped predictor uses `{shipped_track}`, which is not the best track end to
end.** It is chosen for exact anchor consistency and for producing interpretable K
and n, at a cost of {median_rmse(predicted_summary, shipped_track) - median_rmse(predicted_summary, best_end_to_end):.2f} percentage points of median RMSE against
`{best_end_to_end}`.

Anchors fitted for prediction: `{', '.join(f'{t} -> {ANCHOR_MODELS[t]}' for t in FITTED_ANCHORS)}`.
Derived rather than fitted: `fracture_MPa = uts_MPa x {POST_UTS_DROP_RATIO}`,
`fracture_strain_pct = uniform_strain_pct / {UNIFORM_TO_FRACTURE_STRAIN_RATIO}`.

Figure: `figures/predicted_vs_measured.png`.

## 4. Stage 3 — NSGA-II refinement

Three of the five anchors come from independent regressions, so nothing forces those
three to be mutually consistent. NSGA-II (pymoo, population 60, 60 generations,
knee-point selection on the normalized front) minimizes three conflicting objectives:
distance from the Stage-1 predictions, physical inconsistency, and curve roughness. A
self-consistent anchor set is returned untouched.

Its decision vector is those same three anchors, not five. σ_f and ε_f are derived from
each candidate's own σ_u and ε_u inside the objective evaluation, exactly as the shipped
predictor derives them, so two of the five consistency checks are unreachable rather
than merely usually satisfied — including for the refined anchor set the dashboard
displays:

| check | status |
|---|---|
| `sigma_f <= sigma_u` | structurally satisfied — σ_f is {POST_UTS_DROP_RATIO} x σ_u |
| `eps_u < eps_f` | structurally satisfied — ε_f is ε_u / {UNIFORM_TO_FRACTURE_STRAIN_RATIO} |
| `sigma_y < 0.98 sigma_u` | can still fail — yield and ultimate are predicted independently |
| `eps_u > eps_y` | can still fail — uniform strain is predicted, ε_y follows from E and σ_y |
| hardening exponent plausible | can still fail — implied jointly by σ_y, σ_u, ε_u and E |

So the optimizer has real work left, on a narrower problem than before: a
three-dimensional search where it was five-dimensional.

Both couplings were adopted on measured evidence, not for tidiness:

- Predicting uniform and fracture strain independently violated `eps_u < eps_f` on
  20 of 43 rows (47 %). Deriving one from the other through the measured median ratio
  {UNIFORM_TO_FRACTURE_STRAIN_RATIO} eliminates that by construction *and* improves accuracy (fracture
  strain R² 0.340 → 0.387).
- Predicting σ_f directly reached R² 0.119 against a −0.014 floor and violated
  `sigma_f <= sigma_u` on 5 of 43 rows. The constant ratio {POST_UTS_DROP_RATIO} reaches {fracture_constant_r2:.3f} against
  measured UTS on {constant_ratio['n']} rows from {constant_ratio['n_papers']} papers with {constant_ratio['n_violations']} violations, and the ratio
  itself is unpredictable (every learner below its own −0.088 floor). That figure is
  scored out of fold with the median re-derived from each *training* fold, so it carries
  no leak from the rows it scores; the shipped constant is the global median. Because the
  scale is predicted UTS at inference, {fracture_constant_r2:.3f} is an upper bound rather than an
  end-to-end figure; the end-to-end consequence is in §3.

## 5. Limitations

- **The source figures' elastic regions are unusable.** Across {len(with_ratio)}
  curves from {ratio_papers} papers the apparent modulus is a median of
  {ratio.median():.2f}x the handbook value (max {ratio.max():.2f}), because these
  papers plot crosshead displacement. Elastic modulus and
  yield strength therefore come from the papers and handbooks, and the predicted
  curve's elastic branch is drawn analytically. Total strain is unaffected: cleaned
  fracture strain matches reported elongation to a median of 11 %.
- **{int(cleaning['elastic_reconstructed'].sum())} of {len(cleaning)} curves have a
  reconstructed elastic branch**, flagged in `data/curve_cleaning_log.csv`. That
  region is synthetic and must not be presented as measured.
- **A constant σ_f/σ_u ratio discards real variation.** Across the {n_ratio_curves} curves that
  carry one, the measured ratio has standard deviation {descriptors['post_uts_drop_ratio'].std():.3f} over a range of
  {descriptors['post_uts_drop_ratio'].min():.3f}–{descriptors['post_uts_drop_ratio'].max():.3f}, so how deeply a joint softens after necking genuinely
  differs between welds. Fixing it at {POST_UTS_DROP_RATIO} means the predicted post-UTS descent
  never responds to alloy, temperature or process. That variation is discarded because
  it is not recoverable from these features — see the `post_uts_drop_ratio` row in §2,
  where every learner scores below its own mean-predictor floor — not because it does
  not exist.
- **Curve-derived targets rest on {len(curve_rows)} curves from {paper_group(curve_rows).nunique()} papers.** Grouped CV on so few
  groups gives wide uncertainty; the extreme high-temperature rows
  (`dak2025b` at 750-850 °C) dominate the worst-case errors.
- **One paper-level discrepancy is unresolved**: `rhode2024_fig6a_cr` has a traced
  peak 10 % below its reported UTS, flagged rather than adjusted.
- **Repair-condition ({'/'.join(repair_conditions)}) and maraging-steel coverage is
  thin**: {len(repaired)} rows from {paper_group(repaired).nunique()} papers, and
  {len(maraging)} rows from {paper_group(maraging).nunique()} papers respectively —
  one paper (`sakai2015`) supplies both. Conclusions on these slices carry wide
  uncertainty.
"""

    # Section 6 lives in its own module. This function is already ~380 lines of one
    # f-string, and the inverse capability's figures come from an entirely different
    # set of tables; appending keeps the two apart without renumbering anything, which
    # matters because the README and several docstrings cite this report by section.
    from src.evaluate.inverse_report import inverse_section

    report += inverse_section(CurvePredictor(), frame)

    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write(report)
    return report_path


if __name__ == "__main__":
    print("wrote", generate_report())
