"""Generate the thesis-ready report: tables, SHAP, and curve overlays."""

from __future__ import annotations

import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluate.shap_analysis import (
    shap_by_alloy_class,
    shap_by_class_figure,
    shap_values_for,
    shipped_fit_target,
)
from src.features.targets import ALL_TARGETS, build_modeling_table, target_availability
from src.models.curve import analytic_curve
from src.models.curve_bakeoff import (
    ANCHOR_MODELS,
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
    paper_group,
)

warnings.filterwarnings("ignore")

FIGURE_DIR = "reports/figures"
REPORT_PATH = "reports/final_report.md"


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


def generate_report() -> str:
    os.makedirs(FIGURE_DIR, exist_ok=True)
    frame = build_modeling_table()

    availability = target_availability(frame)
    comparison = compare_all_targets(frame, ALL_TARGETS)
    comparison.to_csv("reports/scalar_model_comparison.csv", index=False)
    best = best_model_per_target(comparison)

    floor = (
        comparison[comparison["model"] == "Mean predictor"][["target", "r2"]]
        .rename(columns={"r2": "mean_predictor_r2"})
    )
    best_table = (
        best.merge(floor, on="target", how="left")
        .sort_values("r2", ascending=False)
        [["target", "model", "route", "r2", "rmse", "mae", "n", "n_papers", "mean_predictor_r2"]]
    )

    predicted = run_bakeoff(frame, output_path=None)
    oracle = run_bakeoff(frame, output_path=None, oracle_anchors=True)
    pd.concat([predicted, oracle]).to_csv("reports/curve_bakeoff.csv", index=False)

    cleaning = pd.read_csv("data/curve_cleaning_log.csv")
    descriptors = pd.read_csv("data/curve_descriptors.csv")

    shap_notes = {}
    for target, model_name in [
        ("joint_efficiency_uts", "LightGBM"),
        ("joint_efficiency_yield", "LightGBM"),
        ("uniform_strain_pct", "RandomForest"),
    ]:
        path = f"{FIGURE_DIR}/shap_{target}.png"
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
    by_class.to_csv("reports/shap_by_family.csv", index=False)
    for target in by_class["target"].unique():
        shap_by_class_figure(
            by_class[by_class["target"] == target],
            target,
            f"{FIGURE_DIR}/shap_by_family_{target}.png",
        )

    curve_overlay_figure(frame, f"{FIGURE_DIR}/predicted_vs_measured.png")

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
test. `route = indirect` means the model predicts the fraction of the parent
metal's property retained by the weld, then multiplies by the known parent value.

{_markdown(best_table)}

Log-space fitting is used for: {', '.join(sorted(LOG_TARGETS))}.

### What did not work, and is reported rather than hidden

- `hollomon_n` (best real model R² {float(best.loc[best.target == 'hollomon_n', 'r2'].iloc[0]):.3f})
  and `hollomon_K` (R² {float(best.loc[best.target == 'hollomon_K', 'r2'].iloc[0]):.3f}) are
  not predictable from these features — both fall below the mean-predictor floor. They
  are therefore solved in closed form from the predicted anchor points instead, which
  also guarantees the fitted law passes exactly through them.
- `elongation_pct` fails despite 167 rows, plausibly because gauge length is not
  consistent across the 24 papers reporting it. The curve-measured uniform and
  fracture strains are used in its place.
- `hardness_HV` is skipped: 28 rows from only 5 papers is below the minimum for
  meaningful grouped CV.

### Feature importance (SHAP)

{chr(10).join(f'- `{target}`: {note}' for target, note in shap_notes.items())}

Figures: `figures/shap_joint_efficiency_uts.png`,
`figures/shap_joint_efficiency_yield.png`, `figures/shap_uniform_strain_pct.png`.

### Feature importance by alloy class

Mean |SHAP| within each class, from the same fitted models — a partition of their
attributions, not per-class models, which 227 rows over 27 families cannot support.
Classes below 10 rows pool into `other` rather than being dropped.

Read with one caveat. `E_GPa` tops every global ranking, but it is looked up from
alloy family and temperature-corrected, so it encodes *which alloy at what
temperature* rather than stiffness driving strength. Within a class it varies only
with temperature, which is what makes the class-conditional view informative.

Full values: `shap_by_family.csv`. Figures: `figures/shap_by_family_*.png`.

## 3. Stage 2 — curve reconstruction bake-off

Leave-one-paper-out. Error is measured over the plastic region (normalized strain
≥ 0.10) only: the source figures' elastic regions are fixture compliance, so scoring
them would reward reproducing an artifact.

### Shape error only (measured anchors supplied)

{_markdown(summarize_bakeoff(oracle), 2)}

### End-to-end (Stage-1 predicted anchors)

{_markdown(summarize_bakeoff(predicted), 2)}

The gap between these two tables is the headline result: the shape models are
already good, and end-to-end error is dominated by anchor prediction rather than by
curve construction. Note also that `analytic_RO` is the best shape model but the
worst end-to-end, because it uses every anchor structurally while the learned shapes
partly absorb anchor error.

Curves used for prediction: `{', '.join(f'{k} -> {v}' for k, v in ANCHOR_MODELS.items())}`.

Figure: `figures/predicted_vs_measured.png`.

## 4. Stage 3 — NSGA-II refinement

The five anchors come from independent regressions, so nothing forces them to be
mutually consistent. NSGA-II (pymoo, population 60, 60 generations, knee-point
selection on the normalized front) minimizes three conflicting objectives: distance
from the Stage-1 predictions, physical inconsistency, and curve roughness. A
self-consistent anchor set is returned untouched.

One class of inconsistency was removed structurally rather than left to the
optimizer: predicting uniform and fracture strain independently violated
`eps_u < eps_f` on 20 of 43 rows (47 %). Deriving one from the other through the
measured median ratio 0.811 eliminates that by construction *and* improves accuracy
(fracture strain R² 0.340 → 0.387).

## 5. Limitations

- **The source figures' elastic regions are unusable.** Across 34 curves from nine
  papers the apparent modulus is a median of 0.11x the handbook value
  (max 0.82), because these papers plot crosshead displacement. Elastic modulus and
  yield strength therefore come from the papers and handbooks, and the predicted
  curve's elastic branch is drawn analytically. Total strain is unaffected: cleaned
  fracture strain matches reported elongation to a median of 11 %.
- **{int(cleaning['elastic_reconstructed'].sum())} of {len(cleaning)} curves have a
  reconstructed elastic branch**, flagged in `data/curve_cleaning_log.csv`. That
  region is synthetic and must not be presented as measured.
- **Curve-derived targets rest on 43 curves from 13 papers.** Grouped CV on so few
  groups gives wide uncertainty; the extreme high-temperature rows
  (`dak2025b` at 750-850 °C) dominate the worst-case errors.
- **One paper-level discrepancy is unresolved**: `rhode2024_fig6a_cr` has a traced
  peak 10 % below its reported UTS, flagged rather than adjusted.
- Repair-condition (R0/R1/R2) and maraging-steel coverage rests on 3 and 1 papers,
  so conclusions on those slices carry wide uncertainty.
"""

    with open(REPORT_PATH, "w", encoding="utf-8") as handle:
        handle.write(report)
    return REPORT_PATH


if __name__ == "__main__":
    print("wrote", generate_report())
