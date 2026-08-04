# Stress-Strain Curve Prediction — Cleaning & Modeling Design

Date: 2026-08-04
Status: Implemented — see `reports/final_report.md` for measured results
Supersedes the modeling sections (§4, §5) of `2026-07-03-tig-weld-ml-design.md`.
The data-pipeline sections (§1–§3) of that spec remain in force.

## 1. Goal

Given TIG welding parameters, weld geometry, alloy family, repair condition and test
temperature, predict the full engineering stress-strain curve of the joint — smooth,
physically admissible, and passing through predicted yield / ultimate / fracture
points. Matches the reference architecture: input data → ML models → predicted
properties → curve model → curve.

Deliverable: Python pipeline + thesis-ready reports + a Gradio dashboard.

## 2. Starting-state audit (measured, not assumed)

`data/dataset.csv` holds 227 specimen rows; 43 have digitized curves in
`data/digitized_curves/`. Concrete defects found:

| Defect | Extent | Consequence if unfixed |
|---|---|---|
| Two unit conventions: `true_strain`/`true_stress_MPa` (fraction) vs `strain_pct`/`stress_MPa` | 10 of 43 curves (pan2022, pan2023b) | Strain values differ by 100x between curves; any pooled model is meaningless |
| Curve traced from inside the plastic region — no elastic branch | ~10 curves; worst `dak2022_fig23c_vgroove_aw` starts at 4.17 %, 272 MPa | E and 0.2 % offset yield cannot be measured from the curve |
| Tracer wrap-around artifact: final stress exactly equals minimum stress | 8 curves | Fabricated vertical drop at the curve tail corrupts the fracture point |
| Negative strain at curve start | 2 curves (`dewangan2024_fig10_plateb`, `pan2023b_fig8a_220a`) | Non-physical domain |
| `yield_MPa` missing | 66.5 % of rows | Primary anchor point of the curve is untrainable |
| `fracture_strain_pct` missing | 99.1 % of rows | Curve endpoint is untrainable |
| `test_temp_C` absent from the schema entirely | 10 of 43 curves are elevated-temperature tests (25–850 °C) | Near-identical welding parameters map to UTS values differing by ~12x with no feature to explain it |

Calibration itself is sound: curve peak stress tracks reported UTS closely
(cheng2025 869.8 vs 870; wan2024 308.1 vs 309.6; alzahrani2025 274.1 vs 278), and the
digitizer already sorts and dedupes strain. So the curves are salvageable — they need
conditioning, not re-digitization.

## 3. Decisions taken

1. **Engineering stress-strain everywhere.** The reference architecture shows a
   post-UTS descending branch with sigma_f < sigma_u, which exists only in
   engineering coordinates. The 10 true-stress curves invert exactly (the authors
   produced them from engineering data with the same relation), so no information is
   lost.
2. **Missing targets are measured off the cleaned curves first**, then sourced from
   the source paper, then from alloy-family handbook values — each step recorded in
   `imputed_fields`. Curve-derived scalars are real measurements, not guesses, and
   they are what make yield strength and fracture strain trainable.
3. **All 227 rows retained** for scalar modeling. Only rows with no usable target at
   all are dropped. No outlier pruning: the 850 °C and maraging-steel extremes are
   real coverage, and excluding them to flatter a metric would be indefensible.
4. **No architecture is assumed for the curve model.** Three tracks compete on
   identical leave-one-paper-out scoring; the winner ships and all three appear in the
   thesis comparison table.
5. **NSGA-II is a refinement layer**, applied to curve-shape parameters when
   validation error exceeds threshold. Inverse welding-parameter optimization is out
   of scope.

## 4. Stage 0 — Curve conditioning

Module: `src/curves/clean.py`. Input `data/digitized_curves/*.csv`, output
`data/curves_clean/*.csv` plus `data/curve_cleaning_log.csv` recording every
transformation applied to every curve.

Ordered steps, each independently testable:

1. **Convention detection and unification.** Dispatch on column names. For true-stress
   input: `e_eng = exp(eps_true) - 1`, `sigma_eng = sigma_true * exp(-eps_true)`,
   `strain_pct = 100 * e_eng`.
2. **Domain repair.** Drop strain < 0, enforce a monotone non-decreasing strain grid,
   prepend the origin (0, 0) if absent.
3. **Artifact excision.** Compute local `d(sigma)/d(eps)`; flag runs whose slope
   magnitude exceeds 20x the median plastic-region magnitude. These are the traced
   vertical drops. Then despike against a robust local (LOWESS) fit at 3x MAD.
4. **Fracture-point truncation.** Locate the global peak, keep the contiguous
   post-peak descent, discard anything beyond it. `(eps_f, sigma_f)` is the last
   retained point.
5. **Elastic-branch reconstruction.** Trigger when the first retained point lies above
   `0.5 * sigma_y_est` or the initial secant slope is below `0.5 * E_ref`. Splice
   `sigma = E * eps` from the origin to its intersection with the back-extrapolated
   plastic branch, C1-blended over a short window. Sets
   `elastic_reconstructed = True` on that curve's log row — this flag must be
   surfaced in the thesis, never silently pooled with measured data.
6. **Monotone smooth resample.** PCHIP through the elastic leg (monotone, no
   overshoot) plus a smoothing spline over the plastic and post-peak regions,
   resampled to a fixed 200-point grid. Smoothness of the final prediction is
   established here, before any model sees the data.

## 5. Stage 0b — Descriptor extraction

Module: `src/curves/descriptors.py`, output `data/curve_descriptors.csv`.

### 5.1 Finding that constrains this stage: the figures' elastic regions are unusable

The original plan was to measure `E` and `sigma_y` (0.2 % offset) off the cleaned
curves. Measurement showed this is impossible with this data, and the evidence is
worth stating in the thesis rather than working around silently.

For each of the 34 curves carrying a reported yield strength — drawn from nine
independent papers — the modulus implied by the figure's own strain axis was
computed as the secant to the point where the curve first reaches that reported
yield. The result is a median of **0.11 x the handbook modulus** for the alloy,
with a maximum of 0.82 and only 4 of 43 curves above 0.5:

| curve | apparent E | handbook E | ratio |
|---|---:|---:|---:|
| `dak2022_fig23c_vgroove_aw` | 7.0 GPa | 192.0 | 0.04 |
| `alzahrani2025_fig11a` | 6.3 GPa | 70.0 | 0.09 |
| `dewangan2024_fig10_platea` | 46.0 GPa | 113.8 | 0.40 |

These papers plot crosshead or machine displacement over grip separation, so the
elastic region reflects load-train and fixture compliance, not specimen strain.
Applying the 0.2 % offset construction with handbook moduli returned yield stresses
of 1.6–25 MPa against reported values of 159–360 MPa — a 45 % median error caused by
the input, not the implementation.

Crucially, the distortion is **confined to the elastic region**. Total strain is
well calibrated: cleaned fracture strain matches reported elongation to a median of
11 %, and peak stress matches reported UTS to 0.47 %.

### 5.2 Consequences for the design

- `E` comes from the paper when reported, otherwise from the temperature-corrected
  materials reference. `apparent_E_GPa` and `apparent_E_ratio` are recorded as
  diagnostics so the discrepancy stays visible in the outputs.
- `sigma_y` comes from the source paper. Where no paper value exists (9 of 43
  curves), it is imputed at the dataset level from an alloy-family yield/UTS ratio
  fitted on rows that report both, and flagged — never derived from the curve.
- Derived from the curves, which do support them: `sigma_u`, `eps_u`, `sigma_f`,
  `eps_f`, `K`, `n`, toughness, and post-UTS drop ratio.
- **The predicted curve's elastic branch is supplied analytically from predicted
  `E`, not learned from the training figures.** Curve-shape learning operates in
  normalized coordinates above the yield knee. This is what keeps the delivered
  curve physically correct even though the source figures are not.

Every curve-derived scalar is cross-checked against the paper's reported value, and
deviation above 10 % raises a review flag rather than silently overwriting.

## 6. Stage 1 — Scalar property models

Module: `src/models/scalar.py`.

Nine targets: `E`, `sigma_y`, `eps_y`, `sigma_u`, `eps_u`, `sigma_f`, `eps_f`, `K`, `n`.

Features: current, voltage, travel speed, heat input, gas flow, thickness, bevel angle,
root gap, pass count, HAZ width, alloy family, base-alloy reference E/YS/UTS, TIG
variant, filler, repair condition, and `test_temp_C`.

Five learners per target — Decision Tree, Random Forest, XGBoost, LightGBM, and a Ridge
baseline. The baseline is mandatory: without it there is no evidence the ensembles
earned their complexity.

**Validation: `GroupKFold` grouped by `paper_id`.** Rows from one paper share base
alloy, equipment and operator; random K-fold would leak that and inflate R-squared.
Reported metrics: R-squared, RMSE, MAE per target per model.

SHAP on the winning model per target — global beeswarm plus per-alloy-family breakdown.

## 7. Stage 2 — Curve model bake-off

Module: `src/models/curve/`, one file per track behind a shared
`fit(X, curves) -> predict(X) -> (strain_grid, stress)` interface.

**Track A — functional PCA + regressor.** PCA over the 43 normalized cleaned curves;
retain components to ~98 % variance (expected 3–5). Each coefficient becomes a scalar
regression target reusing the Stage-1 learner pool. Reconstruction is
`mean(xi) + sum(c_i * PC_i(xi))`.
Smooth by construction — a linear combination of smooth basis curves cannot produce a
staircase even when a tree model predicts the coefficients. This is the reason the
track is favored at N=43: it reduces curve prediction to a handful of scalar
regressions, which 43 samples can support.

**Track B — conditioned pointwise regressor.** Input
`[xi, sigma_y/sigma_u, eps_u/eps_f, sigma_f/sigma_u, n, E*eps_u/sigma_u, alloy family,
temperature]`, output `sigma/sigma_u`. 43 curves x 200 points = 8600 training samples.
Any learner is admissible; tree learners produce piecewise-constant output, so
smoothness is restored by a monotone smoothing-spline pass over the predicted point
cloud.

**Track C — analytic Ramberg-Osgood / Hollomon.** Piecewise curve built directly from
Stage-1 scalars: linear elastic to yield, R-O to UTS, parabolic descent to fracture.
The physics baseline the ML tracks must beat.

**Shared post-processing.** A monotone warp pins every predicted curve through
`(eps_y, sigma_y)`, `(eps_u, sigma_u)` and `(eps_f, sigma_f)`, guaranteeing the curve
honors the Stage-1 scalars.

**Scoring — leave-one-paper-out**, so no paper contributes to both training and
evaluation of the same curve. Metrics: normalized curve RMSE, anchor error at
yield/UTS/fracture, toughness (area-under-curve) error, and a roughness measure
`integral of (d2sigma/deps2)^2` to confirm smoothness objectively rather than by eye.

## 8. Stage 3 — NSGA-II refinement

Module: `src/models/nsga_refine.py`, using `pymoo`.

Triggered when a prediction's leave-one-paper-out curve RMSE exceeds threshold.
Decision variables: `K`, `n`, post-UTS descent exponent, and the blend weight between
the winning ML track and the analytic curve.
Objectives: (1) curve RMSE, (2) anchor-point error, (3) roughness.
Population 100, 200 generations. Selection from the Pareto front by knee point, chosen
by a documented rule so the result is reproducible rather than hand-picked.

## 9. Gradio dashboard

Module: `app/dashboard.py`.

Inputs: welding parameters (current, voltage, travel speed, gas flow), geometry
(thickness, bevel angle, root gap, pass count), alloy family, TIG variant, filler,
repair condition, test temperature.

Outputs: the predicted stress-strain curve with sigma_y / sigma_u / sigma_f marked as
in the reference figure; a table of all nine predicted scalars including K and n; and a
SHAP waterfall explaining that specific prediction.

## 10. Expected results, stated honestly

Leave-one-paper-out over ~16 curve-bearing papers with 43 curves should give roughly
5–12 % normalized curve RMSE. Scalar R-squared should land near 0.6–0.85, not the
0.95+ reported by single-alloy studies — cross-alloy heterogeneity at N=227 makes that
the correct expectation, and SHAP is expected to show alloy family and test temperature
dominating. That is a defensible finding to write up.

Limitations to state in the thesis rather than hide: curves with a reconstructed
elastic branch are partly synthetic in that region; repair-condition and maraging-steel
coverage rests on 3 and 1 papers respectively; digitized curves carry pixel-level noise
and are not ground truth on par with reported scalars.


---

## 11. Implementation outcome (added 2026-08-04, after build)

Results are regenerated by `src/evaluate/final_report.py` into
`reports/final_report.md`. Headlines, all under `GroupKFold` by source paper:

| quantity | result |
|---|---|
| yield strength | R² 0.934 (MAE 78 MPa) |
| ultimate strength | R² 0.837 (MAE 101 MPa) |
| toughness | R² 0.807 |
| curve shape, given correct anchors | 4.5 % of peak stress (median RMSE) |
| curve, end to end | 14.4 % of peak stress (median RMSE) |
| curves conditioned | 43/43, zero stress at zero strain, roughness cut ~13x |

### Where the design changed during implementation

1. **Absolute strengths are predicted indirectly.** Predicting the fraction of
   parent-metal strength retained, then multiplying by the known parent value, beat
   direct regression decisively on the same rows: UTS 0.317 → 0.837, yield
   0.679 → 0.934. Parent strengths were added to the materials reference for this.
2. **E and yield are not derived from the curves.** The source figures plot crosshead
   strain (apparent modulus a median of 0.11x handbook across 34 curves from nine
   papers), so the 0.2 % offset construction is inapplicable. Both come from the
   papers/handbooks and the predicted elastic branch is analytic. §5.1 records the
   evidence.
3. **K and n are solved, not predicted.** Direct regression failed (n: −0.414,
   K: −0.052), so both are computed in closed form from the predicted anchors, which
   also forces the fitted law through them.
4. **Uniform and fracture strain are coupled.** Predicted independently they violated
   `eps_u < eps_f` on 47 % of rows; deriving one from the other via the measured
   median ratio 0.811 removes that by construction and is also more accurate.
5. **Curve error is scored on the plastic region only** (normalized strain ≥ 0.10).
   Scoring the full range would reward reproducing the compliance artifact and
   penalise the physically correct elastic branch.
6. **fPCA won the end-to-end bake-off, analytic R-O won on shape.** The two are close
   and the decomposition explains why: R-O uses every anchor structurally, so it is
   more exposed to anchor error, while learned shapes partly absorb it. The shipped
   predictor uses analytic R-O for its exact anchor consistency and interpretable
   K/n output.
7. **Dashboard is Gradio, not Streamlit** (stakeholder request during build).

### Deferred

Per-prediction SHAP in the dashboard. Global SHAP importance figures are produced
instead (`reports/figures/shap_*.png`), which is what the thesis needs; per-prediction
attribution would add latency to every slider move for little interpretive gain.
