# TIG Welding Mechanical-Property & Stress-Strain Prediction — Design Spec

Date: 2026-07-03
Status: Approved for planning

## 1. Goal & Scope

Build an ML/DL pipeline that predicts mechanical properties (elastic modulus, yield
strength, UTS, elongation/fracture strain, hardness) and reconstructs the full
stress-strain curve for **TIG-welded joints**, given welding parameters, weld
geometry, filler composition, and (where available) repair condition.

This project **generalizes** the reference doc's framing (which described a very
specific maraging-steel aerospace motor-case / LSLF / R0-R1-R2 repair-weld scenario).
The literature actually available (44 papers in `research_paper/`) covers TIG welding
across many alloy families — steels, aluminum alloys, nickel superalloys, titanium,
duplex stainless — not maraging steel specifically. The maraging-steel/R0-R1-R2
framing in the doc was a template borrowed from an unrelated prior project and is
**not a hard requirement**. Real maraging-steel and real repair-weld (R0/R1/R2-style)
data found in the literature are folded in as first-class training rows, not treated
as the only target.

The student has ~1 month for this BTP and will also receive some lab-generated data
from their advisor later (form/content unknown yet) — the pipeline must be able to
ingest that as additional rows without redesign.

Deliverable form (per stakeholder decision): a full Python pipeline (data extraction →
curated dataset → trained models → evaluation/SHAP) plus a Streamlit demo app.

## 2. Literature Survey Findings

All 44 PDFs in `research_paper/` were read and classified. Summary:

| Category | Count | Detail |
|---|---:|---|
| TIG papers with a genuinely digitizable plotted stress-strain curve | ~16 | Steels (SS304/316/304H), Al (5083/6061/6082/2219), Inconel (600/625/690/718), Monel 400, Ti-6Al-4V, duplex SS |
| TIG paper with raw tabular stress-strain pairs (no digitizing needed) | 1 | 6061-T6 full/single-pass TIG (Ji et al.) — Table 3 gives 9 explicit stress/strain pairs |
| TIG/GTAW papers with rich scalar-property tables (UTS/YS/elongation vs. parameters) | ~15 | Includes a 50-row parameter sweep (Saha et al., SS304H, TIG/autogenous-TIG/A-TIG) and a 25-row Taguchi sweep (orbital TIG, SUS304 pipe) |
| Real repair-weld papers with R0/R1/R2-style conditions | 3 | Nascimento et al. (AISI 4130, **TIG**, "OR/1R/2R" scheme) is genuine TIG; Shao et al. (SUS304+Q345B, exact "R0/R1/R2" terms + curves) and Liu et al. (06Cr19Ni10, BM/AS-WD/WD-1..3) are MAG, reused only as methodology templates |
| Real maraging-steel + TIG paper | 1 | Takahashi et al., 18Ni-300 maraging steel, HAZ embrittlement, stress-strain curves (unwelded base metal, 2 conditions) + hardness/bend data |
| Excluded (wrong process, review-only, or no mechanical data) | ~9 | GMAW/MAG-only papers, pure literature reviews, residual-stress-only or creep-only studies |

**Binding constraint: N, not topical relevance.** Even generously combined, the
dataset will have roughly 100-150 specimen-level rows for scalar properties and only
~20-25 real digitized curves. This drives every modeling decision below — in
particular it rules out training a generic sequence-generating ANN directly on
curves, per the doc's Figure 2, since that would badly overfit on so few examples.

A per-file survey table (title, authors, exact parameter values, exact mechanical
values, curve digitizability) was produced during brainstorming and should be handed
to the implementation phase as a reference artifact rather than re-derived.

## 3. Data Pipeline & Dataset Schema

### 3.1 Extraction
1. Pull figures/tables out of each relevant PDF (PyMuPDF).
2. For the ~17 papers with real plotted curves: semi-automated digitization. Axis
   calibration is done once per figure using the exact axis ranges already identified
   during the survey (e.g. "stress 0-700 MPa vs strain 0-40%"); a color-segmentation
   script then traces curve pixels and converts them to (strain, stress) points.
   Fully-automatic axis detection is not reliable across such visually inconsistent
   figures, so this hybrid (known calibration + automated tracing) is the right
   balance of automation vs. correctness.
3. For scalar-only papers: transcribe values directly (already captured in the
   survey).
4. Lab data (to arrive later from the advisor): ingested into the same schema once
   its format is known; no pipeline redesign anticipated since the schema below is
   already generic.

### 3.2 Master dataset schema (one row per specimen/condition)
- **Identity:** paper source, alloy family, base alloy
- **Process:** TIG variant (standard / pulsed / A-TIG / autogenous / hybrid), current
  (A), voltage (V), travel speed, heat input (computed from I/V/v when not reported),
  gas flow rate, electrode, filler
- **Geometry:** plate thickness, bevel angle, root gap, pass count, HAZ width
- **Condition:** repair condition (R0/R1/R2/none) — mostly "none" given data
  availability, but modeled as a real categorical feature
- **Targets:** E, yield strength, UTS, elongation/fracture strain, hardness, full
  digitized curve (where available)
- **Provenance:** every imputed field gets a paired `<field>_is_imputed` boolean —
  real and web-search-fallback values are never silently blended

### 3.3 Missing-value fallback
One small materials-reference table (typical E, Poisson's ratio, density, etc. per
alloy family — maraging 18Ni-300, SS304/316, Al 5083/6061/6082/2219, Inconel
600/625/690/718, Monel 400, Ti-6Al-4V, duplex 2205-type) sourced from standard
handbook values via web search. Used only when a specific paper omits that field, and
always flagged via the imputed-flag column. This directly satisfies the
"if information is not available, web-search and use an average value" requirement
without polluting real measurements.

## 4. Modeling Architecture

### 4.1 Stage 1 — Scalar property prediction
- **Single global model** across all alloy families (not per-family models): data per
  family is too sparse to train independently. Alloy family + parent-metal reference
  properties (E/YS/UTS of the base alloy, usually reported) are features that let the
  model condition on material while sharing welding-physics patterns across families.
- Also predict **joint efficiency** (weld property ÷ base-metal property) as an
  auxiliary target — reported directly in many papers and transfers better across
  alloys than raw absolute values.
- **Validation:** grouped K-fold **by paper** (not naive random K-fold) — rows from
  the same paper are correlated (same equipment/operator/base alloy), so random
  splitting would leak information and overstate accuracy. A linear-regression
  baseline is included so the value added by ML is demonstrable.
- Compare XGBoost / LightGBM / Random Forest / Decision Tree per target (matches the
  doc's model list), select the best per target via nested CV, report all four in a
  comparison table.
- SHAP analysis on top (kept from the doc): global beeswarm plus per-alloy-family
  breakdowns, since alloy family is expected to dominate feature importance.

### 4.2 Stage 2 — Ramberg-Osgood fit
Solve K, n analytically from the predicted yield/UTS points (closed form), cross-
checked against a least-squares fit to the ~20 real digitized curves to validate the
analytic approach's accuracy.

### 4.3 Stage 3 — Curve reconstruction
Piecewise physical curve: linear elastic region (0→yield) + Ramberg-Osgood plastic
region (yield→UTS) + simple descent to the fracture point. This alone satisfies the
doc's full pipeline (Figure 2) while remaining data-efficient.

### 4.4 Stretch goal (only if ahead of schedule)
A small residual-correction model (Gaussian Process or tiny NN) layered on the R-O
curve, trained on the digitized curves, to capture shape details R-O can't (serrations,
post-UTS softening). Explicitly optional — never allowed to jeopardize the core
deliverable given the 1-month timeline.

## 5. Evaluation, Demo App, Deliverable

- **Metrics:** R² / RMSE / MAE per scalar target under grouped CV; curve-level RMSE
  and toughness (area-under-curve) error for reconstructed curves.
- **Demo app (Streamlit):** input welding params + geometry + alloy family + repair
  condition → outputs predicted properties, the reconstructed stress-strain curve
  plot, and a SHAP waterfall explaining that specific prediction.
- **Repo layout:**
  - `data/` — raw per-paper extraction + master `dataset.csv`
  - `src/extraction/` — PDF parsing + curve digitization
  - `src/features/` — feature engineering, imputation, materials-reference table
  - `src/models/` — scalar regressors, R-O fitting, curve reconstruction
  - `src/evaluate/` — CV harness, metrics, SHAP plots
  - `app/` — Streamlit demo
  - `notebooks/` — exploratory analysis
  - `reports/` — thesis-ready figures/tables

## 6. Timeline (1 month)

- **Week 1:** data pipeline + dataset assembly (extraction, digitization, imputation
  table)
- **Week 2:** scalar property models + grouped CV + SHAP
- **Week 3:** physics-informed curve reconstruction + validation against digitized
  curves
- **Week 4:** Streamlit demo + polish + thesis figures (residual-correction NN only
  if ahead of schedule)

## 7. Known Limitations (to state explicitly in the thesis, not hide)

- Cross-alloy heterogeneity + modest N (~100-150 scalar rows, ~20-25 curves) means
  expected R² in the 0.6-0.85 range, not the 0.95+ seen in single-alloy papers. This
  is a legitimate, defensible finding, not a shortcoming — SHAP should show alloy
  family as the dominant feature, which explains why.
- Repair-condition (R0/R1/R2) and maraging-steel coverage in the literature is thin
  (3 and 1 papers respectively); conclusions about those specific slices will carry
  wide uncertainty and should be flagged as such rather than over-claimed.
- Digitized curves carry pixel-level extraction noise; curve-level validation must
  account for this (e.g. tolerance bands) rather than treating digitized points as
  ground truth on par with reported scalar values.
