# TIG Weld Stress-Strain Curve Prediction

Predicts the full engineering stress-strain curve of a TIG-welded joint from welding
parameters, weld geometry, alloy family, post-weld condition and test temperature.

```
input data  ->  ML models  ->  predicted properties  ->  curve model  ->  curve
```

## Quick start

Run once:

```
setup_env.bat
```

Then, to open the dashboard:

```
run_dashboard.bat
```

### Why the virtualenv lives outside the project folder

`setup_env.bat` creates the environment at `C:\btp-venv`, **not** at `.venv` inside the
project. That is deliberate.

This project sits in OneDrive. A virtualenv here holds around 25,000 files, all of
which OneDrive syncs. Gradio compounds it: it has no opt-out for its import-time stub
generation, so for each of 47 component classes it reads the source, AST-parses it,
writes a `.pyi`, reads it back, parses again and rewrites it. Every one of those writes
is intercepted by the sync filter, and the dashboard appears to hang on launch — long
enough that pressing Ctrl+C produces a traceback inside `import gradio`.

Your work stays backed up: only the dependencies move out, and they are reinstallable
from `requirements.txt` at any time.

`run_dashboard.bat` prefers the external environment and falls back to `.venv` with a
warning if it is missing.

## What the pipeline does

| Stage | Module | Purpose |
|---|---|---|
| 0 | `src/curves/clean.py` | Condition 43 digitized curves: unify stress conventions, cut tracing artifacts, rebuild missing elastic branches, smooth onto a shared grid |
| 0b | `src/curves/descriptors.py` | Measure scalar descriptors from the cleaned curves |
| 1 | `src/models/scalar.py` | Predict mechanical properties. Decision Tree / Random Forest / XGBoost / LightGBM against a Ridge baseline, `GroupKFold` by paper |
| 2 | `src/models/curve.py` | Reconstruct the curve from predicted anchors |
| 3 | `src/models/nsga_refine.py` | NSGA-II refinement when predicted anchors are mutually inconsistent |
| — | `src/models/predictor.py` | End-to-end: parameters in, curve out |
| — | `app/dashboard.py` | Gradio front end |

## Results

Under `GroupKFold` grouped by source paper, so no paper appears in both training and
test:

| quantity | result |
|---|---|
| Yield strength | R² 0.934 (MAE 78 MPa) |
| Ultimate strength | R² 0.837 (MAE 101 MPa) |
| Toughness | R² 0.807 |
| Curve shape, given correct anchors | 4.5 % of peak stress |
| Curve, end to end | 14.4 % of peak stress |

Full tables, figures and limitations: `reports/final_report.md`.

## What is learned and what is physics

Worth being explicit, because the split is easy to mistake:

- **Trained ML** predicts the anchor points: σ_y, σ_u, σ_f, ε_u.
- **ε_f** is derived from ML-predicted ε_u via a measured constant ratio, so
  `ε_u < ε_f` holds by construction. Predicting the two independently violated that
  ordering on 47 % of rows.
- **E** comes from a handbook lookup with a temperature correction.
- **The curve between the anchors** is Ramberg-Osgood.
- **K and n** are solved in closed form from the predicted anchors. Direct ML
  regression on them scored *below* a mean predictor (−0.414 and −0.052), so it was
  dropped rather than shipped.
- **The elastic branch is analytic, never learned from the source figures.** Those
  plot crosshead displacement, so their apparent modulus is a median of 0.11x the
  handbook value — the figures' elastic regions are fixture compliance, not specimen
  strain.

## Common tasks

```
python -m src.models.train              # retrain and save models
python -m src.models.train --report     # show what is saved, and its provenance
python -m src.evaluate.final_report     # regenerate reports and figures
python -m pytest tests -q               # run the test suite (257 tests)
run_dashboard.bat --share               # dashboard with a public link
run_dashboard.bat --no-browser          # do not auto-open a browser
```

## Data layout

```
data/raw_extracted_specimens.csv   transcribed from the papers, one row per specimen
data/materials_reference.csv       per-alloy constants and parent-metal strengths
data/digitized_curves/             raw traced curves, as digitized
data/curves_clean/                 conditioned curves, 200-point shared grid
data/curve_cleaning_log.csv        every transformation applied to every curve
data/curve_descriptors.csv         scalars measured from the cleaned curves
data/dataset.csv                   assembled specimen table
models/                            trained models plus a provenance manifest
reports/                           results, tables and figures
```

`data/curve_cleaning_log.csv` records which curves had an elastic branch
reconstructed. That region is synthetic and must not be presented as measured.
