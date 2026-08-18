# TIG Weld Stress-Strain Curve Prediction

B.Tech project (BTP). Predicts the full engineering stress-strain curve of a
TIG-welded joint from welding parameters, weld geometry, alloy family, post-weld
condition and test temperature — trained on 227 specimens digitized and transcribed
from 35 published papers.

```
forward:  input data  ->  ML models  ->  predicted properties  ->  curve model  ->  curve
inverse:  target properties  ->  NSGA-II search over those same models  ->  welding recipes
```

A Gradio dashboard (`app/dashboard.py`) runs both directions, so no code needs to be
written to use either: the **forward** tab takes welding parameters and returns the
predicted curve, and the **inverse** tab takes the properties you need and returns
welding parameters that reach them. See [Inverse design](#inverse-design) for what that
second direction can and cannot recover.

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
| — | `app/dashboard.py` | Gradio front end, forward and inverse tabs |
| — | `src/inverse/` | Inverse design: target properties in, welding recipe out, by NSGA-II search over the forward model |
| — | `src/evaluate/final_report.py` | Regenerates `reports/final_report.md`, its tables and figures |
| — | `src/evaluate/bibliography.py` | IEEE-numbered bibliography, derived from `data/references.csv` |
| — | `notebooks/build.py` | Generates the five exploratory notebooks from the live dataset and models |

## Results

Under `GroupKFold` grouped by source paper, so no paper appears in both training and
test:

| quantity | result |
|---|---|
| Yield strength | R² 0.934 (MAE 78 MPa) |
| Ultimate strength | R² 0.837 (MAE 101 MPa) |
| Toughness | R² 0.807 |
| Fracture strength | R² 0.708 against measured UTS (upper bound), derived as σ_u × 0.84 rather than regressed |
| Curve shape, given correct anchors | 4.5 % of peak stress |
| Curve, end to end, as shipped | 14.7 % of peak stress |

Two caveats on that table, both expanded in the report. The fracture-strength R² is
scored against *measured* UTS, so it is an upper bound — at inference the scale is
predicted UTS. And the end-to-end row quotes the shipped analytic Ramberg-Osgood
track, which is not the most accurate of the three: `fPCA` reaches 14.3 %. R-O is
shipped for exact anchor consistency and interpretable K and n, and the report says
so rather than quoting the better number.

Full tables, figures and limitations: `reports/final_report.md`.

## What is learned and what is physics

Worth being explicit, because the split is easy to mistake:

- **Trained ML** predicts three of the five anchor points: σ_y, σ_u, ε_u.
- **σ_f and ε_f are derived from those**, each by a constant ratio measured over the
  43 curves — `σ_f = σ_u × 0.84` and `ε_f = ε_u / 0.811` — so `σ_f < σ_u` and
  `ε_u < ε_f` hold by construction rather than needing repair downstream. Both
  couplings were adopted on measurement, not for neatness: predicting the two strains
  independently violated their ordering on 47 % of rows, and regressing σ_f scored
  R² 0.119 against a −0.014 floor where the constant reaches 0.708. In both cases the
  ratio itself proved unlearnable — every model below its own mean-predictor floor —
  which is what makes the median the best available estimator.
- **E** comes from a handbook lookup with a temperature correction.
- **The curve between the anchors** is Ramberg-Osgood.
- **K and n** are solved in closed form from the predicted anchors, which also
  guarantees the fitted law passes exactly through them. Direct ML regression on both
  was dropped, but not for the same reason: `hollomon_n` (R² −0.414 against a −0.073
  floor) falls below its own mean predictor, while `hollomon_K` (−0.052 against a
  −0.057 floor) technically clears its floor by a margin well inside the noise band at
  n=43. Both R² are negative either way, so neither explains more variance than a
  constant would and neither is usable. See §2 of `reports/final_report.md`.
- **The elastic branch is analytic, never learned from the source figures.** Those
  plot crosshead displacement, so their apparent modulus is a median of 0.11x the
  handbook value — the figures' elastic regions are fixture compliance, not specimen
  strain.

## Inverse design

The dashboard's second tab runs the pipeline backwards: give it a target yield
strength, ultimate strength and elongation, and it returns welding parameters that
reach them.

Not by regressing parameters on properties. That was built first and measured, and on
this corpus nothing it produces is usable — 5 of the 6 scored regression targets fall
below R² 0, and the one that does not, travel speed, reaches 0.055 against a −0.484
floor, which explains 5 % of the variance. Four of the six beat their own floors while
sitting far below zero: better than a constant, still worse than useless. The cause is
structural. Welding parameters here are paper-level constants, with 89–100 % of their
variance lying between papers rather than within them, so grouping by paper asks the
model to reproduce an unseen lab's recipe — and only 60 rows from 13 papers carry all
three properties at once. That regressor ships in `src/inverse/baseline.py` and is
reported rather than used, because it is the evidence for the design that replaced it.

What ships instead searches the *forward* model with NSGA-II for parameter sets whose
predicted properties match the request, over two objectives — property error weighted
by each model's cross-validated R², and heat input — under a hard constraint that the
recipe stay inside the settings that alloy family was actually welded at. Because the
inverse problem is genuinely one-to-many, it returns the family of recipes that reach a
target rather than a single answer.

Three of the requested outputs carry no recoverable signal and are handled as such
rather than fabricated. **Bevel angle** moves the forward model by 0.4 MPa and no paper
varies it within itself, and **repair condition** moves it by 0.0 MPa on 3 R1 and 3 R2
rows, so both become inputs you set. **HAZ width** is excluded for a different reason:
the model does respond to it, but on 16 rows from 7 papers, and a HAZ width is measured
on a section after welding rather than dialled in beforehand.
`src/inverse/identifiability.py` measures all of this at runtime and the test suite
asserts the declared roles still match the evidence, so a parameter that becomes
recoverable as the dataset grows fails a test instead of staying excluded.

A request the models cannot reach — 900 MPa from Al6061 — is reported as outside the
reachable envelope with the closest achievable properties named, not answered.

Full evidence: §6 of `reports/final_report.md`, and `notebooks/05_inverse_design.ipynb`.

## Notebooks

`notebooks/` holds five exploratory notebooks, generated rather than hand-authored:

| Notebook | Covers |
|---|---|
| `01_dataset_exploration.ipynb` | Dataset coverage, and where it is thin |
| `02_curve_conditioning.ipynb` | Curve cleaning and the compliance finding in the elastic branch |
| `03_model_diagnostics.ipynb` | Per-target model comparison and the fracture-anchor evidence |
| `04_prediction_demo.ipynb` | The shipped predictor end to end |
| `05_inverse_design.ipynb` | Why the inverse regression fails, and the search that replaces it |

They quote counts, scores and figures measured live from the dataset and trained
models, so a hand edit would just go stale. Regenerate with `python -m notebooks.build`
after retraining or changing the data.

## Common tasks

```
python -m src.models.train              # retrain and save models
python -m src.models.train --report     # show what is saved, and its provenance
python -m src.evaluate.final_report     # regenerate reports and figures
python -m notebooks.build               # regenerate the five exploratory notebooks
python -m pytest tests -q               # run the test suite
run_dashboard.bat --share               # dashboard with a public link
run_dashboard.bat --no-browser          # do not auto-open a browser
```

## Project layout

```
data/raw_extracted_specimens.csv   transcribed from the papers, one row per specimen
data/materials_reference.csv       per-alloy constants and parent-metal strengths
data/references.csv                curated citation data for the bibliography
data/digitized_curves/             raw traced curves, as digitized
data/curves_clean/                 conditioned curves, 200-point shared grid
data/curve_cleaning_log.csv        every transformation applied to every curve
data/curve_descriptors.csv         scalars measured from the cleaned curves
data/dataset.csv                   assembled specimen table
src/                               extraction, feature building, models, curve reconstruction, evaluation
app/                               Gradio dashboard
notebooks/                         generated exploratory notebooks (see below)
models/                            trained models plus a provenance manifest
reports/                           results, tables and figures (final_report.md is the full writeup)
tests/                             test suite
docs/                              design specs and plans behind each change
```

`data/curve_cleaning_log.csv` records which curves had an elastic branch
reconstructed. That region is synthetic and must not be presented as measured.
