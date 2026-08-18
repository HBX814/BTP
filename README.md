# TIG Weld Stress-Strain Curve Prediction

B.Tech project (BTP). Predicts the full engineering stress-strain curve of a
TIG-welded joint from welding parameters, weld geometry, alloy family, post-weld
condition and test temperature — trained on 227 specimens digitized and transcribed
from 35 published papers.

It runs in both directions over the same dataset and the same trained models:

```
forward:  input data  ->  ML models  ->  predicted properties  ->  curve model  ->  curve
inverse:  target properties  ->  NSGA-II search over those same models  ->  welding recipes
```

A Gradio dashboard (`app/dashboard.py`) runs both, so no code needs to be written to
use either: the **forward** tab takes welding parameters and returns the predicted
curve, and the **inverse** tab takes the properties you need and returns welding
parameters that reach them.

Two things to know before trusting either direction:

- **Held-out accuracy is good for strength, weak for ductility.** Yield reaches
  R² 0.934 and ultimate 0.837 under leave-one-paper-out CV; uniform strain reaches
  0.318. The [Results](#results--how-well-does-it-actually-work) section gives the
  full table.
- **Three of the inverse tab's nine outputs cannot be recovered at all**, and the tool
  says so rather than inventing them. See [Inverse design](#inverse-design).

---

## Quick start

Run once, from a terminal in the project folder:

```
setup_env.bat
```

That creates a virtualenv at `C:\btp-venv`, installs `requirements.txt`, and trains
and saves the models. It takes a few minutes, mostly `pip install`.

Then, any time you want the dashboard:

```
run_dashboard.bat
```

Your browser opens at `http://127.0.0.1:7860`. Startup is 4–12 s, dominated by
`import gradio` rather than by anything in this project — the terminal prints progress
so a working launch is distinguishable from a hang.

### Running the dashboard: options and troubleshooting

`run_dashboard.bat` passes any flags straight through:

```
run_dashboard.bat                  open at http://127.0.0.1:7860 and launch a browser
run_dashboard.bat --no-browser     start the server but do not open a browser
run_dashboard.bat --share          also create a temporary public gradio.live link
run_dashboard.bat --port 7870      use a different port
```

Press `Ctrl+C` in the terminal to stop it.

| symptom | cause and fix |
|---|---|
| `No virtualenv found. Run setup_env.bat first.` | The environment has not been created yet. Run `setup_env.bat`. |
| Terminal prints `Note: using .venv inside OneDrive` | The external environment is missing, so it fell back to `.venv`. It works; run `setup_env.bat` once to move the dependencies out of the sync set. |
| Nothing appears for 10+ seconds | Normal. `import gradio` dominates startup. The terminal prints `loading dataset and trained models...` then `models ready`. |
| Startup hangs for minutes, or `Ctrl+C` shows a traceback inside `import gradio` | You are running from a virtualenv inside OneDrive. See [why the virtualenv lives outside the project folder](#why-the-virtualenv-lives-outside-the-project-folder). |
| Port already in use | Another copy is running, or something else holds 7860. Use `run_dashboard.bat --port 7870`. |
| `models ready (from a fresh fit)` instead of `from saved artifacts` | `models/` is missing or incomplete, so the models were refitted in memory. Run `python -m src.models.train`. |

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

---

## Using the dashboard

The dashboard has two tabs. Both read the same saved models, loaded once at startup.

### Forward tab — welding parameters to curve

Set what you are welding on the left; the curve and properties update on the right.

**Inputs, left column**

| group | fields |
|---|---|
| Material and condition | Alloy family, TIG variant, Post-weld condition, Repair condition, Test temperature (25–900 °C) |
| Welding parameters | Current (A), Voltage (V), Travel speed (mm/min), Shielding gas flow (L/min) |
| Joint geometry | Plate thickness (mm), Bevel angle (°), Root gap (mm), Number of passes |
| Option | *Apply NSGA-II refinement when anchors are inconsistent* — leave on |

You never type alloy constants. Elastic modulus, Poisson ratio, density and
parent-metal strengths are looked up from `data/materials_reference.csv` for the alloy
family you pick, and the modulus is corrected down to the test temperature.

**Outputs, right column**

- **The curve**, with σ_y, σ_u and σ_f marked, dropped guide lines to both axes, and a
  dashed line showing the elastic slope at the reported modulus. The title carries
  Ramberg-Osgood *K* and *n* and the toughness.
- **A property table**: modulus, yield strength and strain, ultimate strength, uniform
  strain, fracture strength and strain, *K*, *n*, toughness, joint efficiency.
- **Notes**, which say whether NSGA-II refinement fired. If the three independently
  predicted anchors were already mutually consistent it was not needed, and the note
  says so. If they were not — a predicted yield above a predicted ultimate, say —
  refinement repaired them and the note reports the change.
- **A CSV download** of the predicted curve.

It recomputes when a dropdown changes or a slider is released, so the curve tracks
your inputs without firing on every intermediate value.

**How to read it.** The elastic branch is drawn analytically from the handbook
modulus. It is *not* learned from the source figures — those plot crosshead
displacement, so their apparent modulus is a median of 0.11× the handbook value and
their elastic regions are fixture compliance rather than specimen strain.

### Inverse tab — target properties to welding parameters

Set the properties you need; press **Find welding parameters**.

**Inputs, left column**

| group | fields |
|---|---|
| Target properties | Target yield strength, Target ultimate strength, Target elongation. **A slider at 0 means "ignore this property"** — set only what you actually care about. |
| Joint you are welding | Alloy family, TIG variant, Post-weld condition, Repair condition (R0/R1/R2), Test temperature, Plate thickness, Bevel angle, Shielding gas flow |
| Search budget | Population and Generations. The 60/60 default takes roughly 10–15 s; raise it for a wider search, lower it for a quicker look. |

Bevel angle and repair condition are **inputs you set, not outputs**. Neither is
recoverable from mechanical properties in this corpus, and the panel under the results
shows the measurement behind that. Plate thickness also caps the root size the search
may recommend — a root opening wider than the plate is not a groove weld.

It runs on the button rather than on every slider release, because a search is seconds
of work rather than milliseconds — firing one per intermediate slider value would queue
runs you never asked for.

**Outputs, right column**

1. **The verdict**, first and in bold. Either *Reachable*, with how far the best recipe
   misses and what it delivers, or *Not reachable for &lt;alloy&gt;*, naming the closest
   properties the model can actually reach. Read this before the table.
2. **The recipe table** — several distinct procedures, balanced recommendation first:

   | column | meaning |
   |---|---|
   | Current, Voltage, Travel speed | the searched process parameters |
   | Heat input | derived exactly as η·0.06·V·I/v, not searched, so it always agrees with the row carrying it |
   | Root size, Passes, Filler | searched geometry and consumable; filler is restricted to those observed with your alloy |
   | Yield, UTS, Elongation | what the forward model predicts this recipe delivers |
   | Miss (%) | weighted distance from what you asked for |
   | In envelope | whether the recipe sits inside settings this alloy was actually welded at |

3. **The curve** the top recipe is predicted to produce, drawn by pushing it back
   through the full forward pipeline — the same path the search optimised against.
4. **The identifiability panel**, showing for every quantity how it was obtained
   (searched / derived / looked up / you set it / not determinable) with the measured
   evidence beside it.

**How to read it.** The spread *down* the table is the point, not just the first row.
The inverse problem is one-to-many: several genuinely different procedures reach the
same properties, and the table shows that rather than hiding it behind one answer. A
recipe is *a* way to reach your target, not *the* way — see
[Results](#inverse-design-round-trip) for how far the recommended recipe sits from what
papers actually used.

---

## Results — how well does it actually work?

Everything below is measured under `GroupKFold` grouped by source paper, so no paper
appears in both training and test. Out-of-fold predictions are pooled before scoring
rather than averaging per-fold R², which at 8–40 rows per fold would be misleading.
Every figure is regenerated by `python -m src.evaluate.final_report`.

### Stage 1 — the mechanical properties (what actually ships)

| quantity | learner | route | R² | MAE | mean-predictor floor | rows / papers |
|---|---|---|---|---|---|---|
| Yield strength σ_y | LightGBM | efficiency × parent | **0.934** | 78 MPa | −0.093 | 76 / 18 |
| Ultimate strength σ_u | LightGBM | efficiency × parent | **0.837** | 101 MPa | −0.059 | 205 / 33 |
| Uniform strain ε_u | RandomForest | direct | **0.318** | 7.0 % | −0.098 | 43 / 13 |
| Fracture strength σ_f | *derived* σ_u × 0.84 | — | 0.708 | 58 MPa | −0.014 | 43 / 13 |
| Fracture strain ε_f | *derived* ε_u / 0.811 | — | 0.387 | — | −0.104 | 45 / 14 |
| Toughness | DecisionTree | direct | 0.807 | 27.8 MJ/m³ | −0.108 | 43 / 13 |

Read the floor column. It is the R² a mean predictor achieves out of fold, and it is
negative because paper-level means differ from the global mean — so "beats zero" and
"beats a constant" are different bars, and both are reported.

Three caveats that matter:

- **σ_f's 0.708 is an upper bound**, not an end-to-end figure. It is scored against
  *measured* UTS; at inference the scale is predicted UTS, so the error compounds.
- **The strength models earn their scores from the ratio route.** Predicting absolute
  strength directly scores 0.317 for UTS and 0.679 for yield. Predicting the fraction
  of parent-metal strength the joint retains, then multiplying by the known parent
  value, reaches 0.837 and 0.934 on the same rows.
- **Ductility is the weak link at 0.318**, and everything downstream of it inherits
  that — including any elongation target you set on the inverse tab.

### Stage 2 — the curve

Leave-one-paper-out, error as a percentage of peak stress, measured over the plastic
region only (the elastic regions of the source figures are fixture compliance).

| | analytic Ramberg-Osgood (shipped) | fPCA | mean shape |
|---|---|---|---|
| **Shape only**, given measured anchors | **4.49 %** | 7.54 % | 6.03 % |
| **End to end**, from predicted anchors | 14.72 % | 14.34 % | 14.37 % |

The gap between those two rows is the headline result: handed correct anchors the
shape model is very good, and end-to-end error is roughly **3.3× larger**, so it is
dominated by anchor prediction rather than curve construction. Improving this project
means improving Stage 1, not Stage 2.

The shipped track is not the best end-to-end one — `fPCA` reaches 14.34 % against
14.72 %, a spread of 0.38 points across all three. Ramberg-Osgood is shipped anyway,
for exact anchor consistency and interpretable *K* and *n*, and the report says so
rather than quoting the better number.

### Inverse design round-trip

The only aggregate measure of the inverse tab. It asks the tool for the *measured*
properties of 13 real specimens — one per paper, 12 alloy families — and compares what
comes back with what that paper actually did.

| measure | value |
|---|---|
| median miss of the recommended recipe | **16.4 %** |
| median miss of the **forward model** given the paper's own real recipe | **42.4 %** (n = 5) |
| specimens where the search matched or beat the real recipe | **4 of 5** |
| requests judged reachable | 4 of 13 |
| median miss among those | 9.3 % |
| top recipe inside the observed envelope | 12 of 13 |
| median distance from the paper's actual current | 20 A (n = 9) |

Three readings, in order of importance:

- **The search is not the bottleneck.** On 4 of the 5 specimens where the comparison is
  possible, the recommended recipe matches the requested properties *at least as well
  as the recipe the paper actually used*, scored by the same forward model. The
  residual is Stage 1's error, and no search over a model can beat the model.
- **9 of 13 requests are refused, and that is correct behaviour.** Reproducing one
  lab's exact measured triple demands the forward model land within 12 % of that
  specimen, which for most rows it cannot. The tool reports that instead of returning a
  confident-looking recipe.
- **The recommended recipe is not the paper's recipe**, and is not meant to be. It sits
  a median of 20 A away. The inverse problem is one-to-many; the search finds *a*
  procedure reaching the target, and §6.1 of the report is the measurement showing that
  recovering *the* procedure is not possible on this corpus.

Two caveats: the round trip runs at a reduced search budget (30 population, 20
generations) because it runs one search per specimen, so it is a floor rather than a
description of the shipped budget; and the specimens are those carrying all three
properties, which is the better-reported end of the corpus.

### Where the numbers come from

| artifact | contents |
|---|---|
| `reports/final_report.md` | Full write-up, all tables, all figures, limitations |
| `reports/scalar_model_comparison.csv` | Every learner × target × route, with floors |
| `reports/curve_bakeoff.csv` | Per-curve error for all three curve tracks |
| `models/manifest.json` | What is saved, its learner, route, measured CV R², and a hash of the training table |
| `notebooks/` | The same evidence, executed and narrated |

---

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
| — | `src/evaluate/inverse_report.py` | §6 of the report: the inverse capability and its evaluation |
| — | `src/evaluate/bibliography.py` | IEEE-numbered bibliography, derived from `data/references.csv` |
| — | `notebooks/build.py` | Generates the five exploratory notebooks from the live dataset and models |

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
python -m src.evaluate.inverse_report   # regenerate just the inverse section
python -m notebooks.build               # regenerate the five exploratory notebooks
python -m notebooks.build 05            # regenerate one, by filename prefix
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
src/inverse/                       inverse design: search space, search, identifiability, baseline
app/                               Gradio dashboard
notebooks/                         generated exploratory notebooks (see below)
models/                            trained models plus a provenance manifest
reports/                           results, tables and figures (final_report.md is the full writeup)
tests/                             test suite
docs/                              design specs and plans behind each change
```

`data/curve_cleaning_log.csv` records which curves had an elastic branch
reconstructed. That region is synthetic and must not be presented as measured.
