# Thesis Document and Remaining Deliverables — Design Spec

Date: 2026-08-05
Status: Approved for planning

Closes out the BTP. Four deliverables: a fix to the weakest anchor model, the two
promises left unfulfilled from `2026-07-03-tig-weld-ml-design.md`, and the thesis
document itself.

Prior specs remain in force. This one supersedes nothing; it adds §6 of the
2026-07-03 spec's repo layout (`notebooks/`), completes the per-alloy-family SHAP
promised in its §4.1, and changes one modeling decision recorded in
`2026-08-04-curve-prediction-design.md` §11.

## 1. Motivation

Four gaps between what the project promised and what it has.

| Gap | Current state | Where promised |
|---|---|---|
| `fracture_MPa` is the weakest shipped anchor | R² 0.119, MAE 103 MPa, barely above the −0.014 mean floor | — |
| SHAP is global only | `reports/figures/shap_*.png`, three targets | 2026-07-03 §4.1, 2026-08-04 §6 |
| No `notebooks/` directory | absent | 2026-07-03 §5 repo layout |
| No thesis document | `reports/final_report.md` is a results dump: tables and numbers, no literature review, methodology narrative, discussion or conclusion | implied throughout |

The fracture item matters more than its R² suggests. σ_f is a curve anchor, and per
the bake-off decomposition (`reports/final_report.md` §3) end-to-end curve error is
dominated by anchor prediction rather than curve construction. The weakest anchor is
therefore where end-to-end error actually lives.

## 2. σ_f becomes a derived anchor

### 2.1 Measurement

Three routes, scored on the identical 43 rows from 13 papers, `GroupKFold` by paper,
out-of-fold predictions pooled before scoring:

| route | R² | RMSE | MAE | rows violating σ_f ≤ σ_u |
|---|---:|---:|---:|---:|
| direct regression, RandomForest (shipped today) | +0.119 | 151.4 | 102.8 | 5 / 43 |
| regressed `post_uts_drop_ratio` × measured UTS, RandomForest | +0.650 | 95.4 | 67.7 | 0 / 43 |
| **constant median ratio 0.84 × measured UTS** | **+0.708** | **87.1** | **57.8** | **0 / 43** |
| mean-predictor floor | −0.014 | 162.5 | 131.2 | — |

The ratio distribution over the 43 curves: median 0.840, mean 0.778, sd 0.180,
range 0.211–1.000.

The ratio itself is not learnable. Scored on the ratio rather than on the
reconstituted stress, every learner falls below its own mean-predictor floor:

| model | R² on `post_uts_drop_ratio` |
|---|---:|
| Mean predictor (floor) | −0.088 |
| Ridge (baseline) | −0.241 |
| RandomForest | −0.290 |
| DecisionTree | −0.499 |
| XGBoost | −0.615 |
| LightGBM | −0.884 |

### 2.2 Decision

`fracture_MPa` leaves `ANCHOR_MODELS` and becomes a derived quantity:

```
POST_UTS_DROP_RATIO = 0.84          # median over the 43 measured curves
fracture_MPa = uts_MPa * POST_UTS_DROP_RATIO
```

This is structurally identical to the existing `UNIFORM_TO_FRACTURE_STRAIN_RATIO =
0.811` treatment of `ε_f`, and rests on the same three-part argument, each part
measured rather than assumed: the constant beats every regression on the reconstituted
quantity; the ratio is not predictable from these features; and the ordering
constraint then holds by construction instead of being repaired downstream by NSGA-II.

The constant is used raw at inference. It is re-derived per training fold for
evaluation, so the reported R² does not leak the test fold's ratios.

### 2.3 What is conceded, and stated rather than hidden

A constant ratio means the predicted post-UTS descent depth never varies with alloy
family, temperature or process. The measured ratio does vary — sd 0.180 over a
0.211–1.000 range — so this discards real variation. It is discarded because that
variation is not recoverable from the available features, which §2.1 demonstrates
rather than asserts. This belongs in the thesis discussion as a limitation with an
evidence trail, not as a silent simplification.

### 2.4 The scale column is predicted, not known

The existing `INDIRECT_ROUTES` entries scale by `base_uts_MPa` and `base_yield_MPa` —
parent-metal properties that are **known inputs** at inference. This new route scales
by `uts_MPa`, which at inference is **itself predicted** (R² 0.837).

Consequence: the 0.708 in §2.1 uses measured UTS and is therefore an upper bound.
End-to-end σ_f error compounds UTS error with ratio spread. The re-run bake-off
supplies the honest end-to-end figure, and 0.708 must never be quoted as an
end-to-end result. This distinction is stated in both the results report and the
thesis methodology chapter.

### 2.5 Evidence retained in the report

`fracture_MPa → ("post_uts_drop_ratio", "uts_MPa")` is registered in
`INDIRECT_ROUTES` and `post_uts_drop_ratio` is added to the scored target list. That
makes `evaluate_absolute_target` emit the direct-versus-indirect comparison through
existing machinery, so the report carries all three routes side by side on an aligned
row set while the shipped path uses the constant.

Registering the route does not cause the regressed version to ship: `fracture_MPa` is
removed from `ANCHOR_MODELS`, and both `CurvePredictor._fit_anchor_models` and
`train_and_save` iterate over `ANCHOR_MODELS`.

### 2.6 Blast radius

| Module | Change |
|---|---|
| `src/features/targets.py` | `post_uts_drop_ratio` added to the scored ratio targets |
| `src/models/scalar.py` | `INDIRECT_ROUTES` entry for reporting |
| `src/models/predictor.py` | `POST_UTS_DROP_RATIO` constant; `predict_anchors` derives σ_f |
| `src/models/curve_bakeoff.py` | `ANCHOR_MODELS` loses `fracture_MPa`; `_anchors_for_row` derives it |
| `src/models/train.py` | manifest gains a `derived` entry for σ_f; `CROSS_VALIDATED_R2` updated |
| `src/models/nsga_refine.py` | the σ_f > σ_u penalty stays as a guard but should no longer fire |
| `models/` | retrained artifacts and regenerated manifest |
| `reports/` | all tables, figures and the bake-off regenerated |
| `tests/` | tests asserting a fitted σ_f model, and any asserting the 0.119 figure |

Acceptance: full suite green; manifest lists σ_f as derived with its ratio; the
regenerated bake-off end-to-end median RMSE is reported whatever it turns out to be,
improvement or not.

## 3. SHAP — a correctness fix, then the per-family breakdown

### 3.1 The fix comes first

`shap_figure()` in `src/evaluate/final_report.py` calls
`fit_final_model(frame, target, model_name)`. For `uts_MPa` and `yield_MPa` that fits
the **direct** model. The shipped model for both is the **indirect** one, and the
report's own table three lines above the SHAP section says `route = indirect`.

So the current SHAP figures explain models that are not in the pipeline, while the
surrounding text implies they explain the shipped ones. This is fixed before any
per-family work: SHAP is computed on whatever target the shipped route actually fits,
and the figure and caption name that target explicitly — `joint_efficiency_uts` where
that is what was fitted, not `uts_MPa`.

### 3.2 Per-alloy-family breakdown

25 distinct alloy families carry a UTS across 205 rows, and 11 of them have fewer
than five such rows — too thin to slice individually. Rows are therefore grouped into
alloy classes, and a class needs ≥ 10 rows for the target in question to get its own
panel. Counts below are measured on rows carrying `uts_MPa` and sum to 205:

| class | families folded in | rows with UTS |
|---|---|---:|
| austenitic stainless | SS304H, SS304, SS316, Super304HCu | 80 |
| dissimilar joints | every `*_dissimilar` family (9 of them) | 49 |
| aluminium | Al6061, Al5083, Al6082, Al2219 | 26 |
| duplex stainless | duplex_2205 | 24 |
| other | ferritic/low-alloy (Armour500, SA516Gr70, AISI_4130), nickel (Inconel600/690), maraging_18Ni300, Ti6Al4V — each below threshold | 26 |

Note that no single-alloy ferritic or nickel class clears the threshold; both fold
into `other`. The class map is defined in code, and the threshold is applied per
target at generation time, so a target with fewer rows collapses more classes into
`other` automatically rather than producing panels backed by three rows.

Method: fit the shipped model once per target, compute tree SHAP over all its rows,
then report mean |SHAP| per feature **within each class subset**. This is a
partition of one model's attributions, not per-class models — the 2026-07-03 spec
§4.1 rules out per-family models on sample-size grounds and that reasoning stands.

Outputs: `reports/figures/shap_by_family_<target>.png` (grouped horizontal bars, top
features × classes) and `reports/shap_by_family.csv` so the thesis can quote exact
values.

Targets covered are the three models the pipeline actually fits after §2 and §3.1:
`joint_efficiency_uts`, `joint_efficiency_yield` and `uniform_strain_pct`. This
resolves a duplication the §3.1 fix would otherwise create — once `uts_MPa` SHAP is
computed on its shipped indirect route it becomes identical to `joint_efficiency_uts`
SHAP, so the report names the fitted target once rather than the same figure twice.

### 3.3 The interpretive caveat this exposes

`E_GPa` currently ranks as the top driver for all three targets carrying SHAP —
`uts_MPa`, `yield_MPa` and `joint_efficiency_uts`. It is not a mechanistic driver. `E_GPa` is looked up from the materials reference keyed on
alloy family, then temperature-corrected — so it encodes *which alloy at what
temperature*, and its SHAP rank measures alloy identity, not stiffness causing
strength.

Reading it as a physical finding would be wrong. The thesis states this plainly in
the discussion chapter. The per-family breakdown is partly a response to it: within a
single alloy class, `E_GPa` varies only with temperature, so the class-conditional
attributions reveal which features carry process information once alloy identity is
held roughly fixed.

## 4. `notebooks/`

Four notebooks, executed and saved with outputs so they render without a kernel.
Narrative in markdown cells; they are exploratory documents, not a second pipeline.
Logic is imported from `src/`, never re-implemented.

| notebook | content |
|---|---|
| `01_dataset_exploration.ipynb` | coverage by alloy family, temperature and process; target availability and missingness; feature correlation structure; where the 227 rows and 43 curves come from |
| `02_curve_conditioning.ipynb` | before/after plots per cleaning step on representative curves; the crosshead-compliance evidence (apparent vs handbook modulus across 34 curves); one reconstructed elastic branch shown as reconstructed |
| `03_model_diagnostics.ipynb` | predicted-vs-actual and residuals per target; per-fold breakdown; global and per-class SHAP; the three-route σ_f comparison from §2.1 |
| `04_prediction_demo.ipynb` | `CurvePredictor` over several parameter sets; anchors, NSGA-II refinement where triggered, final curves |

`02` carries the project's most consequential data finding and `03` its main
methodological one, which is why those two exist at all rather than a single catch-all
notebook.

## 5. The thesis document

### 5.1 Form

`reports/thesis/`, one markdown file per chapter, plus `build.py` concatenating them
into `reports/thesis.md` in order. Diffable, reviewable chapter by chapter, and
convertible to DOCX or PDF by pandoc without committing to a toolchain now.

```
reports/thesis/
  00-front-matter.md
  01-introduction.md
  02-literature-review.md
  03-methodology.md
  04-results.md
  05-discussion.md
  06-conclusion.md
  07-references.md
  build.py
```

Citations are numbered IEEE style, `[n]`, resolving against `07-references.md`.

### 5.2 Chapter content

**00 — Front matter.** Title page, abstract (~250 words), table of contents, list of
figures and tables, nomenclature table for every symbol used (σ_y, σ_u, σ_f, ε_y,
ε_u, ε_f, E, K, n, HI, η).

**01 — Introduction.** TIG welding and why joint mechanical properties matter;
why the *full curve* rather than scalar UTS (downstream FE and design need a
constitutive law, not a number); problem statement; objectives, itemized so Chapter 6
can be scored against them; scope and explicit non-goals (inverse parameter
optimization, fatigue, residual stress, microstructure prediction); contributions;
thesis outline.

**02 — Literature review.** Eight strands, each closing with what it implies for
this work:

1. TIG process variants and parameter effects on joint properties — heat input,
   pulsing, A-TIG, pass count, PWHT, groove geometry.
2. Mechanical characterization of welded joints; joint efficiency as a normalized,
   transferable quantity.
3. Constitutive curve models — Ramberg-Osgood, Hollomon, Ludwik, Voce — and the
   basis for choosing R-O here.
4. Machine learning applied to welding: what prior work predicts (predominantly
   scalar UTS or hardness, usually one alloy system), typical sample sizes, typical
   validation. The random-K-fold leakage problem is named here, since paper-grouped
   CV in this work is a direct response to it and the comparison to published R²
   values is meaningless without it.
5. Functional data analysis and fPCA, as the basis for bake-off Track A.
6. Multi-objective optimization in welding, NSGA-II specifically.
7. Digitization of published figures as accepted research practice, and its known
   error modes — which is what motivates Stage 0 rather than trusting traced points.
8. Research gap. Prior work predicts scalars within one alloy system under
   validation that permits leakage. This work predicts the full curve across 27
   alloy families under paper-grouped CV, with physically constrained anchors.

**03 — Methodology.** Narrative of the implemented pipeline, written so a reader
could rebuild it:

- Corpus selection and inclusion criteria; the 47 PDFs and why some were excluded.
- Extraction: scalar transcription, semi-automated curve digitization, schema, the
  paired `<field>_is_imputed` provenance convention, materials reference, heat-input
  computation, temperature correction of modulus.
- Stage 0 conditioning, all six steps, with the finding that forced the design: the
  source figures plot crosshead displacement, apparent modulus a median 0.11× the
  handbook value across 34 curves from nine papers, so E and σ_y come from papers and
  handbooks and the predicted elastic branch is analytic. Includes why 14 of 43
  reconstructed elastic branches are flagged rather than pooled.
- Stage 0b descriptors.
- Stage 1: features, five learners, the mandatory Ridge baseline, log-space targets,
  indirect ratio routes and the transfer argument for them, `GroupKFold` by paper and
  why random K-fold is invalid here, the mean-predictor floor as an inclusion test.
- Stage 2: three competing tracks, the anchor warp, and why error is scored on the
  plastic region only.
- Stage 3: NSGA-II refinement, objectives, knee-point selection rule.
- Structural couplings, collected in one section because they are the methodological
  core: ε_f from ε_u, σ_f from σ_u (§2, including §2.4's caveat), K and n in closed
  form. Each with the measurement that justified it.
- Reproducibility: module map, the test suite (count taken from the suite as it
  stands when the chapter is written, not quoted from an earlier README), model
  manifest and dataset fingerprint.

**04 — Results.** Numbers regenerated after the §2 change, so nothing drifts.
Dataset coverage; conditioning quality; Stage-1 comparison table with the
mean-predictor floor beside every row; negative results reported as results; global
and per-class SHAP; the bake-off in both its oracle and end-to-end forms; NSGA-II
behaviour; curve overlays.

**05 — Discussion.** The chapter carrying the argument:

- Why indirect routes work — scale-free transfer across families spanning
  50–2159 MPa.
- The oracle-versus-end-to-end gap as the headline: shape models at ~4.5 % of peak
  stress, end-to-end at ~14 %, so anchor prediction dominates. This is what makes
  §2's target the right one to have fixed.
- Why analytic R-O wins on shape and loses end-to-end: it consumes every anchor
  structurally, so it is maximally exposed to anchor error, while learned shapes
  partly absorb it.
- What SHAP does and does not show, including §3.3's `E_GPa` caveat stated plainly.
- The σ_f result, and what it means that a constant beat every learner.
- Negative results interpreted rather than excused: `n` and `K` below floor,
  `elongation_pct` failing at n=167 on inconsistent gauge lengths.
- Comparison against published single-alloy R² of 0.95+, and why those numbers are
  not comparable to these under grouped CV across families.
- Threats to validity: 13 groups for curve-derived targets, digitization noise,
  synthetic elastic branches, thin repair-condition and maraging coverage, the
  unresolved `rhode2024_fig6a_cr` discrepancy.
- Practical use and misuse: what a user may and may not rely on this predictor for.

**06 — Conclusion.** Each Chapter 1 objective scored as met, partly met or not met,
with evidence. Contributions restated. Limitations in one place. Future work: advisor
lab data through the existing schema, more digitized curves to lift the 13-group
ceiling, per-family models once N supports them, uncertainty quantification on
anchors, inverse parameter optimization, and direct σ_f measurement to test the
constant-ratio concession.

**07 — References.** IEEE-numbered. Built by reading front matter from the PDFs in
`research_paper/` that actually contributed — authors, title, venue, year, DOI —
plus a `paper_id → reference number` mapping table so `dak2025b` in the data is
traceable to its citation. Papers used only as background are cited where they appear;
papers that contributed rows or curves are additionally marked as data sources.

### 5.3 Honesty constraints binding on the writing

Non-negotiable, because the project's credibility rests on them:

- No number appears in Chapter 4 that is not regenerated from code.
- Reconstructed elastic branches are never described as measured.
- The 0.708 of §2.1 is never presented as end-to-end.
- SHAP rankings are not narrated as physical mechanisms — see §3.3.
- Negative results keep their own section rather than being distributed into
  footnotes.
- Where the bake-off says the shipped choice is not the best on some metric, the
  thesis says so.

## 6. Sequencing

Dependency-ordered. Chapters are written last so they quote final numbers.

1. σ_f change, retrain, tests green.
2. SHAP route fix, then per-family breakdown.
3. Regenerate `reports/` end to end.
4. Notebooks, against the regenerated artifacts.
5. Bibliography from the PDFs.
6. Thesis chapters, then `build.py`.

## 7. Out of scope

Inverse optimization of welding parameters. Any change to the digitized curves
themselves. Per-alloy-family *models*. Per-prediction SHAP in the dashboard, deferred
in the 2026-08-04 spec §11 and still deferred. Conversion of the thesis to DOCX or
PDF, which is a pandoc invocation once the content is settled.
