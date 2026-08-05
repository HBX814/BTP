# Derived Fracture Anchor and Per-Family SHAP — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make σ_f a derived anchor rather than a predicted one, make the bake-off score the configuration that actually ships, fix SHAP so it explains the shipped models, add a per-alloy-class SHAP breakdown, and regenerate every report artifact.

**Architecture:** Two structural couplings already exist in this pipeline — ε_f from ε_u, and K/n in closed form from the anchors. This adds a third, σ_f from σ_u, on the same evidence pattern: a constant beats every learner on the reconstituted quantity, the ratio itself is unlearnable, and the physical ordering then holds by construction. Both ratio constants move to `src/models/curve.py`, the one module both `predictor.py` and `curve_bakeoff.py` already import, so the two agree by construction instead of by coincidence.

**Tech Stack:** Python 3.10, scikit-learn, LightGBM, XGBoost, pandas, shap, pymoo, matplotlib, pytest.

## Global Constraints

- Interpreter: `C:\btp-venv\Scripts\python.exe`. Run everything from the repo root with `PYTHONPATH=.` set, e.g. `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests -q`.
- `POST_UTS_DROP_RATIO = 0.84` — median `post_uts_drop_ratio` over the 43 measured curves. Exact value, do not round differently.
- `UNIFORM_TO_FRACTURE_STRAIN_RATIO = 0.811` — existing value, unchanged, only relocated.
- Measured reference figures for σ_f on the 43 curve rows, `GroupKFold` by paper, pooled out-of-fold: direct RandomForest R² **+0.119** / MAE **102.8**; constant-ratio × measured UTS R² **+0.708** / MAE **57.8**; mean-predictor floor **−0.014**.
- R² 0.708 uses **measured** UTS. It is an upper bound and must never be recorded as an end-to-end figure. The manifest and reports say so where the number appears.
- No number in any regenerated report may be hand-edited. Everything comes from `src/evaluate/final_report.py`.
- Existing docstring style: prose explaining *why* a decision was taken, with the measurement that justified it. Match it. Do not add narration of *what* the code does.
- The full suite must be green at the end of every task that touches code.

---

### Task 1: Relocate both ratio constants to `curve.py`

`UNIFORM_TO_FRACTURE_STRAIN_RATIO` currently lives in `predictor.py`. `curve_bakeoff.py` needs it too (Task 3), but `predictor.py` imports `ANCHOR_MODELS` *from* `curve_bakeoff`, so importing the other way round is a cycle. `curve.py` is imported by both and imports neither, so it is the correct home.

**Files:**
- Modify: `src/models/curve.py` (add constants near the top, after the imports)
- Modify: `src/models/predictor.py:39-58` (replace the constant definition with an import)
- Test: `tests/models/test_curve.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces: `src.models.curve.UNIFORM_TO_FRACTURE_STRAIN_RATIO: float = 0.811` and `src.models.curve.POST_UTS_DROP_RATIO: float = 0.84`. Both remain importable as `src.models.predictor.<name>` because `predictor.py` imports them by name — `src/models/train.py:31` depends on that and must keep working untouched.

- [ ] **Step 1: Write the failing test**

Append to `tests/models/test_curve.py`:

```python
class TestStructuralRatios:
    def test_both_ratios_live_in_curve_module(self):
        from src.models.curve import (
            POST_UTS_DROP_RATIO,
            UNIFORM_TO_FRACTURE_STRAIN_RATIO,
        )

        assert UNIFORM_TO_FRACTURE_STRAIN_RATIO == 0.811
        assert POST_UTS_DROP_RATIO == 0.84

    def test_ratios_are_bounded_so_the_ordering_holds_by_construction(self):
        """Both are fractions in (0, 1]; that is what makes the couplings safe."""
        from src.models.curve import (
            POST_UTS_DROP_RATIO,
            UNIFORM_TO_FRACTURE_STRAIN_RATIO,
        )

        for ratio in (UNIFORM_TO_FRACTURE_STRAIN_RATIO, POST_UTS_DROP_RATIO):
            assert 0.0 < ratio <= 1.0

    def test_predictor_still_exposes_the_strain_ratio(self):
        """src/models/train.py imports it from predictor; that must not break."""
        from src.models.curve import UNIFORM_TO_FRACTURE_STRAIN_RATIO as canonical
        from src.models.predictor import UNIFORM_TO_FRACTURE_STRAIN_RATIO as reexported

        assert reexported is canonical
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/models/test_curve.py::TestStructuralRatios -v`
Expected: FAIL with `ImportError: cannot import name 'POST_UTS_DROP_RATIO' from 'src.models.curve'`

- [ ] **Step 3: Add the constants to `src/models/curve.py`**

Insert after the module's imports, before the first class or function definition:

```python
"""Median of ``eps_u / eps_f`` across the 43 measured curves.

Uniform and fracture strain are *not* predicted independently. Doing so violated the
required ordering ``eps_u < eps_f`` on 20 of 43 rows -- 47 percent -- because two
unconstrained regressions have nothing to tie them together; the curve then had no
necking branch at all, and NSGA-II was left repairing an inconsistency that need not
have existed.

Deriving one from the other through this ratio removes that failure by construction,
and measured under grouped CV it is also *more* accurate, not a trade:

    fracture strain   direct 0.340  ->  derived from eps_u / 0.811   0.387
    uniform strain    direct 0.318  ->  derived from eps_f x 0.811   0.338

The ratio itself is deliberately a constant. Regressing it scored worse than its own
mean under grouped CV (best model R2 = -0.337 against a -0.112 floor), so the median
is the best available estimator, and it is bounded in (0, 1] which is exactly the
constraint needed.
"""
UNIFORM_TO_FRACTURE_STRAIN_RATIO = 0.811

"""Median of ``sigma_f / sigma_u`` across the same 43 curves.

Fracture strength follows the same argument as fracture strain, and the evidence is
stronger. Measured on the 43 curve-bearing rows under GroupKFold by paper, scored on
absolute sigma_f:

    direct regression, RandomForest       R2 +0.119   MAE 102.8 MPa   5/43 rows sigma_f > sigma_u
    regressed ratio x measured UTS, RF    R2 +0.650   MAE  67.7 MPa   0/43
    this constant x measured UTS          R2 +0.708   MAE  57.8 MPa   0/43
    mean-predictor floor                  R2 -0.014   MAE 131.2 MPa

And the ratio is not learnable: against its own -0.088 mean floor, Ridge scored
-0.241, RandomForest -0.290, DecisionTree -0.499, XGBoost -0.615, LightGBM -0.884.
So the median is the best available estimator here too.

What this concedes, deliberately: the measured ratio has sd 0.180 over a 0.211-1.000
range, so a constant discards real variation in how deeply a joint softens after
necking. That variation is discarded because it is not recoverable from these
features, which the table above demonstrates rather than assumes.

One caveat that does *not* apply to the strain ratio. The existing indirect routes
scale by ``base_uts_MPa``, a known input. This one scales by ``uts_MPa``, which at
inference is itself predicted (R2 0.837), so end-to-end sigma_f error compounds UTS
error with ratio spread. The 0.708 above uses measured UTS and is an upper bound, not
an end-to-end result.
"""
POST_UTS_DROP_RATIO = 0.84
```

- [ ] **Step 4: Replace the definition in `predictor.py` with an import**

In `src/models/predictor.py`, delete lines 39–58 (the `UNIFORM_TO_FRACTURE_STRAIN_RATIO` docstring and assignment) and add both names to the existing `from src.models.curve import (...)` block at line 26, keeping alphabetical order within it:

```python
from src.models.curve import (
    POST_UTS_DROP_RATIO,
    UNIFORM_TO_FRACTURE_STRAIN_RATIO,
    CurveAnchors,
    PredictedCurve,
    analytic_curve,
    hollomon_from_anchors,
    ramberg_osgood_exponent,
)
```

- [ ] **Step 5: Run the tests**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/models/test_curve.py tests/models/test_train.py -q`
Expected: PASS. `test_train.py` exercises the `src/models/train.py:31` re-export path.

- [ ] **Step 6: Commit**

```bash
git add src/models/curve.py src/models/predictor.py tests/models/test_curve.py
git commit -m "refactor: both structural ratios live in curve.py

curve_bakeoff needs the strain ratio too, and predictor imports ANCHOR_MODELS
from curve_bakeoff, so the constant cannot live in predictor without a cycle.
curve.py is imported by both and imports neither. Adds the fracture-strength
ratio alongside it with the measurements that justify it."
```

---

### Task 2: Derive σ_f in the predictor

**Files:**
- Modify: `src/models/predictor.py:230-250` (`predict_anchors`)
- Modify: `src/models/curve_bakeoff.py:52-58` (`ANCHOR_MODELS`)
- Test: `tests/models/test_predictor.py` (create — there is no predictor test module yet)

**Interfaces:**
- Consumes: `POST_UTS_DROP_RATIO` from Task 1.
- Produces: `ANCHOR_MODELS` no longer contains the key `"fracture_MPa"`. Its remaining keys are exactly `{"yield_MPa", "uts_MPa", "uniform_strain_pct", "fracture_strain_pct"}`. `CurvePredictor.predict_anchors` returns `CurveAnchors` whose `fracture_MPa` equals `uts_MPa * POST_UTS_DROP_RATIO`.

- [ ] **Step 1: Write the failing test**

Create `tests/models/test_predictor.py`:

```python
"""The predictor's derived anchors, checked as invariants rather than fixed numbers.

Asserting exact predicted values would make these tests fail whenever the dataset
grows, which is the opposite of useful. What must hold regardless of the data is the
structural coupling and the ordering it guarantees.
"""

import pytest

from src.models.curve import POST_UTS_DROP_RATIO, UNIFORM_TO_FRACTURE_STRAIN_RATIO
from src.models.curve_bakeoff import ANCHOR_MODELS
from src.models.predictor import CurvePredictor

PARAMETERS = dict(
    alloy_family="SS304",
    current_A=150,
    voltage_V=14,
    travel_speed_mm_min=150,
    gas_flow_L_min=12,
    thickness_mm=6,
    n_passes=2,
)


@pytest.fixture(scope="module")
def predictor():
    return CurvePredictor(use_saved=False)


class TestAnchorModelRegistry:
    def test_fracture_strength_is_not_a_fitted_anchor(self):
        assert "fracture_MPa" not in ANCHOR_MODELS

    def test_the_fitted_and_derived_anchors_are_exactly_these(self):
        assert set(ANCHOR_MODELS) == {
            "yield_MPa",
            "uts_MPa",
            "uniform_strain_pct",
            "fracture_strain_pct",
        }


class TestDerivedAnchors:
    def test_no_pipeline_is_fitted_for_fracture_strength(self, predictor):
        assert "fracture_MPa" not in predictor.pipelines

    def test_fracture_strength_is_the_drop_ratio_times_ultimate(self, predictor):
        anchors = predictor.predict_anchors(predictor.build_input_row(**PARAMETERS))
        assert anchors.fracture_MPa == pytest.approx(
            anchors.uts_MPa * POST_UTS_DROP_RATIO
        )

    def test_fracture_strain_is_uniform_strain_over_its_ratio(self, predictor):
        anchors = predictor.predict_anchors(predictor.build_input_row(**PARAMETERS))
        assert anchors.fracture_strain_pct == pytest.approx(
            anchors.uniform_strain_pct / UNIFORM_TO_FRACTURE_STRAIN_RATIO
        )

    def test_the_orderings_hold_without_refinement(self, predictor):
        """Both couplings exist to make these true by construction, not by luck."""
        anchors = predictor.predict_anchors(predictor.build_input_row(**PARAMETERS))
        assert anchors.fracture_MPa < anchors.uts_MPa
        assert anchors.uniform_strain_pct < anchors.fracture_strain_pct

    def test_refinement_is_not_triggered_for_a_plain_case(self, predictor):
        """NSGA-II repaired sigma_f > sigma_u before; it should have nothing to do."""
        prediction = predictor.predict(**PARAMETERS)
        assert prediction.refinement is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/models/test_predictor.py -v`
Expected: FAIL — `test_fracture_strength_is_not_a_fitted_anchor` asserts on a key that is still present.

- [ ] **Step 3: Remove `fracture_MPa` from `ANCHOR_MODELS`**

In `src/models/curve_bakeoff.py`, delete the `"fracture_MPa": "RandomForest",` line from the dict and append to the existing block comment above it:

```python
# fracture_MPa is absent on purpose. Direct regression on it scored R2 0.119 against
# a -0.014 floor and violated sigma_f <= sigma_u on 5 of 43 rows; sigma_u x
# POST_UTS_DROP_RATIO scores 0.708 on the same rows with no violations. See that
# constant's docstring in curve.py for the full comparison.
```

- [ ] **Step 4: Derive σ_f in `predict_anchors`**

In `src/models/predictor.py`, replace the body of `predict_anchors` from the `# Derived, so ...` comment through the `return` with:

```python
        # Both derived, so eps_u < eps_f and sigma_f < sigma_u hold by construction
        # rather than by luck. See the ratio docstrings in curve.py.
        uniform_strain = values["uniform_strain_pct"]
        fracture_strain = uniform_strain / UNIFORM_TO_FRACTURE_STRAIN_RATIO
        ultimate = values["uts_MPa"]

        return CurveAnchors(
            E_GPa=float(row["E_GPa"].iloc[0]),
            yield_MPa=values["yield_MPa"],
            uts_MPa=ultimate,
            uniform_strain_pct=uniform_strain,
            fracture_MPa=ultimate * POST_UTS_DROP_RATIO,
            fracture_strain_pct=fracture_strain,
        )
```

- [ ] **Step 5: Run the tests**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/models/test_predictor.py -v`
Expected: PASS, all six.

- [ ] **Step 6: Run the full suite and fix the one stale assertion**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests -q`
Expected: exactly one failure — `tests/models/test_train.py::TestTrainAndSave::test_writes_one_artifact_per_fitted_target`, which asserts `len(fitted) >= 4`. That number encoded the old anchor count, and this task is what makes it false, so this task fixes it:

```python
    def test_writes_one_artifact_per_fitted_target(self, trained):
        manifest, directory, _ = trained
        fitted = [m for m in manifest["models"] if m["artifact"]]
        # Three: yield_MPa, uts_MPa, uniform_strain_pct. The other two anchors are
        # derived from these by a constant ratio, so they have no artifact.
        assert len(fitted) == 3
        for entry in fitted:
            assert os.path.exists(entry["artifact"])
```

`TestPredictorUsesSavedModels::test_loads_from_disk_and_matches_a_fresh_fit` keeps passing and needs no change: both the disk-loaded and freshly-fitted predictors derive σ_f from σ_u, so a stale `fracture_MPa` pipeline still sitting in `models/` is loaded but never consulted. Task 4 deletes that artifact.

Any *other* failure is unexpected — stop and diagnose rather than patching.

- [ ] **Step 7: Commit**

```bash
git add src/models/curve_bakeoff.py src/models/predictor.py tests/models/test_predictor.py
git commit -m "feat: derive fracture strength from ultimate rather than predicting it

Direct regression scored R2 0.119 against a -0.014 floor and put sigma_f above
sigma_u on 5 of 43 rows, leaving NSGA-II to repair an inconsistency that need
not exist. A constant ratio to UTS scores 0.708 on the same rows with no
violations, and the ratio itself is unlearnable -- every learner below its own
mean floor -- so the median is the best estimator available.

Second structural coupling in the pipeline, on the same evidence pattern as
eps_f from eps_u. Adds the predictor test module, which did not exist.

Leaves one test_train failure: the saved models on disk still hold a fitted
fracture_MPa. Retraining in a later commit clears it."
```

---

### Task 3: Make the bake-off score the configuration that ships

Two divergences, both making the reported end-to-end number describe something other than the shipped pipeline.

`curve_bakeoff._anchors_for_row` iterates every key of `ANCHOR_MODELS`, so it fits and uses a **Ridge model for `fracture_strain_pct`** — while `predictor.py:129` and `train.py:88` both explicitly skip that target and derive it. The 14.4 % end-to-end median RMSE in `reports/final_report.md` was therefore measured on a configuration that does not ship. Task 2 introduces the same divergence for σ_f. This task closes both.

**Files:**
- Modify: `src/models/curve_bakeoff.py:118-130` (`_anchors_for_row`), `:173-176` (the `predicted` dict comprehension)
- Test: `tests/models/test_curve_bakeoff.py` (create)

**Interfaces:**
- Consumes: `POST_UTS_DROP_RATIO`, `UNIFORM_TO_FRACTURE_STRAIN_RATIO` from Task 1; the trimmed `ANCHOR_MODELS` from Task 2.
- Produces: `src.models.curve_bakeoff.FITTED_ANCHORS: tuple[str, ...]` — the anchor targets the bake-off actually fits, `("yield_MPa", "uts_MPa", "uniform_strain_pct")`. `_anchors_for_row(row, predicted, index)` keeps its signature and returns `CurveAnchors` with σ_f and ε_f derived.

- [ ] **Step 1: Write the failing test**

Create `tests/models/test_curve_bakeoff.py`:

```python
"""The bake-off must score the pipeline that ships, not a variant of it.

Before this, ANCHOR_MODELS was iterated wholesale, so the bake-off fitted a Ridge
model for fracture_strain_pct while the predictor derived it -- meaning the reported
end-to-end curve error described a configuration no user could get.
"""

import numpy as np
import pandas as pd
import pytest

from src.models.curve import POST_UTS_DROP_RATIO, UNIFORM_TO_FRACTURE_STRAIN_RATIO
from src.models.curve_bakeoff import (
    ANCHOR_MODELS,
    FITTED_ANCHORS,
    _anchors_for_row,
)


class TestFittedAnchors:
    def test_only_the_three_regressed_anchors_are_fitted(self):
        assert FITTED_ANCHORS == ("yield_MPa", "uts_MPa", "uniform_strain_pct")

    def test_derived_anchors_are_declared_but_not_fitted(self):
        """Both appear in ANCHOR_MODELS only where it documents the full anchor set."""
        assert "fracture_strain_pct" in ANCHOR_MODELS
        assert "fracture_strain_pct" not in FITTED_ANCHORS
        assert "fracture_MPa" not in FITTED_ANCHORS


class TestAnchorsForRow:
    @staticmethod
    def _row():
        return pd.Series({"E_GPa": 200.0, "uts_MPa": 600.0})

    @staticmethod
    def _predicted(**overrides):
        base = {
            "yield_MPa": np.array([400.0]),
            "uts_MPa": np.array([620.0]),
            "uniform_strain_pct": np.array([8.0]),
        }
        base.update(overrides)
        return base

    def test_derives_both_dependent_anchors_from_the_predicted_ones(self):
        anchors = _anchors_for_row(self._row(), self._predicted(), 0)
        assert anchors.uts_MPa == pytest.approx(620.0)
        assert anchors.fracture_MPa == pytest.approx(620.0 * POST_UTS_DROP_RATIO)
        assert anchors.fracture_strain_pct == pytest.approx(
            8.0 / UNIFORM_TO_FRACTURE_STRAIN_RATIO
        )

    def test_orderings_hold_for_the_derived_anchors(self):
        anchors = _anchors_for_row(self._row(), self._predicted(), 0)
        assert anchors.fracture_MPa < anchors.uts_MPa
        assert anchors.uniform_strain_pct < anchors.fracture_strain_pct

    def test_a_non_finite_prediction_falls_back_without_breaking_the_coupling(self):
        """If UTS prediction fails, sigma_f must still track whatever UTS is used."""
        anchors = _anchors_for_row(
            self._row(), self._predicted(uts_MPa=np.array([np.nan])), 0
        )
        assert anchors.uts_MPa == pytest.approx(600.0)
        assert anchors.fracture_MPa == pytest.approx(600.0 * POST_UTS_DROP_RATIO)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/models/test_curve_bakeoff.py -v`
Expected: FAIL with `ImportError: cannot import name 'FITTED_ANCHORS' from 'src.models.curve_bakeoff'`

- [ ] **Step 3: Add `FITTED_ANCHORS` and rewrite `_anchors_for_row`**

In `src/models/curve_bakeoff.py`, immediately after the `ANCHOR_MODELS` dict:

```python
# The subset of ANCHOR_MODELS that is actually regressed. ANCHOR_MODELS still lists
# fracture_strain_pct because it documents the complete anchor set and the manifest
# reports it, but predictor.py and train.py both skip it and derive it instead.
# Iterating the dict wholesale here meant the bake-off fitted a Ridge model for it
# and scored a pipeline no user could get, which is how the previously reported
# end-to-end error came to describe an unshipped configuration.
FITTED_ANCHORS = ("yield_MPa", "uts_MPa", "uniform_strain_pct")
```

Add both ratio constants to the existing `from src.models.curve import (...)` block, then replace `_anchors_for_row` entirely:

```python
def _anchors_for_row(row: pd.Series, predicted: dict, index: int) -> CurveAnchors:
    """Assemble one row's anchors exactly as the shipped predictor would.

    Only the three regressed anchors are read from ``predicted``; sigma_f and eps_f
    are derived from them, matching ``CurvePredictor.predict_anchors``. The fallbacks
    cover a fold in which a target had too few training rows to fit.
    """

    def value(name, fallback):
        candidate = predicted[name][index]
        return float(candidate) if np.isfinite(candidate) else float(fallback)

    ultimate = value("uts_MPa", row["uts_MPa"])
    uniform_strain = value("uniform_strain_pct", 5.0)

    return CurveAnchors(
        E_GPa=float(row["E_GPa"]),
        yield_MPa=value("yield_MPa", 0.6 * row["uts_MPa"]),
        uts_MPa=ultimate,
        uniform_strain_pct=uniform_strain,
        fracture_MPa=ultimate * POST_UTS_DROP_RATIO,
        fracture_strain_pct=uniform_strain / UNIFORM_TO_FRACTURE_STRAIN_RATIO,
    )
```

- [ ] **Step 4: Fit only the regressed anchors**

In `run_bakeoff`, change the `predicted` dict comprehension so it iterates `FITTED_ANCHORS`:

```python
        predicted = {
            target: _predict_anchor(
                scalar_train, test_rows, target, ANCHOR_MODELS[target]
            )
            for target in FITTED_ANCHORS
        }
```

- [ ] **Step 5: Run the tests**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/models/test_curve_bakeoff.py -v`
Expected: PASS, all five.

- [ ] **Step 6: Confirm the bake-off still runs end to end**

Run:
```bash
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -c "
import warnings; warnings.filterwarnings('ignore')
from src.features.targets import build_modeling_table
from src.models.curve_bakeoff import run_bakeoff, summarize_bakeoff
frame = build_modeling_table(output_path=None)
print(summarize_bakeoff(run_bakeoff(frame, output_path=None)).to_string(index=False))
"
```
Expected: three track rows with finite `median_rmse_pct`. Record the numbers in the commit message — this is the first honest end-to-end figure for the shipped configuration, and it may be better *or worse* than the previously reported 14.36 %. Report whichever it is.

- [ ] **Step 7: Commit**

```bash
git add src/models/curve_bakeoff.py tests/models/test_curve_bakeoff.py
git commit -m "fix: the bake-off now scores the pipeline that actually ships

Two divergences. ANCHOR_MODELS was iterated wholesale, so the bake-off fitted a
Ridge model for fracture_strain_pct while predictor.py and train.py both skip it
and derive it -- the reported end-to-end curve error described a configuration
no user could obtain. Deriving sigma_f in the previous commit would have added a
second one.

FITTED_ANCHORS now names the three regressed anchors explicitly, and
_anchors_for_row derives the other two the same way the predictor does."
```

---

### Task 4: Manifest, score registry, retrain

**Files:**
- Modify: `src/models/train.py:57-62` (`CROSS_VALIDATED_R2`), `:80-102` (the derived-entry branch), `:143-155` (manifest assembly)
- Modify: `tests/models/test_train.py:32-37`, `:125`
- Test: `tests/models/test_train.py`

**Interfaces:**
- Consumes: `POST_UTS_DROP_RATIO` from Task 1; trimmed `ANCHOR_MODELS` from Task 2.
- Produces: a manifest with **two** entries whose `route == "derived"` (`fracture_strain_pct`, `fracture_MPa`), each carrying `derivation`, `cv_r2` and `note`; and a top-level `post_uts_drop_ratio` key alongside the existing `uniform_to_fracture_strain_ratio`.

- [ ] **Step 1: Update the two existing tests and add new ones**

In `tests/models/test_train.py`, replace `test_records_the_derived_target_rather_than_omitting_it` with:

```python
    def test_records_both_derived_targets_rather_than_omitting_them(self, trained):
        manifest, _, _ = trained
        derived = {m["target"]: m for m in manifest["models"] if m["route"] == "derived"}
        assert set(derived) == {"fracture_strain_pct", "fracture_MPa"}
        for entry in derived.values():
            assert entry["artifact"] is None
            assert entry["derivation"]
        assert "uniform_strain_pct" in derived["fracture_strain_pct"]["derivation"]
        assert "uts_MPa" in derived["fracture_MPa"]["derivation"]

    def test_manifest_records_both_structural_ratios(self, trained):
        """A reader must be able to reproduce a derived anchor from the manifest."""
        manifest, _, _ = trained
        assert manifest["uniform_to_fracture_strain_ratio"] == 0.811
        assert manifest["post_uts_drop_ratio"] == 0.84

    def test_the_fracture_strength_entry_states_its_upper_bound_caveat(self, trained):
        """0.708 uses measured UTS; the manifest must not imply it is end-to-end."""
        manifest, _, _ = trained
        entry = next(
            m for m in manifest["models"] if m["target"] == "fracture_MPa"
        )
        assert "measured" in entry["note"]
```

Also at line 125, drop `"fracture_MPa"` from the compared-keys list and add a coupling check below the loop:

```python
        for key in ["yield_MPa", "uts_MPa", "uniform_strain_pct"]:
            assert from_disk[key] == pytest.approx(fresh[key])
        # Derived, so equality follows from uts_MPa matching rather than from a
        # separately persisted model.
        assert from_disk["fracture_MPa"] == pytest.approx(fresh["fracture_MPa"])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/models/test_train.py -v`
Expected: FAIL — `set(derived) == {...}` sees only `{"fracture_strain_pct"}`, and `manifest["post_uts_drop_ratio"]` raises `KeyError`.

- [ ] **Step 3: Update `CROSS_VALIDATED_R2`**

Replace the dict in `src/models/train.py`:

```python
# Scores measured by the Stage-1 grouped cross-validation, recorded here so the
# manifest states each model's accuracy without having to rerun the whole comparison.
# fracture_MPa is absent because it is no longer fitted; its derived score is recorded
# on the manifest entry itself, together with the caveat that it uses measured UTS.
CROSS_VALIDATED_R2 = {
    "yield_MPa": 0.934,
    "uts_MPa": 0.837,
    "uniform_strain_pct": 0.359,
}
```

- [ ] **Step 4: Generalize the derived-entry branch**

In `train_and_save`, replace the `if target == "fracture_strain_pct":` branch with a table-driven one covering both derived targets. Place this constant above `train_and_save`:

```python
# Anchors computed from other anchors rather than fitted. Recorded in the manifest
# anyway: a reader who found only three models where the curve needs five anchors
# would reasonably assume two were forgotten.
DERIVED_ANCHORS = {
    "fracture_strain_pct": {
        "derivation": f"uniform_strain_pct / {UNIFORM_TO_FRACTURE_STRAIN_RATIO}",
        "cv_r2": 0.387,
        "note": (
            "predicting this independently violated eps_u < eps_f on 47 % of rows; "
            "deriving it is both consistent and more accurate"
        ),
    },
    "fracture_MPa": {
        "derivation": f"uts_MPa x {POST_UTS_DROP_RATIO}",
        "cv_r2": 0.708,
        "note": (
            "direct regression scored 0.119 against a -0.014 floor and put sigma_f "
            "above sigma_u on 5 of 43 rows. The 0.708 here is scored against "
            "measured UTS, so it is an upper bound, not an end-to-end figure: at "
            "inference the scale is predicted UTS"
        ),
    },
}
```

Import `POST_UTS_DROP_RATIO` alongside the existing `UNIFORM_TO_FRACTURE_STRAIN_RATIO` import at line 31.

Then split the loop in two, so fitting and deriving stop sharing a body with a `continue` in the middle. `fracture_MPa` is no longer a key of `ANCHOR_MODELS`, so a single loop over that dict would silently omit it — and `FITTED_ANCHORS` from Task 3 already names exactly the targets that need a model. Replace the single `for target, model_name in ANCHOR_MODELS.items():` loop with:

```python
    entries = []
    for target in FITTED_ANCHORS:
        model_name = ANCHOR_MODELS[target]
        ...  # the existing fitting body, unchanged, minus the derived branch

    entries.extend(
        {"target": target, "learner": None, "route": "derived",
         "artifact": None, **detail}
        for target, detail in DERIVED_ANCHORS.items()
    )
```

Delete the old `if target == "fracture_strain_pct":` branch entirely — `DERIVED_ANCHORS` replaces it, and `FITTED_ANCHORS` excludes it, so nothing reaches it any more. Import `FITTED_ANCHORS` from `src.models.curve_bakeoff` beside the existing `ANCHOR_MODELS` import.

Manifest entry order changes as a result: the three fitted models now precede the two derived ones. `test_manifest_names_the_learner_and_route_per_target` iterates without assuming order, so this is safe — but check any other test that indexes `manifest["models"]` positionally before assuming the same.

- [ ] **Step 5: Record both ratios on the manifest**

In the `manifest` dict, beside the existing ratio key:

```python
        "uniform_to_fracture_strain_ratio": UNIFORM_TO_FRACTURE_STRAIN_RATIO,
        "post_uts_drop_ratio": POST_UTS_DROP_RATIO,
```

and extend `analytic_components` with:

```python
            "derived_anchors": (
                "sigma_f = sigma_u x 0.84 and eps_f = eps_u / 0.811, both constant "
                "ratios measured over the 43 curves; each beat regression and makes "
                "its ordering constraint hold by construction"
            ),
```

- [ ] **Step 6: Run the tests**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/models/test_train.py -v`
Expected: PASS. `TestSavedModelsMatchFreshlyFitted` still compares against `models/` on disk and will fail until Step 7 retrains.

- [ ] **Step 7: Retrain and inspect**

```bash
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m src.models.train
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m src.models.train --report
```
Expected: three `.joblib` artifacts saved (`yield_MPa`, `uts_MPa`, `uniform_strain_pct`). The report lists both derived rows with `route = derived` and no artifact.

`models/fracture_MPa.joblib` is now stale. It is **tracked** in git (`git ls-files models/` confirms), so remove it with `git rm models/fracture_MPa.joblib` — that deletes the file and stages the deletion in one step. Leaving it would mean `load_saved_models` keeps loading a model the predictor never consults.

- [ ] **Step 8: Run the full suite**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests -q`
Expected: fully green. Anything still red must be diagnosed, not skipped.

- [ ] **Step 9: Commit**

```bash
git add src/models/train.py tests/models/test_train.py models/
git commit -m "feat: manifest records both derived anchors and both ratios

Two anchors are now computed rather than fitted, so the manifest has to say so:
a reader finding three models where the curve needs five would reasonably think
two were forgotten. Each derived entry carries its derivation, its score, and
why it is derived.

The fracture-strength entry states the caveat explicitly -- 0.708 is scored
against measured UTS, and at inference the scale is predicted UTS, so it is an
upper bound and not an end-to-end number."
```

---

### Task 5: SHAP explains the shipped model

`shap_figure()` calls `fit_final_model(frame, target, model_name)`, which fits the model for `target` **directly**. For `uts_MPa` and `yield_MPa` the shipped model is the **indirect** one, fitted on `joint_efficiency_uts` / `joint_efficiency_yield`. So the current figures explain models absent from the pipeline, three lines below a table reading `route = indirect`.

**Files:**
- Modify: `src/evaluate/final_report.py:43-87` (`shap_figure`), `:170-174` (the caller)
- Test: `tests/evaluate/test_shap.py` (create)

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces: `src.evaluate.shap_analysis.shipped_fit_target(target: str) -> str` returning the ratio target for a target with an indirect route and `target` otherwise; and `shap_values_for(frame: pd.DataFrame, target: str, model_name: str) -> tuple[np.ndarray, list[str], pd.DataFrame]` returning `(values, feature_names, rows_used)` where `values.shape == (len(rows_used), len(feature_names))`. Both live in a new module `src/evaluate/shap_analysis.py`; `final_report.py` imports from it. Task 6 builds on both.

- [ ] **Step 1: Write the failing test**

Create `tests/evaluate/test_shap.py`:

```python
"""SHAP must explain the model that ships, not a same-named alternative."""

import numpy as np
import pytest

from src.evaluate.shap_analysis import shap_values_for, shipped_fit_target


class TestShippedFitTarget:
    def test_an_indirect_target_resolves_to_its_ratio(self):
        assert shipped_fit_target("uts_MPa") == "joint_efficiency_uts"
        assert shipped_fit_target("yield_MPa") == "joint_efficiency_yield"

    def test_a_direct_target_resolves_to_itself(self):
        assert shipped_fit_target("uniform_strain_pct") == "uniform_strain_pct"

    def test_every_indirect_route_resolves_away_from_its_absolute_target(self):
        from src.models.scalar import INDIRECT_ROUTES

        for target in INDIRECT_ROUTES:
            assert shipped_fit_target(target) != target


@pytest.fixture(scope="module")
def frame():
    from src.features.targets import build_modeling_table

    return build_modeling_table(output_path=None)


class TestShapValuesFor:
    def test_returns_one_attribution_per_row_and_feature(self, frame):
        values, names, rows = shap_values_for(
            frame, "joint_efficiency_uts", "LightGBM"
        )
        assert values.shape == (len(rows), len(names))
        assert len(rows) > 20

    def test_feature_names_are_stripped_of_transformer_prefixes(self, frame):
        _, names, _ = shap_values_for(frame, "joint_efficiency_uts", "LightGBM")
        assert not any("__" in name for name in names)
        assert "E_GPa" in names

    def test_rows_carry_alloy_family_for_downstream_grouping(self, frame):
        _, _, rows = shap_values_for(frame, "joint_efficiency_uts", "LightGBM")
        assert "alloy_family" in rows.columns
        assert rows["alloy_family"].notna().all()

    def test_attributions_are_finite(self, frame):
        values, _, _ = shap_values_for(frame, "joint_efficiency_uts", "LightGBM")
        assert np.isfinite(values).all()


class TestShapFigureExplainsTheShippedModel:
    """Pins the defect this module exists to fix.

    Without this, reverting shap_figure to fit `target` instead of its resolved
    fitted target leaves the whole suite green -- the figure would silently go back
    to attributing a model absent from the pipeline.
    """

    def test_an_indirect_target_is_reported_as_its_ratio_target(self, frame, tmp_path):
        from src.evaluate.final_report import shap_figure

        note = shap_figure(
            frame, "uts_MPa", "LightGBM", str(tmp_path / "shap.png")
        )
        assert "joint_efficiency_uts" in note
        assert "uts_MPa`" not in note

    def test_the_figure_is_written(self, frame, tmp_path):
        from src.evaluate.final_report import shap_figure

        path = tmp_path / "shap.png"
        shap_figure(frame, "uts_MPa", "LightGBM", str(path))
        assert path.exists() and path.stat().st_size > 0

    def test_a_direct_target_is_reported_under_its_own_name(self, frame, tmp_path):
        from src.evaluate.final_report import shap_figure

        note = shap_figure(
            frame, "uniform_strain_pct", "RandomForest", str(tmp_path / "s.png")
        )
        assert "uniform_strain_pct" in note

    def test_a_real_failure_is_not_swallowed_into_a_skip_note(self, frame, tmp_path):
        """A silently skipped figure in a thesis is worse than a crash."""
        import pytest

        from src.evaluate.final_report import shap_figure

        with pytest.raises(Exception):
            shap_figure(
                frame, "joint_efficiency_uts", "NoSuchModel", str(tmp_path / "s.png")
            )
```

`test_an_indirect_target_is_reported_as_its_ratio_target` asserts on `"uts_MPa`" ` with a trailing backtick so it does not match the `joint_efficiency_uts` substring.

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/evaluate/test_shap.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.evaluate.shap_analysis'`

- [ ] **Step 3: Create `src/evaluate/shap_analysis.py`**

```python
"""SHAP attributions for the models the pipeline actually ships.

Written as its own module because the previous inline version explained the wrong
models. ``final_report.shap_figure`` fitted each target directly, but ``uts_MPa`` and
``yield_MPa`` ship through their indirect ratio routes -- so the published figures
attributed models absent from the pipeline, three lines below a table reading
``route = indirect``. Resolving the fitted target is now a named, tested function
rather than an assumption buried in a plotting call.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.scalar import INDIRECT_ROUTES, fit_final_model


def shipped_fit_target(target: str) -> str:
    """The quantity the shipped model for ``target`` is actually fitted on."""
    if target in INDIRECT_ROUTES:
        ratio_target, _ = INDIRECT_ROUTES[target]
        return ratio_target
    return target


def shap_values_for(
    frame: pd.DataFrame, target: str, model_name: str
) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Tree SHAP for one target, plus the feature names and the rows explained.

    ``target`` is taken as the quantity to fit, not as an absolute property to be
    resolved -- callers pass the output of ``shipped_fit_target`` so that the figure
    caption and the attributions cannot disagree.

    Tree SHAP runs on the transformed matrix because the ``ColumnTransformer`` output
    is what the estimator sees. The rows are returned alongside so a caller can
    partition the attributions by alloy class without re-deriving the row set.
    """
    import shap

    usable = frame[frame[target].notna()].copy()
    pipeline = fit_final_model(frame, target, model_name)

    preprocessor = pipeline.named_steps["prep"]
    estimator = pipeline.named_steps["model"]
    if hasattr(estimator, "regressor_"):
        estimator = estimator.regressor_

    matrix = preprocessor.transform(usable)
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()

    try:
        names = [n.split("__")[-1] for n in preprocessor.get_feature_names_out()]
    except Exception:
        names = [f"f{i}" for i in range(matrix.shape[1])]

    explainer = shap.TreeExplainer(estimator)
    values = np.asarray(explainer.shap_values(matrix, check_additivity=False))
    return values, names, usable
```

- [ ] **Step 4: Run the tests**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/evaluate/test_shap.py -v`
Expected: PASS, all seven.

- [ ] **Step 5: Rewrite `shap_figure` to use it**

Replace `shap_figure` in `src/evaluate/final_report.py` with:

```python
def shap_figure(frame: pd.DataFrame, target: str, model_name: str, path: str) -> str:
    """Global SHAP importance for the model the pipeline ships for ``target``."""
    fit_target = shipped_fit_target(target)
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
```

Add `from src.evaluate.shap_analysis import shap_values_for, shipped_fit_target` to the imports.

**No `try/except` around `shap_values_for`.** The pre-fix code caught only the `shap.TreeExplainer` call; wrapping the whole helper would newly swallow model-fitting and transform failures and render them into the thesis report as `skipped: ValueError` — visually indistinguishable from the intentional too-few-rows skip. §5.3 of the spec forbids exactly that. A genuine failure must crash `generate_report()` loudly. Only the row-count guard produces a "skipped" note, and it says why.

If `shap.TreeExplainer` needs guarding for a non-tree estimator later, guard that one call inside `shap_analysis.shap_values_for` and re-raise anything else — do not widen the net here.

- [ ] **Step 6: Change the caller to name the fitted targets**

The old caller looped over `["uts_MPa", "yield_MPa", "joint_efficiency_uts"]`. Once `uts_MPa` resolves to `joint_efficiency_uts`, two of those three become the same figure. Replace with the three targets the pipeline fits after Tasks 2–4:

```python
    shap_notes = {}
    for target, model_name in [
        ("joint_efficiency_uts", "LightGBM"),
        ("joint_efficiency_yield", "LightGBM"),
        ("uniform_strain_pct", "RandomForest"),
    ]:
        path = f"{FIGURE_DIR}/shap_{target}.png"
        shap_notes[target] = shap_figure(frame, target, model_name, path)
```

Update the figure list in the report body text to match these three filenames.

- [ ] **Step 7: Run the suite**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests -q`
Expected: green.

- [ ] **Step 8: Commit**

```bash
git add src/evaluate/shap_analysis.py src/evaluate/final_report.py tests/evaluate/test_shap.py
git commit -m "fix: SHAP now explains the models the pipeline actually ships

shap_figure fitted each target directly, but uts_MPa and yield_MPa ship through
their indirect ratio routes -- so the published figures attributed models absent
from the pipeline, three lines below a table reading route = indirect.

Resolving the fitted target is now a named, tested function, and the figure
caption states which quantity was fitted so the two cannot disagree. The target
list becomes the three models that are fitted, dropping a duplicate that the fix
would otherwise have produced."
```

---

### Task 6: Per-alloy-class SHAP breakdown

Completes the promise in `2026-07-03-tig-weld-ml-design.md` §4.1 and `2026-08-04-curve-prediction-design.md` §6.

**Files:**
- Modify: `src/evaluate/shap_analysis.py` (add the class map and the breakdown function)
- Modify: `src/evaluate/final_report.py` (call it, write the CSV, add a report section)
- Test: `tests/evaluate/test_shap.py`

**Interfaces:**
- Consumes: `shap_values_for`, `shipped_fit_target` from Task 5.
- Produces: `ALLOY_CLASSES: dict[str, str]` mapping alloy family → class; `alloy_class(family: str) -> str` returning `"other"` for anything unmapped; `shap_by_alloy_class(frame, target, model_name, min_rows=10) -> pd.DataFrame` with columns `["target", "alloy_class", "feature", "mean_abs_shap", "n_rows"]`; `shap_by_class_figure(breakdown, target, path, top_n=8) -> None`.

- [ ] **Step 1: Write the failing test**

Append to `tests/evaluate/test_shap.py`:

```python
class TestAlloyClass:
    def test_maps_the_austenitic_grades_together(self):
        from src.evaluate.shap_analysis import alloy_class

        for family in ["SS304H", "SS304", "SS316", "Super304HCu"]:
            assert alloy_class(family) == "austenitic_stainless"

    def test_every_dissimilar_family_maps_to_one_class(self):
        from src.evaluate.shap_analysis import alloy_class

        for family in [
            "P92_SS304L_dissimilar",
            "Al5083_Al7075_dissimilar",
            "HEA_CoCrFeMnNi_SS304_dissimilar",
        ]:
            assert alloy_class(family) == "dissimilar"

    def test_unmapped_and_missing_families_fall_into_other(self):
        from src.evaluate.shap_analysis import alloy_class

        assert alloy_class("SomeNewAlloy") == "other"
        assert alloy_class(None) == "other"

    def test_the_map_covers_every_family_in_the_dataset(self, frame):
        """A new alloy must not silently vanish into 'other' unnoticed."""
        from src.evaluate.shap_analysis import ALLOY_CLASSES

        families = set(frame["alloy_family"].dropna().unique())
        unmapped = sorted(families - set(ALLOY_CLASSES))
        assert not unmapped, f"unmapped alloy families: {unmapped}"


class TestShapByAlloyClass:
    # classmethod, not an instance method: pytest deprecates instance-method
    # fixtures at class scope and the warning would leave test output non-pristine.
    @pytest.fixture(scope="class")
    @classmethod
    def breakdown(cls, frame):
        from src.evaluate.shap_analysis import shap_by_alloy_class

        return shap_by_alloy_class(frame, "joint_efficiency_uts", "LightGBM")

    def test_has_the_declared_columns(self, breakdown):
        assert list(breakdown.columns) == [
            "target", "alloy_class", "feature", "mean_abs_shap", "n_rows",
        ]

    def test_thin_classes_are_pooled_into_other_not_dropped(self, breakdown, frame):
        """Every row must be accounted for; pooling is not discarding."""
        per_class = breakdown.groupby("alloy_class")["n_rows"].first()
        assert per_class.sum() == int(frame["joint_efficiency_uts"].notna().sum())

    def test_no_class_panel_falls_below_the_row_threshold(self, breakdown):
        thin = breakdown[breakdown["alloy_class"] != "other"]
        assert (thin["n_rows"] >= 10).all()

    def test_the_expected_classes_clear_the_threshold(self, breakdown):
        classes = set(breakdown["alloy_class"])
        assert {"austenitic_stainless", "dissimilar", "aluminium",
                "duplex_stainless"} <= classes

    def test_importances_are_non_negative(self, breakdown):
        assert (breakdown["mean_abs_shap"] >= 0).all()

    def test_writes_a_figure(self, breakdown, tmp_path):
        from src.evaluate.shap_analysis import shap_by_class_figure

        path = tmp_path / "shap_by_family.png"
        shap_by_class_figure(breakdown, "joint_efficiency_uts", str(path))
        assert path.exists() and path.stat().st_size > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/evaluate/test_shap.py -k "AlloyClass or ByAlloyClass" -v`
Expected: FAIL with `ImportError: cannot import name 'alloy_class'`

- [ ] **Step 3: Add the class map and lookup**

Append to `src/evaluate/shap_analysis.py`:

```python
"""Alloy families grouped into classes for the per-class SHAP breakdown.

25 families carry a UTS across 205 rows and 11 of them have fewer than five such
rows, so per-family attributions would be noise. The 2026-07-03 spec already ruled
out per-family *models* on the same sample-size grounds; this is the reporting
analogue of that decision.

Row counts on rows carrying uts_MPa, summing to 205: austenitic_stainless 80,
dissimilar 49, aluminium 26, duplex_stainless 24, and 26 rows across the
ferritic/low-alloy, nickel, maraging and titanium families -- none of which clears
the threshold on its own, so all four pool into 'other'.
"""
ALLOY_CLASSES = {
    "SS304H": "austenitic_stainless",
    "SS304": "austenitic_stainless",
    "SS316": "austenitic_stainless",
    "Super304HCu": "austenitic_stainless",
    "duplex_2205": "duplex_stainless",
    "Al6061": "aluminium",
    "Al5083": "aluminium",
    "Al6082": "aluminium",
    "Al2219": "aluminium",
    "Armour500": "ferritic_low_alloy",
    "SA516Gr70": "ferritic_low_alloy",
    "AISI_4130": "ferritic_low_alloy",
    "Inconel600": "nickel",
    "Inconel625": "nickel",
    "Inconel690": "nickel",
    "Inconel718": "nickel",
    "maraging_18Ni300": "maraging",
    "Ti6Al4V": "titanium",
    "Al5083_Al7075_dissimilar": "dissimilar",
    "HEA_CoCrFeMnNi_SS304_dissimilar": "dissimilar",
    "Monel400_SS316L_dissimilar": "dissimilar",
    "P91_P22_dissimilar": "dissimilar",
    "P92_Inconel617_dissimilar": "dissimilar",
    "P92_SS304L_dissimilar": "dissimilar",
    "SDSS2507_SS316L_dissimilar": "dissimilar",
    "SS304L_409M_dissimilar": "dissimilar",
    "SS304_AISI1018_dissimilar": "dissimilar",
}


def alloy_class(family) -> str:
    """Class for one alloy family; ``'other'`` for anything unmapped or missing."""
    if not isinstance(family, str):
        return "other"
    if family in ALLOY_CLASSES:
        return ALLOY_CLASSES[family]
    return "dissimilar" if family.endswith("_dissimilar") else "other"
```

- [ ] **Step 4: Add the breakdown and the figure**

Append:

```python
def shap_by_alloy_class(
    frame: pd.DataFrame, target: str, model_name: str, min_rows: int = 10
) -> pd.DataFrame:
    """Mean |SHAP| per feature, within each alloy class.

    A partition of one model's attributions, not a set of per-class models -- with
    27 families over 227 rows, fitting per class is exactly what the sample size
    forbids. Classes below ``min_rows`` pool into 'other' rather than being dropped,
    so every explained row stays accounted for.

    This is also the response to a reading hazard in the global figures: ``E_GPa``
    tops every ranking, but it is looked up from alloy family and then temperature-
    corrected, so it encodes alloy identity rather than stiffness driving strength.
    Within one class it varies only with temperature, which is what makes these
    class-conditional attributions worth reading.
    """
    values, names, rows = shap_values_for(frame, target, model_name)
    classes = rows["alloy_family"].map(alloy_class)

    counts = classes.value_counts()
    keep = set(counts[counts >= min_rows].index)
    classes = classes.where(classes.isin(keep), "other")

    records = []
    for label in sorted(classes.unique()):
        # Positional mask: rows of ``values`` align with ``rows`` in order, and
        # ``classes`` was derived from ``rows``, so a positional boolean indexes both.
        mask = (classes == label).to_numpy()
        importance = np.abs(values[mask]).mean(axis=0)
        for name, score in zip(names, importance):
            records.append(
                {
                    "target": target,
                    "alloy_class": label,
                    "feature": name,
                    "mean_abs_shap": float(score),
                    "n_rows": int(mask.sum()),
                }
            )
    return pd.DataFrame(records)


def shap_by_class_figure(
    breakdown: pd.DataFrame, target: str, path: str, top_n: int = 8
) -> None:
    """Grouped bars: the globally strongest features, split by alloy class."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ranked = (
        breakdown.groupby("feature")["mean_abs_shap"].mean()
        .sort_values(ascending=False).head(top_n).index.tolist()
    )
    classes = sorted(breakdown["alloy_class"].unique())
    positions = np.arange(len(ranked))
    width = 0.8 / max(len(classes), 1)

    figure, axis = plt.subplots(figsize=(10, 6))
    for offset, label in enumerate(classes):
        subset = breakdown[breakdown["alloy_class"] == label].set_index("feature")
        heights = [float(subset["mean_abs_shap"].get(f, 0.0)) for f in ranked]
        n_rows = int(subset["n_rows"].iloc[0]) if len(subset) else 0
        axis.barh(
            positions + offset * width, heights, height=width,
            label=f"{label} (n={n_rows})",
        )

    axis.set_yticks(positions + width * (len(classes) - 1) / 2)
    axis.set_yticklabels(ranked)
    axis.set_xlabel("mean |SHAP value| within class")
    axis.set_title(f"Feature importance by alloy class — {target}")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(figure)
```

- [ ] **Step 5: Run the tests**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/evaluate/test_shap.py -v`
Expected: PASS. If `test_the_map_covers_every_family_in_the_dataset` reports unmapped families, add them to `ALLOY_CLASSES` — do not weaken the test.

Expect a *different* number of panels per target, which is the threshold working rather than a bug. Measured class counts on rows carrying each target:

| target | n | classes clearing 10 rows | pooled into `other` |
|---|---:|---|---:|
| `joint_efficiency_uts` | 205 | austenitic 80, dissimilar 49, aluminium 26, duplex 24 | 26 |
| `joint_efficiency_yield` | 76 | dissimilar 36, austenitic 14, aluminium 13 | 13 |
| `uniform_strain_pct` | 43 | dissimilar 19, aluminium 17 | 7 |

`uniform_strain_pct` yielding only two panels is correct: it rests on 43 curve-bearing rows, and a panel built from four rows would be noise presented as a finding.

- [ ] **Step 6: Wire into the report**

In `generate_report`, after the global SHAP loop:

```python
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
```

Add a report subsection under the SHAP section:

```python
### Feature importance by alloy class

Mean |SHAP| within each class, from the same fitted models — a partition of their
attributions, not per-class models, which 227 rows over 27 families cannot support.
Classes below 10 rows pool into `other` rather than being dropped.

Read with one caveat. `E_GPa` tops every global ranking, but it is looked up from
alloy family and temperature-corrected, so it encodes *which alloy at what
temperature* rather than stiffness driving strength. Within a class it varies only
with temperature, which is what makes the class-conditional view informative.

Full values: `shap_by_family.csv`. Figures: `figures/shap_by_family_*.png`.
```

Import both new functions at the top of `final_report.py`.

- [ ] **Step 7: Run the suite**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests -q`
Expected: green.

- [ ] **Step 8: Commit**

```bash
git add src/evaluate/shap_analysis.py src/evaluate/final_report.py tests/evaluate/test_shap.py
git commit -m "feat: per-alloy-class SHAP breakdown

Closes the per-alloy-family SHAP promised in the July spec and restated in the
August one. Families are grouped into classes because 11 of 25 have under five
rows carrying a UTS; thin classes pool into 'other' rather than being dropped,
so every explained row stays accounted for. A test asserts the map covers every
family present, so a new alloy cannot vanish into 'other' unnoticed.

The report states what the figures do not mean: E_GPa tops every ranking, but it
is looked up from alloy family and temperature-corrected, so it encodes alloy
identity, not stiffness driving strength."
```

---

### Task 7: Regenerate every artifact

**Files:**
- Modify: `reports/final_report.md`, `reports/curve_bakeoff.csv`, `reports/scalar_model_comparison.csv`, `reports/shap_by_family.csv`, `reports/figures/*` (all generated)
- Modify: `README.md:59-66` (results table), `:73-85` (learned-vs-physics section)

**Interfaces:**
- Consumes: everything from Tasks 1–6.
- Produces: no new code interfaces. This task only regenerates outputs and reconciles prose that quotes them.

- [ ] **Step 1: Register the reporting route for σ_f**

So the report keeps the direct-versus-indirect evidence even though the shipped path is the constant. In `src/models/scalar.py`, add to `INDIRECT_ROUTES`:

```python
    # Reporting only -- the shipped path is the constant POST_UTS_DROP_RATIO, and
    # fracture_MPa is absent from ANCHOR_MODELS, so nothing fits this route. It is
    # declared so evaluate_absolute_target emits the direct-vs-indirect comparison
    # on an aligned row set. Note the scale column is a *predicted* quantity here,
    # unlike the parent-metal columns above.
    "fracture_MPa": ("post_uts_drop_ratio", "uts_MPa"),
```

In `src/features/targets.py`, add `"post_uts_drop_ratio"` to `EFFICIENCY_TARGETS` so it is scored and appears in the availability table. It is already merged into the modeling table by `build_modeling_table`.

- [ ] **Step 2: Verify the comparison now shows three routes**

```bash
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -c "
import warnings; warnings.filterwarnings('ignore')
from src.features.targets import build_modeling_table
from src.models.scalar import evaluate_absolute_target
frame = build_modeling_table(output_path=None)
print(evaluate_absolute_target(frame, 'fracture_MPa').round(3).to_string(index=False))
"
```
Expected: direct and indirect rows for all five learners on identical `n`, plus the mean-predictor floor. The best indirect R² should land near 0.650 and the best direct near 0.119.

- [ ] **Step 3: Run the suite**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests -q`
Expected: green. `tests/models/test_scalar.py::TestIndirectRoutes::test_declares_a_ratio_and_a_scale_for_each_route` iterates `INDIRECT_ROUTES` and must still pass with the new entry.

- [ ] **Step 4: Regenerate the report**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m src.evaluate.final_report`
Expected: `wrote reports/final_report.md`. Takes several minutes — the bake-off runs twice.

- [ ] **Step 5: Read the regenerated report and reconcile its prose**

Open `reports/final_report.md` and check every claim still matches its numbers:

- The `fracture_MPa` row in the Stage-1 table: it is now a reporting comparison, not a shipped model. The "what did not work" section must state that σ_f is derived, with the three-route comparison, and must not present 0.708 as end-to-end.
- The "Curves used for prediction" line comes from `ANCHOR_MODELS` and will no longer list `fracture_MPa`. Confirm the surrounding sentence still reads correctly.
- The end-to-end bake-off table now scores the shipped configuration for the first time. If the median RMSE moved from 14.36 %, the narrative paragraph beneath it must be rewritten to the new number. **Report the new figure whether or not it improved.**
- The Stage-3 paragraph claims NSGA-II repairs anchor inconsistency. With both couplings structural, σ_f > σ_u can no longer occur. Say what remains for the optimizer to do.
- The SHAP section names three figures; confirm the filenames match what was written.

Any text needing a change lives in the f-string in `src/evaluate/final_report.py`, not in the `.md`. Edit the generator and re-run Step 4.

- [ ] **Step 6: Update the README**

Two sections quote numbers that have changed. In the results table, replace the end-to-end row with the regenerated figure. In "What is learned and what is physics", the third bullet lists σ_y, σ_u, σ_f, ε_u as trained ML — σ_f is no longer among them. Rewrite that bullet and the ε_f bullet as one statement of both structural couplings, with the measurement behind each.

- [ ] **Step 7: Full verification before committing**

```bash
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests -q
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m src.models.train --report
git status --short
```
Expected: suite green; manifest shows three fitted models and two derived anchors; `git status` shows only intended files. Confirm `reports/last_predicted_curve.csv` — modified before this work began — is either intentionally included or left out.

- [ ] **Step 8: Commit**

```bash
git add reports/ README.md src/models/scalar.py src/features/targets.py src/evaluate/final_report.py
git commit -m "docs: regenerate every report artifact after the fracture-anchor change

The end-to-end bake-off row is the first one measuring the configuration that
actually ships, now that the bake-off no longer fits a Ridge model for a target
the predictor derives.

fracture_MPa keeps its direct-vs-indirect comparison in the table even though
neither route ships, so the evidence for deriving it stays visible rather than
becoming a claim in a commit message. The declared scale column there is a
predicted quantity, unlike the parent-metal columns, and the note says so."
```

---

## Verification

Done when all of the following hold:

1. `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests -q` is green.
2. `python -m src.models.train --report` lists three fitted models and two derived anchors, and records both structural ratios.
3. `reports/final_report.md` regenerates from code with no hand edits, and its σ_f narrative shows the three-route comparison without presenting 0.708 as end-to-end.
4. `reports/shap_by_family.csv` and `reports/figures/shap_by_family_*.png` exist, and every global SHAP figure is titled with the quantity its model was fitted on.
5. `README.md` quotes no superseded number.
6. The new end-to-end bake-off median RMSE is stated plainly, improvement or regression.

## Known follow-ups, parked at merge

The final whole-branch review and its fix wave closed three blockers, two Important
findings and ten minors. Seven items were adjudicated non-blocking and deliberately
left. Recorded here rather than in a scratch ledger, because the next plan writes the
thesis methodology chapter from this code and should know what is outstanding.

**From the fix wave itself — do these two before the thesis chapters:**

1. `src/models/nsga_refine.py` — `_evaluate` scores its roughness objective on
   `analytic_curve(candidate.validate())`, while `refine_anchors` now returns
   `validate_preserving_couplings(...)`. Where plain `validate()` raises ε_u to clear
   the elastic limit the two disagree on ε_f (measured 1.2330 vs 1.4797 for
   E 70 / σ_y 560 / σ_u 620 / ε_u 1.0), so the knee point is chosen against a slightly
   shorter curve than the returned anchors produce. Before the fix both sites agreed;
   the fix introduced the divergence. Bounded — it cannot break a coupling or a
   published number — and closed by using `validate_preserving_couplings` in both.
2. No test fails if `refine_anchors`' closing `validate_preserving_couplings` is
   reverted to plain `.validate()`. `test_a_refined_set_still_carries_both_derived_couplings`
   uses E 200 / ε_u 12, which never triggers the ε_u clamp, so both functions return
   identical values there. This is the subtlest part of the σ_f work and currently the
   most likely thing to regress silently. A unit test on the E 70 / σ_y 560 / ε_u 1.0
   set closes it.

**Triaged non-blocking by the final review, lower priority:**

3. No automated test runs `run_bakeoff` end to end. The absence of one is why a
   `KeyError` survived a whole task on this branch; a small-frame smoke test would give
   durable cover.
4. The non-finite anchor fallback in `_anchors_for_row` is covered for `uts_MPa` only,
   not `yield_MPa` or `uniform_strain_pct`.
5. `tests/models/test_train.py`'s caveat test asserts only `"measured" in note`. The
   shipped note is substantively right, but the assertion would pass a future note that
   keeps the word and drops the substance. Add `"upper bound"` and `"predicted"`.
6. `final_report.py` fits and explains each SHAP target twice — once for the global
   figure, once for the by-class breakdown. Correct, just six fits where three would do.
7. Report §2 phrases 0.708 as what "the fixed measured median ratio 0.84" achieves.
   Strictly the fixed 0.84 scores 0.724; 0.708 is the honest per-training-fold figure,
   and §4 spells the distinction out. The error leans conservative — the lower number is
   the published one — but the §2 wording is imprecise, as is the same phrasing in
   `curve.py` and `curve_bakeoff.py`.

## Notes for the implementer

- **The end-to-end number may get worse.** Task 3 removes a Ridge ε_f model the bake-off was using and the predictor was not. That model may have been flattering the score. If the number regresses, that is the correct result — the previous figure described a pipeline nobody could run. Report it, do not tune to recover it.
- **Do not touch the digitized curves.** Out of scope, per the spec.
- **`POST_UTS_DROP_RATIO` is used raw at inference but re-derived per fold when evaluating.** Using the global median inside a fold's evaluation would leak the test fold's ratios.
- The thesis, notebooks and bibliography are a separate plan, written once these numbers are final so no chapter quotes a superseded figure.
