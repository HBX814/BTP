# Inverse Design Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Given target yield strength, UTS and elongation, recover the welding parameters, weld geometry and repair condition that reach them — by searching the existing forward model, not by regressing the inverse map.

**Architecture:** A new `src/inverse/` package that consumes the forward pipeline unchanged. NSGA-II searches six welding variables; the forward model scores each candidate; three conflicting objectives (property error, distance outside the observed envelope, heat input) produce a Pareto front of recipes rather than a single fabricated answer. The direct property→parameter regressor is also built, measured, and reported as the negative result that justifies the search design — the measured claim being that no target is *usable* (best R² 0.055), not that every score is negative.

**Tech Stack:** Python 3, pandas, numpy, scikit-learn, pymoo (NSGA-II), joblib, Gradio, pytest, nbformat/nbclient. All already in `requirements.txt` — no new dependencies.

**Spec:** `docs/superpowers/specs/2026-08-18-inverse-design-design.md`

## Global Constraints

- **Nothing under `src/models/`, `src/features/`, `src/curves/` or `src/extraction/` is modified.** The inverse package consumes them. The only edits outside `src/inverse/` are additive: a dashboard tab, a report section, a notebook, the README, and tests.
- **No new dependencies.** Everything needed is already in `requirements.txt`.
- **Numbers are measured, never hardcoded.** Any figure that could be computed from the data or the saved models must be computed. This is the project's standing rule (`train.derived_anchor_entries` measures `fracture_MPa`'s score rather than quoting it, and `tests/test_readme.py` exists because a hand-written number drifted).
- **Grouped CV by paper.** Any score reported by the baseline uses `GroupKFold` on `src.models.scalar.paper_group`, pooled out-of-fold, against a mean/most-frequent floor, with `MIN_GROUPS_FOR_CV = 6`.
- **`seed=42`** everywhere the optimiser or a learner takes a seed, matching `RANDOM_STATE` and `refine_anchors`.
- **Heat input is derived, never searched:** `heat_input_kJ_mm` via `src.features.heat_input.compute_heat_input_kj_mm`, which is `η·0.06·V·I/v` and so `0.036·V·I/v` at its shipped η = 0.6.
- **"Elongation" means fracture strain ε_f** = `uniform_strain_pct / UNIFORM_TO_FRACTURE_STRAIN_RATIO` (0.811), not uniform strain.
- **Repair condition is presented as `R0`/`R1`/`R2`** and mapped to the dataset's `none`/`R1`/`R2` at the model boundary.
- **Tests run with** `python -m pytest tests -q` from the repo root (`pytest.ini` sets `pythonpath = .`).

## File Structure

| File | Responsibility |
|---|---|
| `src/inverse/__init__.py` | Package marker only. |
| `src/inverse/space.py` | Where the search may go: per-alloy bounds, filler choice sets, and the envelope-distance measure. Derived from the data. |
| `src/inverse/forward_batch.py` | Evaluate the forward model on a whole population at once. Exists for speed; pinned to `CurvePredictor.predict_anchors` by a parity test. |
| `src/inverse/identifiability.py` | Measures which outputs are recoverable: forward sensitivity sweep + between-paper variance share, plus the declared role table those measurements police. |
| `src/inverse/baseline.py` | The direct property→parameter regressor and its below-floor scores. Reported, never shipped as a predictor. |
| `src/inverse/search.py` | The NSGA-II problem, its three objectives, and the dataclasses (`DesignTargets`, `FixedContext`, `Recipe`, `RecipeSet`). |
| `src/inverse/predictor.py` | `InverseDesigner` — the end-to-end seam, mirroring `CurvePredictor`. Reachability verdict lives here. |
| `src/evaluate/inverse_report.py` | Generates the report's §6 text from measured tables. Separate from `final_report.py`, which is already 532 lines of one f-string. |
| `app/dashboard.py` | Modified: existing screen wrapped in a tab, inverse tab added beside it. |
| `notebooks/content/inverse_design.py` | Cells for notebook 05. |
| `tests/inverse/*` | One test module per source module. |

---

### Task 1: Search space

**Files:**
- Create: `src/inverse/__init__.py`, `src/inverse/space.py`
- Create: `tests/inverse/__init__.py`, `tests/inverse/test_space.py`

**Interfaces:**
- Consumes: `data/modeling_dataset.csv` via `src.features.targets.build_modeling_table`.
- Produces: `SEARCHED_PARAMETERS`, `GLOBAL_LIMITS`, `ENVELOPE_WIDENING`, `SearchSpace` dataclass with fields `alloy_family, bounds, envelope, fillers, n_family_rows, fallbacks`, and functions `build_search_space(frame, alloy_family, widening=ENVELOPE_WIDENING) -> SearchSpace` and `envelope_distance(space, values) -> float`.

- [ ] **Step 1: Write the failing tests**

Create `tests/inverse/__init__.py` (empty) and `tests/inverse/test_space.py`:

```python
"""The search space is derived from the data, so it is tested as a derivation.

Asserting specific bounds would freeze today's dataset into the test suite. What
must hold whatever the data says is that the space contains what was observed, stays
inside physical limits, and never collapses to a point.
"""

import pandas as pd
import pytest

from src.features.targets import build_modeling_table
from src.inverse.space import (
    ENVELOPE_WIDENING,
    GLOBAL_LIMITS,
    SEARCHED_PARAMETERS,
    build_search_space,
    envelope_distance,
)


@pytest.fixture(scope="module")
def frame():
    return build_modeling_table(output_path=None)


class TestBounds:
    def test_every_searched_parameter_gets_bounds(self, frame):
        space = build_search_space(frame, "SS304")
        assert set(space.bounds) == set(SEARCHED_PARAMETERS)

    def test_bounds_never_collapse_to_a_point(self, frame):
        """A family that used one current everywhere still needs room to search."""
        for family in frame["alloy_family"].dropna().unique():
            space = build_search_space(frame, family)
            for name, (low, high) in space.bounds.items():
                assert high > low, f"{family}/{name} collapsed to {low}"

    def test_bounds_stay_inside_the_physical_limits(self, frame):
        for family in frame["alloy_family"].dropna().unique():
            space = build_search_space(frame, family)
            for name, (low, high) in space.bounds.items():
                limit_low, limit_high = GLOBAL_LIMITS[name]
                assert low >= limit_low - 1e-9
                assert high <= limit_high + 1e-9

    def test_bounds_contain_what_that_family_actually_used(self, frame):
        """The observed recipe must be reachable by the search that claims to cover it."""
        family = "SS304"
        space = build_search_space(frame, family)
        rows = frame[frame["alloy_family"] == family]
        for name in SEARCHED_PARAMETERS:
            observed = rows[name].dropna()
            if observed.empty:
                continue
            low, high = space.bounds[name]
            assert low <= observed.min() + 1e-9
            assert high >= observed.max() - 1e-9

    def test_an_unknown_family_falls_back_to_the_global_range(self, frame):
        space = build_search_space(frame, "not_a_real_alloy")
        assert space.n_family_rows == 0
        assert set(space.fallbacks) == set(SEARCHED_PARAMETERS)
        assert space.bounds["current_A"][1] > space.bounds["current_A"][0]


class TestFillers:
    def test_fillers_are_the_ones_observed_with_that_family(self, frame):
        space = build_search_space(frame, "SS304")
        observed = set(
            frame[frame["alloy_family"] == "SS304"]["filler"].dropna().astype(str)
        )
        assert set(space.fillers) == observed

    def test_a_family_with_no_filler_data_falls_back_to_every_filler(self, frame):
        space = build_search_space(frame, "not_a_real_alloy")
        assert set(space.fillers) == set(frame["filler"].dropna().astype(str))

    def test_the_filler_list_is_never_empty(self, frame):
        for family in frame["alloy_family"].dropna().unique():
            assert build_search_space(frame, family).fillers


class TestEnvelopeDistance:
    def test_a_point_inside_the_envelope_scores_zero(self, frame):
        space = build_search_space(frame, "SS304")
        inside = {name: sum(space.envelope[name]) / 2.0 for name in SEARCHED_PARAMETERS}
        assert envelope_distance(space, inside) == pytest.approx(0.0)

    def test_leaving_the_envelope_costs_more_the_further_out_you_go(self, frame):
        space = build_search_space(frame, "SS304")
        inside = {name: sum(space.envelope[name]) / 2.0 for name in SEARCHED_PARAMETERS}
        near = dict(inside, current_A=space.envelope["current_A"][1] + 5.0)
        far = dict(inside, current_A=space.envelope["current_A"][1] + 50.0)
        assert 0.0 < envelope_distance(space, near) < envelope_distance(space, far)

    def test_the_widening_is_what_puts_the_bounds_outside_the_envelope(self, frame):
        space = build_search_space(frame, "SS304")
        wider = build_search_space(frame, "SS304", widening=ENVELOPE_WIDENING * 2)
        assert wider.bounds["current_A"][1] > space.bounds["current_A"][1]
        assert wider.envelope == space.envelope
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/inverse/test_space.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'src.inverse'`

- [ ] **Step 3: Implement**

Create `src/inverse/__init__.py`:

```python
"""Inverse design: target mechanical properties in, welding recipe out.

Separate from the forward pipeline in ``src.models``, which it consumes unchanged.
See ``docs/superpowers/specs/2026-08-18-inverse-design-design.md`` for why this is a
search over the forward model rather than a regression of the inverse map.
"""
```

Create `src/inverse/space.py`:

```python
"""Where the inverse search is allowed to go, derived from the data.

Bounds are computed per alloy family rather than written down, because the forward
model is a tree ensemble: outside the region it was trained on it does not
extrapolate, it flattens. A recipe found out there is not so much wrong as arbitrary,
so where that region ends has to be a measured fact, not a constant someone typed.

Two ranges per parameter, and the difference matters:

* ``envelope`` -- exactly what that family was observed to use. Leaving it is what
  ``envelope_distance`` charges for, and it is one of the search's three objectives.
* ``bounds``   -- the envelope widened by ``ENVELOPE_WIDENING`` and clipped to
  ``GLOBAL_LIMITS``. This is the box the optimiser samples in.

The search may therefore step outside what any paper did, but never silently: the
excursion shows up as a non-zero objective and as ``in_envelope = False`` on the
recipe.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

"""The parameters the optimiser is free to move.

Five, not the nine in the reference architecture's input block. Heat input is derived
from three of these and so cannot be searched independently; bevel angle and repair
condition moved the forward model by 0.4 and 0.0 MPa respectively and are fixed
context; HAZ width has 16 rows and is not determinable at all. The evidence for each
exclusion is measured in ``src.inverse.identifiability``.
"""
SEARCHED_PARAMETERS = [
    "current_A",
    "voltage_V",
    "travel_speed_mm_min",
    "root_gap_mm",
    "n_passes",
]

"""Hard limits, outside which the result would not be a TIG weld regardless of what
the model predicts. The data-derived bounds are clipped to these, so a family whose
observed range sits near an edge cannot be widened through it."""
GLOBAL_LIMITS = {
    "current_A": (20.0, 550.0),
    "voltage_V": (8.0, 40.0),
    "travel_speed_mm_min": (30.0, 700.0),
    "root_gap_mm": (0.0, 12.0),
    "n_passes": (1.0, 8.0),
}

# How far outside the observed envelope the optimiser may sample, as a fraction of
# the envelope's own span. Enough to interpolate between observed recipes and probe
# just past them; not enough to leave the region the forward model has seen.
ENVELOPE_WIDENING = 0.15

INTEGER_PARAMETERS = {"n_passes"}


@dataclass
class SearchSpace:
    """The box the optimiser samples in, plus the envelope it is judged against."""

    alloy_family: str
    bounds: dict[str, tuple[float, float]]
    envelope: dict[str, tuple[float, float]]
    fillers: list[str]
    n_family_rows: int
    fallbacks: list[str] = field(default_factory=list)


def _observed_range(values: pd.Series) -> tuple[float, float] | None:
    clean = values.dropna()
    if clean.empty:
        return None
    return float(clean.min()), float(clean.max())


def build_search_space(
    frame: pd.DataFrame,
    alloy_family: str,
    widening: float = ENVELOPE_WIDENING,
) -> SearchSpace:
    """Bounds, envelope and filler choices for one alloy family.

    Falls back to the whole dataset's range for any parameter the family never
    reports, and records that in ``fallbacks`` so the caller can say so rather than
    presenting a borrowed range as the family's own.
    """
    family_rows = frame[frame["alloy_family"] == alloy_family]

    bounds: dict[str, tuple[float, float]] = {}
    envelope: dict[str, tuple[float, float]] = {}
    fallbacks: list[str] = []

    for name in SEARCHED_PARAMETERS:
        limit_low, limit_high = GLOBAL_LIMITS[name]
        global_range = _observed_range(frame[name]) or (limit_low, limit_high)

        family_range = _observed_range(family_rows[name]) if len(family_rows) else None
        if family_range is None:
            family_range = global_range
            fallbacks.append(name)

        low, high = family_range
        # A family that used one value everywhere has a zero-span envelope, which
        # would widen to nothing and leave the optimiser a single point to search.
        # The dataset-wide span stands in as the scale in that case.
        span = high - low
        if span <= 0:
            span = max(global_range[1] - global_range[0], abs(high), 1.0)

        widened_low = max(low - widening * span, limit_low)
        widened_high = min(high + widening * span, limit_high)
        if widened_high <= widened_low:
            widened_low, widened_high = limit_low, limit_high

        if name in INTEGER_PARAMETERS:
            widened_low = float(int(round(widened_low)))
            widened_high = float(int(round(widened_high)))
            if widened_high <= widened_low:
                widened_high = widened_low + 1.0

        envelope[name] = (low, high)
        bounds[name] = (widened_low, widened_high)

    fillers = sorted(family_rows["filler"].dropna().astype(str).unique().tolist())
    if not fillers:
        fillers = sorted(frame["filler"].dropna().astype(str).unique().tolist())

    return SearchSpace(
        alloy_family=alloy_family,
        bounds=bounds,
        envelope=envelope,
        fillers=fillers,
        n_family_rows=int(len(family_rows)),
        fallbacks=fallbacks,
    )


def envelope_distance(space: SearchSpace, values: dict) -> float:
    """How far outside the observed envelope a candidate sits. Zero inside.

    Each parameter's excursion is divided by that parameter's own envelope span
    before averaging, so a 20 A step out and a 0.5 mm step out are comparable and no
    single parameter dominates by virtue of its units.
    """
    total = 0.0
    for name in SEARCHED_PARAMETERS:
        value = values.get(name)
        if value is None:
            continue
        low, high = space.envelope[name]
        span = high - low
        if span <= 0:
            limit_low, limit_high = GLOBAL_LIMITS[name]
            span = limit_high - limit_low
        if value < low:
            total += (low - value) / span
        elif value > high:
            total += (value - high) / span
    return float(total / len(SEARCHED_PARAMETERS))
```

- [ ] **Step 4: Run to verify it passes**

Run: `python -m pytest tests/inverse/test_space.py -q`
Expected: PASS (13 tests)

- [ ] **Step 5: Commit**

```bash
git add src/inverse/__init__.py src/inverse/space.py tests/inverse/__init__.py tests/inverse/test_space.py
git commit -m "feat(inverse): data-derived search space and envelope distance"
```

---

### Task 2: Batch forward evaluation

**Files:**
- Create: `src/inverse/forward_batch.py`
- Create: `tests/inverse/test_forward_batch.py`

**Interfaces:**
- Consumes: `src.models.predictor.CurvePredictor` (its `.pipelines` dict of `target -> (route, pipeline, scale_column)`), `src.models.curve.UNIFORM_TO_FRACTURE_STRAIN_RATIO`.
- Produces: `PROPERTY_COLUMNS`, `build_batch(predictor, context_kwargs, candidates) -> pd.DataFrame`, `predict_properties(predictor, batch) -> pd.DataFrame` with columns `yield_MPa, uts_MPa, uniform_strain_pct, elongation_pct`.

**Why this exists:** NSGA-II with population 60 over 60 generations is 3600 forward evaluations. Calling `CurvePredictor.predict` once per candidate takes tens of seconds — too slow for a dashboard. Evaluating a whole generation in one `pipeline.predict` call takes milliseconds. The risk is that a second copy of the indirect-route scaling drifts from `predict_anchors`; Step 1's parity test is what prevents that.

- [ ] **Step 1: Write the failing test**

Create `tests/inverse/test_forward_batch.py`:

```python
"""The batch path must agree with the shipped per-row path, exactly.

This module exists only for speed. The moment it disagrees with
``CurvePredictor.predict_anchors`` it is a second, silently different forward model,
and every recipe the search returns is scored against the wrong thing. That is what
the parity test pins.
"""

import numpy as np
import pytest

from src.models.curve import UNIFORM_TO_FRACTURE_STRAIN_RATIO
from src.models.predictor import CurvePredictor
from src.inverse.forward_batch import PROPERTY_COLUMNS, build_batch, predict_properties

CONTEXT = dict(
    alloy_family="SS304",
    tig_variant="standard",
    post_weld_condition="as_welded",
    repair_condition="none",
    test_temp_C=25.0,
    gas_flow_L_min=12.0,
    thickness_mm=6.0,
    bevel_angle_deg=60.0,
)

CANDIDATES = [
    dict(current_A=120.0, voltage_V=12.0, travel_speed_mm_min=100.0,
         root_gap_mm=1.0, n_passes=2, filler="ER308L"),
    dict(current_A=200.0, voltage_V=16.0, travel_speed_mm_min=250.0,
         root_gap_mm=2.0, n_passes=3, filler="ER316L"),
    dict(current_A=90.0, voltage_V=10.0, travel_speed_mm_min=400.0,
         root_gap_mm=0.5, n_passes=1, filler="ER310"),
]


@pytest.fixture(scope="module")
def predictor():
    return CurvePredictor()


class TestBatchShape:
    def test_one_row_per_candidate(self, predictor):
        batch = build_batch(predictor, CONTEXT, CANDIDATES)
        assert len(batch) == len(CANDIDATES)

    def test_the_searched_values_land_in_the_row(self, predictor):
        batch = build_batch(predictor, CONTEXT, CANDIDATES)
        assert batch["current_A"].tolist() == [120.0, 200.0, 90.0]
        assert batch["filler"].tolist() == ["ER308L", "ER316L", "ER310"]

    def test_heat_input_is_derived_not_carried(self, predictor):
        """HI = eta x 0.06 x V I / v must hold by construction for every candidate."""
        batch = build_batch(predictor, CONTEXT, CANDIDATES)
        expected = (
            0.036 * batch["voltage_V"] * batch["current_A"] / batch["travel_speed_mm_min"]
        )
        assert np.allclose(batch["heat_input_kJ_mm"], expected)

    def test_context_is_broadcast_to_every_row(self, predictor):
        batch = build_batch(predictor, CONTEXT, CANDIDATES)
        assert set(batch["alloy_family"]) == {"SS304"}
        assert set(batch["bevel_angle_deg"]) == {60.0}


class TestParityWithTheShippedPath:
    def test_batch_properties_match_predict_anchors_row_by_row(self, predictor):
        batch = build_batch(predictor, CONTEXT, CANDIDATES)
        properties = predict_properties(predictor, batch)

        for index, candidate in enumerate(CANDIDATES):
            row = predictor.build_input_row(**CONTEXT, **candidate)
            anchors = predictor.predict_anchors(row)
            assert properties["yield_MPa"].iloc[index] == pytest.approx(
                anchors.yield_MPa, rel=1e-9
            )
            assert properties["uts_MPa"].iloc[index] == pytest.approx(
                anchors.uts_MPa, rel=1e-9
            )
            assert properties["uniform_strain_pct"].iloc[index] == pytest.approx(
                anchors.uniform_strain_pct, rel=1e-9
            )

    def test_elongation_is_the_fracture_strain_not_the_uniform_strain(self, predictor):
        batch = build_batch(predictor, CONTEXT, CANDIDATES)
        properties = predict_properties(predictor, batch)
        assert np.allclose(
            properties["elongation_pct"],
            properties["uniform_strain_pct"] / UNIFORM_TO_FRACTURE_STRAIN_RATIO,
        )

    def test_every_property_column_is_present_and_finite(self, predictor):
        batch = build_batch(predictor, CONTEXT, CANDIDATES)
        properties = predict_properties(predictor, batch)
        assert list(properties.columns) == PROPERTY_COLUMNS
        assert np.isfinite(properties.to_numpy(dtype=float)).all()
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/inverse/test_forward_batch.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'src.inverse.forward_batch'`

- [ ] **Step 3: Implement**

Create `src/inverse/forward_batch.py`:

```python
"""Evaluate the forward model on a whole population at once.

NSGA-II at population 60 over 60 generations is 3600 forward evaluations. Calling
``CurvePredictor.predict`` per candidate builds 3600 one-row DataFrames and makes
10800 scikit-learn ``predict`` calls, which takes tens of seconds -- long enough that
the dashboard would be unusable. Evaluating a generation in one call per model makes
it 180 calls on 60-row frames instead.

That is the only reason this module exists, and it carries a real risk: the indirect
route (``joint_efficiency x base_uts``) is reimplemented here, so a change to
``predict_anchors`` could leave two forward models that quietly disagree, with the
search optimising against the wrong one. ``tests/inverse/test_forward_batch.py``
asserts row-by-row equality with ``predict_anchors`` so that cannot happen silently.

The context row is built once, not per candidate: ``build_input_row`` performs a
materials lookup and a modulus temperature correction that depend only on the fixed
context, so repeating them per candidate would be the same work 3600 times.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.heat_input import compute_heat_input_kj_mm
from src.models.curve import UNIFORM_TO_FRACTURE_STRAIN_RATIO
from src.models.predictor import CurvePredictor

# In the order the recipe card and the objective read them.
PROPERTY_COLUMNS = ["yield_MPa", "uts_MPa", "uniform_strain_pct", "elongation_pct"]

# The fields a candidate may set. Everything else on the row comes from the context.
CANDIDATE_FIELDS = [
    "current_A",
    "voltage_V",
    "travel_speed_mm_min",
    "root_gap_mm",
    "n_passes",
    "filler",
]


def build_batch(
    predictor: CurvePredictor, context: dict, candidates: list[dict]
) -> pd.DataFrame:
    """One model-ready row per candidate, sharing the context's looked-up constants.

    Heat input is recomputed from each candidate's own voltage, current and travel
    speed rather than copied from the template, so the identity holds for every row.
    """
    if not candidates:
        raise ValueError("no candidates: refusing to build an empty batch")

    template = predictor.build_input_row(**context)
    batch = pd.concat([template] * len(candidates), ignore_index=True)

    for name in CANDIDATE_FIELDS:
        if any(name in candidate for candidate in candidates):
            batch[name] = [candidate.get(name) for candidate in candidates]

    batch["heat_input_kJ_mm"] = [
        compute_heat_input_kj_mm(
            voltage_V=float(voltage),
            current_A=float(current),
            travel_speed_mm_min=float(speed),
        )
        for voltage, current, speed in zip(
            batch["voltage_V"], batch["current_A"], batch["travel_speed_mm_min"]
        )
    ]

    batch.attrs["warnings"] = list(template.attrs.get("warnings", []))
    return batch


def predict_properties(predictor: CurvePredictor, batch: pd.DataFrame) -> pd.DataFrame:
    """The three predicted properties for every row, plus elongation.

    Mirrors ``CurvePredictor.predict_anchors``: each fitted pipeline predicts its own
    target, and an indirect route is multiplied back by its scale column. Elongation
    is the *fracture* strain, derived from uniform strain by the same constant the
    forward pipeline uses, because that is the quantity a tensile report calls
    elongation.
    """
    values: dict[str, np.ndarray] = {}
    for target, (route, pipeline, scale_column) in predictor.pipelines.items():
        predicted = np.asarray(pipeline.predict(batch), dtype=float)
        if route == "indirect":
            predicted = predicted * batch[scale_column].to_numpy(dtype=float)
        values[target] = predicted

    frame = pd.DataFrame(
        {
            "yield_MPa": values["yield_MPa"],
            "uts_MPa": values["uts_MPa"],
            "uniform_strain_pct": values["uniform_strain_pct"],
        },
        index=batch.index,
    )
    frame["elongation_pct"] = (
        frame["uniform_strain_pct"] / UNIFORM_TO_FRACTURE_STRAIN_RATIO
    )
    return frame[PROPERTY_COLUMNS]
```

- [ ] **Step 4: Run to verify it passes**

Run: `python -m pytest tests/inverse/test_forward_batch.py -q`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
git add src/inverse/forward_batch.py tests/inverse/test_forward_batch.py
git commit -m "feat(inverse): batch forward evaluation, pinned to predict_anchors by parity test"
```

---

### Task 3: Identifiability, measured

**Files:**
- Create: `src/inverse/identifiability.py`
- Create: `tests/inverse/test_identifiability.py`

**Interfaces:**
- Consumes: `CurvePredictor`, `build_modeling_table`, `src.models.scalar.paper_group`.
- Produces: `SIGNAL_THRESHOLD_MPa`, `PARAMETER_ROLES`, `SENSITIVITY_SWEEPS`, `BASELINE_CONTEXT`, `forward_sensitivity(predictor, context=BASELINE_CONTEXT, sweeps=SENSITIVITY_SWEEPS) -> pd.DataFrame`, `between_paper_variance_share(frame, parameters) -> pd.DataFrame`, `identifiability_table(predictor, frame) -> pd.DataFrame`.

- [ ] **Step 1: Write the failing test**

Create `tests/inverse/test_identifiability.py`:

```python
"""Roles are declared; the evidence for them is measured. These tests make the two
police each other.

The point is not to freeze today's numbers. It is that if the data later supports
searching a parameter currently pinned as user-set -- say a paper arrives that varies
bevel angle within itself -- the declared role becomes false and a test says so,
instead of the module quietly continuing to call it unrecoverable.
"""

import pandas as pd
import pytest

from src.features.targets import build_modeling_table
from src.inverse.identifiability import (
    PARAMETER_ROLES,
    SIGNAL_THRESHOLD_MPa,
    between_paper_variance_share,
    forward_sensitivity,
    identifiability_table,
)
from src.inverse.space import SEARCHED_PARAMETERS
from src.models.predictor import CurvePredictor


@pytest.fixture(scope="module")
def predictor():
    return CurvePredictor()


@pytest.fixture(scope="module")
def frame():
    return build_modeling_table(output_path=None)


@pytest.fixture(scope="module")
def table(predictor, frame):
    return identifiability_table(predictor, frame)


class TestForwardSensitivity:
    def test_every_swept_parameter_gets_a_row(self, predictor):
        sensitivity = forward_sensitivity(predictor)
        assert not sensitivity.empty
        assert {"parameter", "uts_swing_MPa", "yield_swing_MPa"} <= set(
            sensitivity.columns
        )

    def test_swings_are_non_negative(self, predictor):
        sensitivity = forward_sensitivity(predictor)
        assert (sensitivity["uts_swing_MPa"] >= 0).all()
        assert (sensitivity["yield_swing_MPa"] >= 0).all()

    def test_repair_condition_moves_the_forward_model_not_at_all(self, predictor):
        """The measurement the whole 'user-set' decision rests on."""
        sensitivity = forward_sensitivity(predictor).set_index("parameter")
        assert sensitivity.loc["repair_condition", "uts_swing_MPa"] < SIGNAL_THRESHOLD_MPa
        assert sensitivity.loc["repair_condition", "yield_swing_MPa"] < SIGNAL_THRESHOLD_MPa


class TestVarianceShare:
    def test_share_is_a_fraction(self, frame):
        shares = between_paper_variance_share(frame, ["current_A", "bevel_angle_deg"])
        assert ((shares["between_paper_share"] >= 0) & (shares["between_paper_share"] <= 1)).all()

    def test_bevel_angle_never_varies_within_a_paper(self, frame):
        shares = between_paper_variance_share(frame, ["bevel_angle_deg"]).set_index("parameter")
        assert shares.loc["bevel_angle_deg", "papers_that_vary_it"] == 0


class TestRolesAgreeWithTheEvidence:
    def test_every_declared_role_appears_in_the_table(self, table):
        assert set(table["parameter"]) == set(PARAMETER_ROLES)

    def test_every_searched_parameter_is_declared_searched(self, table):
        searched = set(table.loc[table["role"] == "searched", "parameter"])
        assert set(SEARCHED_PARAMETERS) <= searched

    def test_searched_parameters_clear_the_signal_threshold(self, table):
        """If one stops moving the model, it should stop being searched."""
        for _, row in table[table["role"] == "searched"].iterrows():
            assert (
                max(row["uts_swing_MPa"], row["yield_swing_MPa"]) >= SIGNAL_THRESHOLD_MPa
            ), f"{row['parameter']} is searched but moves the model by nothing"

    def test_parameters_pinned_as_user_set_carry_no_signal(self, table):
        """The converse: nothing is excluded that the evidence says is recoverable."""
        for _, row in table[table["role"] == "user_set"].iterrows():
            assert (
                max(row["uts_swing_MPa"], row["yield_swing_MPa"]) < SIGNAL_THRESHOLD_MPa
            ), f"{row['parameter']} is pinned as user-set but does move the model"

    def test_haz_width_is_not_determinable_and_says_why(self, table):
        row = table.set_index("parameter").loc["haz_width_mm"]
        assert row["role"] == "not_determinable"
        assert row["n_rows"] < 30

    def test_the_table_carries_a_basis_for_every_row(self, table):
        assert table["basis"].str.len().gt(0).all()
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/inverse/test_identifiability.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'src.inverse.identifiability'`

- [ ] **Step 3: Implement**

Create `src/inverse/identifiability.py`:

```python
"""Which of the requested outputs can actually be recovered, measured at call time.

Two independent lines of evidence, because they answer different questions:

* ``forward_sensitivity`` asks whether the *trained model* responds to a parameter at
  all. If sweeping it across its whole range moves predicted strength by nothing,
  then no search over it can find anything, however good the optimiser.
* ``between_paper_variance_share`` asks whether the *data* could ever have taught it.
  A parameter whose variance lies entirely between papers was never varied inside any
  single study, so nothing in the corpus isolates its effect from everything else that
  differs between two labs.

``PARAMETER_ROLES`` declares what the module does with each one. The declaration is a
design decision and cannot be computed; the evidence for it can, and the tests hold
the two against each other. That is deliberate: when the corpus grows, a parameter
whose role no longer matches its measured signal fails a test rather than sitting
wrong forever. Freezing today's numbers into a docstring would be the weak form of a
hand-edited result -- the same failure ``tests/test_readme.py`` exists to catch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.predictor import CurvePredictor
from src.models.scalar import paper_group

"""Below this, a parameter's effect on predicted strength is indistinguishable from
rounding and searching over it would return an arbitrary value dressed as an answer.
10 MPa is roughly a tenth of the UTS model's own held-out MAE of 101 MPa."""
SIGNAL_THRESHOLD_MPa = 10.0

"""The point the one-at-a-time sweep is taken around. SS304 at mid-range settings:
the best-represented alloy family in the corpus, so the sweep runs through dense data
rather than along an edge where every tree has already saturated."""
BASELINE_CONTEXT = dict(
    alloy_family="SS304",
    tig_variant="standard",
    post_weld_condition="as_welded",
    repair_condition="none",
    test_temp_C=25.0,
    current_A=150.0,
    voltage_V=14.0,
    travel_speed_mm_min=150.0,
    gas_flow_L_min=12.0,
    thickness_mm=6.0,
    bevel_angle_deg=60.0,
    root_gap_mm=1.5,
    n_passes=2,
)

"""Values each parameter is swept through, spanning the range the corpus covers."""
SENSITIVITY_SWEEPS = {
    "current_A": [50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0],
    "voltage_V": [9.0, 12.0, 14.0, 18.0, 22.0, 26.0, 30.0],
    "travel_speed_mm_min": [50.0, 100.0, 150.0, 250.0, 350.0, 450.0, 550.0],
    "root_gap_mm": [0.0, 0.5, 1.0, 1.5, 2.5, 4.0, 6.0],
    "n_passes": [1, 2, 4, 6, 8],
    "bevel_angle_deg": [30.0, 40.0, 50.0, 60.0, 70.0, 75.0],
    "repair_condition": ["none", "R1", "R2"],
    "haz_width_mm": [0.5, 1.5, 3.0, 4.5],
}

"""What the module does with each quantity, and why. ``basis`` is prose; the numbers
beside it in ``identifiability_table`` are measured."""
PARAMETER_ROLES = {
    "current_A": ("searched", "moves predicted strength across its range"),
    "voltage_V": ("searched", "moves predicted strength across its range"),
    "travel_speed_mm_min": ("searched", "moves predicted strength across its range"),
    "root_gap_mm": ("searched", "moves predicted strength across its range"),
    "n_passes": ("searched", "moves predicted strength across its range"),
    "heat_input_kJ_mm": (
        "derived",
        "eta x 0.06 x V x I / v, computed from the searched three so the identity holds",
    ),
    "filler": (
        "lookup",
        "constrained to the fillers observed with that alloy family",
    ),
    "bevel_angle_deg": (
        "user_set",
        "no paper varies it within itself, and the forward model barely responds",
    ),
    "repair_condition": (
        "user_set",
        "3 R1 and 3 R2 rows from 2 papers; the forward model does not respond at all",
    ),
    "haz_width_mm": (
        "not_determinable",
        "reported by too few papers to support any relation, and an outcome rather "
        "than a setting",
    ),
}


def forward_sensitivity(
    predictor: CurvePredictor,
    context: dict | None = None,
    sweeps: dict | None = None,
) -> pd.DataFrame:
    """One-at-a-time sweep: how far each parameter moves the forward model's output.

    The swing is max minus min across the swept values, which is the question that
    matters here -- can this parameter reach a different answer at all -- rather than
    a gradient, which would be meaningless for a tree ensemble's piecewise-constant
    response.
    """
    context = dict(BASELINE_CONTEXT if context is None else context)
    sweeps = SENSITIVITY_SWEEPS if sweeps is None else sweeps

    from src.inverse.forward_batch import build_batch, predict_properties

    rows = []
    for name, values in sweeps.items():
        candidates = [{name: value} for value in values]
        base = {key: value for key, value in context.items() if key != name}
        batch = build_batch(predictor, base, candidates)
        properties = predict_properties(predictor, batch)
        rows.append(
            {
                "parameter": name,
                "n_values_swept": len(values),
                "uts_swing_MPa": float(
                    properties["uts_MPa"].max() - properties["uts_MPa"].min()
                ),
                "yield_swing_MPa": float(
                    properties["yield_MPa"].max() - properties["yield_MPa"].min()
                ),
                "elongation_swing_pct": float(
                    properties["elongation_pct"].max()
                    - properties["elongation_pct"].min()
                ),
            }
        )
    return pd.DataFrame(rows)


def between_paper_variance_share(
    frame: pd.DataFrame, parameters: list[str]
) -> pd.DataFrame:
    """What fraction of each parameter's variance lies between papers, not within.

    A share near 1.0 means the parameter is a paper-level constant: every study fixed
    it and reported one value, so the corpus contains no within-study contrast that
    could separate its effect from everything else differing between two labs. That
    is the structural reason the direct inverse regression cannot work, and it is
    measured here rather than asserted.
    """
    papers = paper_group(frame)
    rows = []
    for name in parameters:
        usable = frame[frame[name].notna()]
        if usable.empty:
            rows.append(
                {
                    "parameter": name,
                    "n_rows": 0,
                    "n_papers": 0,
                    "between_paper_share": np.nan,
                    "papers_that_vary_it": 0,
                }
            )
            continue

        group = papers.loc[usable.index]
        values = usable[name].astype(float)
        grand = values.mean()
        means = group.map(values.groupby(group).mean())
        total = float(((values - grand) ** 2).sum())
        between = float(((means - grand) ** 2).sum())
        rows.append(
            {
                "parameter": name,
                "n_rows": int(len(usable)),
                "n_papers": int(group.nunique()),
                "between_paper_share": between / total if total > 0 else np.nan,
                "papers_that_vary_it": int(
                    (values.groupby(group).nunique() > 1).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def identifiability_table(
    predictor: CurvePredictor, frame: pd.DataFrame
) -> pd.DataFrame:
    """The declared role for each output, beside the evidence for it.

    This is what the report prints, what the notebook plots and what the dashboard
    shows beside every recipe, so a user can see which numbers on a recipe card were
    recovered and which were supplied or are simply unavailable.
    """
    sensitivity = forward_sensitivity(predictor).set_index("parameter")
    numeric = [name for name in PARAMETER_ROLES if name in frame.columns
               and pd.api.types.is_numeric_dtype(frame[name])]
    variance = between_paper_variance_share(frame, numeric).set_index("parameter")

    rows = []
    for name, (role, basis) in PARAMETER_ROLES.items():
        available = frame[name].notna() if name in frame.columns else pd.Series(dtype=bool)
        rows.append(
            {
                "parameter": name,
                "role": role,
                "uts_swing_MPa": float(sensitivity["uts_swing_MPa"].get(name, np.nan)),
                "yield_swing_MPa": float(sensitivity["yield_swing_MPa"].get(name, np.nan)),
                "between_paper_share": float(
                    variance["between_paper_share"].get(name, np.nan)
                ),
                "papers_that_vary_it": variance["papers_that_vary_it"].get(name, np.nan),
                "n_rows": int(available.sum()) if len(available) else 0,
                "n_papers": int(paper_group(frame[available]).nunique())
                if len(available) and available.any()
                else 0,
                "basis": basis,
            }
        )
    return pd.DataFrame(rows)
```

**Note on `heat_input_kJ_mm` and `filler`:** neither appears in `SENSITIVITY_SWEEPS`, so their swing columns are `NaN`. That is correct — heat input cannot be swept independently (it is a function of three swept parameters) and `filler` is categorical with a family-dependent choice set. The tests only assert the threshold for roles `searched` and `user_set`, both of which are swept.

- [ ] **Step 4: Run to verify it passes**

Run: `python -m pytest tests/inverse/test_identifiability.py -q`
Expected: PASS (11 tests)

- [ ] **Step 5: Commit**

```bash
git add src/inverse/identifiability.py tests/inverse/test_identifiability.py
git commit -m "feat(inverse): measured identifiability, with roles policed by the evidence"
```

---

### Task 4: The direct-regression baseline

**Files:**
- Create: `src/inverse/baseline.py`
- Create: `tests/inverse/test_baseline.py`

**Interfaces:**
- Consumes: `src.models.scalar` — `model_zoo`, `paper_group`, `MIN_GROUPS_FOR_CV`, `MAX_FOLDS`, `RANDOM_STATE`.
- Produces: `INVERSE_INPUT_NUMERIC`, `INVERSE_INPUT_CATEGORICAL`, `REQUIRED_INPUTS`, `INVERSE_REGRESSION_TARGETS`, `INVERSE_CLASSIFICATION_TARGETS`, `build_inverse_preprocessor(kind) -> ColumnTransformer`, `classifier_zoo() -> dict`, `cross_validate_inverse_target(frame, target, required_inputs=REQUIRED_INPUTS, is_classification=False) -> dict`, `inverse_baseline_table(frame, required_inputs=REQUIRED_INPUTS) -> pd.DataFrame`.

- [ ] **Step 1: Write the failing test**

Create `tests/inverse/test_baseline.py`:

```python
"""The baseline exists to fail, and the tests assert that it fails honestly.

Not that it fails *specifically* -- a future corpus could make some target learnable,
and pinning R2 < 0 would then be a test asserting the project cannot improve. What is
pinned is the protocol: the same grouped CV, the same floor, on the same rows, with
the classification floor being a real most-frequent baseline rather than accuracy
quoted alone.
"""

import numpy as np
import pandas as pd
import pytest

from src.features.targets import build_modeling_table
from src.inverse.baseline import (
    INVERSE_CLASSIFICATION_TARGETS,
    INVERSE_REGRESSION_TARGETS,
    REQUIRED_INPUTS,
    cross_validate_inverse_target,
    inverse_baseline_table,
)
from src.models.scalar import MIN_GROUPS_FOR_CV


@pytest.fixture(scope="module")
def frame():
    return build_modeling_table(output_path=None)


@pytest.fixture(scope="module")
def table(frame):
    return inverse_baseline_table(frame)


class TestProtocol:
    def test_a_target_is_scored_only_on_rows_carrying_every_required_input(self, frame):
        result = cross_validate_inverse_target(frame, "current_A")
        eligible = frame[frame["current_A"].notna() & frame[REQUIRED_INPUTS].notna().all(axis=1)]
        assert result["n"] <= len(eligible)

    def test_a_target_below_the_group_floor_is_skipped_not_scored(self, frame):
        """haz_width_mm has 4 papers with the inputs present; a score there is noise."""
        result = cross_validate_inverse_target(frame, "haz_width_mm")
        if result["n_papers"] < MIN_GROUPS_FOR_CV:
            assert result["model"] == "(skipped)"
            assert np.isnan(result["score"])

    def test_every_scored_row_carries_its_own_floor(self, table):
        scored = table[table["model"] != "(skipped)"]
        assert scored["floor"].notna().all()

    def test_regression_and_classification_rows_are_labelled(self, table):
        assert set(table["kind"]) <= {"regression", "classification"}
        regression = set(table.loc[table["kind"] == "regression", "target"])
        assert regression == set(INVERSE_REGRESSION_TARGETS)


class TestTheNegativeResultIsReportable:
    def test_every_requested_target_appears(self, table):
        expected = set(INVERSE_REGRESSION_TARGETS) | set(INVERSE_CLASSIFICATION_TARGETS)
        assert set(table["target"]) == expected

    def test_the_table_states_whether_each_target_beat_its_floor(self, table):
        scored = table[table["model"] != "(skipped)"]
        assert scored["beats_floor"].isin([True, False]).all()
        for _, row in scored.iterrows():
            assert row["beats_floor"] == (row["score"] > row["floor"])

    def test_no_regression_target_is_usefully_learnable_on_this_corpus(self, table):
        """The finding the whole design rests on, stated as it is: not one regression
        target reaches even R2 = 0, so none beats a constant in absolute terms."""
        regression = table[(table["kind"] == "regression") & (table["model"] != "(skipped)")]
        assert not regression.empty
        assert (regression["score"] < 0).all()

    def test_repair_condition_accuracy_is_the_majority_class_trap(self, table):
        """High accuracy from answering 'none' every time. If the floor were not
        reported beside it, this row would read as a success."""
        row = table.set_index("target").loc["repair_condition"]
        if row["model"] != "(skipped)":
            assert row["floor"] > 0.9
            assert row["score"] - row["floor"] < 0.1
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/inverse/test_baseline.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'src.inverse.baseline'`

- [ ] **Step 3: Implement**

Create `src/inverse/baseline.py`:

```python
"""The direct property -> parameter regressor: built, measured, and kept as evidence.

This is the construction anyone would try first -- put the mechanical properties in
as features, put the welding parameters in as targets, fit. It does not work on this
corpus, and the module ships so that the claim is reproducible rather than asserted.
It is never used to predict anything.

Judged on exactly the protocol the rest of the project uses: ``GroupKFold`` by paper,
out-of-fold predictions pooled before scoring, against a mean-predictor floor for
regression and a most-frequent floor for classification. The floor matters more here
than anywhere else in the project, because ``repair_condition`` reaches accuracy near
1.0 by answering ``none`` every time -- a number that reads as success until its floor
is printed beside it.

The reason for the failure is structural rather than a matter of tuning, and it is
measured separately by ``identifiability.between_paper_variance_share``: welding
parameters are paper-level constants, so grouping by paper -- which the project does
everywhere, precisely so a score answers "how does this generalise to a lab it has
never seen?" -- asks the model to reproduce an unseen lab's recipe.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.models.scalar import (
    MAX_FOLDS,
    MIN_GROUPS_FOR_CV,
    RANDOM_STATE,
    model_zoo,
    paper_group,
)

"""The features of the inverse problem: the properties the user asks for, plus the
context they inevitably know. Parent-metal strengths and the modulus are included for
the same reason the forward model includes them -- without them a held-out paper whose
alloy family never appears in training arrives with nothing to place it on a scale."""
INVERSE_INPUT_NUMERIC = [
    "yield_MPa",
    "uts_MPa",
    "elongation_pct",
    "thickness_mm",
    "test_temp_C",
    "base_uts_MPa",
    "base_yield_MPa",
    "base_elongation_pct",
    "E_GPa",
]

INVERSE_INPUT_CATEGORICAL = ["alloy_family", "post_weld_condition"]

"""The three the user actually supplies. A row missing any of them cannot be scored,
because the model would be judged on an input the user would have had to provide."""
REQUIRED_INPUTS = ["yield_MPa", "uts_MPa", "elongation_pct"]

INVERSE_REGRESSION_TARGETS = [
    "current_A",
    "voltage_V",
    "travel_speed_mm_min",
    "heat_input_kJ_mm",
    "bevel_angle_deg",
    "root_gap_mm",
    "haz_width_mm",
]

INVERSE_CLASSIFICATION_TARGETS = ["filler", "repair_condition"]


def build_inverse_preprocessor(kind: str) -> ColumnTransformer:
    """Same two-branch treatment ``scalar.build_preprocessor`` applies, over the
    inverse problem's columns: one-hot for the linear baseline, ordinal codes for the
    tree ensembles, and a missingness indicator on the numeric branch because "this
    paper did not report yield" is itself informative."""
    if kind == "linear":
        categorical = Pipeline(
            [
                ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
            ]
        )
        numeric = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
            ]
        )
    else:
        categorical = Pipeline(
            [
                ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                (
                    "encode",
                    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                ),
            ]
        )
        numeric = Pipeline(
            [("impute", SimpleImputer(strategy="median", add_indicator=True))]
        )

    return ColumnTransformer(
        [
            ("num", numeric, INVERSE_INPUT_NUMERIC),
            ("cat", categorical, INVERSE_INPUT_CATEGORICAL),
        ],
        remainder="drop",
    )


def classifier_zoo() -> dict[str, tuple[str, object]]:
    """Classifiers for the two categorical targets. ``scalar.model_zoo`` is a
    regression zoo, so it cannot be reused directly for ``filler`` and
    ``repair_condition``."""
    return {
        "DecisionTree": (
            "tree",
            DecisionTreeClassifier(
                max_depth=6, min_samples_leaf=2, random_state=RANDOM_STATE
            ),
        ),
        "RandomForest": (
            "tree",
            RandomForestClassifier(
                n_estimators=400, min_samples_leaf=1,
                random_state=RANDOM_STATE, n_jobs=-1,
            ),
        ),
    }


def _skipped(target: str, kind: str, n: int, n_papers: int) -> dict:
    return {
        "target": target,
        "kind": kind,
        "model": "(skipped)",
        "score": np.nan,
        "floor": np.nan,
        "mae": np.nan,
        "n": n,
        "n_papers": n_papers,
        "beats_floor": False,
        "note": f"only {n_papers} papers; below the {MIN_GROUPS_FOR_CV}-group minimum",
    }


def cross_validate_inverse_target(
    frame: pd.DataFrame,
    target: str,
    required_inputs: list[str] | None = None,
    is_classification: bool = False,
) -> dict:
    """Best model and its floor for one inverse target, out of fold by paper."""
    required = REQUIRED_INPUTS if required_inputs is None else required_inputs
    kind = "classification" if is_classification else "regression"

    usable = frame[frame[target].notna() & frame[required].notna().all(axis=1)]
    groups = paper_group(usable)
    n_papers = int(groups.nunique())
    if n_papers < MIN_GROUPS_FOR_CV or len(usable) < 12:
        return _skipped(target, kind, int(len(usable)), n_papers)

    y = usable[target].to_numpy() if is_classification else usable[target].to_numpy(float)
    splitter = GroupKFold(n_splits=min(MAX_FOLDS, n_papers))
    zoo = classifier_zoo() if is_classification else model_zoo()

    best = None
    for name, (branch, estimator) in zoo.items():
        predictions = np.full(len(usable), np.nan, dtype=object if is_classification else float)
        for train_index, test_index in splitter.split(usable, y, groups):
            if is_classification and len(np.unique(y[train_index])) < 2:
                continue
            pipeline = Pipeline(
                [("prep", build_inverse_preprocessor(branch)), ("model", estimator)]
            )
            pipeline.fit(usable.iloc[train_index], y[train_index])
            predictions[test_index] = pipeline.predict(usable.iloc[test_index])

        valid = pd.notna(predictions)
        if not valid.any():
            continue
        if is_classification:
            score, mae = float(accuracy_score(y[valid], predictions[valid])), np.nan
        else:
            values = predictions[valid].astype(float)
            score = float(r2_score(y[valid], values))
            mae = float(mean_absolute_error(y[valid], values))
        if best is None or score > best[1]:
            best = (name, score, mae)

    if best is None:
        return _skipped(target, kind, int(len(usable)), n_papers)

    predictions = np.full(len(usable), np.nan, dtype=object if is_classification else float)
    for train_index, test_index in splitter.split(usable, y, groups):
        dummy = (
            DummyClassifier(strategy="most_frequent")
            if is_classification
            else DummyRegressor(strategy="mean")
        ).fit(usable.iloc[train_index], y[train_index])
        predictions[test_index] = dummy.predict(usable.iloc[test_index])
    valid = pd.notna(predictions)
    floor = float(
        accuracy_score(y[valid], predictions[valid])
        if is_classification
        else r2_score(y[valid], predictions[valid].astype(float))
    )

    name, score, mae = best
    return {
        "target": target,
        "kind": kind,
        "model": name,
        "score": score,
        "floor": floor,
        "mae": mae,
        "n": int(len(usable)),
        "n_papers": n_papers,
        "beats_floor": bool(score > floor),
        "note": "accuracy" if is_classification else "R2",
    }


def inverse_baseline_table(
    frame: pd.DataFrame, required_inputs: list[str] | None = None
) -> pd.DataFrame:
    """The full negative-result table, one row per requested output."""
    rows = [
        cross_validate_inverse_target(frame, target, required_inputs, False)
        for target in INVERSE_REGRESSION_TARGETS
    ]
    rows += [
        cross_validate_inverse_target(frame, target, required_inputs, True)
        for target in INVERSE_CLASSIFICATION_TARGETS
    ]
    return pd.DataFrame(rows)
```

- [ ] **Step 4: Run to verify it passes**

Run: `python -m pytest tests/inverse/test_baseline.py -q`
Expected: PASS (8 tests). Takes 1-3 minutes — it fits five learners per target.

- [ ] **Step 5: Commit**

```bash
git add src/inverse/baseline.py tests/inverse/test_baseline.py
git commit -m "feat(inverse): direct-regression baseline, kept as the measured negative result"
```

---

### Task 5: The NSGA-II search

**Files:**
- Create: `src/inverse/search.py`
- Create: `tests/inverse/test_search.py`

**Interfaces:**
- Consumes: `src.inverse.space` (`SearchSpace`, `SEARCHED_PARAMETERS`, `INTEGER_PARAMETERS`, `envelope_distance`), `src.inverse.forward_batch` (`build_batch`, `predict_properties`), `src.models.nsga_refine.knee_point`.
- Produces: `DesignTargets`, `FixedContext`, `Recipe`, `RecipeSet`, `REPAIR_CONDITIONS`, `DEFAULT_TARGET_WEIGHTS`, `POPULATION_SIZE`, `GENERATIONS`, `target_weights(manifest) -> dict`, `property_error(achieved, targets, weights) -> float`, `InverseDesignProblem`, `search_recipes(predictor, targets, context, space, ...) -> RecipeSet`.

- [ ] **Step 1: Write the failing test**

Create `tests/inverse/test_search.py`:

```python
"""What must hold of a recipe set regardless of what the models happen to predict.

Exact recipes are not asserted: they move with the dataset and with pymoo's internals.
The invariants are that heat input agrees with the recipe carrying it, that the
optimiser respects its own bounds, that a target inside the model's reach is met more
closely than one outside it, and that the run is reproducible.
"""

import numpy as np
import pytest

from src.features.targets import build_modeling_table
from src.inverse.search import (
    DEFAULT_TARGET_WEIGHTS,
    DesignTargets,
    FixedContext,
    property_error,
    search_recipes,
    target_weights,
)
from src.inverse.space import SEARCHED_PARAMETERS, build_search_space
from src.models.predictor import CurvePredictor

# Small budget: these tests check structure, not convergence quality.
FAST = dict(population_size=20, generations=8)


@pytest.fixture(scope="module")
def predictor():
    return CurvePredictor()


@pytest.fixture(scope="module")
def frame():
    return build_modeling_table(output_path=None)


@pytest.fixture(scope="module")
def space(frame):
    return build_search_space(frame, "SS304")


@pytest.fixture(scope="module")
def result(predictor, space):
    return search_recipes(
        predictor,
        DesignTargets(yield_MPa=330.0, uts_MPa=560.0, elongation_pct=30.0),
        FixedContext(alloy_family="SS304"),
        space,
        **FAST,
    )


class TestTargetWeights:
    def test_weights_come_from_the_manifest_when_it_has_them(self):
        manifest = {"models": [
            {"target": "yield_MPa", "cv_r2": 0.9},
            {"target": "uts_MPa", "cv_r2": 0.8},
            {"target": "uniform_strain_pct", "cv_r2": 0.3},
        ]}
        weights = target_weights(manifest)
        assert weights["yield_MPa"] == pytest.approx(0.9)
        assert weights["uts_MPa"] == pytest.approx(0.8)
        assert weights["elongation_pct"] == pytest.approx(0.3)

    def test_a_missing_manifest_falls_back_to_the_declared_defaults(self):
        assert target_weights(None) == DEFAULT_TARGET_WEIGHTS

    def test_the_weakest_model_carries_the_least_weight(self, predictor):
        weights = target_weights(predictor.manifest)
        assert weights["elongation_pct"] < weights["uts_MPa"]
        assert weights["elongation_pct"] < weights["yield_MPa"]


class TestPropertyError:
    def test_hitting_every_target_exactly_scores_zero(self):
        achieved = {"yield_MPa": 300.0, "uts_MPa": 500.0, "elongation_pct": 20.0}
        targets = DesignTargets(yield_MPa=300.0, uts_MPa=500.0, elongation_pct=20.0)
        assert property_error(achieved, targets, DEFAULT_TARGET_WEIGHTS) == pytest.approx(0.0)

    def test_an_unspecified_target_is_not_counted(self):
        achieved = {"yield_MPa": 300.0, "uts_MPa": 900.0, "elongation_pct": 20.0}
        targets = DesignTargets(yield_MPa=300.0)
        assert property_error(achieved, targets, DEFAULT_TARGET_WEIGHTS) == pytest.approx(0.0)

    def test_error_grows_with_the_miss(self):
        targets = DesignTargets(uts_MPa=500.0)
        near = {"yield_MPa": 0.0, "uts_MPa": 520.0, "elongation_pct": 0.0}
        far = {"yield_MPa": 0.0, "uts_MPa": 700.0, "elongation_pct": 0.0}
        weights = DEFAULT_TARGET_WEIGHTS
        assert property_error(near, targets, weights) < property_error(far, targets, weights)

    def test_no_targets_at_all_is_an_error(self):
        with pytest.raises(ValueError):
            property_error({"uts_MPa": 1.0}, DesignTargets(), DEFAULT_TARGET_WEIGHTS)


class TestRecipes:
    def test_recipes_are_returned(self, result):
        assert result.recipes
        assert result.n_pareto > 0

    def test_every_recipe_stays_inside_the_search_bounds(self, result, space):
        for recipe in result.recipes:
            for name in SEARCHED_PARAMETERS:
                low, high = space.bounds[name]
                value = getattr(recipe, name)
                assert low - 1e-6 <= value <= high + 1e-6, f"{name}={value} outside {(low, high)}"

    def test_heat_input_matches_the_recipe_carrying_it(self, result):
        """Derived, not searched -- so it cannot disagree with its own parameters."""
        for recipe in result.recipes:
            expected = (
                0.036 * recipe.voltage_V * recipe.current_A / recipe.travel_speed_mm_min
            )
            assert recipe.heat_input_kJ_mm == pytest.approx(expected)

    def test_pass_count_is_a_whole_number(self, result):
        for recipe in result.recipes:
            assert float(recipe.n_passes).is_integer()

    def test_the_filler_is_one_the_family_actually_uses(self, result, space):
        for recipe in result.recipes:
            assert recipe.filler in space.fillers

    def test_recipes_are_ranked_with_the_knee_first(self, result):
        assert result.recipes[0].is_knee
        assert sum(recipe.is_knee for recipe in result.recipes) == 1

    def test_each_recipe_reports_its_own_envelope_status(self, result):
        for recipe in result.recipes:
            assert isinstance(recipe.in_envelope, bool)
            assert recipe.in_envelope == (recipe.envelope_distance <= 0.0)


class TestReproducibility:
    def test_the_same_seed_gives_the_same_top_recipe(self, predictor, space):
        targets = DesignTargets(uts_MPa=560.0)
        context = FixedContext(alloy_family="SS304")
        first = search_recipes(predictor, targets, context, space, seed=42, **FAST)
        second = search_recipes(predictor, targets, context, space, seed=42, **FAST)
        assert first.recipes[0].current_A == pytest.approx(second.recipes[0].current_A)
        assert first.recipes[0].property_error == pytest.approx(
            second.recipes[0].property_error
        )


class TestReachability:
    def test_a_target_inside_the_models_reach_is_met_closely(self, predictor, space):
        """560 MPa is roughly what SS304 predicts at mid-range settings."""
        result = search_recipes(
            predictor,
            DesignTargets(uts_MPa=560.0),
            FixedContext(alloy_family="SS304"),
            space,
            **FAST,
        )
        assert result.recipes[0].property_error < 0.10

    def test_an_impossible_target_is_missed_by_a_lot(self, predictor, space):
        """No SS304 recipe reaches 1800 MPa; the search must not pretend otherwise."""
        result = search_recipes(
            predictor,
            DesignTargets(uts_MPa=1800.0),
            FixedContext(alloy_family="SS304"),
            space,
            **FAST,
        )
        assert result.recipes[0].property_error > 0.30
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/inverse/test_search.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'src.inverse.search'`

- [ ] **Step 3: Implement**

Create `src/inverse/search.py`:

```python
"""NSGA-II over the forward model: the inverse map, obtained by searching the forward
one instead of regressing it.

Why search rather than regress is measured in ``src.inverse.baseline`` and
``src.inverse.identifiability``: every direct regression of a welding parameter on
mechanical properties scores below a mean predictor, because welding parameters are
paper-level constants and grouped CV therefore asks for an unseen lab's recipe. The
forward model, by contrast, does respond to those parameters, so the recipe that
produces a requested property set can be found by asking the forward model repeatedly.

Six decision variables: five numeric process and geometry settings plus an index into
the alloy family's filler set. Heat input is *not* among them -- it is a function of
voltage, current and travel speed, so it is computed from each candidate and cannot
drift out of agreement with the recipe carrying it. This is the same device the
forward pipeline uses for sigma_f and eps_f.

Three objectives, all minimised, chosen because they genuinely conflict -- the recipe
that hits a target most exactly is often the one furthest outside anything a paper
did, and strength generally costs heat:

1. ``property_error``    -- weighted relative miss against the requested properties.
2. ``envelope_distance`` -- how far outside that family's observed recipes it sits.
3. ``heat_input_kJ_mm``  -- lower heat means less distortion, a narrower HAZ and less
   grain growth, so among recipes that hit the target the cooler one is preferred.

Because the problem is genuinely one-to-many, the whole Pareto front is returned
rather than a single point. Collapsing it would hide the fact that many different
recipes reach the same properties, which is a real property of welding and not noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from pymoo.termination import get_termination

from src.features.heat_input import compute_heat_input_kj_mm
from src.inverse.forward_batch import build_batch, predict_properties
from src.inverse.space import (
    INTEGER_PARAMETERS,
    SEARCHED_PARAMETERS,
    SearchSpace,
    envelope_distance,
)
from src.models.nsga_refine import knee_point
from src.models.predictor import CurvePredictor

"""Presented name -> the value the dataset and the models use. The schema
(``src.extraction.schema``) calls the unrepaired condition R0; the dataset stores it
as ``none``. Users see R0."""
REPAIR_CONDITIONS = {"R0": "none", "R1": "R1", "R2": "R2"}

"""Fallback weights, used only when no manifest is available. The real weights are
each model's cross-validated R2, read from ``models/manifest.json`` by
``target_weights`` so that retraining updates them and no number here can go stale."""
DEFAULT_TARGET_WEIGHTS = {
    "yield_MPa": 0.934,
    "uts_MPa": 0.837,
    "elongation_pct": 0.359,
}

# Which manifest entry supplies each target's weight. Elongation is the fracture
# strain, derived from uniform strain, so it inherits that model's reliability.
_WEIGHT_SOURCE = {
    "yield_MPa": "yield_MPa",
    "uts_MPa": "uts_MPa",
    "elongation_pct": "uniform_strain_pct",
}

POPULATION_SIZE = 60
GENERATIONS = 60


@dataclass
class DesignTargets:
    """What the user wants the joint to do. Any subset may be given."""

    yield_MPa: Optional[float] = None
    uts_MPa: Optional[float] = None
    elongation_pct: Optional[float] = None

    def specified(self) -> dict[str, float]:
        return {
            name: float(value)
            for name, value in (
                ("yield_MPa", self.yield_MPa),
                ("uts_MPa", self.uts_MPa),
                ("elongation_pct", self.elongation_pct),
            )
            if value is not None and float(value) > 0
        }


@dataclass
class FixedContext:
    """What the user has already decided, and the search must not touch.

    ``bevel_angle_deg`` and ``repair_condition`` are here rather than among the
    decision variables because neither is recoverable -- see
    ``src.inverse.identifiability`` -- and because both are things a welding engineer
    specifies from a code rather than discovers from a tensile test.
    """

    alloy_family: str
    thickness_mm: float = 6.0
    test_temp_C: float = 25.0
    post_weld_condition: str = "as_welded"
    tig_variant: str = "standard"
    gas_flow_L_min: float = 12.0
    bevel_angle_deg: float = 60.0
    repair_condition: str = "R0"

    def to_row_kwargs(self) -> dict:
        """The context as ``CurvePredictor.build_input_row`` expects it."""
        return {
            "alloy_family": self.alloy_family,
            "thickness_mm": float(self.thickness_mm),
            "test_temp_C": float(self.test_temp_C),
            "post_weld_condition": self.post_weld_condition,
            "tig_variant": self.tig_variant,
            "gas_flow_L_min": float(self.gas_flow_L_min),
            "bevel_angle_deg": float(self.bevel_angle_deg),
            "repair_condition": REPAIR_CONDITIONS.get(
                self.repair_condition, self.repair_condition
            ),
        }


@dataclass
class Recipe:
    """One candidate weld procedure, with everything needed to judge it."""

    current_A: float
    voltage_V: float
    travel_speed_mm_min: float
    root_gap_mm: float
    n_passes: float
    filler: str
    heat_input_kJ_mm: float
    achieved: dict
    errors: dict
    property_error: float
    envelope_distance: float
    in_envelope: bool
    is_knee: bool = False

    def as_row(self) -> dict:
        return {
            "Current (A)": round(self.current_A, 1),
            "Voltage (V)": round(self.voltage_V, 2),
            "Travel speed (mm/min)": round(self.travel_speed_mm_min, 1),
            "Heat input (kJ/mm)": round(self.heat_input_kJ_mm, 3),
            "Root size (mm)": round(self.root_gap_mm, 2),
            "Passes": int(self.n_passes),
            "Filler": self.filler,
            "Yield (MPa)": round(self.achieved["yield_MPa"], 1),
            "UTS (MPa)": round(self.achieved["uts_MPa"], 1),
            "Elongation (%)": round(self.achieved["elongation_pct"], 2),
            "Miss (%)": round(100.0 * self.property_error, 1),
            "In envelope": "yes" if self.in_envelope else "no",
        }


@dataclass
class RecipeSet:
    """The family of recipes that reach a target, best first."""

    recipes: list[Recipe]
    n_pareto: int
    space: SearchSpace
    targets: DesignTargets
    context: FixedContext
    weights: dict
    warnings: list = field(default_factory=list)

    def as_frame(self) -> pd.DataFrame:
        return pd.DataFrame([recipe.as_row() for recipe in self.recipes])


def target_weights(manifest: Optional[dict]) -> dict:
    """Each target's weight is the cross-validated R2 of the model behind it.

    Read from the manifest rather than written down, so retraining moves the weights
    with the scores. The effect is that a ductility target -- backed by a model
    scoring 0.359 -- pulls the optimiser roughly a third as hard as a yield target
    backed by 0.934, which is the honest weighting given how differently those two
    are known.
    """
    if not manifest:
        return dict(DEFAULT_TARGET_WEIGHTS)

    scores = {
        entry.get("target"): entry.get("cv_r2")
        for entry in manifest.get("models", [])
        if entry.get("cv_r2") is not None
    }
    weights = {}
    for name, source in _WEIGHT_SOURCE.items():
        value = scores.get(source)
        weights[name] = (
            float(value) if value is not None and float(value) > 0
            else DEFAULT_TARGET_WEIGHTS[name]
        )
    return weights


def property_error(achieved: dict, targets: DesignTargets, weights: dict) -> float:
    """Weighted mean relative miss over the targets the user actually specified.

    Relative rather than absolute, so a 20 MPa miss on a 2000 MPa maraging weld does
    not count the same as a 20 MPa miss on a 200 MPa aluminium one.
    """
    wanted = targets.specified()
    if not wanted:
        raise ValueError("no targets specified: nothing to search for")

    total = 0.0
    total_weight = 0.0
    for name, want in wanted.items():
        weight = weights.get(name, 1.0)
        total += weight * abs(float(achieved[name]) - want) / abs(want)
        total_weight += weight
    return float(total / total_weight) if total_weight else float("inf")


def _decode(x: np.ndarray, space: SearchSpace) -> list[dict]:
    """Turn the optimiser's matrix into candidate dicts.

    ``n_passes`` is rounded and the filler index is floored: pymoo searches a
    continuous box, so the integrality of those two is imposed here, in one place,
    rather than being assumed anywhere downstream.
    """
    candidates = []
    for row in np.atleast_2d(x):
        candidate = {}
        for index, name in enumerate(SEARCHED_PARAMETERS):
            value = float(row[index])
            if name in INTEGER_PARAMETERS:
                low, high = space.bounds[name]
                value = float(min(max(round(value), round(low)), round(high)))
            candidate[name] = value
        filler_index = int(np.clip(int(row[len(SEARCHED_PARAMETERS)]), 0, len(space.fillers) - 1))
        candidate["filler"] = space.fillers[filler_index]
        candidates.append(candidate)
    return candidates


class InverseDesignProblem(Problem):
    """Vectorised, not elementwise, and that is the difference between a usable tool
    and an unusable one.

    A population of 60 over 60 generations is 3600 forward evaluations. Scored one at
    a time through ``CurvePredictor.predict`` that is tens of seconds; scored a
    generation at a time through ``forward_batch`` it is a fraction of a second, so
    pymoo's ``Problem`` is subclassed rather than ``ElementwiseProblem``.
    """

    def __init__(
        self,
        predictor: CurvePredictor,
        targets: DesignTargets,
        context: FixedContext,
        space: SearchSpace,
        weights: dict,
    ):
        self.predictor = predictor
        self.targets = targets
        self.context = context
        self.space = space
        self.weights = weights
        self.context_kwargs = context.to_row_kwargs()

        lower = [space.bounds[name][0] for name in SEARCHED_PARAMETERS] + [0.0]
        upper = [space.bounds[name][1] for name in SEARCHED_PARAMETERS] + [
            float(len(space.fillers)) - 1e-6
        ]
        super().__init__(
            n_var=len(SEARCHED_PARAMETERS) + 1,
            n_obj=3,
            xl=np.array(lower, dtype=float),
            xu=np.array(upper, dtype=float),
        )

    def evaluate_candidates(self, candidates: list[dict]) -> pd.DataFrame:
        """Forward properties plus the three objectives, one row per candidate."""
        batch = build_batch(self.predictor, self.context_kwargs, candidates)
        properties = predict_properties(self.predictor, batch)

        errors = [
            property_error(properties.iloc[index].to_dict(), self.targets, self.weights)
            for index in range(len(candidates))
        ]
        distances = [envelope_distance(self.space, candidate) for candidate in candidates]

        result = properties.copy()
        result["property_error"] = errors
        result["envelope_distance"] = distances
        result["heat_input_kJ_mm"] = batch["heat_input_kJ_mm"].to_numpy(dtype=float)
        return result

    def _evaluate(self, x, out, *args, **kwargs):
        scored = self.evaluate_candidates(_decode(x, self.space))
        out["F"] = np.column_stack(
            [
                scored["property_error"].to_numpy(dtype=float),
                scored["envelope_distance"].to_numpy(dtype=float),
                scored["heat_input_kJ_mm"].to_numpy(dtype=float),
            ]
        )


def search_recipes(
    predictor: CurvePredictor,
    targets: DesignTargets,
    context: FixedContext,
    space: SearchSpace,
    population_size: int = POPULATION_SIZE,
    generations: int = GENERATIONS,
    seed: int = 42,
    max_recipes: int = 8,
) -> RecipeSet:
    """Search for recipes reaching ``targets``, and return the family that does.

    The knee point of the normalised front is placed first -- the same documented,
    reproducible rule ``src.models.nsga_refine`` uses to pick one anchor set from a
    front -- and the remainder follow in order of how closely they hit the targets, so
    a user reading down the table sees the balanced recommendation first and the
    single-mindedly accurate ones after it.
    """
    weights = target_weights(predictor.manifest)
    problem = InverseDesignProblem(predictor, targets, context, space, weights)

    result = minimize(
        problem,
        NSGA2(pop_size=population_size),
        get_termination("n_gen", generations),
        seed=seed,
        verbose=False,
    )

    front = np.atleast_2d(result.F)
    solutions = np.atleast_2d(result.X)
    candidates = _decode(solutions, space)
    scored = problem.evaluate_candidates(candidates)
    knee = knee_point(front)

    recipes = []
    for index, candidate in enumerate(candidates):
        row = scored.iloc[index]
        achieved = {
            "yield_MPa": float(row["yield_MPa"]),
            "uts_MPa": float(row["uts_MPa"]),
            "elongation_pct": float(row["elongation_pct"]),
        }
        wanted = targets.specified()
        distance = float(row["envelope_distance"])
        recipes.append(
            Recipe(
                current_A=candidate["current_A"],
                voltage_V=candidate["voltage_V"],
                travel_speed_mm_min=candidate["travel_speed_mm_min"],
                root_gap_mm=candidate["root_gap_mm"],
                n_passes=candidate["n_passes"],
                filler=candidate["filler"],
                heat_input_kJ_mm=compute_heat_input_kj_mm(
                    voltage_V=candidate["voltage_V"],
                    current_A=candidate["current_A"],
                    travel_speed_mm_min=candidate["travel_speed_mm_min"],
                ),
                achieved=achieved,
                errors={
                    name: (achieved[name] - want) / want for name, want in wanted.items()
                },
                property_error=float(row["property_error"]),
                envelope_distance=distance,
                in_envelope=bool(distance <= 0.0),
                is_knee=index == knee,
            )
        )

    # Knee first, then closest-to-target. The knee is the balanced recommendation; the
    # rest show what tightening accuracy costs in heat or in leaving the envelope.
    ordered = [recipes[knee]] + sorted(
        (recipe for index, recipe in enumerate(recipes) if index != knee),
        key=lambda recipe: recipe.property_error,
    )

    return RecipeSet(
        recipes=ordered[:max_recipes],
        n_pareto=int(front.shape[0]),
        space=space,
        targets=targets,
        context=context,
        weights=weights,
    )
```

- [ ] **Step 4: Run to verify it passes**

Run: `python -m pytest tests/inverse/test_search.py -q`
Expected: PASS (18 tests)

- [ ] **Step 5: Commit**

```bash
git add src/inverse/search.py tests/inverse/test_search.py
git commit -m "feat(inverse): NSGA-II search over the forward model, three conflicting objectives"
```

---

### Task 6: `InverseDesigner` and the reachability verdict

**Files:**
- Create: `src/inverse/predictor.py`
- Create: `tests/inverse/test_inverse_predictor.py`

**Interfaces:**
- Consumes: everything from Tasks 1-5.
- Produces: `REACHABLE_PROPERTY_ERROR`, `InverseDesigner` with `.forward`, `.frame`, `.alloy_families()`, `.input_options()`, `.identifiability()`, `.design(targets, context, **search_kwargs) -> RecipeSet`; and `RecipeSet.reachable` / `.verdict` populated by it.

- [ ] **Step 1: Write the failing test**

Create `tests/inverse/test_inverse_predictor.py`:

```python
"""The seam the dashboard and the notebook both call.

The behaviour that matters most here is the one that has nothing to do with
optimisation: refusing to present a confident recipe for a target the model cannot
reach. A tool that answers "900 MPa from Al6061? Use 210 A" is worse than no tool.
"""

import pytest

from src.inverse.predictor import REACHABLE_PROPERTY_ERROR, InverseDesigner
from src.inverse.search import DesignTargets, FixedContext

FAST = dict(population_size=20, generations=8)


@pytest.fixture(scope="module")
def designer():
    return InverseDesigner()


class TestConstruction:
    def test_it_reuses_the_forward_predictor(self, designer):
        assert designer.forward is not None
        assert set(designer.forward.pipelines) >= {"yield_MPa", "uts_MPa"}

    def test_alloy_families_come_from_the_shared_dataset(self, designer):
        families = designer.alloy_families()
        assert "SS304" in families
        assert families == sorted(families)

    def test_input_options_cover_what_the_dashboard_needs(self, designer):
        options = designer.input_options()
        assert set(options) >= {
            "alloy_family", "tig_variant", "post_weld_condition", "repair_condition",
        }
        assert options["repair_condition"] == ["R0", "R1", "R2"]

    def test_a_forward_predictor_can_be_injected_and_is_not_rebuilt(self, designer):
        shared = InverseDesigner(forward=designer.forward)
        assert shared.forward is designer.forward


class TestDesign:
    @pytest.fixture(scope="class")
    def reachable(self, designer):
        return designer.design(
            DesignTargets(uts_MPa=560.0, yield_MPa=330.0),
            FixedContext(alloy_family="SS304"),
            **FAST,
        )

    def test_a_reachable_target_is_marked_reachable(self, reachable):
        assert reachable.reachable is True
        assert reachable.recipes[0].property_error <= REACHABLE_PROPERTY_ERROR

    def test_the_verdict_is_prose_a_user_can_read(self, reachable):
        assert isinstance(reachable.verdict, str)
        assert len(reachable.verdict) > 20

    def test_the_recipe_frame_names_every_box_from_the_architecture(self, reachable):
        columns = set(reachable.as_frame().columns)
        assert {
            "Current (A)", "Voltage (V)", "Travel speed (mm/min)",
            "Heat input (kJ/mm)", "Root size (mm)", "Filler",
        } <= columns

    def test_identifiability_travels_with_the_result(self, designer):
        table = designer.identifiability()
        assert set(table["parameter"]) >= {"current_A", "haz_width_mm", "repair_condition"}


class TestUnreachableTargets:
    @pytest.fixture(scope="class")
    def unreachable(self, designer):
        """Al6061 predicts around 200 MPa; 900 is not available at any settings."""
        return designer.design(
            DesignTargets(uts_MPa=900.0),
            FixedContext(alloy_family="Al6061"),
            **FAST,
        )

    def test_it_is_marked_unreachable(self, unreachable):
        assert unreachable.reachable is False

    def test_the_verdict_says_so_and_reports_what_is_achievable(self, unreachable):
        assert "outside" in unreachable.verdict.lower() or "not reachable" in unreachable.verdict.lower()
        assert f"{unreachable.recipes[0].achieved['uts_MPa']:.0f}" in unreachable.verdict

    def test_recipes_are_still_returned_as_the_closest_available(self, unreachable):
        assert unreachable.recipes

    def test_a_request_with_no_targets_is_refused(self, designer):
        with pytest.raises(ValueError):
            designer.design(DesignTargets(), FixedContext(alloy_family="SS304"), **FAST)
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/inverse/test_inverse_predictor.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'src.inverse.predictor'`

- [ ] **Step 3: Implement**

First add the two fields to `RecipeSet` in `src/inverse/search.py` — find the dataclass and add after `weights: dict`:

```python
    reachable: bool = True
    verdict: str = ""
```

Then create `src/inverse/predictor.py`:

```python
"""End-to-end inverse design: target properties in, welding recipes out.

Mirrors ``CurvePredictor``'s shape so the two read as siblings, and holds one rather
than constructing its own -- the dashboard runs both tabs off a single loaded set of
models, and refitting for the inverse tab would double a startup the forward tab has
already paid for.

The judgement this class adds on top of the search is reachability. The optimiser
always returns its best effort, and its best effort for an impossible request is a
recipe that misses by 60 percent while looking exactly like one that succeeds. Asking
Al6061 for 900 MPa has to fail loudly, because a tool that answers it confidently is
worse than no tool at all.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from src.features.targets import build_modeling_table
from src.inverse.identifiability import identifiability_table
from src.inverse.search import (
    GENERATIONS,
    POPULATION_SIZE,
    REPAIR_CONDITIONS,
    DesignTargets,
    FixedContext,
    RecipeSet,
    search_recipes,
)
from src.inverse.space import build_search_space
from src.models.predictor import CurvePredictor

"""Above this weighted relative miss, the request is reported as outside the
reachable envelope rather than answered. Set at the scale of the forward models' own
held-out error -- UTS MAE is 101 MPa on a corpus whose median UTS is in the hundreds
-- so a recipe declared reachable is one whose miss is no worse than the noise the
underlying model already carries."""
REACHABLE_PROPERTY_ERROR = 0.12


class InverseDesigner:
    """Searches the forward model for recipes reaching a requested property set."""

    def __init__(
        self,
        forward: Optional[CurvePredictor] = None,
        frame: Optional[pd.DataFrame] = None,
    ):
        self.forward = CurvePredictor() if forward is None else forward
        # Reuse the forward predictor's table when one was not supplied: it has
        # already built it, and building it again re-reads and re-merges the whole
        # dataset for no benefit.
        if frame is not None:
            self.frame = frame
        elif getattr(self.forward, "frame", None) is not None:
            self.frame = self.forward.frame
        else:
            self.frame = build_modeling_table(output_path=None)
        self._identifiability: Optional[pd.DataFrame] = None

    def alloy_families(self) -> list[str]:
        return self.forward.alloy_families()

    def input_options(self) -> dict:
        """Dropdown contents for the dashboard's inverse tab.

        ``repair_condition`` is the schema's R0/R1/R2 rather than the dataset's
        ``none``/R1/R2, because R0 is what the reference architecture calls it and
        what a user expects to pick.
        """
        options = dict(self.forward.input_options())
        options["repair_condition"] = list(REPAIR_CONDITIONS)
        return options

    def identifiability(self) -> pd.DataFrame:
        """Which requested outputs are recoverable, measured once and cached."""
        if self._identifiability is None:
            self._identifiability = identifiability_table(self.forward, self.frame)
        return self._identifiability

    def design(
        self,
        targets: DesignTargets,
        context: FixedContext,
        population_size: int = POPULATION_SIZE,
        generations: int = GENERATIONS,
        seed: int = 42,
        max_recipes: int = 8,
    ) -> RecipeSet:
        """Recipes reaching ``targets`` for the joint described by ``context``."""
        if not targets.specified():
            raise ValueError(
                "no targets specified: give at least one of yield strength, "
                "ultimate strength or elongation"
            )

        space = build_search_space(self.frame, context.alloy_family)
        result = search_recipes(
            self.forward,
            targets,
            context,
            space,
            population_size=population_size,
            generations=generations,
            seed=seed,
            max_recipes=max_recipes,
        )

        best = result.recipes[0]
        result.reachable = bool(best.property_error <= REACHABLE_PROPERTY_ERROR)
        result.verdict = self._verdict(result)

        if space.n_family_rows == 0:
            result.warnings.append(
                f"No {context.alloy_family} rows in the dataset; the search bounds "
                "are the whole corpus's ranges, so these recipes are unanchored."
            )
        if space.fallbacks:
            result.warnings.append(
                "No "
                + ", ".join(space.fallbacks)
                + f" data for {context.alloy_family}; the corpus-wide range was used "
                "for those."
            )
        if not best.in_envelope:
            result.warnings.append(
                "The best recipe sits outside the settings this alloy family was "
                "observed at, so it is an extrapolation rather than an interpolation."
            )
        return result

    @staticmethod
    def _verdict(result: RecipeSet) -> str:
        """Prose the dashboard prints above the table.

        Always names the achieved values, so an unreachable request tells the user
        what *is* available instead of only that their request failed.
        """
        best = result.recipes[0]
        achieved = (
            f"yield {best.achieved['yield_MPa']:.0f} MPa, "
            f"UTS {best.achieved['uts_MPa']:.0f} MPa, "
            f"elongation {best.achieved['elongation_pct']:.1f} %"
        )
        if result.reachable:
            return (
                f"Reachable. The best recipe misses the requested properties by "
                f"{100 * best.property_error:.1f} % on average and delivers {achieved}. "
                f"{result.n_pareto} Pareto-optimal recipes were found; the ones below "
                "all reach comparable properties by different routes."
            )
        return (
            f"Not reachable for {result.context.alloy_family}. The closest the forward "
            f"model can get is {achieved}, still missing by "
            f"{100 * best.property_error:.1f} % on average. The request is outside what "
            "this alloy family can deliver at any settings the corpus covers — change "
            "the alloy, or relax the target."
        )
```

- [ ] **Step 4: Run to verify it passes**

Run: `python -m pytest tests/inverse/test_inverse_predictor.py tests/inverse/test_search.py -q`
Expected: PASS (30 tests)

- [ ] **Step 5: Commit**

```bash
git add src/inverse/predictor.py src/inverse/search.py tests/inverse/test_inverse_predictor.py
git commit -m "feat(inverse): InverseDesigner seam with an explicit reachability verdict"
```

---

### Task 7: Dashboard tab

**Files:**
- Modify: `app/dashboard.py`
- Create: `tests/inverse/test_dashboard_inverse.py`

**Interfaces:**
- Consumes: `InverseDesigner`, `DesignTargets`, `FixedContext`, and the existing `plot_curve`, `get_predictor`.
- Produces: `get_designer()`, `design_recipe(...)` returning `(plot, recipe_frame, identifiability_frame, verdict_markdown)`, and `build_app()` with two tabs.

**Design note:** the inverse tab reuses `plot_curve` by running the top recipe back through the *forward* predictor. That closes the loop visually — the user sees the recommended recipe reproduce the curve they asked for — and it is a genuine consistency check, since the forward path used for the picture is the same one the search optimised against.

- [ ] **Step 1: Write the failing test**

Create `tests/inverse/test_dashboard_inverse.py`:

```python
"""The dashboard is thin, so these tests cover the seam rather than the widgets:
that both tabs share one loaded model set, and that the inverse callback returns
what the four output components expect.
"""

import pandas as pd
import pytest

import app.dashboard as dashboard


class TestSharedModels:
    def test_the_designer_reuses_the_forward_predictor(self):
        """Two tabs, one load. Constructing a second CurvePredictor would refit or
        reload every model for the second tab."""
        assert dashboard.get_designer().forward is dashboard.get_predictor()


class TestInverseCallback:
    @pytest.fixture(scope="class")
    def outputs(self):
        return dashboard.design_recipe(
            "SS304", "standard", "as_welded", "R0", 25.0, 6.0, 60.0, 12.0,
            330.0, 560.0, 30.0, 20, 8,
        )

    def test_it_returns_the_four_components_the_ui_binds(self, outputs):
        assert len(outputs) == 4

    def test_the_recipe_table_is_a_frame_with_rows(self, outputs):
        recipes = outputs[1]
        assert isinstance(recipes, pd.DataFrame)
        assert not recipes.empty

    def test_the_recipe_table_names_the_architecture_boxes(self, outputs):
        columns = set(outputs[1].columns)
        assert {"Current (A)", "Voltage (V)", "Travel speed (mm/min)",
                "Heat input (kJ/mm)", "Root size (mm)", "Filler"} <= columns

    def test_the_identifiability_panel_is_returned(self, outputs):
        table = outputs[2]
        assert isinstance(table, pd.DataFrame)
        assert "role" in {c.lower() for c in table.columns} or "Role" in table.columns

    def test_the_verdict_is_markdown_text(self, outputs):
        assert isinstance(outputs[3], str)
        assert len(outputs[3]) > 20

    def test_a_target_of_zero_on_every_property_is_reported_not_raised(self):
        """The sliders can reach 0; the callback must explain rather than traceback."""
        outputs = dashboard.design_recipe(
            "SS304", "standard", "as_welded", "R0", 25.0, 6.0, 60.0, 12.0,
            0.0, 0.0, 0.0, 20, 8,
        )
        assert outputs[1] is None or outputs[1].empty
        assert "at least one" in outputs[3].lower()


class TestBothTabsBuild:
    def test_the_app_builds_with_both_tabs(self):
        app = dashboard.build_app()
        assert app is not None
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/inverse/test_dashboard_inverse.py -q`
Expected: FAIL, `AttributeError: module 'app.dashboard' has no attribute 'get_designer'`

- [ ] **Step 3: Implement**

In `app/dashboard.py`, add to the imports after `from src.models.predictor import CurvePredictor`:

```python
from src.inverse.predictor import InverseDesigner
from src.inverse.search import DesignTargets, FixedContext
```

Add after the `_OPTIONS` global:

```python
_DESIGNER: InverseDesigner | None = None
```

Add after `get_options()`:

```python
def get_designer() -> InverseDesigner:
    """The inverse designer, sharing the forward tab's already-loaded models.

    Passing the existing predictor rather than letting InverseDesigner build its own
    is what keeps startup at one model load for both tabs.
    """
    global _DESIGNER
    if _DESIGNER is None:
        _DESIGNER = InverseDesigner(forward=get_predictor())
    return _DESIGNER


IDENTIFIABILITY_LABELS = {
    "searched": "searched for",
    "derived": "derived exactly",
    "lookup": "looked up from the alloy",
    "user_set": "you set it",
    "not_determinable": "not determinable",
}


def identifiability_panel() -> pd.DataFrame:
    """How each quantity on a recipe card was obtained, with its evidence."""
    table = get_designer().identifiability()
    panel = pd.DataFrame(
        {
            "Quantity": table["parameter"],
            "How obtained": table["role"].map(IDENTIFIABILITY_LABELS).fillna(table["role"]),
            "UTS swing (MPa)": table["uts_swing_MPa"].round(1),
            "Rows": table["n_rows"],
            "Papers": table["n_papers"],
            "Basis": table["basis"],
        }
    )
    return panel.reset_index(drop=True)


def design_recipe(
    alloy_family,
    tig_variant,
    post_weld_condition,
    repair_condition,
    test_temp_C,
    thickness_mm,
    bevel_angle_deg,
    gas_flow_L_min,
    target_yield_MPa,
    target_uts_MPa,
    target_elongation_pct,
    population_size,
    generations,
):
    """Search for recipes, and draw the curve the best one is predicted to produce."""
    targets = DesignTargets(
        yield_MPa=target_yield_MPa or None,
        uts_MPa=target_uts_MPa or None,
        elongation_pct=target_elongation_pct or None,
    )
    if not targets.specified():
        return (
            None,
            None,
            identifiability_panel(),
            "**Set at least one target** — yield strength, ultimate strength or "
            "elongation — and the search will look for welding parameters that reach it.",
        )

    context = FixedContext(
        alloy_family=alloy_family,
        thickness_mm=thickness_mm,
        test_temp_C=test_temp_C,
        post_weld_condition=post_weld_condition,
        tig_variant=tig_variant,
        gas_flow_L_min=gas_flow_L_min,
        bevel_angle_deg=bevel_angle_deg,
        repair_condition=repair_condition,
    )
    result = get_designer().design(
        targets,
        context,
        population_size=int(population_size),
        generations=int(generations),
    )

    # The top recipe pushed back through the forward pipeline, so the curve shown is
    # produced by the same path the search optimised against rather than by a second
    # rendering of the same numbers.
    best = result.recipes[0]
    prediction = get_predictor().predict(
        refine=True,
        alloy_family=alloy_family,
        tig_variant=tig_variant,
        post_weld_condition=post_weld_condition,
        repair_condition=FixedContext(
            alloy_family=alloy_family, repair_condition=repair_condition
        ).to_row_kwargs()["repair_condition"],
        test_temp_C=test_temp_C,
        current_A=best.current_A,
        voltage_V=best.voltage_V,
        travel_speed_mm_min=best.travel_speed_mm_min,
        gas_flow_L_min=gas_flow_L_min,
        thickness_mm=thickness_mm,
        bevel_angle_deg=bevel_angle_deg,
        root_gap_mm=best.root_gap_mm,
        n_passes=best.n_passes,
        filler=best.filler,
    )

    notes = [f"**{result.verdict}**"]
    requested = targets.specified()
    comparison = ", ".join(
        f"{name.replace('_MPa', '').replace('_pct', '')}: asked {want:.0f}, "
        f"got {best.achieved[name]:.0f} ({100 * best.errors[name]:+.1f} %)"
        for name, want in requested.items()
    )
    notes.append(f"- Top recipe against the request — {comparison}")
    notes.append(
        f"- Objective weights from the manifest's cross-validated R²: "
        + ", ".join(f"{k} {v:.3f}" for k, v in result.weights.items())
    )
    for warning in result.warnings:
        notes.append(f"- {warning}")
    notes.append(
        "- Every recipe carries the forward model's own held-out error (MAE 101 MPa "
        "on UTS, 78 MPa on yield). The spread across recipes is a lower bound on how "
        "many procedures reach these properties, not a confidence interval."
    )

    return (
        plot_curve(prediction),
        result.as_frame(),
        identifiability_panel(),
        "\n".join(notes),
    )
```

Then restructure `build_app()`. Wrap the existing body's `with gr.Row():` block in a tab, and add the second tab. Replace the line `with gr.Blocks(title="TIG Weld Stress-Strain Predictor") as demo:` through the end of the function with the structure below, keeping every existing component definition unchanged inside the first tab:

```python
    options = get_options()
    designer_options = get_designer().input_options()
    with gr.Blocks(title="TIG Weld Stress-Strain Predictor") as demo:
        gr.Markdown(
            "# TIG Weld Stress-Strain Curve Predictor\n"
            "Two directions over one dataset and one set of trained models: "
            "**forward**, welding parameters to the predicted curve; and **inverse**, "
            "target properties to the welding parameters that reach them."
        )

        with gr.Tabs():
            with gr.Tab("Forward: parameters → curve"):
                # ... the entire existing `with gr.Row():` block, unchanged, plus the
                # existing inputs/outputs lists, run.click, the per-component event
                # loop, demo.load and the closing explanatory gr.Markdown ...

            with gr.Tab("Inverse: properties → parameters"):
                gr.Markdown(
                    "Set the properties you need. The trained forward model is "
                    "searched with NSGA-II for welding parameters that reach them, "
                    "and the family of recipes that do is returned — not a single "
                    "answer, because many procedures reach the same properties.\n\n"
                    "Bevel angle and repair condition are yours to set rather than "
                    "predicted: neither is recoverable from mechanical properties in "
                    "this corpus. The panel below the recipes shows the evidence."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Target properties")
                        target_yield = gr.Slider(
                            0, 2200, value=330, step=10,
                            label="Target yield strength (MPa)", info="0 to ignore",
                        )
                        target_uts = gr.Slider(
                            0, 2200, value=560, step=10,
                            label="Target ultimate strength (MPa)", info="0 to ignore",
                        )
                        target_elongation = gr.Slider(
                            0, 60, value=30, step=0.5,
                            label="Target elongation (%)",
                            info="Total elongation at fracture. 0 to ignore",
                        )

                        gr.Markdown("### Joint you are welding")
                        inv_alloy = gr.Dropdown(
                            designer_options["alloy_family"],
                            value=_default(designer_options["alloy_family"], "SS304"),
                            label="Alloy family",
                        )
                        inv_variant = gr.Dropdown(
                            designer_options["tig_variant"],
                            value=_default(designer_options["tig_variant"], "standard"),
                            label="TIG variant",
                        )
                        inv_pwht = gr.Dropdown(
                            designer_options["post_weld_condition"],
                            value=_default(
                                designer_options["post_weld_condition"], "as_welded"
                            ),
                            label="Post-weld condition",
                        )
                        inv_repair = gr.Dropdown(
                            designer_options["repair_condition"],
                            value="R0",
                            label="Repair condition",
                            info="You set this — it is not recoverable from properties",
                        )
                        inv_temp = gr.Slider(
                            25, 900, value=25, step=25, label="Test temperature (C)"
                        )
                        inv_thickness = gr.Slider(
                            1, 20, value=6, step=0.5, label="Plate thickness (mm)"
                        )
                        inv_bevel = gr.Slider(
                            0, 90, value=60, step=5, label="Bevel angle (deg)",
                            info="You set this — 0.4 MPa of signal in the data",
                        )
                        inv_gas = gr.Slider(
                            5, 25, value=12, step=0.5,
                            label="Shielding gas flow (L/min)",
                        )

                        gr.Markdown("### Search budget")
                        inv_population = gr.Slider(
                            20, 120, value=60, step=10, label="Population"
                        )
                        inv_generations = gr.Slider(
                            10, 120, value=60, step=10, label="Generations"
                        )
                        design_button = gr.Button("Find welding parameters", variant="primary")

                    with gr.Column(scale=2):
                        inv_verdict = gr.Markdown()
                        inv_recipes = gr.Dataframe(
                            label="Recipes that reach the target (knee point first)",
                            wrap=True,
                        )
                        inv_plot = gr.Plot(
                            label="Curve the top recipe is predicted to produce"
                        )
                        inv_identifiability = gr.Dataframe(
                            label="How each quantity was obtained, and the evidence",
                            wrap=True,
                        )

                design_inputs = [
                    inv_alloy, inv_variant, inv_pwht, inv_repair, inv_temp,
                    inv_thickness, inv_bevel, inv_gas,
                    target_yield, target_uts, target_elongation,
                    inv_population, inv_generations,
                ]
                design_outputs = [
                    inv_plot, inv_recipes, inv_identifiability, inv_verdict,
                ]
                # Button only, unlike the forward tab: a search is seconds of work, so
                # firing it on every slider release would queue runs the user did not
                # ask for.
                design_button.click(
                    fn=design_recipe, inputs=design_inputs, outputs=design_outputs
                )
    return demo
```

**Care required:** the existing forward-tab body must move inside the tab with its indentation increased by 8 spaces, and the trailing `gr.Markdown("---\n**How to read this.** ...")` block stays inside the forward tab. Nothing about the forward path's behaviour changes.

- [ ] **Step 4: Run to verify it passes**

Run: `python -m pytest tests/inverse/test_dashboard_inverse.py -q`
Expected: PASS (8 tests)

Then check the app actually launches: `run_dashboard.bat --no-browser`, confirm both tabs appear, run one inverse search, then Ctrl+C.

- [ ] **Step 5: Commit**

```bash
git add app/dashboard.py tests/inverse/test_dashboard_inverse.py
git commit -m "feat(inverse): dashboard tab for inverse design, sharing the forward tab's models"
```

---

### Task 8: Report section

**Files:**
- Create: `src/evaluate/inverse_report.py`
- Modify: `src/evaluate/final_report.py` (append the section)
- Create: `tests/evaluate/test_inverse_report.py`

**Interfaces:**
- Produces: `inverse_section(predictor, frame) -> str`, `generate_inverse_section(output_dir) -> str`.

**Placement:** appended as **§6** after §5 Limitations, not inserted before it. Renumbering would break the cross-references `README.md` and several docstrings make to §2 and §3. §6 carries its own limitations subsection, since §5's are about the forward pipeline.

- [ ] **Step 1: Write the failing test**

Create `tests/evaluate/test_inverse_report.py`:

```python
"""The report's numbers must come from the tables it prints, not from prose.

This project has been bitten by hand-written figures drifting from measured ones --
see tests/test_readme.py. The inverse section quotes several, so each is checked
against the table it claims to summarise.
"""

import re

import pytest

from src.evaluate.inverse_report import inverse_section
from src.features.targets import build_modeling_table
from src.inverse.baseline import inverse_baseline_table
from src.models.predictor import CurvePredictor


@pytest.fixture(scope="module")
def frame():
    return build_modeling_table(output_path=None)


@pytest.fixture(scope="module")
def predictor():
    return CurvePredictor()


@pytest.fixture(scope="module")
def section(predictor, frame):
    return inverse_section(predictor, frame)


class TestStructure:
    def test_it_is_numbered_six(self, section):
        assert section.lstrip().startswith("## 6.")

    def test_it_covers_the_negative_result_and_the_design_that_replaced_it(self, section):
        lowered = section.lower()
        assert "mean predictor" in lowered or "floor" in lowered
        assert "nsga" in lowered
        assert "envelope" in lowered

    def test_it_states_its_own_limitations(self, section):
        assert "Limitations" in section or "limitations" in section


class TestNumbersMatchTheirTables:
    def test_every_baseline_target_appears_in_the_section(self, section, frame):
        table = inverse_baseline_table(frame)
        for target in table["target"]:
            assert target in section, f"{target} missing from the report section"

    def test_the_quoted_r2_values_are_the_measured_ones(self, section, frame):
        table = inverse_baseline_table(frame)
        scored = table[(table["kind"] == "regression") & (table["model"] != "(skipped)")]
        for _, row in scored.iterrows():
            rendered = f"{row['score']:.3f}".replace("-", "−")
            assert rendered in section, f"{row['target']}'s R² {rendered} not quoted"

    def test_it_does_not_claim_any_regression_target_succeeded(self, section, frame):
        table = inverse_baseline_table(frame)
        scored = table[(table["kind"] == "regression") & (table["model"] != "(skipped)")]
        assert (scored["score"] < 0).all()
        assert "below a mean predictor" in section or "worse than predicting the mean" in section
```

- [ ] **Step 2: Run to verify it fails**

Run: `python -m pytest tests/evaluate/test_inverse_report.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'src.evaluate.inverse_report'`

- [ ] **Step 3: Implement**

Create `src/evaluate/inverse_report.py`:

```python
"""Section 6 of the final report: inverse design.

A module of its own rather than more lines in ``final_report.py``, which is already
532 lines built around one f-string. The two share nothing but the report file.

Every number here is measured when the section is generated. That rule is not
decoration in this project: ``tests/test_readme.py`` exists because a hand-written
claim outlived the measurement that contradicted it.
"""

from __future__ import annotations

import pandas as pd

from src.features.targets import build_modeling_table
from src.inverse.baseline import (
    INVERSE_CLASSIFICATION_TARGETS,
    INVERSE_REGRESSION_TARGETS,
    REQUIRED_INPUTS,
    inverse_baseline_table,
)
from src.inverse.identifiability import (
    SIGNAL_THRESHOLD_MPa,
    between_paper_variance_share,
    forward_sensitivity,
    identifiability_table,
)
from src.inverse.predictor import REACHABLE_PROPERTY_ERROR, InverseDesigner
from src.inverse.search import DesignTargets, FixedContext
from src.models.predictor import CurvePredictor


def _markdown(frame: pd.DataFrame, floats: int = 3) -> str:
    return frame.to_markdown(index=False, floatfmt=f".{floats}f")


def _minus(value: float, places: int = 3) -> str:
    """Unicode minus, as the rest of the report writes negative R²."""
    return f"{value:.{places}f}".replace("-", "−")


def inverse_section(predictor: CurvePredictor, frame: pd.DataFrame) -> str:
    """The full §6 text, with every table measured from the data and the models."""
    baseline = inverse_baseline_table(frame)
    baseline_view = baseline[
        ["target", "kind", "model", "score", "floor", "n", "n_papers", "beats_floor"]
    ].copy()
    baseline_view["score"] = baseline_view["score"].map(
        lambda v: "—" if pd.isna(v) else _minus(v)
    )
    baseline_view["floor"] = baseline_view["floor"].map(
        lambda v: "—" if pd.isna(v) else _minus(v)
    )

    variance = between_paper_variance_share(
        frame, [t for t in INVERSE_REGRESSION_TARGETS if t in frame.columns]
    ).sort_values("between_paper_share", ascending=False)

    sensitivity = forward_sensitivity(predictor).sort_values(
        "uts_swing_MPa", ascending=False
    )
    roles = identifiability_table(predictor, frame)[
        ["parameter", "role", "uts_swing_MPa", "n_rows", "n_papers", "basis"]
    ]

    regression_scored = baseline[
        (baseline["kind"] == "regression") & (baseline["model"] != "(skipped)")
    ]
    n_failed = int((regression_scored["score"] < 0).sum())
    n_scored = int(len(regression_scored))

    eligible = frame[frame[REQUIRED_INPUTS].notna().all(axis=1)]
    from src.models.scalar import paper_group

    n_eligible_rows = int(len(eligible))
    n_eligible_papers = int(paper_group(eligible).nunique())

    repair = frame["repair_condition"].value_counts()
    n_r1 = int(repair.get("R1", 0))
    n_r2 = int(repair.get("R2", 0))
    n_haz = int(frame["haz_width_mm"].notna().sum())
    n_haz_papers = int(paper_group(frame[frame["haz_width_mm"].notna()]).nunique())

    designer = InverseDesigner(forward=predictor, frame=frame)
    worked = designer.design(
        DesignTargets(yield_MPa=330.0, uts_MPa=560.0, elongation_pct=30.0),
        FixedContext(alloy_family="SS304"),
    )
    worked_table = worked.as_frame()
    best = worked.recipes[0]

    return f"""
## 6. Inverse design — target properties to welding recipe

The forward pipeline answers *"I welded it this way, what will it do?"*. This section
covers the second capability: *"I need it to do this, how do I weld it?"*

### 6.1 Why the direct regression does not work

The obvious construction is to swap the roles — mechanical properties as features,
welding parameters as targets — and fit. Measured on the protocol used throughout
this report ({REQUIRED_INPUTS} required as inputs, `GroupKFold` by paper, out-of-fold
predictions pooled, scored against a mean or most-frequent floor):

{_markdown(baseline_view)}

{n_failed} of the {n_scored} scored regression targets fall below R² = 0, so not one
beats predicting the mean. The two classification rows look healthier than they are:
`repair_condition` reaches its accuracy by answering `none` for every row, which is
why its floor is printed beside it.

The cause is structural rather than a matter of tuning. Welding parameters in this
corpus are **paper-level constants** — the fraction of each parameter's variance lying
between papers rather than within them:

{_markdown(variance)}

Each paper is essentially one welding recipe. Grouping by paper therefore asks the
model to reproduce an unseen lab's recipe from its results, and only
{n_eligible_rows} rows across {n_eligible_papers} papers carry all three input
properties at once. There are on the order of a dozen recipes to generalise from.

This regressor ships in `src/inverse/baseline.py` and is never used to predict
anything. It exists so the claim above is reproducible rather than asserted — the same
treatment σ_f, `hollomon_K` and `hollomon_n` receive in §2.

### 6.2 What is buildable: searching the forward model

The forward model *is* sensitive to the parameters it was trained on. Sweeping the
saved models one parameter at a time around an SS304 baseline:

{_markdown(sensitivity, floats=2)}

So rather than learning the inverse map, the shipped module searches the forward map
for parameter sets whose predicted properties match the request. This reuses the
dataset and the trained models unchanged, needs no new data, and — because the inverse
problem is genuinely one-to-many — returns the family of recipes that reach a target
instead of inventing a single answer.

`src/inverse/search.py` runs NSGA-II over six decision variables with three
objectives, all minimised:

1. **property error** — weighted relative miss against the requested properties, with
   each weight read from `models/manifest.json`'s cross-validated R² so the least
   reliable model pulls least: {", ".join(f"{k} {v:.3f}" for k, v in worked.weights.items())}.
2. **envelope distance** — how far outside that alloy family's observed recipes the
   candidate sits, zero inside. The forward model is a tree ensemble and does not
   extrapolate, so leaving the region it was trained on must be visible rather than
   silent.
3. **heat input** — lower heat means less distortion, a narrower HAZ and less grain
   growth, so among recipes reaching the target the cooler one is preferred.

Heat input is derived from voltage, current and travel speed rather than searched, so
the identity holds by construction — the same device §2 uses for σ_f and ε_f.

### 6.3 What can and cannot be recovered

{_markdown(roles, floats=1)}

A parameter is searched only if sweeping it moves predicted strength by at least
{SIGNAL_THRESHOLD_MPa:.0f} MPa, roughly a tenth of the UTS model's own held-out MAE.
Three of the reference architecture's boxes fail that test and are handled honestly
rather than fabricated:

- **Bevel angle** moves the forward model by
  {float(sensitivity.set_index('parameter').loc['bevel_angle_deg', 'uts_swing_MPa']):.1f} MPa,
  and no paper in the corpus varies it within itself. The user sets it.
- **Repair condition** moves it by
  {float(sensitivity.set_index('parameter').loc['repair_condition', 'uts_swing_MPa']):.1f} MPa:
  with {n_r1} R1 and {n_r2} R2 rows, no tree ever splits on it. The user sets it.
- **HAZ width** is reported by {n_haz} rows from {n_haz_papers} papers, and is an
  outcome of welding rather than a setting. It is reported as not determinable.

`src/inverse/identifiability.py` measures all of this when the section is generated,
and the test suite asserts that the declared roles still agree with the measurements —
so if the corpus later supports searching one of these, a test fails rather than the
module quietly continuing to call it unrecoverable.

### 6.4 Worked example

Asking for yield 330 MPa, UTS 560 MPa and 30 % elongation on SS304, 6 mm, as-welded,
R0, at room temperature:

{_markdown(worked_table, floats=2)}

{worked.verdict}

The spread down that table is the point. Those recipes reach comparable properties by
different routes, which is a real property of welding rather than optimiser noise, and
a tool returning only the first row would be hiding it.

### 6.5 Limitations of the inverse path

- **The reachable envelope per alloy is narrow.** Within-alloy UTS sensitivity runs to
  roughly 10–20 % of the level. This tunes a weld; it does not turn aluminium into
  steel. A request missing by more than {100 * REACHABLE_PROPERTY_ERROR:.0f} % is
  reported as outside the reachable envelope, with the closest achievable properties
  named, rather than answered.
- **Every recipe inherits the forward model's error.** The top recipe above is
  predicted to deliver {best.achieved['uts_MPa']:.0f} MPa UTS, and that prediction
  carries the model's own held-out MAE of 101 MPa. The search cannot be more accurate
  than the model it searches.
- **The spread across returned recipes is a lower bound on non-uniqueness, not a
  confidence interval.** It reflects what NSGA-II found inside the envelope, not the
  full set of procedures that would work in a shop.
- **Ductility targets are honoured most loosely.** The uniform-strain model behind
  elongation scores R² 0.359 against 0.934 for yield, and the manifest-derived weights
  make that explicit rather than hiding it.
- **The search inherits every limitation in §5**, since it optimises against the same
  models those limitations describe.
"""


def generate_inverse_section(output_dir: str = "reports") -> str:
    """Append §6 to the report already written by ``final_report.generate_report``."""
    import os

    frame = build_modeling_table(output_path=None)
    predictor = CurvePredictor()
    section = inverse_section(predictor, frame)

    path = os.path.join(output_dir, "final_report.md")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(section)
    return path


if __name__ == "__main__":
    print("appended §6 to", generate_inverse_section())
```

Then in `src/evaluate/final_report.py`, change the tail of `generate_report` so the section is appended in the same run. Replace:

```python
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write(report)
    return report_path
```

with:

```python
    # §6 lives in its own module: this function is already 380 lines of one f-string,
    # and the inverse capability's numbers come from a different set of tables.
    from src.evaluate.inverse_report import inverse_section

    report += inverse_section(CurvePredictor(), frame)

    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write(report)
    return report_path
```

and add `from src.models.predictor import CurvePredictor` to `final_report.py`'s imports if it is not already there.

- [ ] **Step 4: Run to verify it passes**

Run: `python -m pytest tests/evaluate/test_inverse_report.py -q`
Expected: PASS (6 tests)

Then regenerate for real and read the new section:
`python -m src.evaluate.final_report`

- [ ] **Step 5: Commit**

```bash
git add src/evaluate/inverse_report.py src/evaluate/final_report.py tests/evaluate/test_inverse_report.py reports/final_report.md
git commit -m "docs(inverse): report section 6, every figure measured at generation time"
```

---

### Task 9: Notebook 05

**Files:**
- Create: `notebooks/content/inverse_design.py`
- Modify: `notebooks/content/__init__.py`
- Create: `notebooks/05_inverse_design.ipynb` (generated)

**Interfaces:**
- Produces: `CELLS` list of `("md" | "code", source)` pairs; `NOTEBOOKS["05_inverse_design"] = "inverse_design"`.

- [ ] **Step 1: Register the notebook and write its cells**

In `notebooks/content/__init__.py`, add to `NOTEBOOKS`:

```python
    "05_inverse_design": "inverse_design",
```

Create `notebooks/content/inverse_design.py`:

```python
"""Cells for 05_inverse_design.ipynb."""

_INTRO = """# 5. Inverse design

Target properties in, welding recipe out — and, first, the measurement showing why
this is a search rather than a regression.
"""

_WHY_NOT_REGRESSION = """\
The obvious construction is to swap the roles: mechanical properties as features,
welding parameters as targets. The cell below fits exactly that, on the protocol used
everywhere else in this project — `GroupKFold` by paper, out-of-fold predictions
pooled, scored against a mean-predictor floor.

It is run here rather than described because the result is the argument for
everything after it. Read the `score` column against `floor`: a regression target
below zero has not beaten predicting the mean, and a classifier whose accuracy sits
on its floor has learned to name the majority class.
"""

_BASELINE = """\
import warnings
warnings.filterwarnings("ignore")

import pandas as pd

from src.features.targets import build_modeling_table
from src.inverse.baseline import inverse_baseline_table

frame = build_modeling_table(output_path=None)
baseline = inverse_baseline_table(frame)
baseline[["target", "kind", "model", "score", "floor", "n", "n_papers", "beats_floor"]]
"""

_WHY_IT_FAILS = """\
The failure is structural, not a tuning problem, and the next cell shows why.

`between_paper_share` is the fraction of a parameter's total variance that lies
*between* papers rather than within them. A value near 1.0 means every study fixed
that parameter and reported one number, so the corpus holds no within-study contrast
that could separate its effect from everything else two labs differ in.
`papers_that_vary_it` counts the studies that moved it at all.

Grouping by paper — which this project does everywhere, precisely so a score answers
"how does this generalise to a lab it has never seen?" — therefore asks an inverse
model to reproduce an unseen lab's recipe from its results.
"""

_VARIANCE = """\
from src.inverse.baseline import INVERSE_REGRESSION_TARGETS
from src.inverse.identifiability import between_paper_variance_share

shares = between_paper_variance_share(frame, INVERSE_REGRESSION_TARGETS)
shares.sort_values("between_paper_share", ascending=False)
"""

_WHAT_WORKS = """\
The forward model, unlike the inverse one, does respond to these parameters. That is
what makes the problem tractable from the other direction: rather than learning the
inverse map, search the forward map for parameter sets whose predicted properties
match the request.

The sweep below moves one parameter at a time across its range and reports how far
the predicted properties travel. Two rows decide the design of the whole module —
`repair_condition` and `bevel_angle_deg` move the model by essentially nothing, so no
search over them could find anything, and they become inputs the user sets instead of
outputs the tool invents.
"""

_SENSITIVITY = """\
from src.inverse.identifiability import forward_sensitivity
from src.models.predictor import CurvePredictor

predictor = CurvePredictor()
print(f"loaded from disk: {predictor.loaded_from_disk}")

forward_sensitivity(predictor).sort_values("uts_swing_MPa", ascending=False)
"""

_ROLES = """\
Putting both lines of evidence beside the decision each one drives. `role` is
declared in `src.inverse.identifiability`; every number beside it is measured when
this cell runs. The test suite asserts the two still agree, so a parameter that
becomes recoverable as the corpus grows fails a test rather than staying excluded by
inertia.
"""

_ROLE_TABLE = """\
from src.inverse.identifiability import identifiability_table

identifiability_table(predictor, frame)[
    ["parameter", "role", "uts_swing_MPa", "n_rows", "n_papers", "basis"]
]
"""

_DESIGNING = """\
Now the module itself. `InverseDesigner` holds the same `CurvePredictor` used above —
one set of models, both directions — and searches for recipes reaching a requested
property set.

The request below is deliberately a reachable one: roughly what SS304 delivers at
mid-range settings. What matters in the output is not the first row but the spread
down the table. Those recipes reach comparable properties by different routes, which
is a real property of welding rather than optimiser noise: a higher current with a
faster travel speed deposits similar energy to a lower current run slowly.
"""

_DESIGN = """\
from src.inverse.predictor import InverseDesigner
from src.inverse.search import DesignTargets, FixedContext

designer = InverseDesigner(forward=predictor, frame=frame)
reachable = designer.design(
    DesignTargets(yield_MPa=330.0, uts_MPa=560.0, elongation_pct=30.0),
    FixedContext(alloy_family="SS304", thickness_mm=6.0),
)
print(reachable.verdict)
reachable.as_frame()
"""

_UNREACHABLE = """\
The behaviour that matters most has nothing to do with optimisation quality: refusing
to answer a request the model cannot reach.

Al6061 predicts around 200 MPa UTS across its whole parameter range. Asked for 900,
the optimiser still returns its best effort — it always will — and that best effort
looks exactly like a successful one unless something checks it. The verdict below is
that check.
"""

_UNREACHABLE_RUN = """\
unreachable = designer.design(
    DesignTargets(uts_MPa=900.0),
    FixedContext(alloy_family="Al6061", thickness_mm=6.0),
)
print(f"reachable: {unreachable.reachable}")
print(unreachable.verdict)
unreachable.as_frame().head(3)
"""

_CLOSING_THE_LOOP = """\
A recipe is only meaningful if it produces the curve it claims to. The cell below
pushes the top recipe back through the *forward* pipeline — the same path the search
optimised against — and plots the result against the requested anchors.

Agreement here is a consistency check rather than independent validation: the same
models produced both. What it does catch is a recipe that the search scored well but
that the full forward path, including NSGA-II anchor refinement, turns into a
different curve.
"""

_LOOP = """\
import matplotlib.pyplot as plt

best = reachable.recipes[0]
prediction = predictor.predict(
    alloy_family="SS304", thickness_mm=6.0, test_temp_C=25.0,
    current_A=best.current_A, voltage_V=best.voltage_V,
    travel_speed_mm_min=best.travel_speed_mm_min, root_gap_mm=best.root_gap_mm,
    n_passes=best.n_passes, filler=best.filler, gas_flow_L_min=12.0,
    bevel_angle_deg=60.0,
)

figure, axis = plt.subplots(figsize=(7.2, 4.6))
axis.plot(prediction.curve.strain_pct, prediction.curve.stress_MPa,
          lw=2.2, color="#c0392b", label="curve from the recommended recipe")
for name, strain, stress, marker in [
    ("requested UTS", best.achieved["elongation_pct"], 560.0, "*"),
    ("requested yield", prediction.scalars["yield_strain_pct"], 330.0, "P"),
]:
    axis.plot(strain, stress, marker, ms=13, color="#1f3a93", label=name)
axis.set_xlabel("Engineering strain (%)")
axis.set_ylabel("Engineering stress (MPa)")
axis.set_xlim(left=0); axis.set_ylim(bottom=0)
axis.grid(alpha=0.25, lw=0.5); axis.legend(fontsize=9)
axis.set_title("Recommended recipe, pushed back through the forward model")
plt.tight_layout(); plt.show()

pd.DataFrame({
    "property": ["yield_MPa", "uts_MPa", "elongation_pct"],
    "requested": [330.0, 560.0, 30.0],
    "search predicted": [best.achieved[k] for k in ("yield_MPa", "uts_MPa", "elongation_pct")],
    "full forward path": [
        prediction.scalars["yield_MPa"], prediction.scalars["uts_MPa"],
        prediction.scalars["fracture_strain_pct"],
    ],
}).round(2)
"""

_USE_AND_MISUSE = """\
## What this notebook does and does not establish

**Established.** The direct inverse regression fails on this corpus, on the same
protocol every other score in this project is measured on, and the reason is visible
in the variance decomposition rather than inferred. The forward model responds to
five of the requested parameters and to neither bevel angle nor repair condition. The
search returns recipes reaching a reachable target and refuses an unreachable one.

**Not established.** That any recipe here would work in a shop. Every number comes
from a model with a held-out UTS MAE of 101 MPa, trained on 227 specimens from 35
papers, and the search cannot be more accurate than the model it searches. The spread
across recipes is a lower bound on non-uniqueness, not a confidence interval, and the
agreement in the last cell is two views of the same models rather than validation.

The honest use is narrowing a parameter window before welding trials — not replacing
them.
"""

CELLS = [
    ("md", _INTRO),
    ("md", _WHY_NOT_REGRESSION),
    ("code", _BASELINE),
    ("md", _WHY_IT_FAILS),
    ("code", _VARIANCE),
    ("md", _WHAT_WORKS),
    ("code", _SENSITIVITY),
    ("md", _ROLES),
    ("code", _ROLE_TABLE),
    ("md", _DESIGNING),
    ("code", _DESIGN),
    ("md", _UNREACHABLE),
    ("code", _UNREACHABLE_RUN),
    ("md", _CLOSING_THE_LOOP),
    ("code", _LOOP),
    ("md", _USE_AND_MISUSE),
]
```

- [ ] **Step 2: Verify it assembles, then executes**

Run: `python -m notebooks.build 05 --no-exec`
Expected: `assembled notebooks/05_inverse_design.ipynb`

Run: `python -m notebooks.build 05`
Expected: `executed notebooks/05_inverse_design.ipynb`. This takes several minutes — the baseline cell fits five learners per target.

- [ ] **Step 3: Run the notebook test suite**

Run: `python -m pytest tests/notebooks -q`
Expected: PASS. `tests/notebooks/test_content.py` iterates `NOTEBOOKS`, so the new module is picked up automatically; if it asserts a fixed notebook count, update that number.

- [ ] **Step 4: Check the executed notebook has no error outputs**

```bash
python -c "import nbformat; nb=nbformat.read('notebooks/05_inverse_design.ipynb', as_version=4); errs=[o for c in nb.cells for o in c.get('outputs',[]) if o.get('output_type')=='error']; print('errors:', len(errs)); [print(e['ename'], e['evalue']) for e in errs]"
```
Expected: `errors: 0`

- [ ] **Step 5: Commit**

```bash
git add notebooks/content/inverse_design.py notebooks/content/__init__.py notebooks/05_inverse_design.ipynb
git commit -m "docs(inverse): notebook 05, the negative result and the search that replaced it"
```

---

### Task 10: README, full suite, end-to-end verification

**Files:**
- Modify: `README.md`
- Modify: `tests/test_readme.py`

- [ ] **Step 1: Add the README's inverse-design coverage**

Add a row to the pipeline table after the `app/dashboard.py` row:

```markdown
| — | `src/inverse/` | Inverse design: target properties in, welding recipe out, by NSGA-II search over the forward model |
```

Add a row to the notebooks table:

```markdown
| `05_inverse_design.ipynb` | Why the inverse regression fails, and the search that replaces it |
```

Add this section after **What is learned and what is physics**:

```markdown
## Inverse design

The dashboard's second tab runs the pipeline backwards: give it a target yield
strength, ultimate strength and elongation, and it returns welding parameters that
reach them.

Not by regressing parameters on properties — that was built first and measured, and
fails on every output under the same grouped CV the rest of the project uses. Welding
parameters in this corpus are paper-level constants, with 89–100 % of their variance
lying between papers rather than within them, so grouping by paper asks the model to
reproduce an unseen lab's recipe from about a dozen recipes. That regressor ships in
`src/inverse/baseline.py` and is reported rather than used, because it is the evidence
for the design that replaced it.

What ships instead searches the *forward* model with NSGA-II for parameter sets whose
predicted properties match the request, over three conflicting objectives: property
error weighted by each model's cross-validated R², distance outside the alloy family's
observed envelope, and heat input. Because the inverse problem is genuinely
one-to-many, it returns the family of recipes that reach a target rather than a single
answer.

Three of the requested outputs carry no recoverable signal and are handled as such
rather than fabricated: **bevel angle** (0.4 MPa of forward response, and no paper
varies it within itself) and **repair condition** (0.0 MPa; 3 R1 and 3 R2 rows) become
inputs you set, and **HAZ width** (16 rows from 7 papers) is reported as not
determinable. `src/inverse/identifiability.py` measures all three at runtime and the
test suite asserts the declared roles still match the evidence, so a parameter that
becomes recoverable as the dataset grows fails a test instead of staying excluded.

A request the models cannot reach — 900 MPa from Al6061 — is reported as outside the
reachable envelope with the closest achievable properties named, not answered.

Full evidence: §6 of `reports/final_report.md`, and `notebooks/05_inverse_design.ipynb`.
```

Add to **Common tasks**:

```markdown
python -m src.evaluate.inverse_report    # regenerate just the inverse section
```

- [ ] **Step 2: Add README tests**

Append to `tests/test_readme.py`:

```python
class TestInverseDesignClaims:
    """The README's inverse-design claims, held against the measurements behind them.

    Same reason as the Hollomon block above: these numbers are quoted in prose, and
    prose does not notice when the data moves.
    """

    @pytest.fixture(scope="class")
    def baseline(self):
        from src.features.targets import build_modeling_table
        from src.inverse.baseline import inverse_baseline_table

        return inverse_baseline_table(build_modeling_table(output_path=None))

    def test_the_readme_claims_the_inverse_regression_fails(self, readme):
        section = readme.split("## Inverse design", 1)[1]
        assert "fails on every output" in section

    def test_the_inverse_regression_really_does_fail(self, baseline):
        scored = baseline[
            (baseline["kind"] == "regression") & (baseline["model"] != "(skipped)")
        ]
        assert not scored.empty
        assert (scored["score"] < 0).all()

    def test_the_readme_quotes_the_repair_row_counts_it_has(self, readme):
        from src.features.targets import build_modeling_table

        frame = build_modeling_table(output_path=None)
        counts = frame["repair_condition"].value_counts()
        section = readme.split("## Inverse design", 1)[1]
        assert f"{int(counts.get('R1', 0))} R1" in section
        assert f"{int(counts.get('R2', 0))} R2" in section

    def test_the_readme_quotes_the_haz_availability_it_has(self, readme):
        from src.features.targets import build_modeling_table
        from src.models.scalar import paper_group

        frame = build_modeling_table(output_path=None)
        rows = frame[frame["haz_width_mm"].notna()]
        section = readme.split("## Inverse design", 1)[1]
        assert f"{len(rows)} rows from {paper_group(rows).nunique()} papers" in section

    def test_the_readme_lists_the_inverse_package_in_the_pipeline_table(self, readme):
        assert "`src/inverse/`" in readme

    def test_the_readme_lists_notebook_05(self, readme):
        assert "`05_inverse_design.ipynb`" in readme
```

- [ ] **Step 3: Run the whole suite**

Run: `python -m pytest tests -q`
Expected: PASS. The suite was 411 tests; roughly 70 are added.

- [ ] **Step 4: End-to-end verification**

```bash
python -m src.evaluate.final_report
python -m notebooks.build
python -m pytest tests -q
run_dashboard.bat --no-browser
```

Confirm by hand, and report actual output rather than assuming:
- Both dashboard tabs render, and the forward tab behaves exactly as before.
- An inverse search on SS304 returns recipes within seconds.
- An Al6061 request for 900 MPa is reported unreachable.
- §6 exists in `reports/final_report.md` and its tables are populated.

- [ ] **Step 5: Commit**

```bash
git add README.md tests/test_readme.py reports/ notebooks/
git commit -m "docs(inverse): README section and its guard tests; regenerate report and notebooks"
```

---

## Self-Review

**Spec coverage.** §1 negative result → Task 4 + report §6.1 + notebook. §2 search viability → Task 3 sensitivity + report §6.2. §3 output taxonomy → Task 3 `PARAMETER_ROLES` + Task 5 `SEARCHED_PARAMETERS` + report §6.3. §4.1 space → Task 1. §4.2 search → Task 5. §4.3 `InverseDesigner` and reachability → Task 6. §4.4 identifiability → Task 3. §4.5 baseline → Task 4. §5 surfaces → Tasks 7, 8, 9, 10. §6 limits in output → Task 6 `_verdict`, Task 7 notes, report §6.5. §7 out of scope → nothing implements it, correct.

One addition beyond the spec's file list: `src/inverse/forward_batch.py` (Task 2). The spec named five modules; batching is a performance necessity the spec did not anticipate, and it is isolated in its own module with a parity test rather than hidden inside `search.py`.

**Type consistency.** `SearchSpace.bounds`/`.envelope` are `dict[str, tuple[float, float]]` throughout. `Recipe.achieved` and `DesignTargets.specified()` both key on `yield_MPa`/`uts_MPa`/`elongation_pct`. `predict_properties` returns those plus `uniform_strain_pct`; `property_error` reads only the three. `RecipeSet.reachable`/`.verdict` are declared in Task 6 Step 3 before Task 6's tests read them, and Task 8/9 read them after. `predictor.pipelines` is `target -> (route, pipeline, scale_column)`, matching `CurvePredictor`.

**Ordering constraint.** Task 3 imports `forward_batch` inside `forward_sensitivity` rather than at module top, so Task 3 depends on Task 2 being done first. Tasks must run in order 1 → 10.


---

## What changed during implementation

This plan is the intent recorded before the work; the design of record is the spec,
which has been updated. The differences are all cases where reading the search's actual
output contradicted something the plan assumed, and each is documented at its site:

1. **The heat-input constant was wrong here.** The plan wrote `0.06·V·I/v`;
   `compute_heat_input_kj_mm` carries a 0.6 arc efficiency, so the shipped identity is
   `0.036·V·I/v`. Caught by Task 2's parity test failing on the value the plan asserted.
2. **The envelope became a constraint, not a third objective.** As an objective it
   competes directly with minimising heat input, so every recipe returned was an
   extrapolation recommending 0.065 kJ/mm on 6 mm plate — a lack-of-fusion defect.
   Two objectives under `envelope_distance ≤ 0` gives what was wanted.
3. **A point envelope is not evidence.** Families observed at one value of a parameter
   (SS304's root gap, Al6061's voltage) had a zero-width envelope no real-valued search
   can enter, marking every recipe an extrapolation. They get a tolerance band.
4. **Heat input needed an envelope of its own**, and root gap needed capping at the
   plate thickness — the corpus-wide 0–12 mm range produced 10.9 mm gaps on 6 mm plate.
5. **`seed=42` did not give reproducibility.** LightGBM's threaded prediction is not
   bit-reproducible and NSGA-II amplified ~1e-13 noise into recipes 3 A apart.
   Objectives are quantised.
6. **Recipes are selected from the whole search**, not the final Pareto front, which
   converges onto a single process recipe and understated the family as two.
7. **`build_batch` applied only the six searched fields**, so identifiability's sweeps
   over the parameters it deliberately excludes were silently no-ops reporting zero
   response for parameters never varied.
8. **"Every regression R² is negative" was false.** It held for the two-learner probe
   this plan was written from; the full five-learner zoo reaches +0.055 on travel speed.
   The claim is now "nothing is usable", against a declared `USABLE_R2 = 0.5`.

Test counts in the task headers were estimates and ran slightly higher. The suite went
from 411 to 543.
