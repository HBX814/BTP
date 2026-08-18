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

"""The bar for a predicted welding parameter being worth acting on.

Deliberately generous -- R2 0.5 still leaves half the variance unexplained, and no
one would set a travel speed from a model that missed half of it. It exists because
"every score is negative" turned out to be the wrong summary of this table and a
threshold is the honest way to state what is actually true: nothing here is usable,
which is a weaker and more accurate claim than nothing here is positive.

Measured on the full ``model_zoo`` rather than a couple of learners, which is where
the distinction came from. Against RandomForest and Ridge alone every regression
target does score below zero; add the Decision Tree and travel speed reaches 0.055,
clearing its own floor while still explaining 5 percent of the variance.
"""
USABLE_R2 = 0.5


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
                n_estimators=400,
                min_samples_leaf=1,
                random_state=RANDOM_STATE,
                n_jobs=-1,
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

    y = (
        usable[target].to_numpy()
        if is_classification
        else usable[target].to_numpy(dtype=float)
    )
    splitter = GroupKFold(n_splits=min(MAX_FOLDS, n_papers))
    zoo = classifier_zoo() if is_classification else model_zoo()

    best = None
    for name, (branch, estimator) in zoo.items():
        predictions = np.full(
            len(usable), np.nan, dtype=object if is_classification else float
        )
        for train_index, test_index in splitter.split(usable, y, groups):
            # A fold whose training half holds one class cannot be fitted, and
            # scoring the rest of the folds without it is still informative.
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

    predictions = np.full(
        len(usable), np.nan, dtype=object if is_classification else float
    )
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
