"""Stage 1: predict scalar mechanical properties from welding parameters.

Compares the four learners named in the reference architecture -- Decision Tree,
Random Forest, XGBoost, LightGBM -- against a Ridge baseline, per target.

The Ridge baseline is not decoration. With 227 rows spanning 27 alloy families,
gradient boosting can easily score worse than a linear model, and without the
baseline in the table there is no evidence that the ensembles earned their
complexity.

Validation is ``GroupKFold`` grouped by source paper. Rows from one paper share a
base alloy, an operator, a machine and a calibration, so random K-fold would place
near-duplicate rows in both train and test and inflate R-squared. Grouping by paper
answers the question that matters for a predictive model: how well does this
generalize to a weld it has never seen from a lab it has never seen?

Categorical handling differs by model family on purpose: one-hot for the linear
baseline, which cannot use an arbitrary integer ordering, and ordinal codes for the
tree ensembles, which split on thresholds and would be hobbled by 70+ sparse
one-hot columns at this sample size.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.features.targets import FEATURE_COLUMNS_CATEGORICAL, FEATURE_COLUMNS_NUMERIC

RANDOM_STATE = 42

# A target needs at least this many distinct papers to support grouped CV. Below it
# every fold trains on a handful of labs and the score is noise.
MIN_GROUPS_FOR_CV = 6

# Folds are capped by the number of available groups.
MAX_FOLDS = 5


@dataclass
class FoldResult:
    target: str
    model: str
    r2: float
    rmse: float
    mae: float
    n_train: int
    n_test: int


def paper_group(frame: pd.DataFrame) -> pd.Series:
    """Group label for CV: the paper, not the specimen."""
    return frame["paper_id"].str.replace(r"_.*", "", regex=True)


def _numeric_branch() -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )


def _numeric_branch_trees() -> Pipeline:
    # Trees need no scaling; the missingness indicator is still useful because
    # "this paper did not report voltage" is itself informative.
    return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True))])


def build_preprocessor(kind: str) -> ColumnTransformer:
    """Return the preprocessor for ``'linear'`` or ``'tree'`` models."""
    if kind == "linear":
        categorical = Pipeline(
            [
                ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
            ]
        )
        numeric = _numeric_branch()
    else:
        categorical = Pipeline(
            [
                ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                (
                    "encode",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value", unknown_value=-1
                    ),
                ),
            ]
        )
        numeric = _numeric_branch_trees()

    return ColumnTransformer(
        [
            ("num", numeric, FEATURE_COLUMNS_NUMERIC),
            ("cat", categorical, FEATURE_COLUMNS_CATEGORICAL),
        ],
        remainder="drop",
    )


def model_zoo() -> dict[str, tuple[str, object]]:
    """The five candidates, each paired with the preprocessor kind it needs."""
    return {
        "Ridge (baseline)": (
            "linear",
            RidgeCV(alphas=np.logspace(-3, 3, 25)),
        ),
        "DecisionTree": (
            "tree",
            DecisionTreeRegressor(
                max_depth=6, min_samples_leaf=4, random_state=RANDOM_STATE
            ),
        ),
        "RandomForest": (
            "tree",
            RandomForestRegressor(
                n_estimators=500,
                min_samples_leaf=2,
                max_features=0.7,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
        "XGBoost": (
            "tree",
            XGBRegressor(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=1.0,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbosity=0,
            ),
        ),
        "LightGBM": (
            "tree",
            LGBMRegressor(
                n_estimators=500,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=5,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=1.0,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=-1,
            ),
        ),
    }


"""Targets spanning more than roughly an order of magnitude are fitted in log
space. Squared error on a raw target that runs from 50 to 2159 MPa is dominated by
the few strongest specimens, so the model optimises them at the expense of everything
else; in log space a 10 percent error counts the same at both ends, which is how
strength prediction is actually judged."""
LOG_TARGETS = {
    "uts_MPa",
    "yield_MPa",
    "fracture_MPa",
    "hollomon_K",
    "toughness_MJ_m3",
}


def make_pipeline(name: str, target: Optional[str] = None) -> Pipeline:
    kind, estimator = model_zoo()[name]
    if target in LOG_TARGETS:
        estimator = TransformedTargetRegressor(
            regressor=estimator, func=np.log, inverse_func=np.exp
        )
    return Pipeline([("prep", build_preprocessor(kind)), ("model", estimator)])


"""Absolute targets that are better predicted indirectly, as a ratio to the parent
metal's property, then multiplied back.

Measured under GroupKFold by paper, scored on the same absolute quantity and the
same rows:

    uts_MPa              direct R2 0.317 -> indirect 0.837   (MAE 190 -> 101 MPa)
    yield_MPa            direct R2 0.679 -> indirect 0.934   (MAE 197 ->  78 MPa)
    fracture_strain_pct  direct R2 0.030 -> indirect 0.325   (MAE 10.0 -> 7.0 %)

The reason is transfer. Absolute weld strength spans 50-2159 MPa across 27 alloy
families, so a model must learn each family's level before it can learn what welding
does. The retained fraction is roughly scale-free -- a weld holding 85 percent of its
parent does so whether the parent is 300 MPa aluminium or 2000 MPa maraging steel --
so every row informs every other row, and the family level arrives as a known input
rather than something to be inferred.

Maps absolute target -> (ratio target, scale column). For the three routes above the
scale is a parent-metal property and therefore a known input, which is what the
transfer argument rests on. ``fracture_MPa`` is the exception: its scale is ``uts_MPa``,
itself predicted at inference, so its score here is an upper bound rather than an
end-to-end figure. See its entry below.
"""
INDIRECT_ROUTES = {
    "uts_MPa": ("joint_efficiency_uts", "base_uts_MPa"),
    "yield_MPa": ("joint_efficiency_yield", "base_yield_MPa"),
    "fracture_strain_pct": ("ductility_ratio", "base_elongation_pct"),
    # Reporting only -- the shipped path is the constant POST_UTS_DROP_RATIO, and
    # fracture_MPa is absent from ANCHOR_MODELS, so nothing fits this route. It is
    # declared so evaluate_absolute_target emits the direct-vs-indirect comparison
    # on an aligned row set. Note the scale column is a *predicted* quantity here,
    # unlike the parent-metal columns above.
    "fracture_MPa": ("post_uts_drop_ratio", "uts_MPa"),
}


def _out_of_fold_predictions(
    frame: pd.DataFrame, target: str, model: str, splitter: GroupKFold, groups: pd.Series
) -> np.ndarray:
    y = frame[target].to_numpy(dtype=float)
    predictions = np.full(len(frame), np.nan)
    for train_index, test_index in splitter.split(frame, y, groups):
        pipeline = make_pipeline(model, target)
        pipeline.fit(frame.iloc[train_index], y[train_index])
        predictions[test_index] = pipeline.predict(frame.iloc[test_index])
    return predictions


def _usable_rows_and_groups(
    frame: pd.DataFrame, target: str
) -> tuple[pd.DataFrame, pd.Series, int]:
    """Row selection and paper groups shared by every grouped-CV entry point.

    Drops rows missing ``target``, then -- for ``LOG_TARGETS`` -- rows that are
    non-positive, since those targets are fit in log space and a non-positive value
    has no log. This used to be duplicated: ``cross_validate_target`` applied the
    filter and ``out_of_fold_predictions`` did not, so a caller asking for a
    LOG_TARGETS member with any non-positive row got a different row set (and, in
    practice, a crash out of sklearn's finite-value check on ``log(0)``) than the one
    behind the reported score. One function, called from both places, so that gap
    cannot reopen by one of the two being edited without the other.
    """
    usable = frame[frame[target].notna()].copy()
    if target in LOG_TARGETS:
        usable = usable[usable[target] > 0]
    groups = paper_group(usable)
    return usable, groups, groups.nunique()


def out_of_fold_predictions(
    frame: pd.DataFrame, target: str, model: str
) -> tuple[np.ndarray, np.ndarray]:
    """Measured values and their out-of-fold predictions, grouped by paper.

    A public seam over the same machinery the scoring functions use: row selection
    and grouping come from ``_usable_rows_and_groups``, the same helper
    ``cross_validate_target`` calls, so a diagnostic caller gets held-out
    predictions over the identical rows and folds behind the reported scores --
    not a second copy of that selection logic liable to drift from it.

    Raises ``ValueError`` if ``target`` has fewer than ``MIN_GROUPS_FOR_CV`` papers,
    the same floor ``cross_validate_target`` applies before it will report a score,
    rather than letting ``GroupKFold`` fail on too few groups to split.
    """
    usable, groups, n_groups = _usable_rows_and_groups(frame, target)
    if n_groups < MIN_GROUPS_FOR_CV:
        raise ValueError(
            f"{target} has {n_groups} papers; below the {MIN_GROUPS_FOR_CV}-group "
            "minimum for grouped CV"
        )
    splitter = GroupKFold(n_splits=min(MAX_FOLDS, n_groups))
    predictions = _out_of_fold_predictions(usable, target, model, splitter, groups)
    return usable[target].to_numpy(dtype=float), predictions


def evaluate_absolute_target(
    frame: pd.DataFrame,
    target: str,
    models: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Score direct and indirect routes for one absolute target, comparably.

    Both routes are evaluated on the identical row set -- the intersection of rows
    usable by each -- so the R-squared values can be placed side by side. Without
    that alignment the ratio route would be scored on a different denominator and the
    comparison would be meaningless.
    """
    if target not in INDIRECT_ROUTES:
        return cross_validate_target(frame, target, models)

    ratio_target, scale_column = INDIRECT_ROUTES[target]
    direct_rows = frame[frame[target].notna()]
    if target in LOG_TARGETS:
        direct_rows = direct_rows[direct_rows[target] > 0]
    ratio_rows = frame[frame[ratio_target].notna() & frame[scale_column].notna()]
    common = direct_rows.index.intersection(ratio_rows.index)
    if len(common) < 10:
        return cross_validate_target(frame, target, models)

    aligned = frame.loc[common]
    groups = paper_group(aligned)
    n_groups = groups.nunique()
    if n_groups < MIN_GROUPS_FOR_CV:
        return cross_validate_target(frame, target, models)

    splitter = GroupKFold(n_splits=min(MAX_FOLDS, n_groups))
    truth = aligned[target].to_numpy(dtype=float)
    scale = aligned[scale_column].to_numpy(dtype=float)

    results = []
    for name in models or list(model_zoo()):
        for route in ("direct", "indirect"):
            if route == "direct":
                predicted = _out_of_fold_predictions(
                    aligned, target, name, splitter, groups
                )
            else:
                predicted = (
                    _out_of_fold_predictions(
                        aligned, ratio_target, name, splitter, groups
                    )
                    * scale
                )

            valid = np.isfinite(predicted)
            results.append(
                {
                    "target": target,
                    "model": name,
                    "route": route,
                    "r2": float(r2_score(truth[valid], predicted[valid])),
                    "rmse": float(
                        np.sqrt(mean_squared_error(truth[valid], predicted[valid]))
                    ),
                    "mae": float(mean_absolute_error(truth[valid], predicted[valid])),
                    "n": int(valid.sum()),
                    "n_papers": int(n_groups),
                    "note": "" if route == "direct" else f"= {ratio_target} x {scale_column}",
                }
            )

    predictions = np.full(len(aligned), np.nan)
    for train_index, test_index in splitter.split(aligned, truth, groups):
        dummy = DummyRegressor(strategy="mean").fit(
            aligned.iloc[train_index], truth[train_index]
        )
        predictions[test_index] = dummy.predict(aligned.iloc[test_index])
    valid = np.isfinite(predictions)
    results.append(
        {
            "target": target,
            "model": "Mean predictor",
            "route": "direct",
            "r2": float(r2_score(truth[valid], predictions[valid])),
            "rmse": float(np.sqrt(mean_squared_error(truth[valid], predictions[valid]))),
            "mae": float(mean_absolute_error(truth[valid], predictions[valid])),
            "n": int(valid.sum()),
            "n_papers": int(n_groups),
            "note": "reference floor",
        }
    )
    return pd.DataFrame(results)


def evaluate_constant_ratio_route(
    frame: pd.DataFrame, target: str = "fracture_MPa"
) -> dict:
    """Score the *constant*-ratio route for one absolute target, out of fold.

    This is the route the pipeline actually ships for ``fracture_MPa``: no regression
    at all, just a fixed ratio times a scale column. It needs its own scorer because
    ``evaluate_absolute_target`` only compares *learned* routes, so the number
    justifying the branch's central decision -- taking sigma_f as a constant fraction
    of sigma_u rather than regressing it -- was otherwise a literal no code reproduced.

    The constant is re-derived from each training fold's median rather than taken from
    the global ``POST_UTS_DROP_RATIO``. Using the shipped global constant here would
    score a value fitted on the test fold's own ratios, which is exactly the leak
    grouped CV exists to prevent; the shipped inference path may use the global median
    because at inference there is no test fold to leak from.

    Rows are aligned the same way ``evaluate_absolute_target`` aligns them -- the
    intersection of rows carrying the absolute target and rows carrying both the ratio
    and its scale -- so this R-squared sits beside the direct and regressed-ratio
    figures on an identical row set.
    """
    if target not in INDIRECT_ROUTES:
        raise ValueError(f"{target} has no ratio route to hold constant")

    ratio_target, scale_column = INDIRECT_ROUTES[target]
    direct_rows = frame[frame[target].notna()]
    ratio_rows = frame[frame[ratio_target].notna() & frame[scale_column].notna()]
    common = direct_rows.index.intersection(ratio_rows.index)
    aligned = frame.loc[common]

    groups = paper_group(aligned)
    n_groups = groups.nunique()
    if len(aligned) < 10 or n_groups < MIN_GROUPS_FOR_CV:
        raise ValueError(
            f"{target} has {len(aligned)} aligned rows over {n_groups} papers; "
            f"below the {MIN_GROUPS_FOR_CV}-group minimum for grouped CV"
        )

    truth = aligned[target].to_numpy(dtype=float)
    ratio = aligned[ratio_target].to_numpy(dtype=float)
    scale = aligned[scale_column].to_numpy(dtype=float)

    splitter = GroupKFold(n_splits=min(MAX_FOLDS, n_groups))
    predictions = np.full(len(aligned), np.nan)
    fold_constants = []
    for train_index, test_index in splitter.split(aligned, truth, groups):
        constant = float(np.median(ratio[train_index]))
        fold_constants.append(constant)
        predictions[test_index] = constant * scale[test_index]

    valid = np.isfinite(predictions)
    return {
        "target": target,
        "model": f"constant {ratio_target}",
        "route": "constant",
        "r2": float(r2_score(truth[valid], predictions[valid])),
        "rmse": float(np.sqrt(mean_squared_error(truth[valid], predictions[valid]))),
        "mae": float(mean_absolute_error(truth[valid], predictions[valid])),
        "n": int(valid.sum()),
        "n_papers": int(n_groups),
        "n_violations": int((predictions[valid] > scale[valid]).sum()),
        "fold_constants": [round(c, 4) for c in fold_constants],
        "note": f"= median({ratio_target}) per training fold x {scale_column}",
    }


def cross_validate_target(
    frame: pd.DataFrame,
    target: str,
    models: Optional[list[str]] = None,
) -> pd.DataFrame:
    """Grouped cross-validation of every model on one target.

    Returns one row per (model, fold). Out-of-fold predictions are pooled before
    scoring rather than averaging per-fold R-squared: with folds of 8-40 rows,
    per-fold R-squared is extremely unstable and averaging it is misleading.
    """
    usable, groups, n_groups = _usable_rows_and_groups(frame, target)

    if n_groups < MIN_GROUPS_FOR_CV:
        return pd.DataFrame(
            [
                {
                    "target": target,
                    "model": "(skipped)",
                    "route": "direct",
                    "r2": np.nan,
                    "rmse": np.nan,
                    "mae": np.nan,
                    "n": len(usable),
                    "n_papers": n_groups,
                    "note": f"only {n_groups} papers; below the {MIN_GROUPS_FOR_CV}-group "
                            "minimum for grouped CV",
                }
            ]
        )

    n_splits = min(MAX_FOLDS, n_groups)
    splitter = GroupKFold(n_splits=n_splits)
    y = usable[target].to_numpy(dtype=float)

    results = []
    for name in models or list(model_zoo()):
        predictions = np.full(len(usable), np.nan)
        for train_index, test_index in splitter.split(usable, y, groups):
            pipeline = make_pipeline(name, target)
            pipeline.fit(usable.iloc[train_index], y[train_index])
            predictions[test_index] = pipeline.predict(usable.iloc[test_index])

        valid = ~np.isnan(predictions)
        results.append(
            {
                "target": target,
                "model": name,
                "route": "direct",
                "r2": float(r2_score(y[valid], predictions[valid])),
                "rmse": float(np.sqrt(mean_squared_error(y[valid], predictions[valid]))),
                "mae": float(mean_absolute_error(y[valid], predictions[valid])),
                "n": int(valid.sum()),
                "n_papers": int(n_groups),
                "note": "",
            }
        )

    # A mean-only predictor: any model failing to beat this has learned nothing.
    predictions = np.full(len(usable), np.nan)
    for train_index, test_index in splitter.split(usable, y, groups):
        dummy = DummyRegressor(strategy="mean").fit(
            usable.iloc[train_index], y[train_index]
        )
        predictions[test_index] = dummy.predict(usable.iloc[test_index])
    valid = ~np.isnan(predictions)
    results.append(
        {
            "target": target,
            "model": "Mean predictor",
            "route": "direct",
            "r2": float(r2_score(y[valid], predictions[valid])),
            "rmse": float(np.sqrt(mean_squared_error(y[valid], predictions[valid]))),
            "mae": float(mean_absolute_error(y[valid], predictions[valid])),
            "n": int(valid.sum()),
            "n_papers": int(n_groups),
            "note": "reference floor",
        }
    )

    return pd.DataFrame(results)


def compare_all_targets(frame: pd.DataFrame, targets: list[str]) -> pd.DataFrame:
    """Run the model comparison across every requested target.

    Absolute targets with a defined indirect route are evaluated both ways on an
    aligned row set; everything else is evaluated directly.
    """
    return pd.concat(
        [evaluate_absolute_target(frame, target) for target in targets],
        ignore_index=True,
    )


def best_model_per_target(comparison: pd.DataFrame) -> pd.DataFrame:
    """Pick the highest-R-squared real (model, route) per target."""
    real = comparison[
        ~comparison["model"].isin(["Mean predictor", "(skipped)"])
    ].dropna(subset=["r2"])
    if real.empty:
        return real
    return real.loc[real.groupby("target")["r2"].idxmax()].reset_index(drop=True)


def fit_final_model(frame: pd.DataFrame, target: str, model_name: str) -> Pipeline:
    """Fit the chosen model on every available row for that target."""
    usable = frame[frame[target].notna()]
    pipeline = make_pipeline(model_name, target)
    pipeline.fit(usable, usable[target].to_numpy(dtype=float))
    return pipeline
