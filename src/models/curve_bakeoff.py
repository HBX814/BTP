"""Leave-one-paper-out comparison of the three curve-reconstruction tracks.

Leave-one-*paper*-out rather than leave-one-curve-out: several papers contribute
4-6 curves from a single figure that differ only in one welding parameter, so
holding out a single curve leaves its near-twins in the training set and reports an
accuracy the model does not have.

Anchors come from the Stage-1 predictions for the held-out paper, not from its true
values, so the reported curve error is the error a user would actually see.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.curves.clean import NORMALIZED_GRID
from src.features.targets import build_modeling_table
from src.models.curve import (
    POST_UTS_DROP_RATIO,
    UNIFORM_TO_FRACTURE_STRAIN_RATIO,
    CurveAnchors,
    FunctionalPCACurveModel,
    analytic_curve,
    build_curve_from_shape,
    curve_errors,
    curve_matrix,
)
from src.models.scalar import (
    INDIRECT_ROUTES,
    MAX_FOLDS,
    make_pipeline,
    paper_group,
)

CLEAN_CURVE_DIR = "data/curves_clean"

# The scalars a curve is built from, paired with the model chosen for each in
# Stage 1. Absolute strengths use the indirect ratio route, which measured far
# better under grouped CV.
#
# uniform_strain_pct uses RandomForest even though a single DecisionTree scored
# marginally higher in cross-validation (0.469 vs 0.359). A lone tree fitted to 43
# rows is piecewise-constant over a handful of leaves, so it cannot interpolate: it
# returned exactly 7.70 percent for Al6061, P92/304L at 650 C and Ti6Al4V alike,
# which is useless in a dashboard where the user varies inputs and expects the
# output to respond. At n=43 a 0.11 R-squared gap is well inside the noise band,
# whereas the degeneracy is systematic. The DecisionTree result stays in the
# comparison table as the cross-validation winner.
#
# fracture_MPa is absent on purpose. Direct regression on it scored R2 0.119 against
# a -0.014 floor and violated sigma_f <= sigma_u on 5 of 43 rows; sigma_u x
# POST_UTS_DROP_RATIO scores 0.708 on the same rows with no violations. See that
# constant's docstring in curve.py for the full comparison.
ANCHOR_MODELS = {
    "yield_MPa": "LightGBM",
    "uts_MPa": "LightGBM",
    "uniform_strain_pct": "RandomForest",
    "fracture_strain_pct": "Ridge (baseline)",
}

# The subset of ANCHOR_MODELS that is actually regressed. ANCHOR_MODELS still lists
# fracture_strain_pct because it documents the complete anchor set and the manifest
# reports it, but predictor.py and train.py both skip it and derive it instead.
# Iterating the dict wholesale here meant the bake-off fitted a Ridge model for it
# and scored a pipeline no user could get, which is how the previously reported
# end-to-end error came to describe an unshipped configuration.
FITTED_ANCHORS = ("yield_MPa", "uts_MPa", "uniform_strain_pct")


def default_coefficient_regressor():
    """Regressor for one PCA coefficient, including the feature preprocessor.

    The coefficient regressors receive the raw specimen frame, so each needs its own
    preprocessing stage; a bare estimator would be handed alloy-family strings.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline

    from src.models.scalar import RANDOM_STATE, build_preprocessor

    return Pipeline(
        [
            ("prep", build_preprocessor("tree")),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=300,
                    min_samples_leaf=2,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def load_clean_curves(names: list[str], directory: str = CLEAN_CURVE_DIR) -> dict:
    curves = {}
    for name in names:
        path = os.path.join(directory, name)
        if os.path.exists(path):
            curves[name] = pd.read_csv(path)
    return curves


def _predict_anchor(
    train: pd.DataFrame, test: pd.DataFrame, target: str, model: str
) -> np.ndarray:
    """Predict one anchor for the held-out rows, via its indirect route if defined."""
    if target in INDIRECT_ROUTES:
        ratio_target, scale_column = INDIRECT_ROUTES[target]
        usable = train[train[ratio_target].notna() & train[scale_column].notna()]
        if len(usable) >= 10:
            pipeline = make_pipeline(model, ratio_target)
            pipeline.fit(usable, usable[ratio_target].to_numpy(dtype=float))
            scale = test[scale_column].to_numpy(dtype=float)
            return pipeline.predict(test) * scale

    usable = train[train[target].notna()]
    if usable.empty:
        return np.full(len(test), np.nan)
    pipeline = make_pipeline(model, target)
    pipeline.fit(usable, usable[target].to_numpy(dtype=float))
    return pipeline.predict(test)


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


def run_bakeoff(
    frame: Optional[pd.DataFrame] = None,
    regressor_factory: Optional[Callable] = None,
    output_path: Optional[str] = "reports/curve_bakeoff.csv",
    oracle_anchors: bool = False,
) -> pd.DataFrame:
    """Score every track on every curve, holding out one paper at a time.

    ``oracle_anchors=True`` substitutes each curve's *measured* scalars for the
    Stage-1 predictions. That isolates shape error from anchor error: the honest
    number is the predicted-anchor run, but the oracle run says whether remaining
    error lives in the curve model or upstream in the scalar models, which is what
    determines where further work pays off.
    """
    if frame is None:
        frame = build_modeling_table()

    curve_rows = frame[frame["curve_file"].notna() & frame["fracture_MPa"].notna()].copy()
    curves = load_clean_curves(curve_rows["curve_file"].tolist())
    curve_rows = curve_rows[curve_rows["curve_file"].isin(curves)].reset_index(drop=True)

    shapes, names = curve_matrix({n: curves[n] for n in curve_rows["curve_file"]})
    name_to_row = {name: index for index, name in enumerate(names)}

    if regressor_factory is None:
        regressor_factory = default_coefficient_regressor

    groups = paper_group(curve_rows)
    splitter = GroupKFold(n_splits=min(MAX_FOLDS, groups.nunique()))

    records = []
    for train_index, test_index in splitter.split(curve_rows, groups=groups):
        train_rows = curve_rows.iloc[train_index]
        test_rows = curve_rows.iloc[test_index]

        # Stage-1 anchors are trained on every non-held-out specimen, not just those
        # carrying curves, which is how the deployed pipeline works.
        held_out_papers = set(groups.iloc[test_index])
        scalar_train = frame[~paper_group(frame).isin(held_out_papers)]

        predicted = {
            target: _predict_anchor(
                scalar_train, test_rows, target, ANCHOR_MODELS[target]
            )
            for target in FITTED_ANCHORS
        }

        train_shapes = shapes[[name_to_row[n] for n in train_rows["curve_file"]]]
        fpca = FunctionalPCACurveModel(regressor_factory).fit(train_rows, train_shapes)
        predicted_shapes = fpca.predict_shape(test_rows)

        for position, (_, row) in enumerate(test_rows.iterrows()):
            actual = curves[row["curve_file"]]["stress_MPa"].to_numpy(dtype=float)
            peak = float(np.max(actual))
            anchors = (
                CurveAnchors(
                    E_GPa=float(row["E_GPa"]),
                    yield_MPa=float(row["yield_MPa_filled"]),
                    uts_MPa=float(row["uts_MPa"]),
                    uniform_strain_pct=float(row["uniform_strain_pct"]),
                    fracture_MPa=float(row["fracture_MPa"]),
                    fracture_strain_pct=float(row["fracture_strain_pct"]),
                )
                if oracle_anchors
                else _anchors_for_row(row, predicted, position)
            )

            candidates = {
                "analytic_RO": analytic_curve(anchors),
                "fPCA": build_curve_from_shape(
                    predicted_shapes[position], anchors, "fPCA"
                ),
                "mean_shape": build_curve_from_shape(
                    train_shapes.mean(axis=0), anchors, "mean_shape"
                ),
            }

            for track, prediction in candidates.items():
                # Both curves live on the same normalized grid, so comparison needs
                # no interpolation -- only a shared absolute strain axis, which the
                # anchors already provide.
                errors = curve_errors(prediction.stress_MPa, actual, peak)
                records.append(
                    {
                        "curve": row["curve_file"],
                        "paper": groups.iloc[test_index[position]],
                        "alloy_family": row["alloy_family"],
                        "track": track,
                        "anchors": "oracle" if oracle_anchors else "predicted",
                        "n_pca_components": fpca.n_components_used,
                        "pca_variance": round(fpca.explained_variance, 4),
                        **errors,
                    }
                )

    result = pd.DataFrame(records)
    if output_path:
        result.to_csv(output_path, index=False)
    return result


def summarize_bakeoff(result: pd.DataFrame) -> pd.DataFrame:
    """Median and mean error per track, ranked by median RMSE."""
    summary = (
        result.groupby("track")
        .agg(
            median_rmse_pct=("rmse_pct_of_peak", "median"),
            mean_rmse_pct=("rmse_pct_of_peak", "mean"),
            median_mae_pct=("mae_pct_of_peak", "median"),
            median_area_err_pct=("area_err_pct", "median"),
            worst_rmse_pct=("rmse_pct_of_peak", "max"),
            n_curves=("curve", "nunique"),
        )
        .round(2)
        .sort_values("median_rmse_pct")
    )
    return summary.reset_index()
