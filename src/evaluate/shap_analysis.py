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
