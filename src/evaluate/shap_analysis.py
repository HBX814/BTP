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
    """Class for one alloy family.

    An unmapped family ending ``_dissimilar`` still lands in ``'dissimilar'``: every
    such family in the dataset belongs there by definition, and a new dissimilar pair
    added to ``data/`` should not silently dilute ``'other'`` before anyone extends
    ``ALLOY_CLASSES``. Anything else unmapped or missing is ``'other'``.
    """
    if not isinstance(family, str):
        return "other"
    if family in ALLOY_CLASSES:
        return ALLOY_CLASSES[family]
    return "dissimilar" if family.endswith("_dissimilar") else "other"


"""Fewest rows an alloy class needs before it gets a panel of its own.

Below this, a class's mean |SHAP| is dominated by which handful of specimens happened
to be digitized. Named rather than inlined because the report states the threshold and
must state the one the code applies.
"""
MIN_CLASS_ROWS = 10


def shap_by_alloy_class(
    frame: pd.DataFrame, target: str, model_name: str, min_rows: int = MIN_CLASS_ROWS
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
    """Grouped bars: the globally strongest features, split by alloy class.

    "Globally strongest" is a row-weighted mean of each class's mean |SHAP|, which is
    the same quantity as mean |SHAP| over all explained rows. The unweighted mean across
    classes gave a 10-row class the same say as an 80-row one in deciding which bars to
    plot, so the figure could omit a feature that dominates most of the dataset.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    weighted = breakdown.assign(
        weighted=breakdown["mean_abs_shap"] * breakdown["n_rows"]
    ).groupby("feature")[["weighted", "n_rows"]].sum()
    ranked = (
        (weighted["weighted"] / weighted["n_rows"])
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
