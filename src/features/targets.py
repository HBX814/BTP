"""Assemble the modeling table: features, targets, and their provenance.

Merges the specimen dataset with the curve-derived descriptors and resolves the
missing-target policy agreed for this project: measure from the curve where the
curve supports it, else take the paper's value, else impute from the data and flag
it.

Two columns per imputed target, deliberately
--------------------------------------------

An imputed target cannot be scored. If a yield strength is filled in from an
alloy-family ratio and then a yield model is scored against it, the metric partly
measures the imputation rule reproducing itself. So each affected target keeps two
columns:

* ``<target>``        -- measured or reported values only, with gaps left as NaN.
  This is what models train and are scored on.
* ``<target>_filled`` -- gaps closed by imputation, for constructing a complete
  predicted curve at inference and for the dashboard.

``<target>_is_imputed`` marks which rows differ between them.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

FEATURE_COLUMNS_NUMERIC = [
    "current_A",
    "voltage_V",
    "travel_speed_mm_min",
    "heat_input_kJ_mm",
    "gas_flow_L_min",
    "thickness_mm",
    "bevel_angle_deg",
    "root_gap_mm",
    "n_passes",
    "haz_width_mm",
    "test_temp_C",
    "E_GPa",
    "poisson_ratio",
    "density_kg_m3",
    "base_uts_MPa",
    "base_yield_MPa",
    "base_elongation_pct",
]

FEATURE_COLUMNS_CATEGORICAL = [
    "alloy_family",
    "base_alloy",
    "tig_variant",
    "filler",
    "electrode",
    "repair_condition",
    "post_weld_condition",
]

"""Ratio targets: a property expressed against the scale it is naturally measured in.

For the first three the scale is the parent metal. Joint efficiency transfers across
alloy families far better than absolute strength -- a weld retaining 85 percent of its
parent metal does so whether the parent is 300 MPa aluminium or 2000 MPa maraging steel
-- so predicted efficiency times known parent strength is a stronger route to absolute
strength than regressing absolute strength directly.

``post_uts_drop_ratio`` is sigma_f / sigma_u, so its scale is the weld's *own* ultimate
rather than its parent's. It is here for the opposite reason to the others: it is
modelled as a target so its unpredictability can be measured, and every learner scores
below its own mean-predictor floor. That failure is what justifies taking sigma_f as the
fixed median ratio times sigma_u -- being bounded in (0, 1], the ratio also forces
sigma_f < sigma_u. See ``POST_UTS_DROP_RATIO`` in ``src.models.curve``.
"""
EFFICIENCY_TARGETS = [
    "joint_efficiency_uts",
    "joint_efficiency_yield",
    "ductility_ratio",
    "post_uts_drop_ratio",
]

# Targets measured from the cleaned curves.
CURVE_DERIVED_TARGETS = [
    "uniform_strain_pct",
    "fracture_MPa",
    "fracture_strain_pct",
    "hollomon_K",
    "hollomon_n",
    "toughness_MJ_m3",
]

# Targets taken from the source papers.
REPORTED_TARGETS = ["yield_MPa", "uts_MPa", "elongation_pct", "hardness_HV"]

ALL_TARGETS = REPORTED_TARGETS + CURVE_DERIVED_TARGETS + EFFICIENCY_TARGETS


def fit_yield_to_uts_ratio(frame: pd.DataFrame) -> tuple[dict, float]:
    """Median yield/UTS ratio per alloy family, plus a global fallback.

    Fitted only on rows reporting both values. Used to impute yield strength where
    a paper omits it, which is preferable to a base-metal handbook figure: a weld's
    yield strength differs substantially from its parent metal's, but the yield/UTS
    ratio is far more stable across processing conditions.
    """
    both = frame[frame["yield_MPa"].notna() & frame["uts_MPa"].notna()].copy()
    both = both[both["uts_MPa"] > 0]
    if both.empty:
        return {}, 0.6

    both["ratio"] = both["yield_MPa"] / both["uts_MPa"]
    per_family = both.groupby("alloy_family")["ratio"].median().to_dict()
    return per_family, float(both["ratio"].median())


def impute_yield(
    frame: pd.DataFrame, per_family: dict, global_ratio: float
) -> tuple[pd.Series, pd.Series]:
    """Return ``(yield_filled, is_imputed)`` using the family yield/UTS ratio."""
    filled = frame["yield_MPa"].astype(float).copy()
    is_imputed = pd.Series(False, index=frame.index)

    missing = filled.isna() & frame["uts_MPa"].notna()
    ratios = frame.loc[missing, "alloy_family"].map(per_family).fillna(global_ratio)
    filled.loc[missing] = frame.loc[missing, "uts_MPa"].astype(float) * ratios
    is_imputed.loc[missing] = True
    return filled, is_imputed


def build_modeling_table(
    dataset_path: str = "data/dataset.csv",
    descriptor_path: str = "data/curve_descriptors.csv",
    output_path: Optional[str] = "data/modeling_dataset.csv",
) -> pd.DataFrame:
    """Join specimens with curve descriptors and resolve target provenance."""
    dataset = pd.read_csv(dataset_path)
    descriptors = pd.read_csv(descriptor_path)

    descriptor_columns = ["name"] + CURVE_DERIVED_TARGETS + [
        "post_uts_drop_ratio",
        "apparent_E_GPa",
        "apparent_E_ratio",
    ]
    descriptors = descriptors[[c for c in descriptor_columns if c in descriptors.columns]]

    # dataset.csv already carries a fracture_strain_pct column that is 99.1 % empty.
    # Merging without care produces _x/_y suffixes; instead the curve-measured value
    # takes precedence and the handful of originally-reported values fill its gaps.
    merged = dataset.merge(
        descriptors, how="left", left_on="curve_file", right_on="name",
        suffixes=("_reported", ""),
    ).drop(columns=["name"])

    reported_fracture_strain = "fracture_strain_pct_reported"
    if reported_fracture_strain in merged.columns:
        merged["fracture_strain_pct"] = merged["fracture_strain_pct"].fillna(
            merged[reported_fracture_strain]
        )
        merged = merged.drop(columns=[reported_fracture_strain])

    merged["has_curve_derived_targets"] = merged["fracture_MPa"].notna()

    per_family, global_ratio = fit_yield_to_uts_ratio(merged)
    merged["yield_MPa_filled"], merged["yield_MPa_is_imputed"] = impute_yield(
        merged, per_family, global_ratio
    )

    # Uniform strain is the curve-measured counterpart of reported elongation;
    # where no curve exists, reported elongation is the best available stand-in.
    merged["fracture_strain_pct_filled"] = merged["fracture_strain_pct"].fillna(
        merged["elongation_pct"]
    )
    merged["fracture_strain_pct_is_imputed"] = (
        merged["fracture_strain_pct"].isna() & merged["elongation_pct"].notna()
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        merged["joint_efficiency_uts"] = merged["uts_MPa"] / merged["base_uts_MPa"]
        merged["joint_efficiency_yield"] = merged["yield_MPa"] / merged["base_yield_MPa"]
        # Same transfer argument applied to ductility: what carries across alloys is
        # the fraction of parent-metal elongation the joint retains, not the absolute
        # strain, which ranges from 1.6 to 48 percent across these families.
        merged["ductility_ratio"] = (
            merged["fracture_strain_pct"] / merged["base_elongation_pct"]
        )
    merged[EFFICIENCY_TARGETS] = merged[EFFICIENCY_TARGETS].replace(
        [np.inf, -np.inf], np.nan
    )

    if output_path:
        merged.to_csv(output_path, index=False)
    return merged


def target_availability(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows available per target, for deciding which targets are worth modeling."""
    rows = []
    for target in ALL_TARGETS:
        if target not in frame.columns:
            continue
        available = int(frame[target].notna().sum())
        rows.append(
            {
                "target": target,
                "n_available": available,
                "pct_available": round(100.0 * available / len(frame), 1),
                "n_papers": int(frame.loc[frame[target].notna(), "paper_id"]
                                .str.replace(r"_.*", "", regex=True).nunique()),
            }
        )
    return pd.DataFrame(rows).sort_values("n_available", ascending=False)
