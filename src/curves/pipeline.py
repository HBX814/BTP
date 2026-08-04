"""Drive curve conditioning across the whole digitized-curve set."""

from __future__ import annotations

import os
from typing import Optional

import pandas as pd

from src.curves.clean import GRID_POINTS, CleanedCurve, clean_curve
from src.curves.descriptors import describe_curve

RAW_CURVE_DIR = "data/digitized_curves"
CLEAN_CURVE_DIR = "data/curves_clean"
CLEANING_LOG_PATH = "data/curve_cleaning_log.csv"
DESCRIPTOR_PATH = "data/curve_descriptors.csv"

# Per-curve corrections for defects the generic rules cannot safely catch.
# Each entry must cite the evidence that justifies it; a correction without
# evidence is indistinguishable from fitting the data to taste.
CURVE_OVERRIDES: dict[str, dict] = {
    # Its terminal branch collapses to 7.6 % of peak stress, while the three
    # other specimens in the very same figure -- same alloy, same joint, same
    # test, differing only in welding current -- all terminate at 90-93 % of
    # peak (0.902, 0.927, 0.900). The generic plunge detector cannot cut it
    # because the drop is spread across many points rather than concentrated in
    # a few steep steps, and no global rule separates it from genuine
    # high-temperature softening: dak2025b_fig3_650c is a real curve with a
    # comparable descent-rate acceleration (7.5x vs 10.6x). Truncating at the
    # sibling-consistent level is the narrowest defensible correction.
    "pan2023b_fig8a_100a.csv": {
        "min_post_peak_stress_fraction": 0.85,
        "reason": "terminal drop to 7.6% of peak vs 0.90-0.93 for its three siblings",
    },
}


def curve_rows(dataset: pd.DataFrame) -> pd.DataFrame:
    """Return the dataset rows that reference a digitized curve file."""
    has_curve = dataset["has_curve"]
    if has_curve.dtype != bool:
        has_curve = has_curve.astype(str).str.lower().isin(["true", "1"])
    return dataset[has_curve & dataset["curve_file"].notna()]


def clean_all_curves(
    dataset_path: str = "data/dataset.csv",
    raw_dir: str = RAW_CURVE_DIR,
    clean_dir: str = CLEAN_CURVE_DIR,
    log_path: Optional[str] = CLEANING_LOG_PATH,
    n_points: int = GRID_POINTS,
) -> tuple[list[CleanedCurve], pd.DataFrame]:
    """Clean every referenced curve and write results plus a provenance log."""
    dataset = pd.read_csv(dataset_path)
    rows = curve_rows(dataset)
    os.makedirs(clean_dir, exist_ok=True)

    cleaned: list[CleanedCurve] = []
    log_rows = []

    for _, row in rows.iterrows():
        curve_file = row["curve_file"]
        raw_path = os.path.join(raw_dir, curve_file)
        if not os.path.exists(raw_path):
            log_rows.append(
                {
                    "name": curve_file,
                    "paper_id": row["paper_id"],
                    "warnings": "raw curve file missing",
                }
            )
            continue

        raw = pd.read_csv(raw_path)
        override = CURVE_OVERRIDES.get(curve_file, {})
        result = clean_curve(
            raw,
            name=curve_file,
            E_GPa=float(row["E_GPa"]),
            n_points=n_points,
            min_post_peak_stress_fraction=override.get("min_post_peak_stress_fraction"),
        )
        if override:
            result.log.warnings.append(f"override applied: {override['reason']}")

        # Cross-check the cleaned peak against the value the paper reported. A
        # large gap means the figure's axis calibration or the reported table
        # disagree, which is worth surfacing rather than silently accepting.
        reported_uts = row.get("uts_MPa")
        if pd.notna(reported_uts) and result.log.peak_stress_MPa:
            deviation = abs(result.log.peak_stress_MPa - float(reported_uts)) / float(reported_uts)
            if deviation > 0.10:
                result.log.warnings.append(
                    f"cleaned peak {result.log.peak_stress_MPa:.1f} MPa deviates "
                    f"{deviation * 100:.1f}% from reported UTS {float(reported_uts):.1f} MPa"
                )

        out_path = os.path.join(clean_dir, curve_file)
        pd.DataFrame(
            {"strain_pct": result.strain_pct, "stress_MPa": result.stress_MPa}
        ).to_csv(out_path, index=False)

        cleaned.append(result)
        entry = result.log.as_row()
        entry["paper_id"] = row["paper_id"]
        entry["alloy_family"] = row["alloy_family"]
        entry["test_temp_C"] = row["test_temp_C"]
        entry["reported_uts_MPa"] = reported_uts
        log_rows.append(entry)

    log = pd.DataFrame(log_rows)
    if log_path:
        log.to_csv(log_path, index=False)

    return cleaned, log


def extract_all_descriptors(
    dataset_path: str = "data/dataset.csv",
    clean_dir: str = CLEAN_CURVE_DIR,
    output_path: Optional[str] = DESCRIPTOR_PATH,
) -> pd.DataFrame:
    """Measure scalar descriptors from every cleaned curve.

    Joined back to the specimen row so the reported yield strength -- which the
    descriptors deliberately do not derive -- is available for the apparent-modulus
    diagnostic and for downstream comparison.
    """
    dataset = pd.read_csv(dataset_path)
    rows = curve_rows(dataset)

    records = []
    for _, row in rows.iterrows():
        path = os.path.join(clean_dir, row["curve_file"])
        if not os.path.exists(path):
            continue
        curve = pd.read_csv(path)
        descriptors = describe_curve(
            name=row["curve_file"],
            strain_pct=curve["strain_pct"].to_numpy(),
            stress_MPa=curve["stress_MPa"].to_numpy(),
            E_GPa=float(row["E_GPa"]),
            reported_yield_MPa=row.get("yield_MPa"),
        )
        record = descriptors.as_row()
        record["paper_id"] = row["paper_id"]
        record["alloy_family"] = row["alloy_family"]
        record["test_temp_C"] = row["test_temp_C"]
        record["reported_yield_MPa"] = row.get("yield_MPa")
        record["reported_uts_MPa"] = row.get("uts_MPa")
        record["reported_elongation_pct"] = row.get("elongation_pct")
        records.append(record)

    frame = pd.DataFrame(records)
    if output_path:
        frame.to_csv(output_path, index=False)
    return frame
