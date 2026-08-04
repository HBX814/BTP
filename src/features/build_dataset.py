import json
import os

import pandas as pd

from src.extraction.load_specimens import load_raw_specimens
from src.features.heat_input import compute_heat_input_kj_mm
from src.features.materials_reference import (
    apply_materials_fallback,
    attach_parent_strength,
    load_materials_reference,
)
from src.features.stress_convention import normalize_reported_stresses
from src.features.temperature import modulus_at_temperature


def _load_raw_curve(raw_curve_dir: str, curve_file) -> pd.DataFrame | None:
    if not raw_curve_dir or not isinstance(curve_file, str) or not curve_file:
        return None
    path = os.path.join(raw_curve_dir, curve_file)
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def build_dataset(
    raw_csv_path: str,
    materials_ref_path: str,
    output_path: str,
    raw_curve_dir: str = "data/digitized_curves",
) -> pd.DataFrame:
    rows = load_raw_specimens(raw_csv_path)
    ref_table = load_materials_reference(materials_ref_path)

    processed = []
    for row in rows:
        row, imputed = apply_materials_fallback(row, ref_table)
        row = attach_parent_strength(row, ref_table)

        # Two papers report their scalar strengths as true stresses, matching the
        # true stress-strain figures they plot. Converting them here keeps the
        # yield_MPa and uts_MPa columns in one convention across all papers.
        row, converted = normalize_reported_stresses(
            row, _load_raw_curve(raw_curve_dir, row.get("curve_file"))
        )
        imputed.extend(f"{field}_true_to_engineering" for field in converted)

        # The materials reference holds room-temperature moduli. An imputed value
        # on an elevated-temperature specimen must be knocked down, otherwise the
        # 850 C P92/304L row would carry a 192 GPa stiffness it does not have.
        # A modulus the paper actually reported is left alone: it was already
        # measured at the test temperature.
        if "E_GPa" in imputed and row.get("E_GPa") is not None:
            row["E_GPa"] = modulus_at_temperature(
                row["E_GPa"], row.get("test_temp_C"), row["alloy_family"]
            )

        if (
            row.get("heat_input_kJ_mm") is None
            and row.get("voltage_V") is not None
            and row.get("current_A") is not None
            and row.get("travel_speed_mm_min") is not None
        ):
            row["heat_input_kJ_mm"] = compute_heat_input_kj_mm(
                voltage_V=row["voltage_V"],
                current_A=row["current_A"],
                travel_speed_mm_min=row["travel_speed_mm_min"],
            )
            imputed.append("heat_input_kJ_mm")

        row["imputed_fields"] = sorted(set(row.get("imputed_fields") or []) | set(imputed))
        processed.append(row)

    df = pd.DataFrame(processed)

    # imputed_fields holds real Python lists for in-memory consumers; pandas'
    # default CSV serialization of a list is its Python repr, which is not
    # machine-readable on reload. Write JSON arrays instead, without
    # mutating the returned DataFrame's own column.
    csv_df = df.copy()
    csv_df["imputed_fields"] = csv_df["imputed_fields"].apply(json.dumps)
    csv_df.to_csv(output_path, index=False)

    return df
