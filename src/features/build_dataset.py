import json

import pandas as pd

from src.extraction.load_specimens import load_raw_specimens
from src.features.heat_input import compute_heat_input_kj_mm
from src.features.materials_reference import (
    apply_materials_fallback,
    load_materials_reference,
)


def build_dataset(raw_csv_path: str, materials_ref_path: str, output_path: str) -> pd.DataFrame:
    rows = load_raw_specimens(raw_csv_path)
    ref_table = load_materials_reference(materials_ref_path)

    processed = []
    for row in rows:
        row, imputed = apply_materials_fallback(row, ref_table)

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
