import csv
from typing import Optional

IMPUTABLE_FIELDS = ["E_GPa", "poisson_ratio", "density_kg_m3"]


def load_materials_reference(csv_path: str) -> dict:
    table = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            table[row["alloy_family"]] = {
                "E_GPa": float(row["E_GPa"]),
                "poisson_ratio": float(row["poisson_ratio"]),
                "density_kg_m3": float(row["density_kg_m3"]),
                "source_note": row["source_note"],
            }
    return table


def get_reference_value(alloy_family: str, field: str, table: dict) -> Optional[float]:
    entry = table.get(alloy_family)
    if entry is None:
        return None
    return entry.get(field)


def apply_materials_fallback(specimen: dict, table: dict) -> tuple[dict, list[str]]:
    updated = dict(specimen)
    imputed = []
    for field in IMPUTABLE_FIELDS:
        if updated.get(field) is None:
            fallback = get_reference_value(updated["alloy_family"], field, table)
            if fallback is not None:
                updated[field] = fallback
                imputed.append(field)
    return updated, imputed
