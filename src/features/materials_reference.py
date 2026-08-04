import csv
from typing import Optional

IMPUTABLE_FIELDS = ["E_GPa", "poisson_ratio", "density_kg_m3"]

# Parent-metal strengths. Not imputable targets -- they are always looked up, and
# serve as features so a held-out paper whose alloy family never appears in training
# still arrives with its base-metal strength attached. Without them, grouped CV asks
# the model to extrapolate from 200 MPa aluminium welds to 2159 MPa maraging steel
# with nothing to go on.
PARENT_STRENGTH_FIELDS = ["base_uts_MPa", "base_yield_MPa", "base_elongation_pct"]


def _optional_float(value) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def load_materials_reference(csv_path: str) -> dict:
    table = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            entry = {
                "E_GPa": float(row["E_GPa"]),
                "poisson_ratio": float(row["poisson_ratio"]),
                "density_kg_m3": float(row["density_kg_m3"]),
                "source_note": row["source_note"],
            }
            for field in PARENT_STRENGTH_FIELDS:
                entry[field] = _optional_float(row.get(field))
            table[row["alloy_family"]] = entry
    return table


def attach_parent_strength(specimen: dict, table: dict) -> dict:
    """Add parent-metal strength columns to a specimen row."""
    updated = dict(specimen)
    entry = table.get(updated.get("alloy_family")) or {}
    for field in PARENT_STRENGTH_FIELDS:
        updated[field] = entry.get(field)
    return updated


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
