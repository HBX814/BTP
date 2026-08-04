import csv

from pydantic import ValidationError

from src.extraction.schema import Specimen

_BOOL_FIELDS = {"has_curve"}
_INT_FIELDS = {"n_passes"}
_FLOAT_FIELDS = {
    "current_A", "voltage_V", "travel_speed_mm_min", "gas_flow_L_min",
    "thickness_mm", "bevel_angle_deg", "root_gap_mm", "haz_width_mm",
    "E_GPa", "poisson_ratio", "density_kg_m3", "yield_MPa", "uts_MPa",
    "elongation_pct", "fracture_strain_pct", "hardness_HV",
    "heat_input_kJ_mm", "test_temp_C",
}


def _clean_row(row: dict) -> dict:
    cleaned = {}
    for key, value in row.items():
        value = value.strip() if isinstance(value, str) else value
        if value == "":
            cleaned[key] = None
        elif key in _BOOL_FIELDS:
            cleaned[key] = value.lower() == "true"
        elif key in _INT_FIELDS:
            cleaned[key] = int(value)
        elif key in _FLOAT_FIELDS:
            cleaned[key] = float(value)
        else:
            cleaned[key] = value
    return cleaned


def load_raw_specimens(csv_path: str) -> list[dict]:
    results = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cleaned = _clean_row(row)
            try:
                validated = Specimen(**cleaned)
            except ValidationError as exc:
                raise ValidationError.from_exception_data(
                    title=f"Specimen validation failed for paper_id={cleaned.get('paper_id')}",
                    line_errors=exc.errors(),
                ) from exc
            results.append(validated.model_dump())
    return results
