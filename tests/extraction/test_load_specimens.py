import pytest
from pydantic import ValidationError

from src.extraction.load_specimens import load_raw_specimens

RAW_PATH = "data/raw_extracted_specimens.csv"


def test_loads_all_verified_rows():
    rows = load_raw_specimens(RAW_PATH)
    assert len(rows) == 196
    ids = {r["paper_id"] for r in rows}
    assert "wan2024_2219T8_weldI" in ids


def test_empty_fields_become_none():
    rows = load_raw_specimens(RAW_PATH)
    wan = next(r for r in rows if r["paper_id"] == "wan2024_2219T8_weldI")
    assert wan["current_A"] == pytest.approx(287.5)
    assert wan["E_GPa"] is None
    assert wan["electrode"] is None


def test_boolean_and_numeric_types_are_coerced():
    rows = load_raw_specimens(RAW_PATH)
    wan = next(r for r in rows if r["paper_id"] == "wan2024_2219T8_weldI")
    assert wan["has_curve"] is True
    assert wan["n_passes"] == 3
    sample9 = next(r for r in rows if r["paper_id"] == "minh2024_sus304_sample9")
    assert sample9["has_curve"] is False


def test_malformed_row_raises_with_paper_id(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text(
        "paper_id,alloy_family,base_alloy,tig_variant,current_A,voltage_V,"
        "travel_speed_mm_min,gas_flow_L_min,electrode,filler,thickness_mm,"
        "bevel_angle_deg,root_gap_mm,n_passes,haz_width_mm,repair_condition,"
        "E_GPa,poisson_ratio,density_kg_m3,yield_MPa,uts_MPa,elongation_pct,"
        "fracture_strain_pct,hardness_HV,has_curve,curve_file,source_paper\n"
        "bad_row,Al2219,2219-T8,not_a_real_variant,,,,,,,,,,,,none,,,,,,,,,"
        "false,,x\n"
    )
    with pytest.raises(ValidationError, match="bad_row"):
        load_raw_specimens(str(bad_csv))
