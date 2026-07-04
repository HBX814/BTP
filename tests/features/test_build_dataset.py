import json

import pandas as pd
import pytest

from src.features.build_dataset import build_dataset

RAW_PATH = "data/raw_extracted_specimens.csv"
REF_PATH = "data/materials_reference.csv"


def test_build_dataset_fills_missing_material_constants(tmp_path):
    output_path = tmp_path / "dataset.csv"
    df = build_dataset(RAW_PATH, REF_PATH, str(output_path))

    wan_row = df[df["paper_id"] == "wan2024_2219T8_weldI"].iloc[0]
    assert wan_row["E_GPa"] == 73.1  # Al2219 fallback from materials reference
    assert "E_GPa" in wan_row["imputed_fields"]
    assert "poisson_ratio" in wan_row["imputed_fields"]


def test_build_dataset_computes_heat_input_when_possible(tmp_path):
    output_path = tmp_path / "dataset.csv"
    df = build_dataset(RAW_PATH, REF_PATH, str(output_path))

    wan_row = df[df["paper_id"] == "wan2024_2219T8_weldI"].iloc[0]
    # V=18, I=287.5, v=233.3 mm/min, eta=0.6 -> ~0.799 kJ/mm
    assert wan_row["heat_input_kJ_mm"] == pytest.approx(0.799, abs=1e-2)


def test_build_dataset_writes_output_file(tmp_path):
    output_path = tmp_path / "dataset.csv"
    build_dataset(RAW_PATH, REF_PATH, str(output_path))
    assert output_path.exists()
    reloaded = pd.read_csv(output_path)
    assert len(reloaded) == 171


def test_build_dataset_persists_imputed_fields_as_json(tmp_path):
    output_path = tmp_path / "dataset.csv"
    df = build_dataset(RAW_PATH, REF_PATH, str(output_path))

    wan_row = df[df["paper_id"] == "wan2024_2219T8_weldI"].iloc[0]
    assert isinstance(wan_row["imputed_fields"], list)  # in-memory: still a real list

    reloaded = pd.read_csv(output_path)
    reloaded_row = reloaded[reloaded["paper_id"] == "wan2024_2219T8_weldI"].iloc[0]
    parsed = json.loads(reloaded_row["imputed_fields"])  # on-disk: must be valid JSON
    assert "E_GPa" in parsed
    assert "poisson_ratio" in parsed


# A custom temporary CSV isolates this behavior (rather than relying on a specific
# row in the committed data file) so the overwrite-guard test doesn't depend on
# which rows happen to carry a reported heat_input_kJ_mm value.
def test_build_dataset_does_not_overwrite_reported_heat_input(tmp_path):
    custom_raw_csv = tmp_path / "custom_raw.csv"
    custom_raw_csv.write_text(
        "paper_id,alloy_family,base_alloy,tig_variant,current_A,voltage_V,"
        "travel_speed_mm_min,gas_flow_L_min,electrode,filler,thickness_mm,"
        "bevel_angle_deg,root_gap_mm,n_passes,haz_width_mm,repair_condition,"
        "E_GPa,poisson_ratio,density_kg_m3,yield_MPa,uts_MPa,elongation_pct,"
        "fracture_strain_pct,hardness_HV,has_curve,curve_file,source_paper,"
        "heat_input_kJ_mm\n"
        "custom_row,SS304,SUS304,standard,300,18,180,,,,,,,,,none,,,,,,,,,"
        "false,,x,2.5\n"
    )
    output_path = tmp_path / "dataset.csv"

    df = build_dataset(str(custom_raw_csv), REF_PATH, str(output_path))

    row = df[df["paper_id"] == "custom_row"].iloc[0]
    # Formula would compute (0.6*18*300*60)/(180*1000) = 1.08, but the raw
    # data already reports 2.5 kJ/mm directly -- that reported value must win.
    assert row["heat_input_kJ_mm"] == pytest.approx(2.5)
    assert "heat_input_kJ_mm" not in row["imputed_fields"]
