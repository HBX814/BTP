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
    assert len(reloaded) == 5
