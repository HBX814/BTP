import pytest

from src.features.materials_reference import (
    load_materials_reference,
    get_reference_value,
    apply_materials_fallback,
)

REF_PATH = "data/materials_reference.csv"


def test_load_materials_reference_has_expected_rows():
    table = load_materials_reference(REF_PATH)
    assert "Ti6Al4V" in table
    assert "SS304" in table
    assert len(table) == 18


def test_get_reference_value_returns_known_constant():
    table = load_materials_reference(REF_PATH)
    value = get_reference_value("Ti6Al4V", "E_GPa", table)
    assert value == pytest.approx(113.8)


def test_get_reference_value_unknown_alloy_returns_none():
    table = load_materials_reference(REF_PATH)
    assert get_reference_value("unobtainium", "E_GPa", table) is None


def test_apply_materials_fallback_fills_missing_and_flags_it():
    table = load_materials_reference(REF_PATH)
    specimen = {"alloy_family": "Ti6Al4V", "E_GPa": None, "poisson_ratio": None,
                "density_kg_m3": None}
    updated, imputed = apply_materials_fallback(specimen, table)
    assert updated["E_GPa"] == pytest.approx(113.8)
    assert set(imputed) == {"E_GPa", "poisson_ratio", "density_kg_m3"}


def test_apply_materials_fallback_does_not_overwrite_reported_value():
    table = load_materials_reference(REF_PATH)
    specimen = {"alloy_family": "Ti6Al4V", "E_GPa": 120.0, "poisson_ratio": None,
                "density_kg_m3": None}
    updated, imputed = apply_materials_fallback(specimen, table)
    assert updated["E_GPa"] == 120.0
    assert "E_GPa" not in imputed
    assert "poisson_ratio" in imputed
