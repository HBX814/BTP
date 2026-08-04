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
    # Asserting membership rather than a row count: the table grows as new alloy
    # families appear in the literature, and a count makes every addition a test
    # failure without catching anything a membership check misses.
    assert len(table) >= 18


def test_every_dissimilar_joint_family_is_covered():
    """Dissimilar joints were absent originally, leaving 23 curve rows without E."""
    table = load_materials_reference(REF_PATH)
    for family in [
        "P92_SS304L_dissimilar",
        "SS304L_409M_dissimilar",
        "Al5083_Al7075_dissimilar",
        "P91_P22_dissimilar",
        "P92_Inconel617_dissimilar",
        "SDSS2507_SS316L_dissimilar",
        "Monel400_SS316L_dissimilar",
        "SS304_AISI1018_dissimilar",
        "HEA_CoCrFeMnNi_SS304_dissimilar",
    ]:
        assert family in table, f"{family} missing from materials reference"


def test_dissimilar_modulus_lies_between_its_constituents():
    table = load_materials_reference(REF_PATH)
    joint = table["Monel400_SS316L_dissimilar"]["E_GPa"]
    monel = table["Monel400"]["E_GPa"]
    steel = table["SS316"]["E_GPa"]
    assert min(monel, steel) <= joint <= max(monel, steel)


def test_reference_file_is_well_formed_csv_for_pandas_consumers():
    """Unquoted commas in source_note previously shifted every pandas column."""
    import pandas as pd

    frame = pd.read_csv(REF_PATH)
    # Membership, not an exact list: the table gains columns as the pipeline needs
    # them, and an exact match turns every addition into a spurious failure.
    for column in [
        "alloy_family",
        "E_GPa",
        "poisson_ratio",
        "density_kg_m3",
        "base_uts_MPa",
        "base_yield_MPa",
        "base_elongation_pct",
        "source_note",
    ]:
        assert column in frame.columns, f"{column} missing from materials reference"
    # If a row overflows its field count, pandas silently promotes the first
    # column to an index and alloy_family comes back as floats.
    assert frame["alloy_family"].dtype == object
    assert frame["alloy_family"].str.len().min() > 0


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
