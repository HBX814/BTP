import pytest
from pydantic import ValidationError

from src.extraction.schema import Specimen, TigVariant, RepairCondition


def test_valid_specimen_parses():
    spec = Specimen(
        paper_id="wan2024_2219T8",
        alloy_family="Al2219",
        base_alloy="2219-T8",
        tig_variant="hybrid",
        uts_MPa=309.6,
        elongation_pct=4.8,
        has_curve=True,
        curve_file="wan2024_fig7b.csv",
        source_paper="Wan et al. 2024, Mater. Des. 245:113274",
    )
    assert spec.tig_variant == TigVariant.HYBRID
    assert spec.repair_condition == RepairCondition.NONE
    assert spec.imputed_fields == []


def test_missing_required_field_raises():
    with pytest.raises(ValidationError):
        Specimen(
            alloy_family="Al2219",
            base_alloy="2219-T8",
            tig_variant="hybrid",
            source_paper="x",
        )


def test_invalid_enum_value_raises():
    with pytest.raises(ValidationError):
        Specimen(
            paper_id="p1",
            alloy_family="Al2219",
            base_alloy="2219-T8",
            tig_variant="not_a_real_variant",
            source_paper="x",
        )
