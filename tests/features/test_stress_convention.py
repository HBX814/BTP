import numpy as np
import pandas as pd
import pytest

from src.features.stress_convention import (
    normalize_reported_stresses,
    reported_scalars_are_true_stress,
    true_to_engineering_at_first_crossing,
    true_to_engineering_at_peak,
)


def true_curve():
    """A true stress-strain trace peaking at 220 MPa at true strain 0.15."""
    true_strain = np.linspace(0.0, 0.25, 100)
    true_stress = 220.0 * np.sin(np.pi * true_strain / 0.30)
    return pd.DataFrame({"true_strain": true_strain, "true_stress_MPa": true_stress})


class TestPaperIdentification:
    @pytest.mark.parametrize(
        "paper_id",
        ["pan2022_6061_100a_1", "pan2023b_6061_140a", "pan2022_6061_220a_2"],
    )
    def test_flags_true_stress_papers(self, paper_id):
        assert reported_scalars_are_true_stress(paper_id) is True

    @pytest.mark.parametrize(
        "paper_id", ["wan2024_2219T8_weldI", "dak2022_p92_304l_vgroove_aw", "mani2021_x"]
    )
    def test_other_papers_untouched(self, paper_id):
        assert reported_scalars_are_true_stress(paper_id) is False


class TestPeakConversion:
    def test_engineering_value_is_below_the_true_value(self):
        curve = true_curve()
        true_peak = float(curve["true_stress_MPa"].max())
        engineering = true_to_engineering_at_peak(curve, true_peak)
        assert engineering < true_peak

    def test_conversion_matches_the_closed_form(self):
        curve = true_curve()
        peak_index = int(curve["true_stress_MPa"].idxmax())
        strain_at_peak = float(curve["true_strain"].iloc[peak_index])
        expected = 210.0 * np.exp(-strain_at_peak)
        assert true_to_engineering_at_peak(curve, 210.0) == pytest.approx(expected)


class TestFirstCrossingConversion:
    def test_converts_at_the_first_time_the_trace_reaches_the_value(self):
        curve = true_curve()
        result = true_to_engineering_at_first_crossing(curve, 100.0)
        assert result is not None
        # Yield occurs at low strain, so the correction is small.
        assert result == pytest.approx(100.0, rel=0.05)

    def test_returns_none_when_the_trace_never_reaches_the_value(self):
        curve = true_curve()
        assert true_to_engineering_at_first_crossing(curve, 5000.0) is None


class TestNormalizeReportedStresses:
    def test_converts_both_scalars_for_a_true_stress_paper(self):
        specimen = {"paper_id": "pan2022_6061_100a_1", "uts_MPa": 210.7, "yield_MPa": 82.6}
        updated, converted = normalize_reported_stresses(specimen, true_curve())
        assert set(converted) == {"uts_MPa", "yield_MPa"}
        assert updated["uts_MPa"] < 210.7
        assert updated["yield_MPa"] <= 82.6

    def test_leaves_other_papers_untouched(self):
        specimen = {"paper_id": "wan2024_2219T8_weldI", "uts_MPa": 309.6, "yield_MPa": None}
        updated, converted = normalize_reported_stresses(specimen, true_curve())
        assert converted == []
        assert updated["uts_MPa"] == 309.6

    def test_no_curve_means_no_conversion(self):
        specimen = {"paper_id": "pan2022_6061_100a_1", "uts_MPa": 210.7, "yield_MPa": 82.6}
        updated, converted = normalize_reported_stresses(specimen, None)
        assert converted == []
        assert updated["uts_MPa"] == 210.7

    def test_missing_yield_is_skipped_not_crashed(self):
        specimen = {"paper_id": "pan2022_6061_100a_1", "uts_MPa": 210.7, "yield_MPa": None}
        updated, converted = normalize_reported_stresses(specimen, true_curve())
        assert converted == ["uts_MPa"]
        assert updated["yield_MPa"] is None

    def test_does_not_mutate_the_input(self):
        specimen = {"paper_id": "pan2022_6061_100a_1", "uts_MPa": 210.7, "yield_MPa": 82.6}
        normalize_reported_stresses(specimen, true_curve())
        assert specimen["uts_MPa"] == 210.7
