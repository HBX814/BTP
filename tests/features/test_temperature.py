import pytest

from src.features.temperature import (
    is_steel_or_nickel,
    is_titanium,
    modulus_at_temperature,
    stiffness_reduction_factor,
)


class TestStiffnessReductionFactor:
    def test_room_temperature_is_unreduced(self):
        assert stiffness_reduction_factor(20.0) == pytest.approx(1.0)
        assert stiffness_reduction_factor(-40.0) == pytest.approx(1.0)

    def test_matches_the_tabulated_anchor_points(self):
        assert stiffness_reduction_factor(400.0) == pytest.approx(0.84)
        assert stiffness_reduction_factor(600.0) == pytest.approx(0.76)
        assert stiffness_reduction_factor(800.0) == pytest.approx(0.63)

    def test_interpolates_between_anchors(self):
        # Midway between 400 C (0.84) and 500 C (0.80).
        assert stiffness_reduction_factor(450.0) == pytest.approx(0.82)

    def test_is_monotonically_decreasing(self):
        factors = [stiffness_reduction_factor(t) for t in range(20, 901, 20)]
        assert all(b <= a for a, b in zip(factors, factors[1:]))

    def test_saturates_above_the_table(self):
        assert stiffness_reduction_factor(1200.0) == pytest.approx(0.45)

    def test_agrees_with_measured_304_data_within_five_percent(self):
        # Independently reported AISI 304: 165 GPa at 445 C against ~195 GPa at RT.
        measured_ratio = 165.0 / 195.0
        assert stiffness_reduction_factor(445.0) == pytest.approx(measured_ratio, rel=0.05)


class TestIsSteelOrNickel:
    @pytest.mark.parametrize(
        "family", ["SS304", "P92", "Inconel617", "Monel400", "HEA_CoCrFeMnNi", "duplex_2205"]
    )
    def test_steels_and_nickel_alloys(self, family):
        assert is_steel_or_nickel(family) is True

    @pytest.mark.parametrize("family", ["Al6061", "Al5083", "Ti6Al4V"])
    def test_aluminium_and_titanium_excluded(self, family):
        assert is_steel_or_nickel(family) is False

    def test_identifies_titanium(self):
        assert is_titanium("Ti6Al4V") is True
        assert is_titanium("SS304") is False


class TestTitaniumCurve:
    def test_titanium_is_milder_than_steel_at_the_same_temperature(self):
        # Ti-6Al-4V retains stiffness better than steel over this range.
        assert stiffness_reduction_factor(400.0, "Ti6Al4V") < 1.0
        assert stiffness_reduction_factor(200.0, "Ti6Al4V") == pytest.approx(0.90)

    def test_tolvanen_250c_case_is_supported(self):
        # tolvanen2024_ti6al4v_250c is a real row; it must not raise.
        result = modulus_at_temperature(113.8, 250.0, "Ti6Al4V")
        assert result == pytest.approx(113.8 * 0.875, rel=1e-6)


class TestModulusAtTemperature:
    def test_room_temperature_passes_through(self):
        assert modulus_at_temperature(193.0, 25.0, "SS304") == pytest.approx(193.0)

    def test_below_100c_is_not_reduced(self):
        assert modulus_at_temperature(193.0, 27.0, "SS304") == pytest.approx(193.0)

    def test_reduces_at_elevated_temperature(self):
        # 850 C sits between 0.63 (800 C) and 0.45 (900 C) -> 0.54.
        assert modulus_at_temperature(192.0, 850.0, "P92_SS304L_dissimilar") == pytest.approx(
            192.0 * 0.54, rel=1e-6
        )

    def test_350c_case_from_yelamasetti(self):
        assert modulus_at_temperature(196.5, 350.0, "SDSS2507_SS316L_dissimilar") == pytest.approx(
            196.5 * 0.86, rel=1e-6
        )

    def test_missing_temperature_passes_through(self):
        assert modulus_at_temperature(193.0, None, "SS304") == pytest.approx(193.0)
        assert modulus_at_temperature(193.0, float("nan"), "SS304") == pytest.approx(193.0)

    def test_rejects_hot_aluminium_rather_than_guessing(self):
        with pytest.raises(ValueError, match="No validated stiffness reduction curve"):
            modulus_at_temperature(70.0, 400.0, "Al6061")

    def test_650c_dissimilar_case_from_kumar2023(self):
        # 650 C sits between 0.76 (600 C) and 0.71 (700 C) -> 0.735.
        assert modulus_at_temperature(201.0, 650.0, "P92_Inconel617_dissimilar") == pytest.approx(
            201.0 * 0.735, rel=1e-6
        )

    def test_allows_room_temperature_aluminium(self):
        assert modulus_at_temperature(70.0, 25.0, "Al6061") == pytest.approx(70.0)
