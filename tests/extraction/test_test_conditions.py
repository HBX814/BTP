import pytest

from src.extraction.test_conditions import (
    AS_WELDED,
    BASE_RECRYSTALLIZED,
    CRYOTREATED,
    PWHT,
    ROOM_TEMPERATURE_C,
    VALID_CONDITIONS,
    VERIFIED,
    resolve,
    resolve_post_weld_condition,
    resolve_test_temperature,
)


class TestNumericTemperatureSuffix:
    @pytest.mark.parametrize(
        "paper_id,expected",
        [
            ("dak2025b_p92_304l_25c", 25.0),
            ("dak2025b_p92_304l_450c", 450.0),
            ("dak2025b_p92_304l_850c", 850.0),
            ("vinothkumar2018_304hcu_650c", 650.0),
            ("tolvanen2024_ti6al4v_250c", 250.0),
            ("kumar2023_p92_inc617_nvg_650c", 650.0),
        ],
    )
    def test_parses_explicit_temperature(self, paper_id, expected):
        temperature, assumed = resolve_test_temperature(paper_id)
        assert temperature == expected
        assert assumed is False

    def test_rt_suffix_is_room_temperature_and_not_assumed(self):
        temperature, assumed = resolve_test_temperature("vinothkumar2018_304hcu_rt")
        assert temperature == ROOM_TEMPERATURE_C
        assert assumed is False

    def test_unmarked_specimen_defaults_to_room_temperature_and_is_flagged(self):
        temperature, assumed = resolve_test_temperature("saha2025_ss304h_run7")
        assert temperature == ROOM_TEMPERATURE_C
        assert assumed is True


class TestAmbiguousSuffixesUseVerifiedValues:
    """The three papers whose suffixes do not mean what they look like."""

    def test_mani_ht_is_a_heat_treatment_not_a_hot_test(self):
        temperature, condition = (
            resolve_test_temperature("mani2021_monel400_ss316l_ht")[0],
            resolve_post_weld_condition("mani2021_monel400_ss316l_ht")[0],
        )
        assert temperature == ROOM_TEMPERATURE_C
        assert condition == PWHT

    def test_mani_ct_is_cryotreatment(self):
        assert resolve_post_weld_condition("mani2021_monel400_ss316l_ct")[0] == CRYOTREATED
        assert resolve_test_temperature("mani2021_monel400_ss316l_ct")[0] == ROOM_TEMPERATURE_C

    def test_rhode_ht_is_a_base_metal_condition(self):
        assert resolve_post_weld_condition("rhode2024_hea_ss304_ht")[0] == BASE_RECRYSTALLIZED
        assert resolve_test_temperature("rhode2024_hea_ss304_ht")[0] == ROOM_TEMPERATURE_C

    def test_yelamasetti_ht_really_is_an_elevated_temperature_test(self):
        assert resolve_test_temperature("yelamasetti2024_sdss_ss316l_cc_ht")[0] == 350.0
        assert resolve_test_temperature("yelamasetti2024_sdss_ss316l_pc_rt")[0] == 27.0

    def test_verified_entries_are_never_flagged_as_assumed(self):
        for paper_id in VERIFIED:
            _, _, assumed = resolve(paper_id)
            assert assumed == []


class TestPostWeldCondition:
    def test_aw_suffix(self):
        condition, assumed = resolve_post_weld_condition("dak2022_p92_304l_vgroove_aw")
        assert condition == AS_WELDED
        assert assumed is False

    def test_pwht_suffix(self):
        condition, assumed = resolve_post_weld_condition("dak2022_p92_304l_vgroove_pwht")
        assert condition == PWHT
        assert assumed is False

    def test_shridhar_pair_is_distinguished(self):
        assert resolve_post_weld_condition("shridhar2025_304_1018_gtaw_aw")[0] == AS_WELDED
        assert resolve_post_weld_condition("shridhar2025_304_1018_gtaw_pwht")[0] == PWHT

    def test_unmarked_defaults_to_as_welded_and_is_flagged(self):
        condition, assumed = resolve_post_weld_condition("wan2024_2219T8_weldI")
        assert condition == AS_WELDED
        assert assumed is True

    def test_all_declared_conditions_are_valid(self):
        for _, condition in VERIFIED.values():
            assert condition in VALID_CONDITIONS


class TestResolve:
    def test_returns_all_three_parts(self):
        temperature, condition, assumed = resolve("dak2022_p92_304l_vgroove_pwht")
        assert temperature == ROOM_TEMPERATURE_C
        assert condition == PWHT
        # Temperature was not stated for this specimen, condition was.
        assert assumed == ["test_temp_C"]

    def test_fully_unmarked_row_flags_both_fields(self):
        _, _, assumed = resolve("saha2025_ss304h_run7")
        assert set(assumed) == {"test_temp_C", "post_weld_condition"}
