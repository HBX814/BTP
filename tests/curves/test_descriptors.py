import re

import numpy as np
import pandas as pd
import pytest

from src.curves import descriptors as descriptors_module
from src.curves.descriptors import (
    YIELD_OFFSET_PCT,
    apparent_modulus,
    describe_curve,
    elastic_slope_per_pct,
    fit_hollomon,
    fracture_point,
    post_uts_drop_ratio,
    toughness,
    ultimate_point,
)


def hollomon_curve(E_GPa=200.0, K=800.0, n=0.15, eps_f_pct=30.0, n_points=600):
    """Analytic curve with known K and n, so fits can be checked against truth."""
    slope = elastic_slope_per_pct(E_GPa)
    stress = np.linspace(1.0, K * (eps_f_pct / 100.0) ** n, n_points)
    plastic_pct = 100.0 * (stress / K) ** (1.0 / n)
    strain = stress / slope + plastic_pct
    keep = strain <= eps_f_pct
    return strain[keep], stress[keep]


def necking_curve():
    strain = np.linspace(0, 20, 200)
    stress = np.concatenate([np.linspace(0, 500, 120), np.linspace(500, 430, 80)])
    return strain, stress


class TestElasticSlope:
    def test_converts_gpa_to_mpa_per_percent(self):
        assert elastic_slope_per_pct(200.0) == pytest.approx(2000.0)
        assert elastic_slope_per_pct(68.9) == pytest.approx(689.0)

    def test_offset_constant_is_the_astm_convention(self):
        assert YIELD_OFFSET_PCT == 0.2


class TestUltimateAndFracture:
    def test_ultimate_is_the_peak(self):
        strain, stress = necking_curve()
        uts, uniform = ultimate_point(strain, stress)
        assert uts == pytest.approx(500.0)
        assert uniform == pytest.approx(strain[119], abs=0.2)

    def test_fracture_is_the_last_point(self):
        strain, stress = necking_curve()
        sigma_f, eps_f = fracture_point(strain, stress)
        assert sigma_f == pytest.approx(430.0)
        assert eps_f == pytest.approx(20.0)

    def test_fracture_stress_is_below_ultimate_after_necking(self):
        strain, stress = necking_curve()
        assert fracture_point(strain, stress)[0] < ultimate_point(strain, stress)[0]


class TestApparentModulus:
    def test_recovers_the_secant_of_an_undistorted_curve(self):
        E = 200.0
        strain = np.linspace(0.0, 5.0, 2000)
        stress = np.minimum(elastic_slope_per_pct(E) * strain, 400.0)
        apparent, ratio = apparent_modulus(strain, stress, E, reference_yield_MPa=400.0)
        assert apparent == pytest.approx(E, rel=0.02)
        assert ratio == pytest.approx(1.0, rel=0.02)

    def test_detects_a_compliance_distorted_axis(self):
        """Mirrors dak2022_fig23c_vgroove_aw: yield reached at 4.17 % not 0.15 %."""
        strain = np.linspace(0.0, 36.0, 500)
        stress = np.interp(strain, [0.0, 4.171, 36.0], [0.0, 291.0, 660.0])
        apparent, ratio = apparent_modulus(strain, stress, 192.0, reference_yield_MPa=291.0)
        assert apparent < 20.0
        assert ratio < 0.15

    def test_falls_back_to_a_peak_fraction_without_a_reported_yield(self):
        strain, stress = hollomon_curve()
        apparent, ratio = apparent_modulus(strain, stress, 200.0, reference_yield_MPa=None)
        assert apparent is not None and apparent > 0
        assert ratio is not None

    def test_returns_none_when_the_target_is_never_reached(self):
        strain, stress = hollomon_curve()
        assert apparent_modulus(strain, stress, 200.0, reference_yield_MPa=5000.0) == (None, None)

    def test_is_diagnostic_only_and_does_not_replace_the_reference(self):
        """describe_curve must echo the reference E, never the apparent one."""
        strain = np.linspace(0.0, 36.0, 500)
        stress = np.interp(strain, [0.0, 4.171, 36.0], [0.0, 291.0, 660.0])
        d = describe_curve("distorted", strain, stress, 192.0, reported_yield_MPa=291.0)
        assert d.E_GPa == pytest.approx(192.0)
        assert d.apparent_E_GPa < 20.0


class TestFitHollomon:
    def test_recovers_known_k_and_n(self):
        strain, stress = hollomon_curve(K=800.0, n=0.15)
        K, n = fit_hollomon(strain, stress, 200.0)
        assert n == pytest.approx(0.15, rel=0.05)
        assert K == pytest.approx(800.0, rel=0.10)

    def test_exponent_is_positive_for_a_hardening_curve(self):
        strain, stress = hollomon_curve()
        _, n = fit_hollomon(strain, stress, 200.0)
        assert n > 0

    def test_ignores_the_necking_branch(self):
        strain, stress = hollomon_curve()
        extra_strain = np.linspace(strain[-1], strain[-1] * 1.6, 300)
        extra_stress = np.linspace(stress[-1], stress[-1] * 0.6, 300)
        _, n = fit_hollomon(
            np.concatenate([strain, extra_strain]),
            np.concatenate([stress, extra_stress]),
            200.0,
        )
        assert n is not None and n > 0

    def test_returns_none_for_too_short_a_curve(self):
        assert fit_hollomon(np.array([0.0, 1.0]), np.array([0.0, 100.0]), 200.0) == (None, None)


class TestToughness:
    def test_rectangle_area(self):
        strain = np.linspace(0.0, 10.0, 500)
        stress = np.full_like(strain, 200.0)
        assert toughness(strain, stress) == pytest.approx(20.0, rel=1e-3)

    def test_triangle_area(self):
        strain = np.linspace(0.0, 10.0, 500)
        stress = np.linspace(0.0, 200.0, 500)
        assert toughness(strain, stress) == pytest.approx(10.0, rel=1e-3)

    def test_a_more_ductile_curve_is_tougher(self):
        a = hollomon_curve(eps_f_pct=10.0)
        b = hollomon_curve(eps_f_pct=30.0)
        assert toughness(*b) > toughness(*a)


class TestPostUtsDropRatio:
    def test_is_one_when_the_curve_ends_at_its_peak(self):
        strain, stress = hollomon_curve()
        assert post_uts_drop_ratio(stress) == pytest.approx(1.0, rel=1e-6)

    def test_is_below_one_after_a_necking_descent(self):
        _, stress = necking_curve()
        assert post_uts_drop_ratio(stress) == pytest.approx(430.0 / 500.0, rel=1e-6)


class TestDescribeCurve:
    def test_produces_the_curve_supported_descriptors(self):
        strain, stress = hollomon_curve()
        d = describe_curve("analytic", strain, stress, 200.0)
        assert d.name == "analytic"
        assert d.uts_MPa is not None and d.uniform_strain_pct is not None
        assert d.fracture_MPa is not None and d.fracture_strain_pct is not None
        assert d.hollomon_K is not None and d.hollomon_n is not None
        assert d.toughness_MJ_m3 > 0

    def test_does_not_expose_a_derived_yield_or_modulus(self):
        """Both are unrecoverable from a compliance-distorted strain axis."""
        d = describe_curve("analytic", *hollomon_curve(), 200.0)
        row = d.as_row()
        assert "yield_MPa" not in row
        assert "yield_strain_pct" not in row

    def test_descriptors_are_physically_ordered(self):
        strain, stress = necking_curve()
        d = describe_curve("necking", strain, stress, 200.0)
        assert d.fracture_MPa <= d.uts_MPa
        assert d.uniform_strain_pct <= d.fracture_strain_pct

    def test_as_row_is_flat_and_serializable(self):
        row = describe_curve("analytic", *hollomon_curve(), 200.0).as_row()
        assert row["name"] == "analytic"
        assert all(not isinstance(v, (list, dict)) for v in row.values())


class TestModuleDocstringExampleRowsMatchTheData:
    """The module docstring illustrates the elastic-modulus distortion with three
    representative rows instead of a hardcoded aggregate -- an aggregate was the
    original defect (Task 8, Step 3). But a literal in a docstring can drift from
    the data even when it is "just" an example, and one of these three already
    had: `dak2022_fig23c_vgroove_aw` said 7.0 GPa (0.04) when the data says 16.3
    GPa (0.08). Nothing caught that because nothing checked these rows against
    `data/curve_descriptors.csv`. This walks all three by name and asserts the
    docstring's numbers still match what is measured, so a future drift here
    fails a test instead of sitting unnoticed in prose.
    """

    ROWS = [
        "dak2022_fig23c_vgroove_aw",
        "alzahrani2025_fig11a",
        "dewangan2024_fig10_platea",
    ]

    # classmethod, not an instance method: pytest deprecates instance-method
    # fixtures at class scope and the warning would leave test output non-pristine.
    @pytest.fixture(scope="class")
    @classmethod
    def descriptors_frame(cls):
        return pd.read_csv("data/curve_descriptors.csv")

    def test_every_illustrative_row_still_exists_in_the_data(self, descriptors_frame):
        names = set(descriptors_frame["name"])
        for curve_name in self.ROWS:
            assert f"{curve_name}.csv" in names

    def test_each_illustrative_rows_numbers_match_the_docstring(self, descriptors_frame):
        doc = descriptors_module.__doc__
        for curve_name in self.ROWS:
            row = descriptors_frame.loc[
                descriptors_frame["name"] == f"{curve_name}.csv"
            ].iloc[0]

            match = re.search(
                rf"{re.escape(curve_name)}\s+E_apparent\s+([\d.]+) GPa vs handbook\s+"
                rf"([\d.]+)\s+\(([\d.]+)\)",
                doc,
            )
            assert match is not None, f"{curve_name} not found in module docstring"
            doc_apparent, doc_handbook, doc_ratio = (float(g) for g in match.groups())

            assert doc_apparent == round(float(row["apparent_E_GPa"]), 1)
            assert doc_handbook == round(float(row["E_GPa"]), 1)
            assert doc_ratio == round(float(row["apparent_E_ratio"]), 2)
