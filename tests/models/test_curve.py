import numpy as np
import pandas as pd
import pytest

from src.curves.clean import ELASTIC_GRID_POINTS, NORMALIZED_GRID
from src.models.curve import (
    PLASTIC_SCORING_START,
    CurveAnchors,
    analytic_curve,
    anchor_warp,
    build_curve_from_shape,
    curve_errors,
    curve_matrix,
    hollomon_from_anchors,
    impose_elastic_branch,
    raw_hardening_exponent,
)


def anchors(**overrides):
    base = dict(
        E_GPa=200.0,
        yield_MPa=300.0,
        uts_MPa=600.0,
        uniform_strain_pct=12.0,
        fracture_MPa=520.0,
        fracture_strain_pct=25.0,
    )
    base.update(overrides)
    return CurveAnchors(**base)


class TestCurveAnchorsValidate:
    def test_leaves_a_valid_set_essentially_unchanged(self):
        a = anchors().validate()
        assert a.yield_MPa == pytest.approx(300.0)
        assert a.uts_MPa == pytest.approx(600.0)

    def test_repairs_yield_above_ultimate(self):
        a = anchors(yield_MPa=700.0).validate()
        assert a.yield_MPa < a.uts_MPa

    def test_repairs_fracture_stress_above_ultimate(self):
        a = anchors(fracture_MPa=900.0).validate()
        assert a.fracture_MPa <= a.uts_MPa

    def test_repairs_reversed_strains(self):
        a = anchors(uniform_strain_pct=30.0, fracture_strain_pct=10.0).validate()
        assert a.fracture_strain_pct > a.uniform_strain_pct

    def test_yield_strain_includes_the_offset(self):
        a = anchors()
        # 300 MPa / (10 x 200) = 0.15 %, plus the 0.2 % offset.
        assert a.yield_strain_pct() == pytest.approx(0.35, abs=1e-9)


class TestHollomonFromAnchors:
    def test_passes_through_the_ultimate_point(self):
        a = anchors().validate()
        K, n = hollomon_from_anchors(a)
        plastic_uniform = a.uniform_strain_pct / 100.0 - a.uts_MPa / (1000.0 * a.E_GPa)
        assert K * plastic_uniform**n == pytest.approx(a.uts_MPa, rel=0.02)

    def test_exponent_stays_in_a_usable_range(self):
        _, n = hollomon_from_anchors(anchors(yield_MPa=50.0, uts_MPa=1500.0).validate())
        assert 0.01 <= n <= 0.6

    def test_raw_exponent_is_not_clipped(self):
        """The unclipped value is what makes an implausible anchor set detectable."""
        extreme = anchors(yield_MPa=100.0, uts_MPa=900.0, uniform_strain_pct=3.0)
        assert raw_hardening_exponent(extreme.validate()) > 0.6

    def test_a_stronger_hardening_ratio_gives_a_larger_exponent(self):
        low = raw_hardening_exponent(anchors(uts_MPa=400.0).validate())
        high = raw_hardening_exponent(anchors(uts_MPa=900.0).validate())
        assert high > low


class TestAnalyticCurve:
    def test_starts_at_the_origin(self):
        curve = analytic_curve(anchors())
        assert curve.strain_pct[0] == pytest.approx(0.0)
        assert curve.stress_MPa[0] == pytest.approx(0.0)

    def test_ends_at_the_fracture_strain(self):
        a = anchors()
        curve = analytic_curve(a)
        assert curve.strain_pct[-1] == pytest.approx(a.fracture_strain_pct)

    def test_peak_matches_the_predicted_ultimate(self):
        a = anchors()
        curve = analytic_curve(a)
        assert curve.stress_MPa.max() == pytest.approx(a.uts_MPa, rel=0.02)

    def test_stress_is_never_negative(self):
        assert analytic_curve(anchors()).stress_MPa.min() >= 0.0

    def test_never_exceeds_the_elastic_line(self):
        a = anchors()
        curve = analytic_curve(a)
        assert np.all(curve.stress_MPa <= 10.0 * a.E_GPa * curve.strain_pct + 1e-6)

    def test_elastic_region_follows_the_modulus(self):
        """Slope must equal E where the response is genuinely elastic.

        The window is a fraction of the *elastic limit*, not of the offset yield
        strain. Ramberg-Osgood has no sharp knee by design, so its plastic term is
        already contributing well before the offset yield point; measuring the slope
        out to 0.175 % strain on a 0.15 % elastic limit reads 1527 GPa for a 200 GPa
        material simply because most of that window is not elastic.
        """
        a = anchors()
        curve = analytic_curve(a)
        # Secant from the origin to the first grid point: at 0.025 % strain the
        # plastic term contributes about 4e-6 %, so this is pure elastic response.
        assert curve.strain_pct[1] < a.elastic_limit_strain_pct()
        slope = curve.stress_MPa[1] / curve.strain_pct[1]
        assert slope == pytest.approx(10.0 * a.E_GPa, rel=0.02)

    def test_rises_to_the_peak_then_falls(self):
        curve = analytic_curve(anchors())
        peak = int(np.argmax(curve.stress_MPa))
        assert 0 < peak < curve.stress_MPa.size - 1
        assert np.all(np.diff(curve.stress_MPa[: peak + 1]) >= -1e-6)
        assert curve.stress_MPa[-1] < curve.stress_MPa[peak]

    def test_is_smooth(self):
        from src.curves.clean import ROUGHNESS_TARGET, curve_roughness

        assert curve_roughness(analytic_curve(anchors()).stress_MPa) <= ROUGHNESS_TARGET

    def test_survives_a_degenerate_anchor_set(self):
        curve = analytic_curve(anchors(yield_MPa=700.0, fracture_strain_pct=1.0))
        assert np.isfinite(curve.stress_MPa).all()


class TestImposeElasticBranch:
    def test_replaces_rather_than_clips_the_toe(self):
        """A minimum would keep the distorted, lower training values."""
        a = anchors()
        strain = NORMALIZED_GRID * a.fracture_strain_pct
        distorted = np.full_like(strain, 50.0)  # a compliance toe
        result = impose_elastic_branch(strain, distorted, a)
        early = strain < a.yield_strain_pct() * 0.5
        assert result[early].max() > 50.0

    def test_starts_at_zero(self):
        a = anchors()
        strain = NORMALIZED_GRID * a.fracture_strain_pct
        result = impose_elastic_branch(strain, np.full_like(strain, 400.0), a)
        assert result[0] == pytest.approx(0.0)

    def test_plastic_region_is_not_pushed_below_yield(self):
        a = anchors()
        strain = NORMALIZED_GRID * a.fracture_strain_pct
        result = impose_elastic_branch(strain, np.full_like(strain, 10.0), a)
        above = strain > a.yield_strain_pct()
        assert result[above].min() >= a.yield_MPa - 1e-6


class TestAnchorWarp:
    def test_rescales_the_peak_to_the_predicted_ultimate(self):
        a = anchors()
        strain = NORMALIZED_GRID * a.fracture_strain_pct
        shape = np.interp(NORMALIZED_GRID, [0, 0.5, 1.0], [0.0, 1.0, 0.8]) * 100.0
        warped = anchor_warp(strain, shape, a)
        assert warped.max() == pytest.approx(a.uts_MPa, rel=1e-6)

    def test_never_returns_negative_stress(self):
        a = anchors()
        strain = NORMALIZED_GRID * a.fracture_strain_pct
        shape = np.linspace(-5.0, 100.0, strain.size)
        assert anchor_warp(strain, shape, a).min() >= 0.0


class TestCurveMatrix:
    def test_normalizes_each_curve_by_its_own_peak(self):
        frames = {
            "a": pd.DataFrame(
                {"strain_pct": NORMALIZED_GRID * 10, "stress_MPa": NORMALIZED_GRID * 400}
            ),
            "b": pd.DataFrame(
                {"strain_pct": NORMALIZED_GRID * 20, "stress_MPa": NORMALIZED_GRID * 900}
            ),
        }
        matrix, names = curve_matrix(frames)
        assert matrix.shape == (2, NORMALIZED_GRID.size)
        assert names == ["a", "b"]
        np.testing.assert_allclose(matrix.max(axis=1), [1.0, 1.0])

    def test_skips_a_curve_of_the_wrong_length(self):
        frames = {
            "good": pd.DataFrame(
                {"strain_pct": NORMALIZED_GRID, "stress_MPa": NORMALIZED_GRID * 400}
            ),
            "short": pd.DataFrame({"strain_pct": [0, 1], "stress_MPa": [0, 100]}),
        }
        _, names = curve_matrix(frames)
        assert names == ["good"]


class TestCurveErrors:
    def test_identical_curves_have_zero_error(self):
        stress = np.linspace(0, 500, NORMALIZED_GRID.size)
        errors = curve_errors(stress, stress, 500.0)
        assert errors["rmse_pct_of_peak"] == pytest.approx(0.0)
        assert errors["area_err_pct"] == pytest.approx(0.0)

    def test_errors_are_expressed_as_a_percent_of_peak(self):
        actual = np.full(NORMALIZED_GRID.size, 400.0)
        predicted = actual + 40.0
        errors = curve_errors(predicted, actual, 400.0)
        assert errors["rmse_pct_of_peak"] == pytest.approx(10.0, rel=1e-6)

    def test_ignores_the_compliance_distorted_elastic_region(self):
        """Only tau >= PLASTIC_SCORING_START is scored."""
        actual = np.full(NORMALIZED_GRID.size, 400.0)
        predicted = actual.copy()
        predicted[NORMALIZED_GRID < PLASTIC_SCORING_START] = 0.0
        assert curve_errors(predicted, actual, 400.0)["rmse_pct_of_peak"] == pytest.approx(0.0)

    def test_scoring_window_starts_inside_the_plastic_region(self):
        assert PLASTIC_SCORING_START > NORMALIZED_GRID[ELASTIC_GRID_POINTS - 1]


class TestBuildCurveFromShape:
    def test_produces_a_physical_curve_from_a_learned_shape(self):
        a = anchors()
        shape = np.interp(NORMALIZED_GRID, [0, 0.4, 1.0], [0.0, 1.0, 0.85])
        curve = build_curve_from_shape(shape, a, "test")
        assert curve.strain_pct[0] == pytest.approx(0.0)
        assert curve.stress_MPa[0] == pytest.approx(0.0)
        assert curve.stress_MPa.min() >= 0.0
        assert curve.stress_MPa.max() == pytest.approx(a.uts_MPa, rel=0.05)

    def test_elastic_branch_comes_from_the_modulus_not_the_shape(self):
        a = anchors()
        # A shape with a badly distorted toe, as the training figures have.
        shape = np.full(NORMALIZED_GRID.size, 0.9)
        curve = build_curve_from_shape(shape, a, "test")
        early = curve.strain_pct < a.yield_strain_pct() * 0.5
        slope = np.polyfit(curve.strain_pct[early], curve.stress_MPa[early], 1)[0]
        assert slope == pytest.approx(10.0 * a.E_GPa, rel=0.05)


class TestStructuralRatios:
    def test_both_ratios_live_in_curve_module(self):
        from src.models.curve import (
            POST_UTS_DROP_RATIO,
            UNIFORM_TO_FRACTURE_STRAIN_RATIO,
        )

        assert UNIFORM_TO_FRACTURE_STRAIN_RATIO == 0.811
        assert POST_UTS_DROP_RATIO == 0.84

    def test_ratios_are_bounded_so_the_ordering_holds_by_construction(self):
        """Both are fractions in (0, 1]; that is what makes the couplings safe."""
        from src.models.curve import (
            POST_UTS_DROP_RATIO,
            UNIFORM_TO_FRACTURE_STRAIN_RATIO,
        )

        for ratio in (UNIFORM_TO_FRACTURE_STRAIN_RATIO, POST_UTS_DROP_RATIO):
            assert 0.0 < ratio <= 1.0

    def test_predictor_still_exposes_the_strain_ratio(self):
        """src/models/train.py imports it from predictor; that must not break."""
        from src.models.curve import UNIFORM_TO_FRACTURE_STRAIN_RATIO as canonical
        from src.models.predictor import UNIFORM_TO_FRACTURE_STRAIN_RATIO as reexported

        assert reexported is canonical
