import numpy as np
import pytest

from src.models.curve import (
    POST_UTS_DROP_RATIO,
    UNIFORM_TO_FRACTURE_STRAIN_RATIO,
    CurveAnchors,
    raw_hardening_exponent,
)
from src.models.nsga_refine import (
    ANCHOR_ORDER,
    PLAUSIBLE_N_RANGE,
    SEARCH_BOUNDS,
    CurveRefinementProblem,
    anchor_deviation,
    knee_point,
    physics_violation,
    refine_anchors,
)

FAST = dict(population_size=24, generations=15)


def consistent():
    return CurveAnchors(200.0, 300.0, 600.0, 12.0, 520.0, 25.0)


class TestPhysicsViolation:
    def test_zero_for_a_consistent_anchor_set(self):
        assert physics_violation(consistent()) == pytest.approx(0.0)

    def test_penalizes_yield_above_ultimate(self):
        bad = CurveAnchors(200.0, 650.0, 600.0, 12.0, 520.0, 25.0)
        assert physics_violation(bad) > 0

    def test_penalizes_fracture_stress_above_ultimate(self):
        bad = CurveAnchors(200.0, 300.0, 600.0, 12.0, 700.0, 25.0)
        assert physics_violation(bad) > 0

    def test_penalizes_reversed_strains(self):
        bad = CurveAnchors(200.0, 300.0, 600.0, 25.0, 520.0, 12.0)
        assert physics_violation(bad) > 0

    def test_penalizes_an_implausible_hardening_exponent(self):
        bad = CurveAnchors(200.0, 100.0, 900.0, 3.0, 800.0, 6.0)
        assert raw_hardening_exponent(bad.validate()) > PLAUSIBLE_N_RANGE[1]
        assert physics_violation(bad) > 0

    def test_a_worse_violation_scores_higher(self):
        mild = CurveAnchors(200.0, 595.0, 600.0, 12.0, 520.0, 25.0)
        severe = CurveAnchors(200.0, 900.0, 600.0, 12.0, 520.0, 25.0)
        assert physics_violation(severe) > physics_violation(mild)

    def test_is_scale_free_across_alloys(self):
        """Penalties must be comparable between a 300 MPa and a 2000 MPa weld."""
        weak = CurveAnchors(70.0, 320.0, 300.0, 10.0, 260.0, 20.0)
        strong = CurveAnchors(200.0, 2130.0, 2000.0, 10.0, 1730.0, 20.0)
        assert physics_violation(weak) == pytest.approx(physics_violation(strong), rel=0.2)


class TestAnchorDeviation:
    def test_zero_against_itself(self):
        a = consistent()
        assert anchor_deviation(a, a) == pytest.approx(0.0)

    def test_grows_with_distance(self):
        a = consistent()
        near = CurveAnchors(200.0, 310.0, 600.0, 12.0, 520.0, 25.0)
        far = CurveAnchors(200.0, 450.0, 600.0, 12.0, 520.0, 25.0)
        assert anchor_deviation(far, a) > anchor_deviation(near, a)

    def test_weights_ultimate_more_than_strain(self):
        """UTS is predicted far better than uniform strain, so it is trusted more."""
        a = consistent()
        # Both moved by the same 10 percent, so only the weights differ.
        moved_uts = CurveAnchors(200.0, 300.0, 660.0, 12.0, 520.0, 25.0)
        moved_strain = CurveAnchors(200.0, 300.0, 600.0, 13.2, 520.0, 25.0)
        assert anchor_deviation(moved_uts, a) > anchor_deviation(moved_strain, a)

    def test_ignores_the_derived_anchors(self):
        """sigma_f and eps_f are functions of their parents, so counting them as well
        would weigh the same two movements twice."""
        a = consistent()
        moved_derived = CurveAnchors(200.0, 300.0, 600.0, 12.0, 400.0, 40.0)
        assert anchor_deviation(moved_derived, a) == pytest.approx(0.0)


class TestKneePoint:
    def test_picks_the_closest_point_to_the_normalized_origin(self):
        front = np.array([[0.0, 1.0, 1.0], [0.5, 0.5, 0.5], [1.0, 0.0, 0.0]])
        assert knee_point(front) == 1

    def test_normalizes_so_one_objective_cannot_dominate_by_scale(self):
        # Third objective has a huge numeric range but should not decide alone.
        front = np.array([[0.0, 1.0, 10000.0], [0.5, 0.5, 5000.0], [1.0, 0.0, 0.0]])
        assert knee_point(front) == 1

    def test_rejects_an_empty_front(self):
        with pytest.raises(ValueError, match="empty Pareto front"):
            knee_point(np.empty((0, 3)))


class TestRefinementProblem:
    def test_bounds_bracket_the_prediction(self):
        problem = CurveRefinementProblem(consistent())
        for index, name in enumerate(ANCHOR_ORDER):
            value = getattr(consistent(), name)
            assert problem.xl[index] < value < problem.xu[index]

    def test_bounds_respect_the_declared_search_width(self):
        problem = CurveRefinementProblem(consistent())
        for index, name in enumerate(ANCHOR_ORDER):
            value = getattr(consistent(), name)
            assert problem.xu[index] == pytest.approx(value * (1 + SEARCH_BOUNDS[name]))

    def test_evaluates_to_three_objectives(self):
        problem = CurveRefinementProblem(consistent())
        out = {}
        problem._evaluate(np.array([300.0, 600.0, 12.0]), out)
        assert len(out["F"]) == 3
        assert all(np.isfinite(out["F"]))

    def test_searches_only_the_three_regressed_anchors(self):
        """sigma_f and eps_f are derived, so they must not be decision variables.

        With them free, sigma_f at +30 % against sigma_u at -15 % put a candidate's
        fracture stress above its ultimate -- inside the very loop whose report section
        claims that ordering cannot fail.
        """
        problem = CurveRefinementProblem(consistent())
        assert problem.n_var == 3
        assert ANCHOR_ORDER == ["yield_MPa", "uts_MPa", "uniform_strain_pct"]
        assert "fracture_MPa" not in SEARCH_BOUNDS
        assert "fracture_strain_pct" not in SEARCH_BOUNDS

    def test_every_candidate_satisfies_both_couplings(self):
        """Not sampled optimism: the corners of the search box are checked too."""
        problem = CurveRefinementProblem(consistent())
        for x in [problem.xl, problem.xu, (problem.xl + problem.xu) / 2,
                  np.array([problem.xu[0], problem.xl[1], problem.xl[2]])]:
            candidate = problem._candidate(np.asarray(x, dtype=float))
            assert candidate.fracture_MPa == pytest.approx(
                candidate.uts_MPa * POST_UTS_DROP_RATIO
            )
            assert candidate.fracture_strain_pct == pytest.approx(
                candidate.uniform_strain_pct / UNIFORM_TO_FRACTURE_STRAIN_RATIO
            )
            assert candidate.fracture_MPa < candidate.uts_MPa
            assert candidate.uniform_strain_pct < candidate.fracture_strain_pct


class TestRefineAnchors:
    def test_leaves_a_consistent_set_untouched(self):
        result = refine_anchors(consistent(), **FAST)
        assert result.n_pareto == 0
        assert result.improved is False
        assert "already self-consistent" in result.reason

    def test_improves_yield_above_ultimate(self):
        bad = CurveAnchors(200.0, 650.0, 600.0, 12.0, 520.0, 25.0)
        result = refine_anchors(bad, **FAST)
        assert result.n_pareto > 0
        assert result.objectives["physics_violation"] < physics_violation(bad)
        assert result.anchors.yield_MPa < result.anchors.uts_MPa

    def test_improves_reversed_strains(self):
        bad = CurveAnchors(113.8, 350.0, 420.0, 20.0, 380.0, 12.0)
        # This used to need a 40 x 40 budget: with eps_f free, the feasible region was a
        # narrow band where the two strains cross and a 24 x 15 search missed it. Now
        # eps_f is derived, so no candidate has reversed strains and the minimal budget
        # suffices -- which is the search-space reduction, visible as a test cost.
        result = refine_anchors(bad, **FAST)
        assert result.objectives["physics_violation"] < physics_violation(bad)
        assert result.anchors.fracture_strain_pct > result.anchors.uniform_strain_pct

    def test_a_refined_set_still_carries_both_derived_couplings(self):
        """The optimiser must not be able to hand back an uncoupled anchor set.

        Refinement is the one path that replaces the predictor's whole anchor set, so
        it is where 'sigma_f = 0.84 sigma_u by construction' would quietly stop being
        true. Checked after the closing validate(), which is what could break it.
        """
        bad = CurveAnchors(200.0, 650.0, 600.0, 12.0, 520.0, 25.0)
        result = refine_anchors(bad, **FAST)
        assert result.n_pareto > 0
        assert result.anchors.fracture_MPa == pytest.approx(
            result.anchors.uts_MPa * POST_UTS_DROP_RATIO
        )
        assert result.anchors.fracture_strain_pct == pytest.approx(
            result.anchors.uniform_strain_pct / UNIFORM_TO_FRACTURE_STRAIN_RATIO
        )

    def test_pulls_an_implausible_exponent_back_toward_range(self):
        bad = CurveAnchors(200.0, 100.0, 900.0, 3.0, 800.0, 6.0)
        before = raw_hardening_exponent(bad.validate())
        result = refine_anchors(bad, **FAST)
        after = raw_hardening_exponent(result.anchors)
        assert after < before

    def test_stays_within_the_search_bounds(self):
        bad = CurveAnchors(200.0, 650.0, 600.0, 12.0, 520.0, 25.0)
        result = refine_anchors(bad, **FAST)
        for name in ANCHOR_ORDER:
            predicted = getattr(bad, name)
            refined = getattr(result.anchors, name)
            span = SEARCH_BOUNDS[name]
            assert predicted * (1 - span) - 1e-6 <= refined <= predicted * (1 + span) + 1e-6

    def test_is_reproducible_for_a_fixed_seed(self):
        bad = CurveAnchors(200.0, 650.0, 600.0, 12.0, 520.0, 25.0)
        first = refine_anchors(bad, seed=7, **FAST).anchors
        second = refine_anchors(bad, seed=7, **FAST).anchors
        for name in ANCHOR_ORDER:
            assert getattr(first, name) == pytest.approx(getattr(second, name))

    def test_reports_what_it_did(self):
        bad = CurveAnchors(200.0, 650.0, 600.0, 12.0, 520.0, 25.0)
        result = refine_anchors(bad, **FAST)
        assert "physics violation" in result.reason
        assert set(result.objectives) == {
            "anchor_deviation",
            "physics_violation",
            "roughness",
        }
