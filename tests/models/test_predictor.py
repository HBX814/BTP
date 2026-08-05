"""The predictor's derived anchors, checked as invariants rather than fixed numbers.

Asserting exact predicted values would make these tests fail whenever the dataset
grows, which is the opposite of useful. What must hold regardless of the data is the
structural coupling and the ordering it guarantees.
"""

import pytest

from src.models.curve import (
    POST_UTS_DROP_RATIO,
    UNIFORM_TO_FRACTURE_STRAIN_RATIO,
    couple_derived_anchors,
)
from src.models.curve_bakeoff import ANCHOR_MODELS, FITTED_ANCHORS
from src.models.predictor import CurvePredictor

PARAMETERS = dict(
    alloy_family="SS304",
    current_A=150,
    voltage_V=14,
    travel_speed_mm_min=150,
    gas_flow_L_min=12,
    thickness_mm=6,
    n_passes=2,
)


@pytest.fixture(scope="module")
def predictor():
    return CurvePredictor(use_saved=False)


class TestAnchorModelRegistry:
    def test_fracture_strength_is_not_a_fitted_anchor(self):
        assert "fracture_MPa" not in ANCHOR_MODELS

    def test_the_fitted_and_derived_anchors_are_exactly_these(self):
        assert set(ANCHOR_MODELS) == {
            "yield_MPa",
            "uts_MPa",
            "uniform_strain_pct",
            "fracture_strain_pct",
        }


class TestDerivedAnchors:
    def test_no_pipeline_is_fitted_for_fracture_strength(self, predictor):
        assert "fracture_MPa" not in predictor.pipelines

    def test_the_fitted_pipelines_are_exactly_the_declared_fitted_anchors(
        self, predictor
    ):
        """train.py, curve_bakeoff.py and this must agree by construction.

        They used to agree by coincidence: the predictor skipped fracture_strain_pct by
        string comparison while the other two iterated FITTED_ANCHORS, in the exact spot
        the previous divergence lived.
        """
        assert set(predictor.pipelines) == set(FITTED_ANCHORS)

    def test_fracture_strength_is_the_drop_ratio_times_ultimate(self, predictor):
        anchors = predictor.predict_anchors(predictor.build_input_row(**PARAMETERS))
        assert anchors.fracture_MPa == pytest.approx(
            anchors.uts_MPa * POST_UTS_DROP_RATIO
        )

    def test_fracture_strain_is_uniform_strain_over_its_ratio(self, predictor):
        anchors = predictor.predict_anchors(predictor.build_input_row(**PARAMETERS))
        assert anchors.fracture_strain_pct == pytest.approx(
            anchors.uniform_strain_pct / UNIFORM_TO_FRACTURE_STRAIN_RATIO
        )

    def test_the_orderings_hold_without_refinement(self, predictor):
        """Both couplings exist to make these true by construction, not by luck."""
        anchors = predictor.predict_anchors(predictor.build_input_row(**PARAMETERS))
        assert anchors.fracture_MPa < anchors.uts_MPa
        assert anchors.uniform_strain_pct < anchors.fracture_strain_pct

    def test_refinement_is_not_triggered_for_a_plain_case(self, predictor):
        """NSGA-II repaired sigma_f > sigma_u before; it should have nothing to do."""
        prediction = predictor.predict(**PARAMETERS)
        assert prediction.refinement is None


class TestTheRefinedPathKeepsTheCouplings:
    """The refined path replaces the entire anchor set, so it is where the couplings
    would quietly stop holding -- and nothing covered it.

    The Stage-1 anchors are stubbed with a deliberately inconsistent set rather than
    hunting for real parameters that trigger refinement: sigma_y above sigma_u is the
    one violation the derived couplings cannot remove, so refinement is guaranteed to
    fire and the test cannot silently degrade into the untouched-anchors path.
    """

    @staticmethod
    def _inconsistent(*_args, **_kwargs):
        # sigma_y 650 against sigma_u 600, with sigma_f and eps_f derived as the real
        # predict_anchors derives them.
        return couple_derived_anchors(
            E_GPa=200.0, yield_MPa=650.0, uts_MPa=600.0, uniform_strain_pct=12.0
        )

    # classmethod, not an instance method: pytest deprecates instance-method fixtures
    # at class scope and the warning would leave test output non-pristine.
    @pytest.fixture(scope="class")
    @classmethod
    def refined(cls, predictor, request):
        monkeypatch = pytest.MonkeyPatch()
        request.addfinalizer(monkeypatch.undo)
        monkeypatch.setattr(predictor, "predict_anchors", cls._inconsistent)
        return predictor.predict(**PARAMETERS)

    def test_refinement_actually_fired(self, refined):
        assert refined.refinement is not None
        assert refined.refinement.n_pareto > 0
        assert any("NSGA-II refined" in w for w in refined.warnings)

    def test_fracture_strength_is_still_the_drop_ratio_times_ultimate(self, refined):
        assert refined.anchors.fracture_MPa == pytest.approx(
            refined.anchors.uts_MPa * POST_UTS_DROP_RATIO
        )

    def test_fracture_strain_is_still_uniform_strain_over_its_ratio(self, refined):
        assert refined.anchors.fracture_strain_pct == pytest.approx(
            refined.anchors.uniform_strain_pct / UNIFORM_TO_FRACTURE_STRAIN_RATIO
        )

    def test_the_reported_scalars_carry_the_same_couplings(self, refined):
        """The dashboard reads scalars, not anchors, so they are checked separately."""
        assert refined.scalars["fracture_MPa"] == pytest.approx(
            refined.scalars["uts_MPa"] * POST_UTS_DROP_RATIO
        )
        assert refined.scalars["fracture_strain_pct"] == pytest.approx(
            refined.scalars["uniform_strain_pct"] / UNIFORM_TO_FRACTURE_STRAIN_RATIO
        )

    def test_the_violation_it_was_run_for_is_reduced(self, refined):
        assert refined.anchors.yield_MPa < refined.anchors.uts_MPa
