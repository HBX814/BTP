"""The predictor's derived anchors, checked as invariants rather than fixed numbers.

Asserting exact predicted values would make these tests fail whenever the dataset
grows, which is the opposite of useful. What must hold regardless of the data is the
structural coupling and the ordering it guarantees.
"""

import pytest

from src.models.curve import POST_UTS_DROP_RATIO, UNIFORM_TO_FRACTURE_STRAIN_RATIO
from src.models.curve_bakeoff import ANCHOR_MODELS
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
